"""The admin service: the admin page and its API, a process of its own.

    uvicorn llm_gateway.admin.app:app --host 127.0.0.1 --port 8001

It is the control plane, kept off the request path: the gateway reads what the admin writes from
Postgres (with each app key, cached for AUTH_CACHE_TTL_S), so the admin can be down, redeployed
or busy replaying without a request noticing, and its port can live on the operators' network
only, never behind the gateway's ingress. Every API route needs an admin key besides.

The page is static (admin/static/): a script that calls the API with the admin key in a header.
No cookies, so no cross-site request forgery; the page builds every element from text, never
from HTML, and the Content-Security-Policy allows only its own script, so logged prompts can't
run as code in an admin's browser.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from zoneinfo import ZoneInfo

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from redis.exceptions import RedisError
from sqlalchemy.exc import DBAPIError, IntegrityError, InterfaceError, OperationalError
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from llm_gateway.admin import api
from llm_gateway.admin.queries import find_admin_key
from llm_gateway.cache.store import CacheStore
from llm_gateway.config import get_settings
from llm_gateway.db import make_engine
from llm_gateway.errors import (
    ConflictError,
    GatewayError,
    InvalidRequestError,
    NotFoundError,
    ServiceUnavailableError,
    install_error_handlers,
)
from llm_gateway.limits.ledger import UsageLedger
from llm_gateway.main import make_redis
from llm_gateway.observability.logging import setup_logging
from llm_gateway.observability.middleware import ObservabilityMiddleware
from llm_gateway.providers.registry import build_providers
from llm_gateway.routing.catalog import build_catalog
from llm_gateway.routing.circuit import Circuits
from llm_gateway.routing.router import Router

log = structlog.get_logger()

STATIC = Path(__file__).parent / "static"

SECURITY_HEADERS = {
    "content-security-policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "cache-control": "no-store",  # responses carry new keys' secrets and logged prompts
}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Replays call models, so the admin has its own providers, circuits (shared with the
    gateway through Redis) and ledger."""
    settings = get_settings()
    app.state.db = make_engine(settings)
    app.state.redis = make_redis(settings)
    app.state.cache_store = CacheStore(app.state.redis, timeout_s=60)  # purges scan the keyspace
    app.state.find_admin = partial(find_admin_key, app.state.db)
    app.state.timezone = ZoneInfo(settings.budget_timezone)
    app.state.catalog = build_catalog(settings)
    providers = build_providers(settings)
    circuits = Circuits(app.state.redis, timeout_s=settings.redis_timeout_s)
    app.state.router = Router(app.state.catalog, providers, circuits)
    app.state.ledger = UsageLedger(app.state.db)
    circuits.start()
    app.state.ledger.start()
    log.info("admin.startup")
    try:
        yield
    finally:
        await circuits.aclose()
        await providers.aclose()
        await app.state.ledger.aclose()
        await app.state.redis.aclose()
        await app.state.db.dispose()
        log.info("admin.shutdown")


class SecurityHeaders:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    headers[name] = value
            await send(message)

        await self.app(scope, receive, send_with_headers)


def create_admin_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_json)
    app = FastAPI(
        title="LLM Gateway admin",
        lifespan=lifespan,
        docs_url=None,  # Swagger's page loads from a CDN, which the page's policy refuses
        redoc_url=None,
        openapi_url=None,
        telemetry={"tracing": False, "metrics": False, "logs": False, "auto_configure": False},
    )
    app.add_middleware(SecurityHeaders)
    app.add_middleware(ObservabilityMiddleware)
    install_error_handlers(app)
    app.add_exception_handler(IntegrityError, _integrity_error)
    for unavailable in (OperationalError, InterfaceError, OSError, TimeoutError, RedisError):
        app.add_exception_handler(unavailable, _unavailable)
    app.include_router(api.router)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app


async def _integrity_error(request: Request, exc: Exception) -> JSONResponse:
    """What Postgres refused, by SQLSTATE: the slug or foreign key the API's checks don't cover."""
    assert isinstance(exc, IntegrityError)
    match getattr(exc.orig, "sqlstate", None):
        case "23505":
            error: GatewayError = ConflictError("it already exists", code="already_exists")
        case "23503":
            error = NotFoundError("no such app", param="app_id", code="app_not_found")
        case _:
            error = InvalidRequestError(f"refused by the database: {exc.orig}")
    return await _send(request, error)


async def _unavailable(request: Request, exc: Exception) -> JSONResponse:
    if isinstance(exc, DBAPIError) and not exc.connection_invalidated:
        if not isinstance(exc, OperationalError | InterfaceError):
            raise exc
    log.warning("admin.store_unavailable", error=f"{type(exc).__name__}: {exc}"[:300])
    return await _send(request, ServiceUnavailableError("Postgres or Redis is unavailable"))


async def _send(request: Request, error: GatewayError) -> JSONResponse:
    body = error.to_body()
    request.state.error = body.error
    return JSONResponse(body.model_dump(), status_code=error.status_code, headers=error.headers())


app = create_admin_app()

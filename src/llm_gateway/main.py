from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import partial

import structlog
from fastapi import FastAPI
from redis.asyncio import Redis

from llm_gateway.api import health, v1
from llm_gateway.auth.queries import find_active_key
from llm_gateway.auth.store import KeyStore
from llm_gateway.config import get_settings
from llm_gateway.db import make_engine
from llm_gateway.errors import install_error_handlers
from llm_gateway.observability.logging import RequestLoggingMiddleware, setup_logging
from llm_gateway.providers.registry import build_providers

log = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Create shared clients once per process; every request reuses their connection pools."""
    settings = get_settings()
    app.state.db = make_engine(settings)
    app.state.redis = Redis.from_url(settings.redis_url.get_secret_value())
    app.state.providers = build_providers(settings)
    app.state.keys = KeyStore(
        partial(find_active_key, app.state.db),
        ttl_s=settings.auth_cache_ttl_s,
        timeout_s=settings.auth_lookup_timeout_s,
    )
    log.info("startup", providers=sorted(app.state.providers.chat))
    try:
        yield
    finally:
        await app.state.providers.aclose()
        await app.state.keys.drain()
        await app.state.redis.aclose()
        await app.state.db.dispose()
        log.info("shutdown")


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_json)

    app = FastAPI(title="LLM Gateway", lifespan=lifespan)
    app.add_middleware(RequestLoggingMiddleware)
    install_error_handlers(app)
    app.include_router(health.router)
    app.include_router(v1.router)
    return app


app = create_app()

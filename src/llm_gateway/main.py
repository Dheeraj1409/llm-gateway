from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import partial

import structlog
from fastapi import FastAPI
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import ConnectionError as RedisConnectionError

from llm_gateway.api import health, v1
from llm_gateway.auth.queries import find_active_key
from llm_gateway.auth.store import KeyStore
from llm_gateway.config import Settings, get_settings
from llm_gateway.db import make_engine
from llm_gateway.errors import install_error_handlers
from llm_gateway.limits.rate import RateLimiter
from llm_gateway.observability import metrics
from llm_gateway.observability.logging import setup_logging
from llm_gateway.observability.middleware import ObservabilityMiddleware
from llm_gateway.observability.tracing import setup_tracing
from llm_gateway.providers.registry import build_providers
from llm_gateway.routing.catalog import build_catalog
from llm_gateway.routing.circuit import Circuits
from llm_gateway.routing.router import Router

log = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Create shared clients once per process; every request reuses their connection pools."""
    settings = get_settings()
    tracer_provider = setup_tracing(settings)
    app.state.db = make_engine(settings)
    app.state.redis = make_redis(settings)
    app.state.limiter = RateLimiter(app.state.redis, timeout_s=settings.redis_timeout_s)
    app.state.providers = build_providers(settings)
    app.state.circuits = Circuits(app.state.redis, timeout_s=settings.redis_timeout_s)
    app.state.router = Router(build_catalog(settings), app.state.providers, app.state.circuits)
    app.state.circuits.start()
    app.state.keys = KeyStore(
        partial(find_active_key, app.state.db),
        ttl_s=settings.auth_cache_ttl_s,
        timeout_s=settings.auth_lookup_timeout_s,
    )
    log.info(
        "startup", providers=sorted(app.state.providers.chat), tracing=tracer_provider is not None
    )
    try:
        yield
    finally:
        await app.state.circuits.aclose()
        await app.state.providers.aclose()
        await app.state.keys.drain()
        await app.state.limiter.drain()
        await app.state.redis.aclose()
        await app.state.db.dispose()
        if tracer_provider is not None:
            tracer_provider.shutdown()  # sends the spans still queued
        log.info("shutdown")


def make_redis(settings: Settings) -> Redis:
    """redis-py's defaults (5 s timeouts, 10 retries with back-off) would hold each request for
    up to a minute on a hung Redis. One immediate retry on a connection error replaces a pooled
    connection that died, e.g. when Redis restarted; a timeout isn't retried."""
    return Redis.from_url(
        settings.redis_url.get_secret_value(),
        socket_timeout=settings.redis_timeout_s,
        socket_connect_timeout=settings.redis_timeout_s,
        retry=Retry(NoBackoff(), 1, supported_errors=(RedisConnectionError,)),
    )


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_json)

    app = FastAPI(
        title="LLM Gateway",
        lifespan=lifespan,
        # Our middleware builds each request's trace and metrics. FastAPI's own OpenTelemetry
        # support turns on with any global tracer provider and would add a second root span.
        telemetry={"tracing": False, "metrics": False, "logs": False, "auto_configure": False},
    )
    app.add_middleware(ObservabilityMiddleware)
    install_error_handlers(app)
    app.include_router(health.router)
    app.include_router(metrics.router)
    app.include_router(v1.router)
    return app


app = create_app()

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import partial
from zoneinfo import ZoneInfo

import structlog
from fastapi import FastAPI
from redis.asyncio import BlockingConnectionPool, Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import RedisError

from llm_gateway.api import health, v1
from llm_gateway.auth.queries import find_active_key
from llm_gateway.auth.store import KeyStore
from llm_gateway.cache.embedder import Embedder, load_embedder
from llm_gateway.cache.store import CacheStore
from llm_gateway.config import Settings, get_settings
from llm_gateway.db import make_engine
from llm_gateway.errors import install_error_handlers
from llm_gateway.limits import ledger
from llm_gateway.limits.budget import BudgetGuard
from llm_gateway.limits.ledger import UsageLedger
from llm_gateway.limits.rate import RateLimiter
from llm_gateway.observability import metrics
from llm_gateway.observability.logging import setup_logging
from llm_gateway.observability.middleware import ObservabilityMiddleware
from llm_gateway.observability.request_log import RequestLog
from llm_gateway.observability.tracing import setup_tracing
from llm_gateway.pipeline.admission import Admission
from llm_gateway.pipeline.cache import Cache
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
    app.state.ledger = UsageLedger(app.state.db)
    app.state.admission = Admission(
        RateLimiter(app.state.redis, timeout_s=settings.redis_timeout_s),
        BudgetGuard(
            app.state.redis,
            partial(ledger.spent, app.state.db),
            timeout_s=settings.redis_timeout_s,
        ),
        app.state.ledger,
        ZoneInfo(settings.budget_timezone),
    )
    embedder = load_embedder(settings.cache_embedder_dir, workers=settings.cache_embed_workers)
    app.state.cache = Cache(await _cache_store(app.state.redis, settings, embedder), embedder)
    app.state.providers = build_providers(settings)
    app.state.circuits = Circuits(app.state.redis, timeout_s=settings.redis_timeout_s)
    app.state.router = Router(build_catalog(settings), app.state.providers, app.state.circuits)
    app.state.request_log = RequestLog(app.state.db)
    app.state.circuits.start()
    app.state.ledger.start()
    app.state.request_log.start()
    app.state.keys = KeyStore(
        partial(find_active_key, app.state.db),
        ttl_s=settings.auth_cache_ttl_s,
        timeout_s=settings.auth_lookup_timeout_s,
    )
    log.info(
        "startup",
        providers=sorted(app.state.providers.chat),
        tracing=tracer_provider is not None,
        cache_embedder=None if embedder is None else embedder.name,
    )
    try:
        yield
    finally:
        await app.state.circuits.aclose()
        await app.state.providers.aclose()
        await app.state.keys.drain()
        await app.state.admission.drain()
        await app.state.ledger.aclose()  # after the settlements, which record into it
        await app.state.request_log.aclose()
        await app.state.cache.drain()
        if embedder is not None:
            embedder.close()
        await app.state.redis.aclose()
        await app.state.db.dispose()
        if tracer_provider is not None:
            tracer_provider.shutdown()  # sends the spans still queued
        log.info("shutdown")


async def _cache_store(redis: Redis, settings: Settings, embedder: Embedder | None) -> CacheStore:
    """Without an embedder, or if Redis can't hold the vector index, the store matches exactly.
    An index Redis refused now is retried when a search finds it missing."""
    if embedder is None:
        return CacheStore(redis, timeout_s=settings.redis_timeout_s)
    store = CacheStore(
        redis, timeout_s=settings.redis_timeout_s, embedder=embedder.name, dim=embedder.dim
    )
    try:
        async with asyncio.timeout(settings.redis_timeout_s):
            await store.ensure_index()
    except (RedisError, OSError, TimeoutError) as e:
        # e.g. "Cannot create index on db != 0": RediSearch indexes database 0 only
        log.warning("cache.index_failed", error=f"{type(e).__name__}: {e}")
    return store


def make_redis(settings: Settings) -> Redis:
    """redis-py's defaults (5 s timeouts, 10 retries with back-off) would hold each request for
    up to a minute on a hung Redis. One immediate retry on a connection error replaces a pooled
    connection that died, e.g. when Redis restarted; a timeout isn't retried.

    Its default pool also fails a call outright once 100 connections are in use. A burst of 50
    concurrent requests gets there (each makes up to two calls, and two settlements follow in
    the background), and the error looked like an outage: the rate limits failed open, the
    budgets closed. A blocking pool makes a call wait for a free connection instead. The wait
    has no limit of its own: every caller's asyncio.timeout bounds it, and ends it as a timeout
    rather than a connection error, which would make the budgets skip Redis."""
    pool = BlockingConnectionPool.from_url(
        settings.redis_url.get_secret_value(),
        max_connections=settings.redis_max_connections,
        timeout=None,
        socket_timeout=settings.redis_timeout_s,
        socket_connect_timeout=settings.redis_timeout_s,
        retry=Retry(NoBackoff(), 1, supported_errors=(RedisConnectionError,)),
    )
    return Redis.from_pool(pool)  # the client owns the pool: aclose() closes it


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

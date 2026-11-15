from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import create_async_engine

from llm_gateway.api import health
from llm_gateway.config import get_settings
from llm_gateway.errors import install_error_handlers
from llm_gateway.observability.logging import RequestLoggingMiddleware, setup_logging
from llm_gateway.providers.registry import build_providers

log = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Create shared clients once per process; every request reuses their connection pools."""
    settings = get_settings()
    app.state.db = create_async_engine(settings.database_url.get_secret_value())
    app.state.redis = Redis.from_url(settings.redis_url.get_secret_value())
    app.state.providers = build_providers(settings)
    log.info("startup", providers=sorted(app.state.providers))
    try:
        yield
    finally:
        for provider in app.state.providers.values():
            await provider.aclose()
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
    return app


app = create_app()

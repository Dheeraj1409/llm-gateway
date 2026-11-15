import asyncio

import structlog
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

log = structlog.get_logger()
router = APIRouter(prefix="/health", tags=["health"])

CHECK_TIMEOUT_S = 1.0


@router.get("/live")
async def live() -> dict[str, str]:
    """The process is up. Must not touch dependencies, or a DB blip restarts every replica."""
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request) -> JSONResponse:
    """The process can serve traffic. A load balancer stops sending requests while this is 503.

    Redis is reported but doesn't decide it: the rate limits (and later the cache) fail open,
    so requests still work without Redis. If its outage failed this check, every replica would
    leave the load balancer at once, turning a degraded gateway into a dead one."""
    postgres_ok, redis_ok = await asyncio.gather(
        _check_postgres(request.app.state.db),
        _check_redis(request.app.state.redis),
    )
    status = "ready" if redis_ok else "degraded"
    return JSONResponse(
        status_code=200 if postgres_ok else 503,
        content={
            "status": status if postgres_ok else "unavailable",
            "checks": {
                "postgres": "ok" if postgres_ok else "down",
                "redis": "ok" if redis_ok else "down",
            },
        },
    )


async def _check_postgres(engine: AsyncEngine) -> bool:
    try:
        async with asyncio.timeout(CHECK_TIMEOUT_S):
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        log.warning("health.postgres_down", error=repr(exc))
        return False


async def _check_redis(redis: Redis) -> bool:
    try:
        async with asyncio.timeout(CHECK_TIMEOUT_S):
            await redis.ping()
        return True
    except Exception as exc:
        log.warning("health.redis_down", error=repr(exc))
        return False

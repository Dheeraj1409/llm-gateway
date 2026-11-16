"""SQL for cache rules: the admin tools write them here, and the gateway reads them together
with the app's key (auth/queries.py)."""

from collections.abc import Iterable, Sequence
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from llm_gateway.cache.policy import CachePolicy
from llm_gateway.db import cache_rules

_c = cache_rules.c
COLUMNS = (_c.feature, _c.mode, _c.scope, _c.similarity, _c.ttl_s)


def to_policies(rows: Iterable[Sequence[Any]]) -> dict[str, CachePolicy]:
    """(feature, mode, scope, similarity, ttl_s) rows, by feature."""
    return {
        feature: CachePolicy(mode, scope, similarity, ttl_s)
        for feature, mode, scope, similarity, ttl_s in rows
    }


async def list_policies(engine: AsyncEngine, app_id: str) -> dict[str, CachePolicy]:
    stmt = select(*COLUMNS).where(_c.app_id == app_id).order_by(_c.feature)
    async with engine.connect() as conn:
        return to_policies((await conn.execute(stmt)).all())


async def set_policy(
    engine: AsyncEngine, app_id: str, feature: str, policy: CachePolicy | None
) -> None:
    """Replaces the feature's rule; None deletes it, so the feature gets the default."""
    if policy is None:
        stmt = delete(cache_rules).where(_c.app_id == app_id, _c.feature == feature)
    else:
        values = {
            "mode": policy.mode,
            "scope": policy.scope,
            "similarity": policy.similarity,
            "ttl_s": policy.ttl_s,
        }
        stmt = (
            insert(cache_rules)
            .values(app_id=app_id, feature=feature, **values)
            .on_conflict_do_update(
                index_elements=[_c.app_id, _c.feature], set_=values | {"updated_at": func.now()}
            )
        )
    async with engine.begin() as conn:
        await conn.execute(stmt)

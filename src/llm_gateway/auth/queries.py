"""SQL for apps and their keys: the lookup the gateway runs, and the writes the admin tools run."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import JSON, func, insert, select, update
from sqlalchemy.ext.asyncio import AsyncEngine

from llm_gateway.auth import keys
from llm_gateway.auth.keys import AppKey
from llm_gateway.cache import queries as caching
from llm_gateway.db import app_keys, apps, cache_rules, guardrail_rules, routing_rules
from llm_gateway.guardrails import queries as guarding
from llm_gateway.limits.budget import Budgets, to_nano
from llm_gateway.limits.rate import RateLimits
from llm_gateway.routing import queries as routing

_LIMITS = (apps.c.rpm_limit, apps.c.tpm_limit, apps.c.user_rpm_limit, apps.c.user_tpm_limit)
_BUDGETS = (apps.c.daily_budget_usd, apps.c.monthly_budget_usd)
# The app's routing, cache and guardrail rules, each as one JSON array of rows (NULL if none),
# so the lookup stays one round trip. SQLAlchemy correlates app_keys to the UPDATE's row.
_RULES = (
    select(func.json_agg(func.json_build_array(*routing.COLUMNS), type_=JSON))
    .where(routing_rules.c.app_id == app_keys.c.app_id)
    .scalar_subquery()
)
_CACHE_RULES = (
    select(func.json_agg(func.json_build_array(*caching.COLUMNS), type_=JSON))
    .where(cache_rules.c.app_id == app_keys.c.app_id)
    .scalar_subquery()
)
_GUARDRAIL_RULES = (
    select(func.json_agg(func.json_build_array(*guarding.COLUMNS), type_=JSON))
    .where(guardrail_rules.c.app_id == app_keys.c.app_id)
    .scalar_subquery()
)


async def find_active_key(engine: AsyncEngine, digest: bytes) -> AppKey | None:
    """The key with this hash, unless revoked, with its app's limits, budgets, routing rules,
    cache rules, guardrail rules and request log setting. Records the use in the same round
    trip. The key cache holds those too, so a change reaches every gateway process within the
    cache TTL, like a revocation."""
    stmt = (
        update(app_keys)
        .where(
            app_keys.c.key_hash == digest,
            app_keys.c.revoked_at.is_(None),
            app_keys.c.app_id == apps.c.id,
        )
        .values(last_used_at=func.now())
        .returning(
            app_keys.c.id,
            app_keys.c.app_id,
            _RULES.label("rules"),
            _CACHE_RULES.label("cache_rules"),
            _GUARDRAIL_RULES.label("guardrail_rules"),
            *_LIMITS,
            *_BUDGETS,
            apps.c.log_days,
        )
    )
    async with engine.begin() as conn:
        row = (await conn.execute(stmt)).one_or_none()
    if row is None:
        return None
    return AppKey(
        key_id=row.id,
        app_id=row.app_id,
        limits=RateLimits(*row[5:9]),
        budgets=_budgets(row[9:11]),
        routing=routing.to_rules(row.rules or ()),
        caching=caching.to_policies(row.cache_rules or ()),
        guardrails=guarding.to_policies(row.guardrail_rules or ()),
        log_days=row.log_days,
    )


async def create_app(engine: AsyncEngine, app_id: str) -> None:
    async with engine.begin() as conn:
        await conn.execute(insert(apps).values(id=app_id))


async def set_limits(
    engine: AsyncEngine, app_id: str, changes: Mapping[str, int | None]
) -> RateLimits | None:
    """Applies `changes` (field of RateLimits -> value, None to remove the limit) and returns the
    app's limits; None if there is no such app. With no changes it only reads them."""
    if changes:
        values = {f"{name}_limit": value for name, value in changes.items()}
        stmt = update(apps).where(apps.c.id == app_id).values(values).returning(*_LIMITS)
    else:
        stmt = select(*_LIMITS).where(apps.c.id == app_id)
    async with engine.begin() as conn:
        row = (await conn.execute(stmt)).one_or_none()
    return None if row is None else RateLimits(*row)


async def set_budgets(
    engine: AsyncEngine, app_id: str, changes: Mapping[str, Decimal | None]
) -> Budgets | None:
    """Applies `changes` ("daily" or "monthly" -> US dollars, None to remove the budget) and
    returns the app's budgets; None if there is no such app. With no changes it only reads."""
    if changes:
        values = {f"{period}_budget_usd": amount for period, amount in changes.items()}
        stmt = update(apps).where(apps.c.id == app_id).values(values).returning(*_BUDGETS)
    else:
        stmt = select(*_BUDGETS).where(apps.c.id == app_id)
    async with engine.begin() as conn:
        row = (await conn.execute(stmt)).one_or_none()
    return None if row is None else _budgets(row)


def _budgets(dollars: Sequence[Decimal | None]) -> Budgets:
    daily, monthly = dollars
    return Budgets(to_nano(daily), to_nano(monthly))


async def create_key(engine: AsyncEngine, app_id: str, name: str) -> tuple[UUID, str]:
    """Returns the key's id and its secret, which exists nowhere else afterwards."""
    new = keys.generate()
    stmt = (
        insert(app_keys)
        .values(app_id=app_id, key_hash=new.digest, prefix=new.prefix, name=name)
        .returning(app_keys.c.id)
    )
    async with engine.begin() as conn:
        key_id = (await conn.execute(stmt)).scalar_one()
    return key_id, new.secret


async def revoke_key(engine: AsyncEngine, key_id: UUID) -> bool:
    """False if there is no such key or it was already revoked."""
    stmt = (
        update(app_keys)
        .where(app_keys.c.id == key_id, app_keys.c.revoked_at.is_(None))
        .values(revoked_at=func.now())
    )
    async with engine.begin() as conn:
        return (await conn.execute(stmt)).rowcount == 1


@dataclass(frozen=True, slots=True)
class KeyInfo:
    id: UUID
    app_id: str
    prefix: str
    name: str
    created_at: datetime
    last_used_at: datetime | None
    revoked_at: datetime | None


async def list_keys(engine: AsyncEngine, app_id: str | None = None) -> list[KeyInfo]:
    c = app_keys.c
    stmt = select(
        c.id, c.app_id, c.prefix, c.name, c.created_at, c.last_used_at, c.revoked_at
    ).order_by(c.app_id, c.created_at)
    if app_id is not None:
        stmt = stmt.where(c.app_id == app_id)
    async with engine.connect() as conn:
        rows = (await conn.execute(stmt)).all()
    return [KeyInfo(*row) for row in rows]

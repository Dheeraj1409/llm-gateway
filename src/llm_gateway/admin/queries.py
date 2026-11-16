"""SQL the admin tools run: admin keys, apps and their settings, spend reports. App keys are in
auth/queries.py, and each kind of rule in its own module's queries.py."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import func, insert, select, update
from sqlalchemy.ext.asyncio import AsyncEngine

from llm_gateway.auth import keys
from llm_gateway.db import admin_keys, app_keys, apps, usage_daily

# What PATCH /api/apps/{app} and gateway-admin can change; None removes a limit or a budget,
# or stops keeping the app's requests.
SETTINGS = (
    "rpm_limit",
    "tpm_limit",
    "user_rpm_limit",
    "user_tpm_limit",
    "daily_budget_usd",
    "monthly_budget_usd",
    "log_days",
)


@dataclass(frozen=True, slots=True)
class AppSettings:
    id: str
    created_at: datetime
    rpm_limit: int | None
    tpm_limit: int | None
    user_rpm_limit: int | None
    user_tpm_limit: int | None
    daily_budget_usd: Decimal | None
    monthly_budget_usd: Decimal | None
    log_days: int | None
    active_keys: int


_ACTIVE_KEYS = (
    select(func.count())
    .where(app_keys.c.app_id == apps.c.id, app_keys.c.revoked_at.is_(None))
    .scalar_subquery()
)
_APP = (apps.c.id, apps.c.created_at, *(apps.c[name] for name in SETTINGS))


async def list_apps(engine: AsyncEngine) -> list[AppSettings]:
    stmt = select(*_APP, _ACTIVE_KEYS).order_by(apps.c.id)
    async with engine.connect() as conn:
        return [AppSettings(*row) for row in await conn.execute(stmt)]


async def app_settings(
    engine: AsyncEngine, app_id: str, changes: Mapping[str, Any] | None = None
) -> AppSettings | None:
    """Applies `changes` (names from SETTINGS) and returns the app's settings; None if there is
    no such app. With no changes it only reads them."""
    if changes:
        stmt = (
            update(apps)
            .where(apps.c.id == app_id)
            .values(dict(changes))
            .returning(*_APP, _ACTIVE_KEYS)
        )
    else:
        stmt = select(*_APP, _ACTIVE_KEYS).where(apps.c.id == app_id)
    async with engine.begin() as conn:
        row = (await conn.execute(stmt)).one_or_none()
    return None if row is None else AppSettings(*row)


async def features(engine: AsyncEngine, app_id: str, since: date) -> list[str]:
    """The features that reached a model or the cache since `since`, for the admin page."""
    c = usage_daily.c
    stmt = (
        select(c.feature).distinct().where(c.app_id == app_id, c.day >= since).order_by(c.feature)
    )
    async with engine.connect() as conn:
        return list((await conn.scalars(stmt)).all())


async def top_features(
    engine: AsyncEngine, since: date, until: date, limit: int = 25
) -> list[dict[str, Any]]:
    """Spend per app and feature over the days from `since` to `until`, most first. Money in
    nano-dollars."""
    c = usage_daily.c
    cost = func.sum(c.cost_nano_usd)
    stmt = (
        select(
            c.app_id,
            c.feature,
            func.sum(c.requests).label("requests"),
            func.sum(c.cache_hits).label("cache_hits"),
            func.sum(c.prompt_tokens).label("prompt_tokens"),
            func.sum(c.completion_tokens).label("completion_tokens"),
            cost.label("cost_nano_usd"),
            func.sum(c.saved_nano_usd).label("saved_nano_usd"),
        )
        .where(c.day >= since, c.day <= until)
        .group_by(c.app_id, c.feature)
        .order_by(cost.desc(), c.app_id, c.feature)
        .limit(limit)
    )
    async with engine.connect() as conn:
        rows = await conn.execute(stmt)
        return [
            {name: value if isinstance(value, str) else int(value) for name, value in r.items()}
            for r in rows.mappings()
        ]


# ---------------------------------------------------------------- admin keys


@dataclass(frozen=True, slots=True)
class AdminKey:
    id: UUID
    name: str


@dataclass(frozen=True, slots=True)
class AdminKeyInfo:
    id: UUID
    name: str
    prefix: str
    created_at: datetime
    last_used_at: datetime | None
    revoked_at: datetime | None


async def create_admin_key(engine: AsyncEngine, name: str) -> tuple[UUID, str]:
    """Returns the key's id and its secret, which exists nowhere else afterwards."""
    new = keys.generate(keys.ADMIN_PREFIX)
    stmt = (
        insert(admin_keys)
        .values(name=name, key_hash=new.digest, prefix=new.prefix)
        .returning(admin_keys.c.id)
    )
    async with engine.begin() as conn:
        key_id = (await conn.execute(stmt)).scalar_one()
    return key_id, new.secret


async def find_admin_key(engine: AsyncEngine, digest: bytes) -> AdminKey | None:
    """The admin key with this hash, unless revoked, recording its use. Read on every admin
    request, uncached: admin traffic is light, and a revocation applies at once."""
    c = admin_keys.c
    stmt = (
        update(admin_keys)
        .where(c.key_hash == digest, c.revoked_at.is_(None))
        .values(last_used_at=func.now())
        .returning(c.id, c.name)
    )
    async with engine.begin() as conn:
        row = (await conn.execute(stmt)).one_or_none()
    return None if row is None else AdminKey(*row)


async def list_admin_keys(engine: AsyncEngine) -> Sequence[AdminKeyInfo]:
    c = admin_keys.c
    stmt = select(c.id, c.name, c.prefix, c.created_at, c.last_used_at, c.revoked_at).order_by(
        c.created_at
    )
    async with engine.connect() as conn:
        return [AdminKeyInfo(*row) for row in await conn.execute(stmt)]


async def revoke_admin_key(engine: AsyncEngine, key_id: UUID) -> bool:
    """False if there is no such key or it was already revoked."""
    c = admin_keys.c
    stmt = (
        update(admin_keys)
        .where(c.id == key_id, c.revoked_at.is_(None))
        .values(revoked_at=func.now())
    )
    async with engine.begin() as conn:
        return (await conn.execute(stmt)).rowcount == 1

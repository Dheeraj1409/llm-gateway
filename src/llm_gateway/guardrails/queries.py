"""SQL for guardrail rules: the admin tools write them here, and the gateway reads them together
with the app's key (auth/queries.py)."""

from collections.abc import Iterable, Sequence
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from llm_gateway.db import guardrail_rules
from llm_gateway.guardrails.policy import GuardrailPolicy

_c = guardrail_rules.c
COLUMNS = (_c.feature, _c.pii, _c.restore, _c.injection, _c.deny, _c.leaks, _c.format)


def to_policies(rows: Iterable[Sequence[Any]]) -> dict[str, GuardrailPolicy]:
    """(feature, pii, restore, injection, deny, leaks, format) rows, by feature."""
    return {
        feature: GuardrailPolicy(pii, restore, injection, tuple(deny), leaks, format)
        for feature, pii, restore, injection, deny, leaks, format in rows
    }


async def list_policies(engine: AsyncEngine, app_id: str) -> dict[str, GuardrailPolicy]:
    stmt = select(*COLUMNS).where(_c.app_id == app_id).order_by(_c.feature)
    async with engine.connect() as conn:
        return to_policies((await conn.execute(stmt)).all())


async def set_policy(
    engine: AsyncEngine, app_id: str, feature: str, policy: GuardrailPolicy | None
) -> None:
    """Replaces the feature's rule; None deletes it, so the feature gets the default."""
    if policy is None:
        stmt = delete(guardrail_rules).where(_c.app_id == app_id, _c.feature == feature)
    else:
        values = {
            "pii": policy.pii,
            "restore": policy.restore,
            "injection": policy.injection,
            "deny": list(policy.deny),
            "leaks": policy.leaks,
            "format": policy.format,
        }
        stmt = (
            insert(guardrail_rules)
            .values(app_id=app_id, feature=feature, **values)
            .on_conflict_do_update(
                index_elements=[_c.app_id, _c.feature], set_=values | {"updated_at": func.now()}
            )
        )
    async with engine.begin() as conn:
        await conn.execute(stmt)

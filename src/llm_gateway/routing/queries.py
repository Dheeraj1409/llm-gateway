"""SQL for routing rules: the admin tools write them here, and the gateway reads them together
with the app's key (auth/queries.py)."""

from collections.abc import Iterable, Sequence
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from llm_gateway.db import routing_rules
from llm_gateway.routing.rules import Experiment, RoutingRule

_c = routing_rules.c
COLUMNS = (_c.feature, _c.model, _c.experiment_model, _c.experiment_percent)


def to_rules(rows: Iterable[Sequence[Any]]) -> dict[str, RoutingRule]:
    """(feature, model, experiment_model, experiment_percent) rows, by feature."""
    rules: dict[str, RoutingRule] = {}
    for feature, model, experiment_model, percent in rows:
        experiment = None if experiment_model is None else Experiment(experiment_model, percent)
        rules[feature] = RoutingRule(model, experiment)
    return rules


async def list_rules(engine: AsyncEngine, app_id: str) -> dict[str, RoutingRule]:
    stmt = select(*COLUMNS).where(_c.app_id == app_id).order_by(_c.feature)
    async with engine.connect() as conn:
        return to_rules((await conn.execute(stmt)).all())


async def set_rule(engine: AsyncEngine, app_id: str, feature: str, rule: RoutingRule) -> None:
    """Replaces the feature's rule. A rule that changes nothing deletes it."""
    if rule == RoutingRule():
        stmt = delete(routing_rules).where(_c.app_id == app_id, _c.feature == feature)
    else:
        experiment = rule.experiment
        values = {
            "model": rule.model,
            "experiment_model": None if experiment is None else experiment.model,
            "experiment_percent": None if experiment is None else experiment.percent,
        }
        stmt = (
            insert(routing_rules)
            .values(app_id=app_id, feature=feature, **values)
            .on_conflict_do_update(
                index_elements=[_c.app_id, _c.feature], set_=values | {"updated_at": func.now()}
            )
        )
    async with engine.begin() as conn:
        await conn.execute(stmt)

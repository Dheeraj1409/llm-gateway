"""The admin API: JSON under /api for the admin page (admin/static/). Every route needs an admin
key (admin/auth.py).

Changes go to Postgres, where gateway processes read them with each app key, so they apply
within AUTH_CACHE_TTL_S, as with gateway-admin. Each change is logged as an admin.change line,
which names the admin: the audit trail. Money goes out in US dollars: budgets as decimal
strings (exact, as set), spend as numbers. A rule for an app that doesn't exist fails its
foreign key, which admin/app.py turns into a 404.
"""

import asyncio
import json
from collections.abc import Callable
from dataclasses import asdict
from datetime import date, datetime, timedelta, tzinfo
from decimal import Decimal
from typing import Annotated, Any
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, Path, Query, Request, Response
from pydantic import Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from llm_gateway.admin import queries as admin_queries
from llm_gateway.admin.auth import Admin, authenticate
from llm_gateway.admin.queries import AppSettings
from llm_gateway.admin.replay import replay
from llm_gateway.auth import queries
from llm_gateway.cache import queries as caching
from llm_gateway.cache.policy import (
    DEFAULT_POLICY,
    DEFAULT_TTL_S,
    MAX_TTL_S,
    CachePolicy,
    Mode,
    Scope,
)
from llm_gateway.cache.store import CacheStore
from llm_gateway.config import get_settings
from llm_gateway.db import FEATURE, MAX_LOG_DAYS, SLUG
from llm_gateway.errors import ConflictError, InvalidRequestError, NotFoundError
from llm_gateway.guardrails import queries as guarding
from llm_gateway.guardrails.policy import (
    DEFAULT_GUARDRAILS,
    MAX_DENY_PHRASES,
    MAX_PHRASE_CHARS,
    Action,
    FormatAction,
    GuardrailPolicy,
    LeakAction,
    PiiMode,
)
from llm_gateway.guardrails.scan import normalize_phrase
from llm_gateway.limits import ledger
from llm_gateway.limits.budget import periods
from llm_gateway.observability import request_log
from llm_gateway.routing import queries as routing
from llm_gateway.routing.catalog import NANO_PER_USD, TIERS, Catalog
from llm_gateway.routing.router import Router
from llm_gateway.routing.rules import Experiment, RoutingRule
from llm_gateway.schemas.common import StrictModel

log = structlog.get_logger()
router = APIRouter(prefix="/api", dependencies=[Depends(authenticate)])

AppId = Annotated[str, Path(pattern=SLUG)]
Feature = Annotated[str, Path(pattern=FEATURE)]
Limit = Annotated[int, Field(gt=0, le=2**31 - 1)]  # apps.*_limit is an integer
# apps.*_budget_usd is numeric(16, 6)
Dollars = Annotated[Decimal, Field(gt=0, max_digits=16, decimal_places=6)]
FEATURES_SINCE_DAYS = 30


# ---------------------------------------------------------------- request bodies


class NewApp(StrictModel):
    id: str = Field(pattern=SLUG)


class AppChanges(StrictModel):
    """Only the fields sent change; null removes a limit or a budget, or stops keeping the
    app's requests (the ones kept are deleted within the hour)."""

    rpm_limit: Limit | None = None
    tpm_limit: Limit | None = None
    user_rpm_limit: Limit | None = None
    user_tpm_limit: Limit | None = None
    daily_budget_usd: Dollars | None = None
    monthly_budget_usd: Dollars | None = None
    log_days: int | None = Field(default=None, ge=1, le=MAX_LOG_DAYS)


class NewKey(StrictModel):
    name: str = Field(default="default", min_length=1, max_length=64)


class ExperimentIn(StrictModel):
    model: str
    percent: int = Field(ge=1, le=99)


class RuleIn(StrictModel):
    """Both null: the rule is deleted."""

    model: str | None = None
    experiment: ExperimentIn | None = None


class CacheIn(StrictModel):
    mode: Mode
    scope: Scope = "user"
    similarity: float | None = None
    ttl_s: int = Field(default=DEFAULT_TTL_S, ge=1, le=MAX_TTL_S)


class GuardrailsIn(StrictModel):
    pii: PiiMode = "mask"
    restore: bool = True
    injection: Action = "flag"
    deny: list[str] = Field(default_factory=list[str], max_length=MAX_DENY_PHRASES)
    leaks: LeakAction = "flag"
    format: FormatAction = "reprompt"


class Purge(StrictModel):
    feature: str | None = Field(default=None, pattern=FEATURE)


class ReplayIn(StrictModel):
    model: str = Field(min_length=1)


# ---------------------------------------------------------------- who, and what can be named


@router.get("/me")
async def me(admin: Admin) -> dict[str, Any]:
    return {"name": admin.name, "applies_within_s": get_settings().auth_cache_ttl_s}


@router.get("/models")
async def models(request: Request) -> dict[str, Any]:
    """rule: what a routing rule may name (the catalog). replay: what this deployment can call."""
    catalog: Catalog = request.app.state.catalog
    gateway_router: Router = request.app.state.router
    return {
        "tiers": list(TIERS),
        "rule": sorted(catalog.names()),
        "replay": gateway_router.chat_names(),
    }


# ---------------------------------------------------------------- apps


@router.get("/apps")
async def list_apps(request: Request) -> list[dict[str, Any]]:
    engine = _db(request)
    found, spent = await asyncio.gather(
        admin_queries.list_apps(engine),
        ledger.spent_by_app(engine, periods(_now(request))),
    )
    return [_app(app, spent.get(app.id)) for app in found]


@router.post("/apps", status_code=201)
async def create_app(request: Request, body: NewApp) -> dict[str, Any]:
    engine = _db(request)
    try:
        await queries.create_app(engine, body.id)
    except IntegrityError:
        raise ConflictError(f"app {body.id!r} already exists", code="already_exists") from None
    log.info("admin.change", action="create_app", app_id=body.id)
    return _app(await _settings(engine, body.id), None)


@router.get("/apps/{app_id}")
async def get_app(request: Request, app_id: AppId) -> dict[str, Any]:
    engine, now = _db(request), _now(request)
    since = now.date() - timedelta(days=FEATURES_SINCE_DAYS)
    settings = await _settings(engine, app_id)
    spent, keys, rules, caches, guards, features = await asyncio.gather(
        ledger.spent(engine, app_id, periods(now)),
        queries.list_keys(engine, app_id),
        routing.list_rules(engine, app_id),
        caching.list_policies(engine, app_id),
        guarding.list_policies(engine, app_id),
        admin_queries.features(engine, app_id, since),
    )
    return _app(settings, spent) | {
        "keys": [asdict(key) for key in keys],
        "routing": {feature: asdict(rule) for feature, rule in rules.items()},
        "cache": {feature: asdict(policy) for feature, policy in caches.items()},
        "guardrails": {feature: asdict(policy) for feature, policy in guards.items()},
        "defaults": {"cache": asdict(DEFAULT_POLICY), "guardrails": asdict(DEFAULT_GUARDRAILS)},
        "features": sorted(set(features) | rules.keys() | caches.keys() | guards.keys()),
    }


@router.patch("/apps/{app_id}")
async def change_app(request: Request, app_id: AppId, body: AppChanges) -> dict[str, Any]:
    changes = body.model_dump(include=body.model_fields_set)
    engine = _db(request)
    settings = await admin_queries.app_settings(engine, app_id, changes)
    if settings is None:
        raise _no_app(app_id)
    log.info("admin.change", action="app_settings", app_id=app_id, changes=_loggable(changes))
    spent = await ledger.spent(engine, app_id, periods(_now(request)))
    return _app(settings, spent)


# ---------------------------------------------------------------- app keys


@router.post("/apps/{app_id}/keys", status_code=201)
async def create_key(request: Request, app_id: AppId, body: NewKey) -> dict[str, Any]:
    """The secret is in this response only."""
    key_id, secret = await queries.create_key(_db(request), app_id, body.name)
    log.info("admin.change", action="create_key", app_id=app_id, key=str(key_id), name=body.name)
    return {"id": key_id, "name": body.name, "prefix": secret[:12], "key": secret}


@router.post("/keys/{key_id}/revoke")
async def revoke_key(request: Request, key_id: UUID) -> dict[str, Any]:
    if not await queries.revoke_key(_db(request), key_id):
        raise NotFoundError("no active key with that id", param="key_id", code="key_not_found")
    log.info("admin.change", action="revoke_key", key=str(key_id))
    return {"revoked": key_id, "applies_within_s": get_settings().auth_cache_ttl_s}


# ---------------------------------------------------------------- rules, per feature


@router.put("/apps/{app_id}/routing/{feature}")
async def set_routing(
    request: Request, app_id: AppId, feature: Feature, body: RuleIn
) -> dict[str, Any]:
    names = request.app.state.catalog.names()
    for param, model in (("model", body.model), ("experiment.model", _experiment_model(body))):
        if model is not None and model not in names:
            raise InvalidRequestError(
                f"{param}: {model!r} isn't a tier or a model of the catalog", param=param
            )
    experiment = body.experiment
    rule = RoutingRule(
        body.model, None if experiment is None else Experiment(experiment.model, experiment.percent)
    )
    await routing.set_rule(_db(request), app_id, feature, rule)
    _changed("routing_rule", app_id, feature, asdict(rule))
    return asdict(rule)


@router.delete("/apps/{app_id}/routing/{feature}", status_code=204)
async def delete_routing(request: Request, app_id: AppId, feature: Feature) -> Response:
    await routing.set_rule(_db(request), app_id, feature, RoutingRule())
    _changed("routing_rule", app_id, feature, None)
    return Response(status_code=204)


@router.put("/apps/{app_id}/cache/{feature}")
async def set_cache(
    request: Request, app_id: AppId, feature: Feature, body: CacheIn
) -> dict[str, Any]:
    policy = _valid(lambda: CachePolicy(body.mode, body.scope, body.similarity, body.ttl_s))
    await caching.set_policy(_db(request), app_id, feature, policy)
    _changed("cache_rule", app_id, feature, asdict(policy))
    return asdict(policy)


@router.delete("/apps/{app_id}/cache/{feature}", status_code=204)
async def delete_cache(request: Request, app_id: AppId, feature: Feature) -> Response:
    await caching.set_policy(_db(request), app_id, feature, None)
    _changed("cache_rule", app_id, feature, None)
    return Response(status_code=204)


@router.post("/apps/{app_id}/purge-cache")
async def purge_cache(request: Request, app_id: AppId, body: Purge) -> dict[str, int]:
    """Deletes the app's cached answers (or one feature's) now, e.g. after a wrong answer was
    found or a rule changed what may be stored."""
    store: CacheStore = request.app.state.cache_store
    deleted = await store.purge(app_id, body.feature)
    _changed("purge_cache", app_id, body.feature, {"deleted": deleted})
    return {"deleted": deleted}


@router.put("/apps/{app_id}/guardrails/{feature}")
async def set_guardrails(
    request: Request, app_id: AppId, feature: Feature, body: GuardrailsIn
) -> dict[str, Any]:
    deny = tuple(dict.fromkeys(normalize_phrase(phrase) for phrase in body.deny))
    if any(not 0 < len(phrase) <= MAX_PHRASE_CHARS for phrase in deny):
        raise InvalidRequestError(
            f"deny: each phrase must be 1 to {MAX_PHRASE_CHARS} characters", param="deny"
        )
    policy = _valid(
        lambda: GuardrailPolicy(
            body.pii, body.restore, body.injection, deny, body.leaks, body.format
        )
    )
    await guarding.set_policy(_db(request), app_id, feature, policy)
    _changed("guardrail_rule", app_id, feature, asdict(policy))
    return asdict(policy)


@router.delete("/apps/{app_id}/guardrails/{feature}", status_code=204)
async def delete_guardrails(request: Request, app_id: AppId, feature: Feature) -> Response:
    await guarding.set_policy(_db(request), app_id, feature, None)
    _changed("guardrail_rule", app_id, feature, None)
    return Response(status_code=204)


# ---------------------------------------------------------------- spend


@router.get("/spend")
async def spend(request: Request, days: Annotated[int, Query(ge=1, le=366)] = 7) -> dict[str, Any]:
    """The top-spending features over the last `days` days (today included), in the budget
    timezone. Replays show as feature _replay."""
    timezone: tzinfo = request.app.state.timezone
    until = _now(request).date()
    since = until - timedelta(days=days - 1)
    rows = await admin_queries.top_features(_db(request), since, until)
    return {
        "since": since,
        "until": until,
        "timezone": str(timezone),
        "features": [_money(row, "cost_nano_usd", "saved_nano_usd") for row in rows],
    }


# ---------------------------------------------------------------- the request log, and replay


@router.get("/apps/{app_id}/requests")
async def list_requests(
    request: Request,
    app_id: AppId,
    feature: Annotated[str | None, Query(pattern=FEATURE)] = None,
    user_id: Annotated[str | None, Query(max_length=128)] = None,
    before: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[dict[str, Any]]:
    rows = await request_log.recent(
        _db(request), app_id, feature=feature, user_id=user_id, before=before, limit=limit
    )
    return [_money(dict(row), "cost_nano_usd") for row in rows]


@router.get("/requests/{request_id}")
async def get_request(request: Request, request_id: UUID) -> dict[str, Any]:
    logged = await _logged(request, request_id)
    row = asdict(logged) | {
        "request": _json(logged.request),
        "answer": _json(logged.answer),
        "replayable": logged.request is not None,
    }
    return _money(row, "cost_nano_usd")


@router.post("/requests/{request_id}/replay")
async def replay_request(request: Request, request_id: UUID, body: ReplayIn) -> dict[str, Any]:
    logged = await _logged(request, request_id)
    state = request.app.state
    result = await replay(state.router, state.ledger, state.timezone, logged, body.model)
    return _money(asdict(result), "cost_nano_usd")


# ---------------------------------------------------------------- helpers


def _db(request: Request) -> AsyncEngine:
    return request.app.state.db


def _now(request: Request) -> datetime:
    return datetime.now(request.app.state.timezone)


async def _settings(engine: AsyncEngine, app_id: str) -> AppSettings:
    settings = await admin_queries.app_settings(engine, app_id)
    if settings is None:
        raise _no_app(app_id)
    return settings


async def _logged(request: Request, request_id: UUID) -> request_log.Logged:
    logged = await request_log.find(_db(request), request_id)
    if logged is None:
        raise NotFoundError(
            "no logged request with that id: its app doesn't keep requests, or it is older than "
            "the app's log_days",
            param="request_id",
            code="request_not_found",
        )
    return logged


def _app(settings: AppSettings, spent: list[int] | None) -> dict[str, Any]:
    """Budgets as decimal strings; spend in dollars, as the budgets count it (replays left
    out), in the current budget day and month."""
    row = asdict(settings)
    for name in ("daily_budget_usd", "monthly_budget_usd"):
        if (amount := row[name]) is not None:
            row[name] = format(amount.normalize(), "f")
    today, month = spent or (0, 0)
    return row | {"spent_today_usd": today / NANO_PER_USD, "spent_month_usd": month / NANO_PER_USD}


def _money(row: dict[str, Any], *nano: str) -> dict[str, Any]:
    """Swaps nano-dollar fields (name_nano_usd) for dollars (name_usd)."""
    for name in nano:
        amount = row.pop(name)
        row[name.replace("_nano_usd", "_usd")] = None if amount is None else amount / NANO_PER_USD
    return row


def _json(text: str | None) -> Any:
    return None if text is None else json.loads(text)


def _valid[T](build: Callable[[], T]) -> T:
    try:
        return build()
    except ValueError as e:
        raise InvalidRequestError(str(e)) from None


def _experiment_model(body: RuleIn) -> str | None:
    return None if body.experiment is None else body.experiment.model


def _no_app(app_id: str) -> NotFoundError:
    return NotFoundError(f"no app {app_id!r}", param="app_id", code="app_not_found")


def _changed(action: str, app_id: str, feature: str | None, now: dict[str, Any] | None) -> None:
    """`now`: the feature's rule after the change (None: deleted), or the change's result."""
    log.info("admin.change", action=action, app_id=app_id, feature=feature, now=now)


def _loggable(changes: dict[str, Any]) -> dict[str, Any]:
    return {k: str(v) if isinstance(v, Decimal | date) else v for k, v in changes.items()}

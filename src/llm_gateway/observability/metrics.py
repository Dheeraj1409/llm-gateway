"""Prometheus metrics, scraped from GET /metrics.

Labels stay low-cardinality: app, provider, model and error codes come from our own catalog
and database. user_id is never a label. feature is chosen by the app, so each app gets at most
MAX_FEATURES_PER_APP distinct values per process, and the rest are counted as "_other" (a value
no real feature can take, since features must start with a letter or digit).

Each process has its own registry, so run one uvicorn worker per container and scale by
adding containers. /metrics is unauthenticated, like /health: the ingress must route only
/v1/* to the gateway.

Other modules update metrics of their own here (circuits, budget alerts), so this module
imports the request types for type checking only: at runtime it depends on nothing of ours.
"""

from typing import TYPE_CHECKING

import structlog
from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from llm_gateway.routing.catalog import NANO_PER_USD

if TYPE_CHECKING:
    from llm_gateway.observability.exchange import Exchange

log = structlog.get_logger()
router = APIRouter(include_in_schema=False)

MAX_FEATURES_PER_APP = 50
OTHER_FEATURE = "_other"

REQUESTS = Counter(
    "gateway_requests",
    "HTTP requests by route, status and error code (blocked requests show up by reason here).",
    ["route", "status", "error"],
)
LLM_REQUESTS = Counter(
    "gateway_llm_requests",
    "Requests routed to a model. outcome: ok, interrupted, or the upstream error kind.",
    ["endpoint", "app", "feature", "provider", "model", "outcome"],
)
ATTEMPTS = Counter(
    "gateway_llm_attempts",
    "Calls to a model, each retry and fallback counted: the provider's own error rate, which "
    "gateway_llm_requests hides once a retry or fallback has answered. outcome: ok, "
    "interrupted, or the upstream error kind.",
    ["endpoint", "provider", "model", "outcome"],
)
CIRCUIT_STATE = Gauge(
    "gateway_circuit_state",
    "Each model's circuit in this process: 0 closed, 1 half-open, 2 open (out of rotation).",
    ["provider", "model"],
)
TOKENS = Counter(
    "gateway_llm_tokens",
    "Tokens the provider reported, by type (prompt or completion).",
    ["app", "feature", "provider", "model", "type"],
)
RATE_LIMIT = Counter(
    "gateway_rate_limit_checks",
    "Rate-limit checks by result: ok, unavailable (Redis failed, so the request went through "
    "unchecked), or the limit that refused the request (rpm, tpm, user_rpm, user_tpm).",
    ["app", "result"],
)
COST = Counter(
    "gateway_llm_cost_usd",
    "Money spent on model calls, in US dollars at the catalog's prices.",
    ["app", "feature", "provider", "model"],
)
BUDGET = Counter(
    "gateway_budget_checks",
    "Budget checks by result: ok, unavailable (Redis or the ledger failed, so the request was "
    "refused), or the budget that refused the request (daily, monthly).",
    ["app", "result"],
)
BUDGET_ALERTS = Counter(
    "gateway_budget_alerts",
    "Budgets whose spend reached 80% for the first time in their period (counted once across "
    "all processes): what to alert the app's owner on.",
    ["app", "period"],
)
# Latency histograms count successful requests only: a fast failure would pull the
# percentiles down. Feature isn't a label here: each label value costs one series per bucket.
DURATION = Histogram(
    "gateway_llm_request_duration_seconds",
    "End-to-end request time, from arrival to the last byte sent.",
    ["endpoint", "provider", "model", "stream"],
    buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120),
)
TTFT = Histogram(
    "gateway_llm_ttft_seconds",
    "Streams: time from arrival to the first byte of the body (time to first token).",
    ["provider", "model"],
    buckets=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10),
)
OVERHEAD = Histogram(
    "gateway_overhead_seconds",
    "Added latency: request time minus the time spent waiting on the provider.",
    ["endpoint", "stream"],
    # Dense around the 30 ms p95 target, with a bucket edge exactly on it: the share of
    # requests within target is then exact (le="0.03"), not interpolated.
    buckets=(0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.1, 0.25),
)

_features: dict[str, set[str]] = {}


def record(x: "Exchange") -> None:
    error = "" if x.error is None else (x.error.code or x.error.type)
    status = "none" if x.status is None else str(x.status)
    REQUESTS.labels(x.route or "unmatched", status, error).inc()
    if x.ctx is not None and x.ctx.rate_limit is not None:
        RATE_LIMIT.labels(x.ctx.app_id, x.ctx.rate_limit).inc()
    if x.ctx is not None and x.ctx.budget is not None:
        BUDGET.labels(x.ctx.app_id, x.ctx.budget).inc()

    ctx = x.routed
    if ctx is None:
        return
    provider, model, t = ctx.provider or "", ctx.model or "", x.timeline
    feature = feature_label(ctx.app_id, ctx.feature)
    outcome = ctx.upstream_error or ctx.outcome
    LLM_REQUESTS.labels(ctx.endpoint, ctx.app_id, feature, provider, model, outcome).inc()
    for step in t.llm_steps():
        attempt = step.error or ctx.outcome  # only the last attempt can end without an error
        ATTEMPTS.labels(ctx.endpoint, step.provider or "", step.model or "", attempt).inc()
    if ctx.prompt_tokens is not None:
        TOKENS.labels(ctx.app_id, feature, provider, model, "prompt").inc(ctx.prompt_tokens)
    if ctx.completion_tokens is not None:
        TOKENS.labels(ctx.app_id, feature, provider, model, "completion").inc(ctx.completion_tokens)
    if ctx.cost:
        COST.labels(ctx.app_id, feature, provider, model).inc(ctx.cost / NANO_PER_USD)
    if ctx.outcome != "ok":
        return
    stream = "true" if ctx.stream else "false"
    DURATION.labels(ctx.endpoint, provider, model, stream).observe(t.duration_ns() / 1e9)
    OVERHEAD.labels(ctx.endpoint, stream).observe(t.overhead_ns() / 1e9)
    if ctx.stream and (ttft := t.ttft_ns()) is not None:
        TTFT.labels(provider, model).observe(ttft / 1e9)


def feature_label(app: str, feature: str) -> str:
    seen = _features.setdefault(app, set())
    if feature in seen:
        return feature
    if len(seen) < MAX_FEATURES_PER_APP:
        seen.add(feature)
        return feature
    if OTHER_FEATURE not in seen:
        seen.add(OTHER_FEATURE)  # so the warning is logged once per app
        log.warning("metrics.feature_limit", app_id=app, limit=MAX_FEATURES_PER_APP)
    return OTHER_FEATURE


@router.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

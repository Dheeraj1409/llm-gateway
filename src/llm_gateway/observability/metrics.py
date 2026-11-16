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
    from llm_gateway.pipeline.context import RequestContext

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
    "Calls to a model, each retry, fallback and format re-prompt counted: the provider's own "
    "error rate, which gateway_llm_requests hides once a retry or fallback has answered. "
    "outcome: ok, interrupted, or the upstream error kind.",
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
    "all processes): what to alert the app's owner on. Each series starts at 0 (watch_budget).",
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
    "Streams: time from arrival to the first text sent (content or tool call arguments): the "
    "time to first word. A chunk without text, such as the role, doesn't count.",
    ["provider", "model"],
    buckets=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10),
)
OVERHEAD = Histogram(
    "gateway_overhead_seconds",
    "Added latency: request time minus the time spent waiting on the provider. cache: hit, "
    "miss (looked up, then called a model) or none (called a model without a lookup). The "
    "30 ms p95 target is for the requests that call a model: miss and none.",
    ["endpoint", "stream", "cache"],
    # Dense around the 30 ms p95 target, with a bucket edge exactly on it: the share of
    # requests within target is then exact (le="0.03"), not interpolated.
    buckets=(0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.1, 0.25),
)

PII_MASKED = Counter(
    "gateway_pii_masked",
    "Personal data masked in chat requests, by type (email, phone, aadhaar, pan): each distinct "
    "value once per request, so a value in a conversation's history counts again on each turn.",
    ["app", "feature", "type"],
)
GUARDRAIL = Counter(
    "gateway_guardrail_input",
    "Chat requests an input check matched, by check (prompt_injection, disallowed) and action "
    "(flagged: let through; blocked: refused). The flag rate per feature is what to look at "
    "before switching a feature from flag to block.",
    ["app", "feature", "check", "action"],
)
PII_LEAKED = Counter(
    "gateway_pii_leaked",
    "Personal data in answers that their requests didn't hold, by type: each distinct value "
    "once per answer.",
    ["app", "feature", "type"],
)
GUARDRAIL_OUTPUT = Counter(
    "gateway_guardrail_output",
    "Answers an output check matched, by model, check and action. pii_leak: flagged (let "
    "through), redacted or blocked. format: fixed (by the re-prompt) or flagged (the answer that "
    "went out isn't the JSON asked for). The format rate per model is a routing signal.",
    ["app", "feature", "model", "check", "action"],
)
CACHE = Counter(
    "gateway_cache_requests",
    "Chat requests by what the cache did: exact_hit, semantic_hit, miss, unavailable, or why "
    "it wasn't looked up (refresh, bypass, off, tools, temperature).",
    ["app", "feature", "result"],
)
CACHE_SAVED = Counter(
    "gateway_cache_saved_usd",
    "What the requests answered from the cache would have cost: their original calls' cost.",
    ["app", "feature", "provider", "model"],
)
# The nearest stored question's similarity on every vector search, by whether it was served:
# what a feature's threshold would gain or risk if moved.
CACHE_SIMILARITY = Histogram(
    "gateway_cache_similarity",
    "Semantic cache: cosine similarity of the served entry, or of the nearest one on a miss.",
    ["app", "feature", "result"],
    buckets=(0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1.0),
)

REQUEST_LOG_DROPPED = Counter(
    "gateway_request_log_dropped",
    "Rows the request log didn't keep. full: MAX_PENDING rows were already waiting, e.g. while "
    "Postgres is down. refused: Postgres refused the batch they were in.",
    ["reason"],
)

_features: dict[str, set[str]] = {}
_budgets_watched: set[tuple[str, str]] = set()


def record(x: "Exchange") -> None:
    error = "" if x.error is None else (x.error.code or x.error.type)
    status = "none" if x.status is None else str(x.status)
    REQUESTS.labels(x.route or "unmatched", status, error).inc()
    if x.ctx is not None and x.ctx.rate_limit is not None:
        RATE_LIMIT.labels(x.ctx.app_id, x.ctx.rate_limit).inc()
    if x.ctx is not None and x.ctx.budget is not None:
        BUDGET.labels(x.ctx.app_id, x.ctx.budget).inc()
    if x.ctx is not None:
        _record_guardrails(x.ctx)
    if x.ctx is not None and x.ctx.cache is not None:
        _record_cache(x)

    ctx = x.routed
    if ctx is None:
        return
    provider, model, t = ctx.provider or "", ctx.model or "", x.timeline
    feature = feature_label(ctx.app_id, ctx.feature)
    outcome = ctx.upstream_error or ctx.outcome
    LLM_REQUESTS.labels(ctx.endpoint, ctx.app_id, feature, provider, model, outcome).inc()
    steps = t.llm_steps()
    for i, step in enumerate(steps):
        # The last attempt ended as the request did; each earlier one failed, or answered before
        # a format re-prompt.
        attempt = step.error or (ctx.outcome if i == len(steps) - 1 else "ok")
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
    looked_up = ctx.cache in ("miss", "unavailable")
    DURATION.labels(ctx.endpoint, provider, model, stream).observe(t.duration_ns() / 1e9)
    OVERHEAD.labels(ctx.endpoint, stream, "miss" if looked_up else "none").observe(
        t.overhead_ns() / 1e9
    )
    if ctx.stream and (ttft := t.ttft_ns()) is not None:
        TTFT.labels(provider, model).observe(ttft / 1e9)


def _record_guardrails(ctx: "RequestContext") -> None:
    if not (ctx.pii_masked or ctx.injection or ctx.denied or ctx.leaks or ctx.format_error):
        return
    feature = feature_label(ctx.app_id, ctx.feature)
    for kind, count in ctx.pii_masked.items():
        PII_MASKED.labels(ctx.app_id, feature, kind).inc(count)
    if ctx.injection is not None:
        action = "flagged" if ctx.flagged else "blocked"
        GUARDRAIL.labels(ctx.app_id, feature, "prompt_injection", action).inc()
    if ctx.denied is not None:
        GUARDRAIL.labels(ctx.app_id, feature, "disallowed", "blocked").inc()
    model = ctx.model or ""
    for kind, count in ctx.leaks.items():
        PII_LEAKED.labels(ctx.app_id, feature, kind).inc(count)
    if ctx.leak_action is not None:
        GUARDRAIL_OUTPUT.labels(ctx.app_id, feature, model, "pii_leak", ctx.leak_action).inc()
    if ctx.format_error is not None:
        action = "flagged" if ctx.format_failed else "fixed"
        GUARDRAIL_OUTPUT.labels(ctx.app_id, feature, model, "format", action).inc()


def _record_cache(x: "Exchange") -> None:
    ctx = x.ctx
    assert ctx is not None and ctx.cache is not None
    feature = feature_label(ctx.app_id, ctx.feature)
    CACHE.labels(ctx.app_id, feature, ctx.cache).inc()
    hit = ctx.cache_hit
    if ctx.cache_similarity is not None:
        result = "hit" if ctx.cache == "semantic_hit" else "miss"
        CACHE_SIMILARITY.labels(ctx.app_id, feature, result).observe(ctx.cache_similarity)
    if hit is None:
        return
    CACHE_SAVED.labels(ctx.app_id, feature, hit.provider, hit.model).inc(hit.cost / NANO_PER_USD)
    if x.status == 200:
        stream = "true" if ctx.stream else "false"
        OVERHEAD.labels(ctx.endpoint, stream, "hit").observe(x.timeline.overhead_ns() / 1e9)


def watch_budget(app: str, period: str) -> None:
    """Creates the app's budget alert series at 0, before its first alert. Prometheus sees an
    increase only between two samples, so a series that first appeared at 1 would never fire
    the alert (deploy/prometheus/alerts.yml)."""
    if (app, period) not in _budgets_watched:
        _budgets_watched.add((app, period))
        BUDGET_ALERTS.labels(app, period)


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

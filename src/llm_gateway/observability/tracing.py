"""One OpenTelemetry trace per request, exported over OTLP/HTTP (Langfuse, or any OTLP backend).

The spans are built from the request's timeline after the response has been sent, with the
recorded start and end times: a root SERVER span, one child per step, and a CLIENT span per
model call (each retry and fallback is one) carrying the GenAI semantic-convention attributes,
which Langfuse reads as a generation. Usage and finish reason go on the last call's span.
The `langfuse.*` attributes are for what the conventions don't cover; Langfuse wants
trace-level ones (user, metadata) on every span.

Prompts and completions are not exported yet: that waits for the Langfuse setup, with a
per-app opt-in and a retention period (the spec's "full prompts only when an app turns it on").

Export never slows a request: the BatchSpanProcessor queues spans and a background thread
sends them. If the backend is down, the queue fills and new spans are dropped.
"""

from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import Span, SpanKind, Status, StatusCode, format_trace_id
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from llm_gateway.config import Settings
from llm_gateway.observability.exchange import Exchange
from llm_gateway.observability.timeline import LLM_STEP, Step, Timeline
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.routing.catalog import NANO_PER_USD

_tracer = trace.get_tracer("llm_gateway")
_propagator = TraceContextTextMapPropagator()


def setup_tracing(settings: Settings) -> TracerProvider | None:
    """Installs the global tracer provider, or nothing (spans are then no-ops) if no endpoint
    is set. Called once per process, at startup."""
    if settings.otlp_traces_endpoint is None:
        return None
    headers = settings.otlp_traces_headers
    exporter = OTLPSpanExporter(
        endpoint=settings.otlp_traces_endpoint,
        headers=parse_headers(headers.get_secret_value()) if headers else None,
    )
    provider = TracerProvider(
        resource=Resource.create({"service.name": "llm-gateway"}),
        # A caller that sends a sampled traceparent gets its trace continued whatever the ratio.
        sampler=ParentBased(TraceIdRatioBased(settings.trace_sample_ratio)),
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return provider


def parse_headers(raw: str) -> dict[str, str]:
    """'k1=v1,k2=v2', the format of OTEL_EXPORTER_OTLP_HEADERS."""
    pairs = (item.split("=", 1) for item in raw.split(",") if item.strip())
    return {k.strip(): v.strip() for k, v in pairs}


def export(x: Exchange) -> str | None:
    """Builds and ends the request's spans. Returns the trace id if the trace is sampled."""
    t = x.timeline
    root = _tracer.start_span(
        f"{x.method} {x.route}" if x.route else x.method,
        context=_parent(x),
        kind=SpanKind.SERVER,
        start_time=t.wall(t.start),
    )
    if not root.is_recording():
        return None
    common = _trace_attributes(x.ctx)
    root.set_attributes(_root_attributes(x) | common)
    if x.status is None or x.status >= 500:
        root.set_status(Status(StatusCode.ERROR, x.error.code if x.error else None))
    if x.crash is not None:
        root.record_exception(x.crash)

    parent = trace.set_span_in_context(root)
    calls = t.llm_steps()
    last = calls[-1] if calls else None
    for step in t.steps:
        _step_span(step, x, parent, common, last=step is last)
    root.end(end_time=t.wall(t.end))
    return format_trace_id(root.get_span_context().trace_id)


def _parent(x: Exchange) -> Context:
    """The caller's trace context, or an empty one: never whatever span happens to be current."""
    carrier: dict[str, str] = {}
    if x.traceparent is not None:
        carrier["traceparent"] = x.traceparent
    if x.tracestate is not None:
        carrier["tracestate"] = x.tracestate
    return _propagator.extract(carrier)


def _root_attributes(x: Exchange) -> dict[str, Any]:
    attributes: dict[str, Any] = {
        "http.request.method": x.method,
        "url.path": x.path,
        "gateway.request_id": x.request_id,
    }
    if x.route is not None:
        attributes["http.route"] = x.route
    if x.status is not None:
        attributes["http.response.status_code"] = x.status
    if x.error is not None:
        attributes["error.type"] = x.error.code or x.error.type
    if (ctx := x.ctx) is not None:
        if ctx.pii_masked:
            attributes["gateway.pii_masked"] = sum(ctx.pii_masked.values())
        if ctx.injection is not None:
            attributes["gateway.injection"] = ctx.injection
        if ctx.denied is not None:
            attributes["gateway.denied"] = ctx.denied
        if ctx.leaks:
            attributes["gateway.pii_leaked"] = sum(ctx.leaks.values())
            attributes["gateway.leak_action"] = ctx.leak_action or ""
        if ctx.format_error is not None:
            attributes["gateway.format_error"] = ctx.format_error
        if ctx.reprompt is not None:
            attributes["gateway.reprompt"] = ctx.reprompt
        if ctx.budget is not None:
            attributes["gateway.budget"] = ctx.budget
        if ctx.rate_limit is not None:
            attributes["gateway.rate_limit"] = ctx.rate_limit
        if ctx.route is not None:
            attributes["gateway.route"] = ctx.route
        if ctx.experiment is not None:
            attributes["gateway.experiment"] = ctx.experiment
        if ctx.circuit_open:
            attributes["gateway.circuit_open"] = ctx.circuit_open
        if ctx.cache is not None:
            attributes["gateway.cache"] = ctx.cache
        if ctx.cache_similarity is not None:
            attributes["gateway.cache.similarity"] = ctx.cache_similarity
        if ctx.cache_hit is not None:
            attributes["gateway.cache.source"] = ctx.cache_hit.source
            attributes["gen_ai.response.model"] = ctx.cache_hit.model
    return attributes


def _trace_attributes(ctx: RequestContext | None) -> dict[str, Any]:
    if ctx is None:
        return {}
    return {
        "user.id": ctx.user_id,
        "langfuse.trace.metadata.app_id": ctx.app_id,
        "langfuse.trace.metadata.feature": ctx.feature,
    }


def _step_span(
    step: Step, x: Exchange, parent: Context, common: dict[str, Any], *, last: bool
) -> None:
    t, ctx = x.timeline, x.routed
    if step.name == LLM_STEP and ctx is not None:
        span = _tracer.start_span(
            f"{ctx.endpoint} {step.model}",
            context=parent,
            kind=SpanKind.CLIENT,
            start_time=t.wall(step.start),
            attributes=_llm_attributes(ctx, step, t, last=last) | common,
        )
    else:
        span = _tracer.start_span(
            step.name, context=parent, start_time=t.wall(step.start), attributes=common
        )
    _end(span, step, t)


def _llm_attributes(ctx: RequestContext, step: Step, t: Timeline, *, last: bool) -> dict[str, Any]:
    attributes: dict[str, Any] = {
        "gen_ai.operation.name": ctx.endpoint,  # "chat" / "embeddings", as in the conventions
        "gen_ai.provider.name": step.provider,
        "gen_ai.request.model": step.model,
        "gateway.requested_model": ctx.requested_model,
        "gateway.outcome": "error" if step.error else ctx.outcome,
        "langfuse.observation.type": "generation" if ctx.endpoint == "chat" else "embedding",
    }
    if not last:  # a failed attempt: nothing came back
        return attributes
    if ctx.prompt_tokens is not None:
        attributes["gen_ai.usage.input_tokens"] = ctx.prompt_tokens
    if ctx.completion_tokens is not None:
        attributes["gen_ai.usage.output_tokens"] = ctx.completion_tokens
    if ctx.cost is not None:
        attributes["gen_ai.usage.cost"] = ctx.cost / NANO_PER_USD  # Langfuse: the total cost
    if ctx.finish_reason is not None:
        attributes["gen_ai.response.finish_reasons"] = [ctx.finish_reason]
    if ctx.stream and t.first_token is not None:
        first = datetime.fromtimestamp(t.wall(t.first_token) / 1e9, UTC)
        attributes["langfuse.observation.completion_start_time"] = first.isoformat()
    return attributes


def _end(span: Span, step: Step, t: Timeline) -> None:
    if step.error is not None:
        span.set_attribute("error.type", step.error)
        span.set_status(Status(StatusCode.ERROR, step.error))
    span.end(end_time=t.wall(step.end))

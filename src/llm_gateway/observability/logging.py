from typing import Any

import structlog

from llm_gateway.observability.exchange import Exchange
from llm_gateway.observability.timeline import LLM_STEP, READ_BODY_STEP, RETRY_WAIT_STEP, ms
from llm_gateway.routing.catalog import NANO_PER_USD

log = structlog.get_logger()

# One list for the life of the process: loggers cache a reference to it on first use, so
# reconfiguring fills it in place rather than replacing it.
_processors: list[structlog.typing.Processor] = []


def setup_logging(level: str, json_logs: bool) -> None:
    _processors[:] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]
    if json_logs:
        _processors.extend(
            [structlog.processors.dict_tracebacks, structlog.processors.JSONRenderer()]
        )
    else:
        _processors.append(structlog.dev.ConsoleRenderer())

    structlog.configure(
        processors=_processors,
        wrapper_class=structlog.make_filtering_bound_logger(level),
        cache_logger_on_first_use=True,
    )


def log_request(x: Exchange, trace_id: str | None) -> None:
    """The request's one log line. request_id, app_id and key_id come from contextvars."""
    t = x.timeline
    fields: dict[str, Any] = {
        "method": x.method,
        "path": x.path,
        "status": x.status,
        "duration_ms": ms(t.duration_ns()),
    }
    if trace_id is not None:
        fields["trace_id"] = trace_id
    if x.error is not None:
        fields |= {"error_type": x.error.type, "error_code": x.error.code}
        if x.error.param is not None:
            fields["error_param"] = x.error.param
    if (ctx := x.ctx) is not None:
        fields |= {
            "endpoint": ctx.endpoint,
            "requested_model": ctx.requested_model,
            "stream": ctx.stream,
            "user_id": ctx.user_id,
            "feature": ctx.feature,
        }
        if ctx.pii_masked:
            fields["pii_masked"] = ctx.pii_masked
        if ctx.injection is not None:
            fields["injection"] = ctx.injection
        if ctx.denied is not None:
            fields["denied"] = ctx.denied
        if ctx.leaks:
            fields |= {"pii_leaked": ctx.leaks, "leak_action": ctx.leak_action}
        if ctx.format_error is not None:
            fields["format_error"] = ctx.format_error
        if ctx.reprompt is not None:
            fields["reprompt"] = ctx.reprompt
        if ctx.budget is not None:
            fields["budget"] = ctx.budget
        if ctx.rate_limit is not None:
            fields["rate_limit"] = ctx.rate_limit
        if ctx.route is not None:
            fields["route"] = ctx.route
        if ctx.experiment is not None:
            fields["experiment"] = ctx.experiment
        if ctx.circuit_open:
            fields["circuit_open"] = ctx.circuit_open
        if ctx.cache is not None:
            fields |= _cache_fields(x)
    if (ctx := x.routed) is not None:
        fields |= {
            "provider": ctx.provider,
            "model": ctx.model,
            "outcome": ctx.outcome,
            "upstream_error": ctx.upstream_error,
            "upstream_detail": ctx.upstream_detail,
            "finish_reason": ctx.finish_reason,
            "prompt_tokens": ctx.prompt_tokens,
            "prompt_tokens_est": ctx.prompt_estimate,  # to check the estimate against
            "completion_tokens": ctx.completion_tokens,
            "cost_usd": None if ctx.cost is None else ctx.cost / NANO_PER_USD,
            # duration_ms = read_body_ms + upstream_ms + overhead_ms (+ retry_wait_ms)
            "read_body_ms": ms(t.step_ns(READ_BODY_STEP)),
            "upstream_ms": ms(t.step_ns(LLM_STEP)),
            "overhead_ms": ms(t.overhead_ns()),
        }
        if ctx.stream and (ttft := t.ttft_ns()) is not None:
            fields["ttft_ms"] = ms(ttft)
        if (attempts := len(t.llm_steps())) > 1:
            # upstream_ms then sums every attempt, a re-prompt's included
            fields |= {
                "attempts": attempts,
                "attempt_errors": ctx.attempt_errors,
                "retry_wait_ms": ms(t.step_ns(RETRY_WAIT_STEP)),
            }
    if x.status is None or x.status >= 500:
        log.warning("request", **fields)
    else:
        log.info("request", **fields)


def _cache_fields(x: Exchange) -> dict[str, Any]:
    ctx = x.ctx
    assert ctx is not None
    fields: dict[str, Any] = {"cache": ctx.cache}
    if ctx.cache_semantic is not None:
        fields["cache_semantic"] = ctx.cache_semantic
    if ctx.cache_similarity is not None:
        fields["cache_similarity"] = round(ctx.cache_similarity, 4)
    if (hit := ctx.cache_hit) is not None:
        # No model was called: the model is the one that wrote the answer, at request `source`.
        t = x.timeline
        fields |= {
            "provider": hit.provider,
            "model": hit.model,
            "cache_source": hit.source,
            "cost_usd": 0.0,
            "saved_usd": hit.cost / NANO_PER_USD,
            "read_body_ms": ms(t.step_ns(READ_BODY_STEP)),
            "overhead_ms": ms(t.overhead_ns()),
        }
    return fields

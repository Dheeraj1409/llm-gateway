"""Replaying a logged request against another model, to compare the answers before moving a
feature to it (a routing rule) or starting an experiment.

The request goes as the original model got it (masked: observability/request_log.py), straight
to the model: no guardrails, cache, rate limits or budgets, and no format re-prompt, so the
answer is the model's own. Retries, fallback within a tier and circuits work as for any
request. The format the request asked for is checked, since that is often what decides whether
a cheaper model will do. Personal data in the answer is redacted, as in the request log.

The cost goes on the ledger under the request's app as feature REPLAY_FEATURE, which reports
show and budgets leave out.
"""

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, tzinfo
from functools import partial

import structlog
from pydantic import ValidationError

from llm_gateway.errors import ConflictError
from llm_gateway.guardrails import formats
from llm_gateway.guardrails.formats import FormatError
from llm_gateway.limits import tokens
from llm_gateway.limits.ledger import REPLAY_FEATURE, UsageLedger
from llm_gateway.observability.request_log import Logged, redacted
from llm_gateway.observability.timeline import Timeline, ms
from llm_gateway.pipeline import chat
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.pipeline.retry import with_fallback
from llm_gateway.routing.catalog import NANO_PER_USD
from llm_gateway.routing.router import Router
from llm_gateway.schemas.chat import ChatCompletionRequest, Choice, FinishReason, ResponseMessage

log = structlog.get_logger()


@dataclass(frozen=True, slots=True)
class Replayed:
    provider: str
    model: str  # the concrete model that answered
    answer: ResponseMessage  # redacted
    finish_reason: FinishReason
    prompt_tokens: int
    completion_tokens: int
    cost_nano_usd: int
    duration_ms: float
    format_error: FormatError | None  # None: the right format, or none was asked for


async def replay(
    router: Router, ledger: UsageLedger, timezone: tzinfo, logged: Logged, model: str
) -> Replayed:
    """Raises the error a client would get if `model` can't take the request or fails, and
    ConflictError if the request wasn't kept or no longer passes validation."""
    req = _request(logged, model)
    ctx = RequestContext(
        request_id=uuid.uuid4().hex,
        timeline=Timeline(),
        endpoint="chat",
        requested_model=model,
        app_id=logged.app_id,
        user_id=logged.user_id,
        feature=REPLAY_FEATURE,
    )
    ctx.prompt_estimate = tokens.chat_prompt(req)
    plan = router.chat(ctx, req)
    start = Timeline.now()
    reply = await with_fallback(ctx, plan.routes, partial(chat.attempt, ctx, req))
    duration_ms = ms(Timeline.now() - start)
    assert ctx.provider is not None and ctx.model is not None and ctx.price is not None
    usage = reply.usage
    cost = ctx.price.cost(usage.prompt_tokens, usage.completion_tokens)
    day = datetime.now(timezone).date()
    key = (day, logged.app_id, REPLAY_FEATURE, ctx.provider, ctx.model)
    ledger.record(key, usage.prompt_tokens, usage.completion_tokens, cost)
    choice = reply.choices[0]
    result = Replayed(
        provider=ctx.provider,
        model=ctx.model,
        answer=_redacted(choice.message),
        finish_reason=choice.finish_reason,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        cost_nano_usd=cost,
        duration_ms=duration_ms,
        format_error=_format_error(req, choice),
    )
    log.info(
        "admin.replay",
        replayed=str(logged.id),
        app_id=logged.app_id,
        feature=logged.feature,
        provider=ctx.provider,
        model=ctx.model,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        cost_usd=cost / NANO_PER_USD,
        duration_ms=duration_ms,
        format_error=result.format_error,
    )
    return result


def _request(logged: Logged, model: str) -> ChatCompletionRequest:
    if logged.request is None:
        raise ConflictError(
            "this request wasn't kept, so it can't be replayed: the input guardrails refused "
            "it, or it was too long to keep",
            code="not_replayable",
        )
    body = json.loads(logged.request) | {
        "model": model,
        "gateway": {"user_id": logged.user_id, "feature": logged.feature},
    }
    try:
        return ChatCompletionRequest.model_validate(body)
    except ValidationError as e:  # kept by an older version of the gateway
        detail = e.errors()[0]["msg"]
        raise ConflictError(
            f"the logged request no longer passes validation: {detail}", code="not_replayable"
        ) from None


def _format_error(req: ChatCompletionRequest, choice: Choice) -> FormatError | None:
    """As output.format_problem: complete answers without tool calls only."""
    if choice.finish_reason != "stop" or choice.message.tool_calls:
        return None
    try:
        required = formats.required(req.response_format)
    except formats.InvalidSchema:
        return None
    if required is None:
        return None
    problem = required.check(choice.message.content or "")
    return None if problem is None else problem.kind


def _redacted(message: ResponseMessage) -> ResponseMessage:
    if message.content:
        message.content = redacted(message.content)
    for call in message.tool_calls or ():
        call.function.arguments = redacted(call.function.arguments)
    return message

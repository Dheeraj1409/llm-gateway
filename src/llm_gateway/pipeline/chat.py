"""The chat pipeline: plain functions called in order, sharing one RequestContext.

The steps don't share an interface: a cache hit skips the rest, retries wrap only the provider
call, and output guardrails may call the provider again. So each step is an explicit call:

    route -> rate limits -> provider call (retries + fallback: pipeline/retry.py) -> settle

Routing comes first because it does no I/O and can refuse the request (unknown model, too
long): such a request then spends none of the caller's quota and never touches Redis.

The app key is already checked (api/auth.py) when these run. Later topics add, in order:
input guardrails (12) before routing; budgets (10) next to the rate limits; a cache lookup
(11) before the provider call, keyed on the routed model so an experiment's arms never share
answers; output guardrails (13), the cache write (11) and the budget charge (10) after it.
Each step records its time on ctx.timeline; the middleware logs the request and builds its
metrics and trace once the response is sent.
"""

from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass
from functools import partial

from pydantic import BaseModel
from pydantic_core import to_json

from llm_gateway.errors import from_upstream
from llm_gateway.limits import tokens
from llm_gateway.limits.rate import RateLimiter, Reservation
from llm_gateway.observability.timeline import Timeline
from llm_gateway.pipeline.admission import admit, used_tokens
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.pipeline.retry import with_fallback
from llm_gateway.providers.base import UpstreamError
from llm_gateway.routing.circuit import Permit
from llm_gateway.routing.router import ChatPlan, ChatRoute, Router
from llm_gateway.schemas.chat import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionRequest,
    Delta,
)

DONE = b"data: [DONE]\n\n"


async def complete(
    ctx: RequestContext, req: ChatCompletionRequest, router: Router, limiter: RateLimiter
) -> ChatCompletion:
    plan = _route(ctx, req, router)
    reservation = await admit(ctx, limiter, tokens.output_cap(req))
    try:
        return await with_fallback(ctx, plan.routes, partial(_complete, ctx, req))
    finally:
        reservation.settle(used_tokens(ctx, generated=False))


async def _complete(
    ctx: RequestContext, req: ChatCompletionRequest, route: ChatRoute, permit: Permit
) -> ChatCompletion:
    ctx.calling(route.model.provider, route.model.id)
    start = Timeline.now()
    try:
        reply = await route.provider.chat(req, route.model.id)
    except UpstreamError as e:
        ctx.fail(e)
        raise
    finally:
        ctx.end_call(start)
    reply.id = ctx.completion_id
    ctx.prompt_tokens = reply.usage.prompt_tokens
    ctx.completion_tokens = reply.usage.completion_tokens
    ctx.finish_reason = reply.choices[0].finish_reason
    ctx.outcome = "ok"
    route.circuit.succeeded(permit)
    return reply


async def open_stream(
    ctx: RequestContext, req: ChatCompletionRequest, router: Router, limiter: RateLimiter
) -> AsyncGenerator[bytes]:
    """Returns once the first chunk has arrived. Starlette sends 200 and the headers before it
    reads the body, so this wait is what lets a failure up to the first chunk still be an
    ordinary HTTP error, and lets it be retried or fall back."""
    plan = _route(ctx, req, router)
    reservation = await admit(ctx, limiter, tokens.output_cap(req))
    try:
        started = await with_fallback(ctx, plan.routes, partial(_first_chunk, ctx, req))
    except BaseException:
        reservation.settle(used_tokens(ctx, generated=False))
        raise
    return _relay(ctx, req, started, reservation)


@dataclass(frozen=True, slots=True)
class _Started:
    """A stream whose first chunk has arrived."""

    route: ChatRoute
    permit: Permit  # reported to the circuit when the stream ends
    chunks: AsyncGenerator[ChatCompletionChunk]
    first: ChatCompletionChunk
    start: int  # when the attempt started


async def _first_chunk(
    ctx: RequestContext, req: ChatCompletionRequest, route: ChatRoute, permit: Permit
) -> _Started:
    ctx.calling(route.model.provider, route.model.id)
    start = Timeline.now()
    chunks = route.provider.chat_stream(req, route.model.id)
    try:
        first = await anext(chunks, None)
        if first is None:
            raise UpstreamError(
                route.model.provider, "bad_response", "stream ended before any chunk"
            )
    except UpstreamError as e:
        ctx.fail(e)
        ctx.end_call(start)
        raise
    return _Started(route, permit, chunks, first, start)


async def _relay(
    ctx: RequestContext, req: ChatCompletionRequest, started: _Started, reservation: Reservation
) -> AsyncGenerator[bytes]:
    """SSE events for the client. [DONE] goes out only after a complete answer. A failure
    after the first byte can't change the 200, so it goes out as an error event in our
    envelope, which the OpenAI SDK raises as APIError. The model's circuit hears how the
    stream ended: done, failed, or neither (the client left). If the client leaves, closing
    this generator closes the chunks, which drops the upstream connection and stops
    generation."""
    send_usage = req.stream_options is not None and req.stream_options.include_usage
    circuit, last = started.route.circuit, DONE
    try:
        async with aclosing(started.chunks) as chunks:
            if event := _event(ctx, started.first, send_usage):
                yield event
            async for chunk in chunks:
                if event := _event(ctx, chunk, send_usage):
                    yield event
        ctx.outcome = "ok"
        circuit.succeeded(started.permit)
    except UpstreamError as e:
        ctx.fail(e)
        circuit.failed(started.permit, e)
        last = _sse(from_upstream(e).to_body())
    finally:
        # Also when the client leaves: the step ends, and the outcome stays "interrupted".
        if ctx.outcome == "interrupted":
            circuit.release(started.permit)
        ctx.end_call(started.start)
        reservation.settle(used_tokens(ctx, generated=True))
    yield last


def _event(ctx: RequestContext, chunk: ChatCompletionChunk, send_usage: bool) -> bytes | None:
    """The chunk as an SSE event, or None to drop it. Adapters always ask for usage (limits and
    budgets need it); the client gets the usage chunk only if it asked, as with OpenAI."""
    chunk.id = ctx.completion_id
    if chunk.usage is not None:
        ctx.prompt_tokens = chunk.usage.prompt_tokens
        ctx.completion_tokens = chunk.usage.completion_tokens
    if not chunk.choices:
        return _sse(chunk) if send_usage and chunk.usage is not None else None
    choice = chunk.choices[0]
    ctx.output_chars += _chars(choice.delta)
    if choice.finish_reason is not None:
        ctx.finish_reason = choice.finish_reason
    return _sse(chunk)


def _chars(delta: Delta) -> int:
    chars = len(delta.content or "")
    for call in delta.tool_calls or ():
        if call.function is not None:
            chars += len(call.function.name or "") + len(call.function.arguments or "")
    return chars


def _sse(body: BaseModel) -> bytes:
    return b"data: " + to_json(body) + b"\n\n"


def _route(ctx: RequestContext, req: ChatCompletionRequest, router: Router) -> ChatPlan:
    ctx.prompt_estimate = tokens.chat_prompt(req)
    with ctx.timeline.step("route"):
        plan = router.chat(ctx, req)
    ctx.route, ctx.experiment = plan.source, plan.experiment
    return plan

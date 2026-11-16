"""The chat pipeline: plain functions called in order, sharing one RequestContext.

The steps don't share an interface: a cache hit skips the rest, retries wrap only the provider
call, and output guardrails may call the provider again. So each step is an explicit call:

    input guardrails (pipeline/guardrails.py): scan, mask
          -> route -> cache lookup (pipeline/cache.py): a hit is the answer
          -> budgets, rate limits (pipeline/admission.py)
          -> provider call (retries + fallback: pipeline/retry.py) -> settle -> cache store
          -> restore the masked values in what goes to the client

The guardrails come first so that nothing after them sees personal data, and a request they
refuse costs nothing. Routing comes next because it does no I/O and can refuse the request
(unknown model, too long): such a request then spends none of the caller's quota and never
touches Redis. It also gives the cache the concrete model to key on, and the budget check the
price to reserve at. The cache stores the model's answer as it came, placeholders included.

The app key is already checked (api/auth.py) when these run. Output guardrails (Topic 13) go
after the provider call, before the cache store, so an answer they reject is never stored.
Each step records its time on ctx.timeline; the middleware logs the request and builds its
metrics and trace once the response is sent.
"""

import time
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass
from functools import partial

from pydantic import BaseModel
from pydantic_core import to_json

from llm_gateway.cache.entry import Entry
from llm_gateway.errors import from_upstream
from llm_gateway.guardrails import pii
from llm_gateway.limits import tokens
from llm_gateway.observability.timeline import Timeline
from llm_gateway.pipeline import guardrails
from llm_gateway.pipeline.admission import Admission, Ticket
from llm_gateway.pipeline.cache import Cache, Lookup
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.pipeline.guardrails import ChunkRestorer
from llm_gateway.pipeline.retry import with_fallback
from llm_gateway.providers.base import UpstreamError
from llm_gateway.routing.circuit import Permit
from llm_gateway.routing.router import ChatPlan, ChatRoute, Router
from llm_gateway.schemas.chat import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionRequest,
    Choice,
    ChunkChoice,
    Delta,
    ResponseMessage,
    Usage,
)

DONE = b"data: [DONE]\n\n"


async def complete(
    ctx: RequestContext,
    req: ChatCompletionRequest,
    router: Router,
    admission: Admission,
    cache: Cache,
) -> ChatCompletion:
    checked = guardrails.check(ctx, req)
    req = checked.req
    plan = _route(ctx, req, router)
    lookup = await cache.lookup(ctx, req, plan.routes[0].model.id)
    if lookup.hit is not None:
        admission.record_cache_hit(ctx, lookup.hit)
        reply = _cached_completion(ctx, lookup.hit)
    else:
        reply = await _call(ctx, req, plan, admission, cache, lookup)
    return reply if checked.values is None else guardrails.restore(reply, checked.values)


async def _call(
    ctx: RequestContext,
    req: ChatCompletionRequest,
    plan: ChatPlan,
    admission: Admission,
    cache: Cache,
    lookup: Lookup,
) -> ChatCompletion:
    ticket = await admission.admit(ctx, plan.routes[0].model.price, tokens.output_cap(req))
    try:
        reply = await with_fallback(ctx, plan.routes, partial(_complete, ctx, req))
    finally:
        ticket.settle(ctx, generated=False)
    choice = reply.choices[0]
    if choice.finish_reason == "stop" and choice.message.content and not choice.message.tool_calls:
        cache.save(lookup, ctx, choice.message.content)
    return reply


async def _complete(
    ctx: RequestContext, req: ChatCompletionRequest, route: ChatRoute, permit: Permit
) -> ChatCompletion:
    ctx.calling(route.model)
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
    ctx: RequestContext,
    req: ChatCompletionRequest,
    router: Router,
    admission: Admission,
    cache: Cache,
) -> AsyncGenerator[bytes]:
    """Returns once the first chunk has arrived. Starlette sends 200 and the headers before it
    reads the body, so this wait is what lets a failure up to the first chunk still be an
    ordinary HTTP error, and lets it be retried or fall back."""
    checked = guardrails.check(ctx, req)
    req = checked.req
    plan = _route(ctx, req, router)
    lookup = await cache.lookup(ctx, req, plan.routes[0].model.id)
    if lookup.hit is not None:
        admission.record_cache_hit(ctx, lookup.hit)
        content = lookup.hit.content
        if checked.values is not None:
            content = pii.restore(content, checked.values)
        return _replay(ctx, req, lookup.hit, content)
    ticket = await admission.admit(ctx, plan.routes[0].model.price, tokens.output_cap(req))
    try:
        started = await with_fallback(ctx, plan.routes, partial(_first_chunk, ctx, req))
    except BaseException:
        ticket.settle(ctx, generated=False)
        raise
    restorer = None if checked.values is None else ChunkRestorer(checked.values)
    return _relay(ctx, req, started, ticket, _Store(cache, lookup), restorer)


@dataclass(frozen=True, slots=True)
class _Started:
    """A stream whose first chunk has arrived."""

    route: ChatRoute
    permit: Permit  # reported to the circuit when the stream ends
    chunks: AsyncGenerator[ChatCompletionChunk]
    first: ChatCompletionChunk
    start: int  # when the attempt started


@dataclass(frozen=True, slots=True)
class _Store:
    """Where a stream's answer goes once it is complete."""

    cache: Cache
    lookup: Lookup


async def _first_chunk(
    ctx: RequestContext, req: ChatCompletionRequest, route: ChatRoute, permit: Permit
) -> _Started:
    ctx.calling(route.model)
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
    ctx: RequestContext,
    req: ChatCompletionRequest,
    started: _Started,
    ticket: Ticket,
    store: _Store,
    restorer: ChunkRestorer | None,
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
            if event := _event(ctx, started.first, send_usage, restorer):
                yield event
            async for chunk in chunks:
                if event := _event(ctx, chunk, send_usage, restorer):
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
        ticket.settle(ctx, generated=True)
        if ctx.outcome == "ok" and ctx.finish_reason == "stop":
            store.cache.save(store.lookup, ctx, "".join(ctx.output_text))
    yield last


def _event(
    ctx: RequestContext,
    chunk: ChatCompletionChunk,
    send_usage: bool,
    restorer: ChunkRestorer | None,
) -> bytes | None:
    """The chunk as an SSE event, or None to drop it. Adapters always ask for usage (limits and
    budgets need it); the client gets the usage chunk only if it asked, as with OpenAI. ctx
    records the model's text as it came; the client gets it restored."""
    chunk.id = ctx.completion_id
    if chunk.usage is not None:
        ctx.prompt_tokens = chunk.usage.prompt_tokens
        ctx.completion_tokens = chunk.usage.completion_tokens
    if not chunk.choices:
        return _sse(chunk) if send_usage and chunk.usage is not None else None
    choice = chunk.choices[0]
    ctx.output_chars += _chars(choice.delta)
    if choice.delta.content:
        ctx.output_text.append(choice.delta.content)
    if choice.finish_reason is not None:
        ctx.finish_reason = choice.finish_reason
    if restorer is not None:
        restorer(choice)
    return _sse(chunk)


def _chars(delta: Delta) -> int:
    chars = len(delta.content or "")
    for call in delta.tool_calls or ():
        if call.function is not None:
            chars += len(call.function.name or "") + len(call.function.arguments or "")
    return chars


def _cached_completion(ctx: RequestContext, entry: Entry) -> ChatCompletion:
    """The stored answer, as this request's response. Usage is the original call's, as a
    replayed response; what the gateway charged (nothing) is in its own accounting."""
    return ChatCompletion(
        id=ctx.completion_id,
        created=int(time.time()),
        model=entry.model,
        choices=[Choice(message=ResponseMessage(content=entry.content), finish_reason="stop")],
        usage=_usage(entry),
    )


async def _replay(
    ctx: RequestContext, req: ChatCompletionRequest, entry: Entry, content: str
) -> AsyncGenerator[bytes]:
    """The stored answer (`content`: restored for this request) as a stream: all of it in the
    first chunk, as nothing is gained by holding any back."""
    created = int(time.time())

    def chunk(choices: list[ChunkChoice], usage: Usage | None = None) -> bytes:
        return _sse(
            ChatCompletionChunk(
                id=ctx.completion_id,
                created=created,
                model=entry.model,
                choices=choices,
                usage=usage,
            )
        )

    yield chunk([ChunkChoice(delta=Delta(role="assistant", content=content))])
    yield chunk([ChunkChoice(delta=Delta(), finish_reason="stop")])
    if req.stream_options is not None and req.stream_options.include_usage:
        yield chunk([], _usage(entry))
    yield DONE


def _usage(entry: Entry) -> Usage:
    total = entry.prompt_tokens + entry.completion_tokens
    return Usage(
        prompt_tokens=entry.prompt_tokens,
        completion_tokens=entry.completion_tokens,
        total_tokens=total,
    )


def _sse(body: BaseModel) -> bytes:
    return b"data: " + to_json(body) + b"\n\n"


def _route(ctx: RequestContext, req: ChatCompletionRequest, router: Router) -> ChatPlan:
    ctx.prompt_estimate = tokens.chat_prompt(req)
    with ctx.timeline.step("route"):
        plan = router.chat(ctx, req)
    ctx.route, ctx.experiment = plan.source, plan.experiment
    return plan

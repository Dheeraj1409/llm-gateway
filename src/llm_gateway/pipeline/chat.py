"""The chat pipeline: plain functions called in order, sharing one RequestContext.

The steps don't share an interface: a cache hit skips the rest, retries wrap only the provider
call, and output guardrails may call the provider again. So each step is an explicit call:

    route (Topic 8) -> provider call (retries + fallback, Topic 9) -> log the call (Topic 6)

The app key is already checked (api/auth.py) when these run. Later topics add, in order:
limits + budgets (7, 10) and input guardrails (12) before routing; a cache lookup (11) before
the provider call; output guardrails (13), the cache write (11) and usage accounting (7, 10)
after it.
"""

from collections.abc import AsyncGenerator
from contextlib import aclosing

from pydantic import BaseModel
from pydantic_core import to_json

from llm_gateway.errors import from_upstream
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.pipeline.router import chat_route
from llm_gateway.providers.base import ChatProvider, UpstreamError
from llm_gateway.providers.registry import Providers
from llm_gateway.schemas.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionRequest

DONE = b"data: [DONE]\n\n"


async def complete(
    ctx: RequestContext, req: ChatCompletionRequest, providers: Providers
) -> ChatCompletion:
    provider, model = _route(ctx, req, providers)
    try:
        reply = await provider.chat(req, model)
        reply.id = ctx.completion_id
        ctx.prompt_tokens = reply.usage.prompt_tokens
        ctx.completion_tokens = reply.usage.completion_tokens
        ctx.finish_reason = reply.choices[0].finish_reason
        ctx.outcome = "ok"
        return reply
    except UpstreamError as e:
        ctx.fail(str(e))
        raise from_upstream(e) from e
    finally:
        ctx.log_finished()


async def open_stream(
    ctx: RequestContext, req: ChatCompletionRequest, providers: Providers
) -> AsyncGenerator[bytes]:
    """Returns once the first chunk has arrived. Starlette sends 200 and the headers before it
    reads the body, so this wait is what lets a failure up to the first chunk still be an
    ordinary HTTP error. Topic 9 retries and falls back around this call."""
    provider, model = _route(ctx, req, providers)
    chunks = provider.chat_stream(req, model)
    try:
        first = await anext(chunks, None)
        if first is None:
            raise UpstreamError(provider.name, "bad_response", "stream ended before any chunk")
    except UpstreamError as e:
        ctx.fail(str(e))
        ctx.log_finished()
        raise from_upstream(e) from e
    ctx.ttft_ms = ctx.elapsed_ms()
    return _relay(ctx, req, chunks, first)


async def _relay(
    ctx: RequestContext,
    req: ChatCompletionRequest,
    chunks: AsyncGenerator[ChatCompletionChunk],
    first: ChatCompletionChunk,
) -> AsyncGenerator[bytes]:
    """SSE events for the client. [DONE] goes out only after a complete answer. A failure
    after the first byte can't change the 200, so it goes out as an error event in our
    envelope, which the OpenAI SDK raises as APIError. If the client leaves, closing this
    generator closes `chunks`, which drops the upstream connection and stops generation."""
    send_usage = req.stream_options is not None and req.stream_options.include_usage
    try:
        async with aclosing(chunks):
            if event := _event(ctx, first, send_usage):
                yield event
            async for chunk in chunks:
                if event := _event(ctx, chunk, send_usage):
                    yield event
        ctx.outcome = "ok"
        yield DONE
    except UpstreamError as e:
        ctx.fail(str(e))
        yield _sse(from_upstream(e).to_body())
    finally:
        ctx.log_finished()


def _event(ctx: RequestContext, chunk: ChatCompletionChunk, send_usage: bool) -> bytes | None:
    """The chunk as an SSE event, or None to drop it. Adapters always ask for usage (limits and
    budgets need it); the client gets the usage chunk only if it asked, as with OpenAI."""
    chunk.id = ctx.completion_id
    if chunk.usage is not None:
        ctx.prompt_tokens = chunk.usage.prompt_tokens
        ctx.completion_tokens = chunk.usage.completion_tokens
    if not chunk.choices:
        return _sse(chunk) if send_usage and chunk.usage is not None else None
    if (reason := chunk.choices[0].finish_reason) is not None:
        ctx.finish_reason = reason
    return _sse(chunk)


def _sse(body: BaseModel) -> bytes:
    return b"data: " + to_json(body) + b"\n\n"


def _route(
    ctx: RequestContext, req: ChatCompletionRequest, providers: Providers
) -> tuple[ChatProvider, str]:
    route = chat_route(req.model)
    ctx.provider, ctx.model = route.provider, route.model
    return providers.chat[route.provider], route.model

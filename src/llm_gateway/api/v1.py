"""The OpenAI-compatible routes. FastAPI validates the body; the pipeline does the rest.

Chat responses say what the cache did in `x-gateway-cache` (cache/policy.py Result: exact_hit,
miss, temperature, ...), and a cached answer's age in seconds in `Age`, as HTTP caches do.
`x-gateway-flagged` lists what the guardrails found and let through: prompt_injection (in the
request), pii_leak and invalid_format (in the answer), so the app can act on it, e.g. by not
running the model's tool calls. A stream's headers go out before its answer is checked, so for
streams it can only say prompt_injection.
"""

import time
from collections.abc import AsyncGenerator
from typing import Literal

from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from pydantic_core import to_json
from starlette.types import Receive, Scope, Send

from llm_gateway.api.auth import Caller
from llm_gateway.auth.keys import AppKey
from llm_gateway.pipeline import chat
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.pipeline.embeddings import embed
from llm_gateway.schemas.chat import ChatCompletion, ChatCompletionRequest
from llm_gateway.schemas.common import GatewayOptions
from llm_gateway.schemas.embeddings import EmbeddingRequest, EmbeddingResponse

router = APIRouter(prefix="/v1", tags=["v1"])


@router.post("/chat/completions", response_model=ChatCompletion)
async def chat_completions(
    body: ChatCompletionRequest, request: Request, caller: Caller
) -> Response:
    ctx = _context(request, caller, "chat", body.model, body.gateway, stream=body.stream)
    state = request.app.state
    if body.stream:
        events = await chat.open_stream(ctx, body, state.router, state.admission, state.cache)
        return EventStreamResponse(events, _headers(ctx))
    reply = await chat.complete(ctx, body, state.router, state.admission, state.cache)
    return _json(reply, _headers(ctx))


@router.post("/embeddings", response_model=EmbeddingResponse)
async def embeddings(body: EmbeddingRequest, request: Request, caller: Caller) -> Response:
    ctx = _context(request, caller, "embeddings", body.model, body.gateway)
    state = request.app.state
    return _json(await embed(ctx, body, state.router, state.admission))


class EventStreamResponse(StreamingResponse):
    """Closes the body however the response ends. When the client leaves during a write,
    Starlette stops reading the body without closing it, which would hold the upstream
    connection open (and the provider generating) until garbage collection."""

    media_type = "text/event-stream"

    def __init__(self, events: AsyncGenerator[bytes], headers: dict[str, str]) -> None:
        super().__init__(events, headers={"cache-control": "no-cache"} | headers)
        self._events = events

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._events.aclose()


def _context(
    request: Request,
    caller: AppKey,
    endpoint: Literal["chat", "embeddings"],
    model: str,
    gateway: GatewayOptions,
    *,
    stream: bool = False,
) -> RequestContext:
    ctx = RequestContext(
        request_id=request.state.request_id,
        timeline=request.state.timeline,
        endpoint=endpoint,
        requested_model=model,
        app_id=caller.app_id,
        user_id=gateway.user_id,
        feature=gateway.feature,
        stream=stream,
        limits=caller.limits,
        budgets=caller.budgets,
        rule=caller.routing.get(gateway.feature),
        cache_option=gateway.cache,
        log_days=caller.log_days,
    )
    if (policy := caller.caching.get(gateway.feature)) is not None:
        ctx.cache_policy = policy
    if (guardrails := caller.guardrails.get(gateway.feature)) is not None:
        ctx.guardrails = guardrails
    request.state.ctx = ctx  # read back by the middleware when the request ends
    return ctx


def _headers(ctx: RequestContext) -> dict[str, str]:
    headers: dict[str, str] = {}
    if flags := ctx.flags:
        headers["x-gateway-flagged"] = ", ".join(flags)
    if ctx.cache is not None:
        headers["x-gateway-cache"] = ctx.cache
    if ctx.cache_hit is not None:
        headers["age"] = str(max(0, int(time.time()) - ctx.cache_hit.created))
    return headers


def _json(body: BaseModel, headers: dict[str, str] | None = None) -> Response:
    """Bypasses FastAPI's response handling, which would validate the reply a second time."""
    return Response(to_json(body), media_type="application/json", headers=headers)

"""The OpenAI-compatible routes. FastAPI validates the body; the pipeline does the rest."""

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
        return EventStreamResponse(await chat.open_stream(ctx, body, state.router, state.admission))
    return _json(await chat.complete(ctx, body, state.router, state.admission))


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

    def __init__(self, events: AsyncGenerator[bytes]) -> None:
        super().__init__(events, headers={"cache-control": "no-cache"})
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
    )
    request.state.ctx = ctx  # read back by the middleware when the request ends
    return ctx


def _json(body: BaseModel) -> Response:
    """Bypasses FastAPI's response handling, which would validate the reply a second time."""
    return Response(to_json(body), media_type="application/json")

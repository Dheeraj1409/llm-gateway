"""Test doubles, no network: httpx2.MockTransport answers adapters; FakeProvider is one."""

import json
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

import anyio
import httpx2
from fastapi import FastAPI

from llm_gateway.main import create_app
from llm_gateway.providers.base import UpstreamError
from llm_gateway.providers.registry import Providers
from llm_gateway.schemas.chat import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionRequest,
    Choice,
    ChunkChoice,
    Delta,
    FinishReason,
    ResponseMessage,
    Usage,
)
from llm_gateway.schemas.embeddings import (
    Embedding,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingUsage,
)


class Upstream:
    """A fake provider: records each request and answers with one canned response."""

    def __init__(self, response: httpx2.Response | Exception) -> None:
        self.response = response
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    def client(self, base_url: str) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self), base_url=base_url)

    def body(self) -> Any:
        return json.loads(self.requests[-1].content)


def sse(*events: str) -> bytes:
    return b"".join(f"data: {event}\n\n".encode() for event in events)


def chat_request(**fields: Any) -> ChatCompletionRequest:
    body = {"model": "standard", "messages": [{"role": "user", "content": "hi"}]}
    return ChatCompletionRequest.model_validate(body | {"gateway": {"user_id": "u1"}} | fields)


async def collect(stream: AsyncIterator[ChatCompletionChunk]) -> list[ChatCompletionChunk]:
    return [chunk async for chunk in stream]


class FakeProvider:
    """An in-memory adapter (chat and embeddings) for testing the pipeline without HTTP.

    The stream is: role + "Hello", " there", the finish chunk, the usage chunk. Set `error`
    to raise it before chunk number `fail_at` (0 = before the first), or `hang_at` to stall
    there forever, like a slow provider."""

    name = "ollama"

    def __init__(self) -> None:
        self.error: UpstreamError | None = None
        self.fail_at = 0
        self.hang_at: int | None = None
        self.models: list[str] = []
        self.stream_closed = False

    async def aclose(self) -> None:
        pass

    async def chat(self, req: ChatCompletionRequest, model: str) -> ChatCompletion:
        self.models.append(model)
        if self.error is not None:
            raise self.error
        message = ResponseMessage(content="Hello there")
        return ChatCompletion(
            id="upstream-id",
            created=0,
            model=model,
            choices=[Choice(message=message, finish_reason="stop")],
            usage=USAGE,
        )

    async def chat_stream(
        self, req: ChatCompletionRequest, model: str
    ) -> AsyncGenerator[ChatCompletionChunk]:
        self.models.append(model)
        try:
            for i, chunk in enumerate(stream_chunks(model)):
                if self.error is not None and i == self.fail_at:
                    raise self.error
                if i == self.hang_at:
                    await anyio.sleep_forever()
                yield chunk
        finally:
            self.stream_closed = True

    async def embed(self, req: EmbeddingRequest, model: str) -> EmbeddingResponse:
        self.models.append(model)
        if self.error is not None:
            raise self.error
        return EmbeddingResponse(
            data=[Embedding(index=0, embedding=[0.5, -0.25])],
            model=model,
            usage=EmbeddingUsage(prompt_tokens=1, total_tokens=1),
        )


USAGE = Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7)


def stream_chunks(model: str) -> list[ChatCompletionChunk]:
    def chunk(delta: Delta, finish: FinishReason | None = None) -> ChatCompletionChunk:
        choice = ChunkChoice(delta=delta, finish_reason=finish)
        return ChatCompletionChunk(id="upstream-id", created=0, model=model, choices=[choice])

    return [
        chunk(Delta(role="assistant", content="Hello")),
        chunk(Delta(content=" there")),
        chunk(Delta(), "stop"),
        ChatCompletionChunk(id="upstream-id", created=0, model=model, choices=[], usage=USAGE),
    ]


def gateway_app(provider: FakeProvider) -> FastAPI:
    """The real app with `provider` as its only provider. The lifespan doesn't run."""
    app = create_app()
    app.state.providers = Providers(chat={"ollama": provider}, embedding={"ollama": provider})
    return app

"""Any server that speaks OpenAI's Chat Completions format: Ollama now, the load-test stub
later, and OpenAI, Groq or OpenRouter with only a new base URL and key.

Our schemas already are that format, so the work is small: set the concrete model, drop the
gateway-only fields, always ask for usage on streams, and ignore fields providers add (Ollama
puts `index` inside tool_calls, which our strict request models would reject).
"""

from collections.abc import AsyncGenerator
from typing import Any

import httpx2
from pydantic import ValidationError
from pydantic_core import from_json, to_json

from llm_gateway.providers.base import UpstreamError
from llm_gateway.providers.http import (
    JSON_HEADERS,
    error_message,
    iter_sse_data,
    raise_for_status,
    upstream_errors,
)
from llm_gateway.schemas.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionRequest
from llm_gateway.schemas.embeddings import EmbeddingRequest, EmbeddingResponse

# The router owns `model`, `gateway` means nothing upstream, and each method sets streaming.
_NOT_FORWARDED = {"model", "gateway", "stream", "stream_options"}


class OpenAICompatAdapter:
    def __init__(self, name: str, client: httpx2.AsyncClient) -> None:
        self.name = name
        self._client = client

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat(self, req: ChatCompletionRequest, model: str) -> ChatCompletion:
        body = _chat_body(req, model, stream=False)
        async with upstream_errors(self.name):
            response = await self._client.post(
                "chat/completions", content=body, headers=JSON_HEADERS
            )
            await raise_for_status(self.name, response)
            return ChatCompletion.model_validate_json(response.content, extra="ignore")

    async def chat_stream(
        self, req: ChatCompletionRequest, model: str
    ) -> AsyncGenerator[ChatCompletionChunk]:
        body = _chat_body(req, model, stream=True)
        async with (
            upstream_errors(self.name),
            self._client.stream(
                "POST", "chat/completions", content=body, headers=JSON_HEADERS
            ) as response,
        ):
            await raise_for_status(self.name, response)
            async for data in iter_sse_data(response):
                if data == "[DONE]":
                    return
                yield self._parse_chunk(data)
        raise UpstreamError(self.name, "connection", "stream ended without [DONE]")

    async def embed(self, req: EmbeddingRequest, model: str) -> EmbeddingResponse:
        body = req.model_dump(exclude_unset=True, exclude={"model", "gateway"}) | {"model": model}
        async with upstream_errors(self.name):
            response = await self._client.post(
                "embeddings", content=to_json(body), headers=JSON_HEADERS
            )
            await raise_for_status(self.name, response)
            return EmbeddingResponse.model_validate_json(response.content, extra="ignore")

    def _parse_chunk(self, data: str) -> ChatCompletionChunk:
        try:
            return ChatCompletionChunk.model_validate_json(data, extra="ignore")
        except ValidationError:
            # A failure after the stream started arrives as `data: {"error": {...}}`.
            message = error_message(_json_or_none(data))
            if message is None:
                raise
            raise UpstreamError(self.name, "server", message) from None


def _chat_body(req: ChatCompletionRequest, model: str, *, stream: bool) -> bytes:
    body: dict[str, Any] = req.model_dump(exclude_unset=True, exclude=_NOT_FORWARDED, by_alias=True)
    body["model"] = model
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    return to_json(body)


def _json_or_none(data: str) -> Any:
    try:
        return from_json(data)
    except ValueError:
        return None

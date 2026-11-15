"""Test doubles for provider adapters. No network: httpx2.MockTransport answers every request."""

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx2

from llm_gateway.schemas.chat import ChatCompletionChunk, ChatCompletionRequest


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

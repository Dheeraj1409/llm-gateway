"""What every provider adapter promises the rest of the gateway.

An adapter makes one attempt against one provider. It never retries, falls back or picks a
model: the router has already resolved `model` to a concrete id. It never reads `req.model`
(still the tier alias) or `req.gateway` (meaningless to a provider).
"""

from collections.abc import AsyncGenerator
from typing import Literal, Protocol

from llm_gateway.schemas.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionRequest
from llm_gateway.schemas.embeddings import EmbeddingRequest, EmbeddingResponse

# What went wrong, and what the retry layer (Topic 9) is meant to do about it:
#   timeout, connection, server  transient: retry with back-off, then fall back
#   rate_limited                 fall back now; leave this provider alone for retry_after_s
#   auth, not_found              our config is wrong (key, model id): fall back, never retry
#   bad_request                  the provider rejected what we sent: don't retry, may fall back
#   bad_response                 a 2xx we can't use (unparseable, or a failed finish): retry once
UpstreamErrorKind = Literal[
    "timeout",
    "connection",
    "server",
    "rate_limited",
    "auth",
    "not_found",
    "bad_request",
    "bad_response",
]


class UpstreamError(Exception):
    """The only exception an adapter raises. Internal: the message can hold the provider's own
    error text, so it is mapped to a GatewayError before any client sees it."""

    def __init__(
        self,
        provider: str,
        kind: UpstreamErrorKind,
        message: str,
        *,
        status: int | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(f"{provider} {kind}: {message}")
        self.provider = provider
        self.kind: UpstreamErrorKind = kind
        self.status = status
        self.retry_after_s = retry_after_s


class ChatProvider(Protocol):
    name: str

    async def chat(self, req: ChatCompletionRequest, model: str) -> ChatCompletion: ...

    def chat_stream(
        self, req: ChatCompletionRequest, model: str
    ) -> AsyncGenerator[ChatCompletionChunk]:
        """HTTP errors raise before the first chunk, so the caller can still fall back.

        The stream ends with a finish chunk, then a usage chunk (`choices=[]`) whatever the
        client asked for: rate limits and budgets need the token counts. A caller that stops
        early must close the iterator (`contextlib.aclosing`) to release the connection."""
        ...

    async def aclose(self) -> None: ...


class EmbeddingProvider(Protocol):
    name: str

    async def embed(self, req: EmbeddingRequest, model: str) -> EmbeddingResponse: ...

    async def aclose(self) -> None: ...

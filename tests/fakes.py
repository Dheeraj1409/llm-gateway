"""Test doubles, no network: httpx2.MockTransport answers adapters; FakeProvider is one."""

import hashlib
import json
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from datetime import UTC
from functools import partial
from typing import Any
from uuid import UUID

import anyio
import httpx2
import numpy as np
from fastapi import FastAPI
from redis.exceptions import ConnectionError as RedisConnectionError

from llm_gateway.auth import keys
from llm_gateway.auth.keys import AppKey
from llm_gateway.auth.store import KeyStore
from llm_gateway.cache.embedder import Embedder
from llm_gateway.cache.entry import Entry
from llm_gateway.cache.store import CacheStore, CacheUnavailable, Neighbor
from llm_gateway.config import get_settings
from llm_gateway.db import make_engine
from llm_gateway.limits import ledger
from llm_gateway.limits.budget import BudgetGuard
from llm_gateway.limits.ledger import UsageLedger
from llm_gateway.limits.rate import RateLimiter
from llm_gateway.main import create_app, make_redis
from llm_gateway.pipeline.admission import Admission
from llm_gateway.pipeline.cache import Cache
from llm_gateway.providers.base import UpstreamError
from llm_gateway.providers.registry import Providers
from llm_gateway.routing.catalog import Catalog, build_catalog
from llm_gateway.routing.circuit import Circuits
from llm_gateway.routing.router import Router
from llm_gateway.schemas.chat import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionRequest,
    Choice,
    ChunkChoice,
    Delta,
    FinishReason,
    ResponseMessage,
    ToolCall,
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

    The answer is "Hello there"; streamed: role + "Hello", " there", the finish chunk, the usage
    chunk. Set `pieces` to answer with other text, streamed in those pieces, `answers` to answer
    each call in turn with other pieces (then `pieces`), and `tool_calls` to add tool calls to a
    non-streamed answer. `requests` holds every request it was sent. Set
    `error` to raise it before chunk number `fail_at` (0 = before the first), or `hang_at` to
    stall there forever, like a slow provider. `failures[model]` decides that model's next
    calls, one each, in order, before anything else: an error fails the call, None lets it
    through. For retries and fallbacks."""

    name = "ollama"

    def __init__(self) -> None:
        self.error: UpstreamError | None = None
        self.fail_at = 0
        self.hang_at: int | None = None
        self.failures: dict[str, list[UpstreamError | None]] = {}
        self.models: list[str] = []
        self.stream_closed = False
        self.finish_reason: FinishReason = "stop"
        self.pieces = ["Hello", " there"]
        self.answers: list[list[str]] = []
        self.tool_calls: list[ToolCall] | None = None
        self.requests: list[ChatCompletionRequest] = []

    async def aclose(self) -> None:
        pass

    def _called(self, model: str) -> None:
        self.models.append(model)
        if (queue := self.failures.get(model)) and (error := queue.pop(0)) is not None:
            raise error

    async def chat(self, req: ChatCompletionRequest, model: str) -> ChatCompletion:
        self.requests.append(req)
        self._called(model)
        if self.error is not None:
            raise self.error
        message = ResponseMessage(content="".join(self._pieces()), tool_calls=self.tool_calls)
        return ChatCompletion(
            id="upstream-id",
            created=0,
            model=model,
            choices=[Choice(message=message, finish_reason=self.finish_reason)],
            usage=USAGE,
        )

    async def chat_stream(
        self, req: ChatCompletionRequest, model: str
    ) -> AsyncGenerator[ChatCompletionChunk]:
        self.requests.append(req)
        self._called(model)
        try:
            for i, chunk in enumerate(stream_chunks(model, self.finish_reason, self._pieces())):
                if self.error is not None and i == self.fail_at:
                    raise self.error
                if i == self.hang_at:
                    await anyio.sleep_forever()
                yield chunk
        finally:
            self.stream_closed = True

    def _pieces(self) -> list[str]:
        return self.answers.pop(0) if self.answers else self.pieces

    async def embed(self, req: EmbeddingRequest, model: str) -> EmbeddingResponse:
        self._called(model)
        if self.error is not None:
            raise self.error
        return EmbeddingResponse(
            data=[Embedding(index=0, embedding=[0.5, -0.25])],
            model=model,
            usage=EmbeddingUsage(prompt_tokens=1, total_tokens=1),
        )


USAGE = Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7)


def stream_chunks(
    model: str, finish_reason: FinishReason = "stop", pieces: Sequence[str] = ("Hello", " there")
) -> list[ChatCompletionChunk]:
    def chunk(delta: Delta, finish: FinishReason | None = None) -> ChatCompletionChunk:
        choice = ChunkChoice(delta=delta, finish_reason=finish)
        return ChatCompletionChunk(id="upstream-id", created=0, model=model, choices=[choice])

    first, *rest = pieces
    return [
        chunk(Delta(role="assistant", content=first)),
        *(chunk(Delta(content=piece)) for piece in rest),
        chunk(Delta(), finish_reason),
        ChatCompletionChunk(id="upstream-id", created=0, model=model, choices=[], usage=USAGE),
    ]


TEST_KEY = keys.PREFIX + "t" * 43
TEST_CALLER = AppKey(key_id=UUID(int=1), app_id="test-app")
AUTH_HEADER = {"Authorization": f"Bearer {TEST_KEY}"}


class FakeLookup:
    """Stands in for the Postgres key lookup. Set `error` to make it fail."""

    def __init__(self, table: Mapping[str, AppKey]) -> None:
        self.table = {keys.digest(secret): key for secret, key in table.items()}
        self.calls = 0
        self.error: Exception | None = None
        self.release: anyio.Event | None = None  # when set, each lookup waits for it

    async def __call__(self, digest: bytes) -> AppKey | None:
        self.calls += 1
        if self.release is not None:
            await self.release.wait()
        if self.error is not None:
            raise self.error
        return self.table.get(digest)


def key_store(lookup: FakeLookup | None = None, ttl_s: float = 3600) -> KeyStore:
    return KeyStore(lookup or FakeLookup({TEST_KEY: TEST_CALLER}), ttl_s=ttl_s, timeout_s=1)


def gateway_app(
    provider: FakeProvider,
    keys: KeyStore | None = None,
    limiter: RateLimiter | None = None,
    catalog: Catalog | None = None,
    budgets: BudgetGuard | None = None,
    usage: UsageLedger | None = None,
    cache: Cache | None = None,
) -> FastAPI:
    """The real app with `provider` as its only provider and TEST_KEY as its only key, which
    has no rate limits, budgets or cache rules. By default Redis and Postgres are unreachable
    (the ledger is never flushed). The lifespan doesn't run."""
    app = create_app()
    app.state.router = fake_router(provider, catalog)
    app.state.keys = keys or key_store()
    app.state.admission = admission(limiter, budgets, usage)
    app.state.cache = cache or unreachable_cache()
    return app


def admission(
    limiter: RateLimiter | None = None,
    budgets: BudgetGuard | None = None,
    usage: UsageLedger | None = None,
) -> Admission:
    """Budget periods in UTC."""
    return Admission(
        limiter or unreachable_limiter(),
        budgets or unreachable_budgets(),
        usage or idle_ledger(),
        UTC,
    )


def idle_ledger() -> UsageLedger:
    """A ledger on the conftest Postgres URL. Nothing flushes it unless a test does."""
    return UsageLedger(make_engine(get_settings()))


def fake_router(provider: FakeProvider, catalog: Catalog | None = None) -> Router:
    """The real catalog (or `catalog`), with `provider` serving every Ollama model. Its
    circuits are local: no Redis."""
    providers = Providers(chat={"ollama": provider}, embedding={"ollama": provider})
    return Router(catalog or build_catalog(get_settings()), providers, Circuits())


def unreachable_limiter() -> RateLimiter:
    """A limiter on the conftest Redis URL, where nothing listens."""
    settings = get_settings()
    return RateLimiter(make_redis(settings), timeout_s=settings.redis_timeout_s)


def unreachable_budgets() -> BudgetGuard:
    """Budgets on the conftest Redis and Postgres URLs, where nothing listens."""
    settings = get_settings()
    seed = partial(ledger.spent, make_engine(settings))
    return BudgetGuard(make_redis(settings), seed, timeout_s=settings.redis_timeout_s)


def unreachable_cache() -> Cache:
    """A cache on the conftest Redis URL, where nothing listens, and no embedder. Requests that
    don't ask for a reproducible answer never reach it."""
    settings = get_settings()
    return Cache(CacheStore(make_redis(settings), timeout_s=settings.redis_timeout_s), None)


class BrokenScripts:
    """Stands in for a Redis whose every call fails, or hangs."""

    def __init__(self, hang: bool = False) -> None:
        self.calls = 0
        self.hang = hang

    def register_script(self, script: str) -> Callable[..., Awaitable[Any]]:
        async def call(**_: Any) -> Any:
            self.calls += 1
            if self.hang:
                await anyio.sleep_forever()
            raise RedisConnectionError("down")

        return call


class MemoryStore(CacheStore):
    """The cache store in a dict: exact keys, and a brute-force cosine search. Set `error` to
    make every call fail as if Redis were down."""

    def __init__(self, embedder: str | None = "fake") -> None:
        settings = get_settings()
        super().__init__(make_redis(settings), timeout_s=1, embedder=embedder, dim=FAKE_DIM)
        self.entries: dict[str, tuple[Entry, int, dict[str, Any]]] = {}  # key: entry, ttl, rest
        self.error: CacheUnavailable | None = None

    async def get(self, key: str) -> Entry | None:
        self._fail()
        stored = self.entries.get(key)
        return None if stored is None else stored[0]

    async def search(self, context: str, vector: bytes, k: int) -> list[Neighbor]:
        self._fail()
        query = np.frombuffer(vector, dtype=np.float32)
        found: list[Neighbor] = []
        for entry, _, fields in self.entries.values():
            if fields.get("context") == context and fields.get("vector") is not None:
                similarity = float(query @ np.frombuffer(fields["vector"], dtype=np.float32))
                found.append(Neighbor(similarity, fields["text"], entry))
        return sorted(found, key=lambda n: -n.similarity)[:k]

    async def put(
        self,
        key: str,
        entry: Entry,
        ttl_s: int,
        *,
        context: str | None = None,
        vector: bytes | None = None,
        text: str | None = None,
    ) -> None:
        self._fail()
        self.entries[key] = (entry, ttl_s, {"context": context, "vector": vector, "text": text})

    def _fail(self) -> None:
        if self.error is not None:
            raise self.error


FAKE_DIM = 8


class FakeEmbedder(Embedder):
    """Texts in `vectors` get that direction; any other text a random one of its own (random
    directions in 8 dimensions are far apart). Texts over 200 characters are too long. Set
    `busy` to shed every call, or `error` to fail it."""

    def __init__(self, vectors: Mapping[str, tuple[float, ...]] | None = None) -> None:
        self.name = "fake"
        self.dim = FAKE_DIM
        self.vectors = dict(vectors or {})
        self.texts: list[str] = []  # embedded, in order
        self.busy = False
        self.error: Exception | None = None

    def tokens(self, text: str) -> list[int] | None:
        return None if len(text) > 200 else [ord(c) for c in text]  # reversible, for embed

    async def embed(self, ids: list[int]) -> bytes | None:
        if self.busy:
            return None
        if self.error is not None:
            raise self.error
        text = "".join(map(chr, ids))
        self.texts.append(text)
        if text in self.vectors:
            vector = np.array(self.vectors[text] + (0.0,) * FAKE_DIM, dtype=np.float32)[:FAKE_DIM]
        else:
            seed = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest())
            vector = np.random.default_rng(seed).standard_normal(FAKE_DIM).astype(np.float32)
        return (vector / np.linalg.norm(vector)).astype(np.float32).tobytes()

    def close(self) -> None:
        pass

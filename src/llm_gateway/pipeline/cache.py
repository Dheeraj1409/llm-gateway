"""The cache step of the chat pipeline: after routing, before budgets and rate limits.

    eligible?   not if the request sends tools, or didn't ask for a reproducible answer
                (cache/policy.py), or the feature's rule or the request turns caching off
    exact       one Redis read by the request's exact key (cache/keys.py)
    semantic    for semantic features, on an exact miss: embed the question, search the
                vector index, and take the nearest entry above the feature's threshold that
                has the same numbers and negations (cache/match.py)
    store       after a complete answer, in the background

It runs after routing because the key holds the concrete model: an answer is never served for
a different model, so a routing change or an experiment's arms never share answers. It runs
before budgets and rate limits because a hit costs neither money nor provider capacity: an
app out of budget still gets its cached answers.
"""

import asyncio
import time
from dataclasses import dataclass

import structlog

from llm_gateway.cache import match
from llm_gateway.cache.embedder import Embedder
from llm_gateway.cache.entry import Entry
from llm_gateway.cache.keys import Fingerprint, fingerprint
from llm_gateway.cache.policy import MAX_TEMPERATURE, Result
from llm_gateway.cache.store import CacheStore, CacheUnavailable
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.schemas.chat import ChatCompletionRequest, UserMessage

log = structlog.get_logger()

NEIGHBORS = 3  # how many of the nearest questions get the specifics check
MAX_ANSWER_CHARS = 100_000  # longer answers aren't stored
_WARN_EVERY_S = 10.0


@dataclass(slots=True)
class Lookup:
    """One request as the cache sees it, from the lookup to storing its answer."""

    req: ChatCompletionRequest | None  # None: the request isn't cached
    model: str = ""  # looked up for
    print: Fingerprint | None = None
    question: str | None = None  # semantic features: the text matched on meaning
    ids: list[int] | None = None  # its tokens; None when the request is matched exactly
    vector: bytes | None = None
    hit: Entry | None = None


_NOT_CACHED = Lookup(None)


class Cache:
    def __init__(self, store: CacheStore, embedder: Embedder | None) -> None:
        self._store = store
        self._embedder = embedder
        self._saving: set[asyncio.Task[None]] = set()
        self._warn_after = 0.0

    async def lookup(self, ctx: RequestContext, req: ChatCompletionRequest, model: str) -> Lookup:
        """Sets ctx.cache. `model` is the concrete model the request would go to first."""
        skip = _skip_reason(ctx, req)
        if skip is not None:
            ctx.cache = skip
            return _NOT_CACHED
        lookup = self._prepare(ctx, req, model)
        if ctx.cache_option == "refresh":
            ctx.cache = "refresh"
            return lookup
        try:
            await self._read(ctx, lookup)
        except CacheUnavailable:
            ctx.cache = "unavailable"
        return lookup

    def save(self, lookup: Lookup, ctx: RequestContext, answer: str) -> None:
        """Stores a complete answer (the caller checks it is one), in the background, under
        the model that wrote it: after a fallback, that's not the one looked up."""
        req = lookup.req
        if req is None or not answer or len(answer) > MAX_ANSWER_CHARS or ctx.model is None:
            return
        if ctx.model != lookup.model or lookup.print is None:
            lookup.print = self._fingerprint(ctx, req, ctx.model)
        entry = Entry(
            content=answer,
            provider=ctx.provider or "",
            model=ctx.model,
            prompt_tokens=ctx.prompt_tokens or 0,
            completion_tokens=ctx.completion_tokens or 0,
            cost=ctx.cost or 0,
            source=ctx.request_id,
            created=int(time.time()),
        )
        key = self._key(ctx, lookup)
        task = asyncio.create_task(self._put(key, lookup, entry, ctx.cache_policy.ttl_s))
        self._saving.add(task)
        task.add_done_callback(self._saving.discard)

    async def drain(self) -> None:
        """Waits for the stores in flight. Called at shutdown, before Redis closes."""
        while self._saving:
            await asyncio.gather(*self._saving, return_exceptions=True)

    def _prepare(self, ctx: RequestContext, req: ChatCompletionRequest, model: str) -> Lookup:
        lookup = Lookup(req, model, self._fingerprint(ctx, req, model))
        if ctx.cache_policy.mode != "semantic":
            return lookup
        question = _question(req)
        if question is None:
            ctx.cache_semantic = "not_user"
        elif self._embedder is None:
            ctx.cache_semantic = "no_embedder"
        elif (ids := self._embedder.tokens(question)) is None:
            ctx.cache_semantic = "too_long"
        else:
            lookup.question, lookup.ids = question, ids
        return lookup

    async def _read(self, ctx: RequestContext, lookup: Lookup) -> None:
        with ctx.timeline.step("cache"):
            entry = await self._store.get(self._key(ctx, lookup))
        if entry is not None:
            ctx.cache, ctx.cache_hit, lookup.hit = "exact_hit", entry, entry
            return
        ctx.cache = "miss"
        if lookup.ids is not None:
            await self._search(ctx, lookup)

    async def _search(self, ctx: RequestContext, lookup: Lookup) -> None:
        assert lookup.question is not None and lookup.print is not None
        lookup.vector = await self._embed(ctx, lookup.ids or [])
        if lookup.vector is None:
            return
        with ctx.timeline.step("cache_search"):
            neighbors = await self._store.search(lookup.print.context, lookup.vector, NEIGHBORS)
        ctx.cache_semantic = "searched"
        threshold = ctx.cache_policy.similarity or 1.0
        for i, n in enumerate(neighbors):
            if i == 0:
                ctx.cache_similarity = n.similarity  # the nearest, hit or not: to calibrate
            if n.similarity < threshold:
                return
            if match.same_specifics(lookup.question, n.text):
                ctx.cache, ctx.cache_hit, lookup.hit = "semantic_hit", n.entry, n.entry
                ctx.cache_similarity = n.similarity
                return

    async def _embed(self, ctx: RequestContext, ids: list[int]) -> bytes | None:
        assert self._embedder is not None
        try:
            with ctx.timeline.step("embed"):
                vector = await self._embedder.embed(ids)
        except Exception as e:
            ctx.cache_semantic = "failed"
            self._warn("cache.embed_failed", e)
            return None
        if vector is None:
            ctx.cache_semantic = "shed"
        return vector

    async def _put(self, key: str, lookup: Lookup, entry: Entry, ttl_s: int) -> None:
        vector = lookup.vector
        if vector is None and lookup.ids is not None and self._embedder is not None:
            try:
                vector = await self._embedder.embed(lookup.ids)  # e.g. a refresh didn't embed
            except Exception as e:
                self._warn("cache.embed_failed", e)  # stored anyway: found by its exact key
        context = lookup.print.context if lookup.print is not None else None
        try:
            await self._store.put(
                key, entry, ttl_s, context=context, vector=vector, text=lookup.question
            )
        except CacheUnavailable:
            pass  # the store has logged it

    def _key(self, ctx: RequestContext, lookup: Lookup) -> str:
        assert lookup.print is not None
        semantic = lookup.ids is not None
        return self._store.key(ctx.app_id, ctx.feature, lookup.print.exact, semantic=semantic)

    @staticmethod
    def _fingerprint(ctx: RequestContext, req: ChatCompletionRequest, model: str) -> Fingerprint:
        return fingerprint(ctx.app_id, ctx.feature, ctx.user_id, ctx.cache_policy, req, model)

    def _warn(self, event: str, error: Exception) -> None:
        now = time.monotonic()
        if now >= self._warn_after:
            self._warn_after = now + _WARN_EVERY_S
            log.warning(event, error=f"{type(error).__name__}: {error}", exc_info=error)


def _skip_reason(ctx: RequestContext, req: ChatCompletionRequest) -> Result | None:
    if ctx.cache_option == "off":
        return "bypass"
    if ctx.cache_policy.mode == "off":
        return "off"
    if req.tools:
        return "tools"
    if req.seed is None and (req.temperature is None or req.temperature > MAX_TEMPERATURE):
        return "temperature"
    return None


def _question(req: ChatCompletionRequest) -> str | None:
    last = req.messages[-1]
    if not isinstance(last, UserMessage):
        return None
    if isinstance(last.content, str):
        return last.content
    return "\n".join(part.text for part in last.content)

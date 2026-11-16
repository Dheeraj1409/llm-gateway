"""Cached answers in Redis, shared by every gateway process.

Each entry is a hash with its own expiry (the feature's TTL). Two kinds of key:

    cache:x:<app>:<feature>:<exact>               exact matching only
    cache:v:<embedder>:<app>:<feature>:<exact>    also in the vector index

Both are read by their exact key. A `v` entry also holds the question's vector, the question
and its context fingerprint, and the index (RediSearch HNSW, cosine) finds the nearest
questions among entries with the same context: the context is a TAG filter, so the search
only ever compares questions asked in the same conversation, of the same model, by the same
user if the feature is user-scoped. An expired or deleted key leaves the index with it.

The index and the key prefix are named after the embedder, so a new model never compares its
vectors with the old one's; the old entries expire. RediSearch indexes only Redis database 0.

Fail open: a Redis error or timeout is a miss (CacheUnavailable) and the request goes to the
model. After an error that shows Redis unreachable (refused, reset), Redis is skipped for
RETRY_AFTER_FAILURE_S, as for the budgets; a timeout costs only its own request.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import structlog
from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError, ResponseError
from redis.exceptions import TimeoutError as RedisTimeoutError
from redis.typing import EncodableT, FieldT

from llm_gateway.cache.entry import Entry

log = structlog.get_logger()

RETRY_AFTER_FAILURE_S = 1.0
RECREATE_INDEX_EVERY_S = 10.0


class CacheUnavailable(Exception):
    """Redis failed, or is being skipped after a failure."""


@dataclass(frozen=True, slots=True)
class Neighbor:
    similarity: float  # cosine
    text: str  # the question the entry answered
    entry: Entry


class CacheStore:
    def __init__(
        self,
        redis: Redis,
        *,
        timeout_s: float,
        embedder: str | None = None,
        dim: int = 0,
        prefix: str = "cache",
    ) -> None:
        """`embedder` and `dim` name the vectors' model and size; without them the store does
        exact matching only. `prefix` keeps tests apart from a real cache."""
        if embedder is not None and ":" in embedder:
            raise ValueError(f"embedder name {embedder!r}: no ':' allowed, keys split on it")
        self._redis = redis
        self._timeout_s = timeout_s
        self._prefix = prefix
        self._embedder = embedder
        self._dim = dim
        self._index = f"{prefix}-idx:{embedder}"
        self._skip_until = 0.0
        self._warn_after = 0.0
        self._index_checked = 0.0

    def key(self, app_id: str, feature: str, exact: str, *, semantic: bool) -> str:
        if semantic:
            return f"{self._prefix}:v:{self._embedder}:{app_id}:{feature}:{exact}"
        return f"{self._prefix}:x:{app_id}:{feature}:{exact}"

    async def ensure_index(self) -> None:
        """Creates the vector index unless it exists. Raises if Redis refuses (e.g. not
        database 0)."""
        if self._embedder is None:
            return
        self._index_checked = time.monotonic()
        prefix = f"{self._prefix}:v:{self._embedder}:"
        schema = (
            f"context TAG vec VECTOR HNSW 6 TYPE FLOAT32 DIM {self._dim} DISTANCE_METRIC COSINE"
        )
        try:
            await self._redis.execute_command(
                "FT.CREATE", self._index, "ON", "HASH", "PREFIX", "1", prefix,
                "SCHEMA", *schema.split(),
            )  # fmt: skip
        except ResponseError as e:
            if "SEARCH_INDEX_EXISTS" not in str(e):
                raise

    async def get(self, key: str) -> Entry | None:
        raw: bytes | None = await self._call(partial(self._redis.hget, key, "entry"))
        return None if raw is None else _entry(raw, key)

    async def search(self, context: str, vector: bytes, k: int) -> list[Neighbor]:
        """The k entries with this context whose questions are nearest the vector, nearest
        first."""
        query = f"(@context:{{{context}}})=>[KNN {k} @vec $vec AS dist]"
        options = f"RETURN 3 dist text entry SORTBY dist LIMIT 0 {k} DIALECT 2"
        search = partial(
            self._redis.execute_command,
            "FT.SEARCH", self._index, query, "PARAMS", "2", "vec", vector, *options.split(),
        )  # fmt: skip
        try:
            reply: dict[bytes, Any] = await self._call(search)
        except CacheUnavailable as e:
            if "SEARCH_INDEX_NOT_FOUND" in str(e.__cause__):
                await self._recreate_index()  # Redis lost it: flushed, or a new instance
            raise
        neighbors: list[Neighbor] = []
        for result in reply[b"results"]:
            fields = result[b"extra_attributes"]
            entry = _entry(fields[b"entry"], result[b"id"])
            if entry is not None:
                similarity = 1.0 - float(fields[b"dist"])
                neighbors.append(Neighbor(similarity, fields[b"text"].decode(), entry))
        return neighbors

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
        """A `v` entry without its vector can still be read by its exact key."""
        fields: dict[FieldT, EncodableT] = {"entry": entry.model_dump_json()}
        if context is not None and text is not None:
            fields |= {"context": context, "text": text}
            if vector is not None:
                fields["vec"] = vector

        async def write() -> None:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.hset(key, mapping=fields)
                pipe.expire(key, ttl_s)
                await pipe.execute()

        await self._call(write)

    async def purge(self, app_id: str, feature: str | None = None) -> int:
        """Deletes the app's entries (or one feature's), of every embedder. Returns how many.
        No part of a key holds a ':' (apps and features are slugs), so each pattern's fixed
        parts can only fall in their own places: the app is never taken for a feature."""
        name = feature or "*"
        patterns = (
            f"{self._prefix}:x:{app_id}:{name}:*",
            f"{self._prefix}:v:*:{app_id}:{name}:*",
        )
        deleted = 0
        for pattern in patterns:
            batch: list[bytes] = []
            async for key in self._redis.scan_iter(match=pattern, count=1000):
                batch.append(key)
                if len(batch) >= 500:
                    deleted += await self._redis.unlink(*batch)
                    batch.clear()
            if batch:
                deleted += await self._redis.unlink(*batch)
        return deleted

    async def _call(self, op: Callable[[], Awaitable[Any]]) -> Any:
        if time.monotonic() < self._skip_until:
            raise CacheUnavailable("skipped after a failure")
        try:
            async with asyncio.timeout(self._timeout_s):
                return await op()
        except (RedisError, OSError, TimeoutError) as e:
            self._failed(e)
            raise CacheUnavailable(str(e)) from e

    def _failed(self, error: Exception) -> None:
        now = time.monotonic()
        unreachable = not isinstance(error, (TimeoutError, RedisTimeoutError, ResponseError))
        if now >= self._warn_after:  # one warning per RETRY_AFTER_FAILURE_S at most
            self._warn_after = now + RETRY_AFTER_FAILURE_S
            log.warning(
                "cache.unavailable", error=f"{type(error).__name__}: {error}", skip=unreachable
            )
        if unreachable:
            self._skip_until = now + RETRY_AFTER_FAILURE_S

    async def _recreate_index(self) -> None:
        if time.monotonic() - self._index_checked < RECREATE_INDEX_EVERY_S:
            return
        try:
            async with asyncio.timeout(self._timeout_s):
                await self.ensure_index()
            log.info("cache.index_recreated", index=self._index)
        except (RedisError, OSError, TimeoutError) as e:
            log.warning("cache.index_failed", index=self._index, error=f"{type(e).__name__}: {e}")


def _entry(raw: bytes | str, key: bytes | str) -> Entry | None:
    """An entry another version wrote in another shape is a miss, never a failed request."""
    try:
        return Entry.model_validate_json(raw)
    except ValidationError:
        log.warning("cache.bad_entry", key=key if isinstance(key, str) else key.decode())
        return None

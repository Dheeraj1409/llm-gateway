"""In-process key cache, so a request never waits on Postgres for a key the process has seen.

An entry older than the TTL is still served while one background lookup refreshes it
(stale-while-revalidate). Consequences:
- A revoked key stops working within the TTL plus one request, on every process.
- A slow or down Postgres adds no latency for known keys. A failed refresh keeps the entry and
  retries a TTL later. That lets nothing revoked through: a revocation is a write to the same
  Postgres, so none can happen during the outage.
- Only a key this process has never seen waits for Postgres. If Postgres fails then, the
  answer is 503, not 401: the key may well be valid.
- Concurrent lookups of one key share a single query.

Only existing keys are cached, so memory is bounded by the number of active keys.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial

import structlog

from llm_gateway.auth import keys
from llm_gateway.auth.keys import AppKey
from llm_gateway.errors import ServiceUnavailableError

log = structlog.get_logger()

Lookup = Callable[[bytes], Awaitable[AppKey | None]]


@dataclass(slots=True)
class _Entry:
    key: AppKey
    expires: float  # time.monotonic()


class KeyStore:
    def __init__(self, lookup: Lookup, *, ttl_s: float, timeout_s: float) -> None:
        self._lookup = lookup
        self._ttl_s = ttl_s
        self._timeout_s = timeout_s
        self._cache: dict[bytes, _Entry] = {}
        self._inflight: dict[bytes, asyncio.Task[AppKey | None]] = {}

    async def find(self, secret: str) -> AppKey | None:
        """The key's owner, or None if the key doesn't exist or is revoked."""
        digest = keys.digest(secret)
        entry = self._cache.get(digest)
        if entry is not None:
            if entry.expires <= time.monotonic():
                self._fetch(digest)  # in the background; this request uses the cached entry
            return entry.key
        try:
            # Shielded: a client that leaves doesn't cancel a lookup other requests share.
            return await asyncio.shield(self._fetch(digest))
        except Exception as e:
            raise ServiceUnavailableError(
                "can't verify the API key right now; retry shortly", code="auth_unavailable"
            ) from e

    async def drain(self) -> None:
        """Waits for lookups in flight, each bounded by the timeout. Called at shutdown."""
        await asyncio.gather(*self._inflight.values(), return_exceptions=True)

    def _fetch(self, digest: bytes) -> asyncio.Task[AppKey | None]:
        task = self._inflight.get(digest)
        if task is None:
            task = asyncio.create_task(self._load(digest))
            self._inflight[digest] = task
            task.add_done_callback(partial(self._done, digest))
        return task

    async def _load(self, digest: bytes) -> AppKey | None:
        try:
            async with asyncio.timeout(self._timeout_s):
                key = await self._lookup(digest)
        except Exception:
            if (entry := self._cache.get(digest)) is not None:
                entry.expires = time.monotonic() + self._ttl_s
            raise
        if key is None:
            self._cache.pop(digest, None)
        else:
            self._cache[digest] = _Entry(key, time.monotonic() + self._ttl_s)
        return key

    def _done(self, digest: bytes, task: asyncio.Task[AppKey | None]) -> None:
        if self._inflight.get(digest) is task:
            del self._inflight[digest]
        # Read the exception here too, or asyncio logs it as "never retrieved" for refreshes.
        if not task.cancelled() and (e := task.exception()) is not None:
            log.warning("auth.lookup_failed", error=repr(e))

"""Requests-per-minute and tokens-per-minute limits, per app and per user of an app, shared by
every gateway process through Redis.

Each limit is a bucket holding one minute's worth: 600 RPM lets 600 requests through at once,
then one every 100 ms. The bucket is stored GCRA-style, as one timestamp: when it will be full
again (the algorithm of redis-cell's CL.THROTTLE). Unlike a fixed window there is no double
burst at the window edge, and unlike a log of timestamps it is one small key however high the
limit, and a request can weigh more than 1 (its tokens).

One Lua script checks and charges all of a request's buckets (app and user, RPM and TPM), so a
request refused by one limit uses none of the others, and the check is one round trip. It reads
Redis' clock, so processes whose clocks disagree still agree on the limits. An app's keys share
the hash tag {app_id}, which Redis Cluster requires of a multi-key script.

Tokens aren't known until the call ends, so a request reserves its estimate (limits/tokens.py)
and settles the difference once the provider has counted. A request that used more than it
reserved leaves its buckets in debt, which refuses the next requests until they refill: over
time, usage stays at the limit.

If Redis fails or doesn't answer within the timeout, the request goes through unchecked (fail
open), and Redis is skipped for RETRY_AFTER_FAILURE_S, so a dead Redis costs one timeout per
period, not one per request.
"""

import asyncio
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import structlog
from redis.asyncio import Redis
from redis.exceptions import RedisError

from llm_gateway.errors import GatewayError, InvalidRequestError, RateLimitError

log = structlog.get_logger()

LimitName = Literal["rpm", "tpm", "user_rpm", "user_tpm"]
# "unavailable": Redis failed, so the request went through unchecked.
Status = Literal["ok", "unavailable"]

RETRY_AFTER_FAILURE_S = 1.0

# KEYS: the buckets. ARGV: the window in ms, then each bucket's limit and cost.
# Returns {1, 0, 0} if allowed; else {0, bucket, wait_ms}, where wait_ms is -1 if the cost
# exceeds the bucket's whole capacity, so no wait will help.
_ACQUIRE = """
local t = redis.call('TIME')
local now = t[1] * 1000 + t[2] / 1000
local window = tonumber(ARGV[1])
local full = {}
local worst, wait = 0, 0
for i, key in ipairs(KEYS) do
  local cost = tonumber(ARGV[2 * i + 1]) * window / tonumber(ARGV[2 * i])
  if cost > window then
    return {0, i, -1}
  end
  full[i] = math.max(tonumber(redis.call('GET', key)) or now, now) + cost
  local over = full[i] - now - window
  if over > wait then
    worst, wait = i, over
  end
end
if worst > 0 then
  return {0, worst, math.ceil(wait)}
end
for i, key in ipairs(KEYS) do
  -- Near 10^9 per minute a charge is below the float resolution of now, so full == now.
  local ttl = math.max(1, math.ceil(full[i] - now))
  redis.call('SET', key, string.format('%.17g', full[i]), 'PX', ttl)
end
return {1, 0, 0}
"""

# KEYS: TPM buckets. ARGV: the window in ms, the token difference, then each bucket's limit.
_SETTLE = """
local t = redis.call('TIME')
local now = t[1] * 1000 + t[2] / 1000
local window = tonumber(ARGV[1])
local delta = tonumber(ARGV[2])
for i, key in ipairs(KEYS) do
  local full = math.max(tonumber(redis.call('GET', key)) or now, now)
    + delta * window / tonumber(ARGV[i + 2])
  if full > now then
    redis.call('SET', key, string.format('%.17g', full), 'PX', math.ceil(full - now))
  else
    redis.call('DEL', key)
  end
end
return 0
"""


@dataclass(frozen=True, slots=True)
class RateLimits:
    """One app's limits; None means no limit. Each user of the app gets the user_* limits."""

    rpm: int | None = None
    tpm: int | None = None
    user_rpm: int | None = None
    user_tpm: int | None = None


@dataclass(frozen=True, slots=True)
class _Bucket:
    name: LimitName
    key: str
    limit: int

    @property
    def counts_tokens(self) -> bool:
        return self.name in ("tpm", "user_tpm")


class Denied(Exception):
    """A limit refused the request. `error` is what the client gets."""

    def __init__(self, limit: LimitName, error: GatewayError) -> None:
        super().__init__(error.message)
        self.limit: LimitName = limit
        self.error = error


_Adjust = Callable[[tuple[_Bucket, ...], int], None]


class Reservation:
    """The tokens an admitted request holds in its TPM buckets until it settles."""

    __slots__ = ("_adjust", "_buckets", "_tokens", "status")

    def __init__(
        self,
        status: Status | None,  # None: the app has no limits
        buckets: tuple[_Bucket, ...] = (),
        tokens: int = 0,
        adjust: _Adjust | None = None,
    ) -> None:
        self.status: Status | None = status
        self._buckets = buckets
        self._tokens = tokens
        self._adjust = adjust

    def settle(self, used_tokens: int) -> None:
        """Swaps the reserved tokens for the tokens used. Only the first call counts. Returns at
        once: Redis is updated in a task of its own, so it neither delays the response nor gets
        cancelled with a request whose client has left."""
        buckets, self._buckets = self._buckets, ()
        if buckets and self._adjust is not None and used_tokens != self._tokens:
            self._adjust(buckets, used_tokens - self._tokens)


class RateLimiter:
    def __init__(self, redis: Redis, *, timeout_s: float, window_s: float = 60.0) -> None:
        self._acquire_script = redis.register_script(_ACQUIRE)
        self._settle_script = redis.register_script(_SETTLE)
        self._timeout_s = timeout_s
        self._window_ms = window_s * 1000
        self._skip_until = 0.0
        self._settling: set[asyncio.Task[None]] = set()

    async def acquire(
        self, app_id: str, user_id: str, limits: RateLimits, tokens: int
    ) -> Reservation:
        """Charges one request and `tokens` to the app's and the user's buckets, or raises
        Denied and charges nothing."""
        buckets = _buckets(app_id, user_id, limits)
        if not buckets:
            return Reservation(None)
        if self._skipping():
            return Reservation("unavailable")
        args: list[float] = [self._window_ms]
        for bucket in buckets:
            args += (bucket.limit, tokens if bucket.counts_tokens else 1)
        try:
            async with asyncio.timeout(self._timeout_s):
                allowed, index, wait_ms = await self._acquire_script(
                    keys=[bucket.key for bucket in buckets], args=args
                )
        except (RedisError, OSError, TimeoutError) as e:
            self._failed(e)
            return Reservation("unavailable")
        if not allowed:
            bucket = buckets[index - 1]
            raise Denied(bucket.name, _refusal(bucket, app_id, user_id, tokens, wait_ms))
        held = tuple(bucket for bucket in buckets if bucket.counts_tokens)
        return Reservation("ok", held, tokens, self._adjust)

    async def drain(self) -> None:
        """Waits for the settlements in flight, each bounded by the timeout. Called at shutdown."""
        await asyncio.gather(*self._settling, return_exceptions=True)

    def _adjust(self, buckets: tuple[_Bucket, ...], delta: int) -> None:
        if self._skipping():
            return
        task = asyncio.create_task(self._settle(buckets, delta))
        self._settling.add(task)
        task.add_done_callback(self._settling.discard)

    async def _settle(self, buckets: tuple[_Bucket, ...], delta: int) -> None:
        args = [self._window_ms, delta, *(bucket.limit for bucket in buckets)]
        try:
            async with asyncio.timeout(self._timeout_s):
                await self._settle_script(keys=[bucket.key for bucket in buckets], args=args)
        except (RedisError, OSError, TimeoutError) as e:
            self._failed(e)

    def _skipping(self) -> bool:
        return time.monotonic() < self._skip_until

    def _failed(self, error: Exception) -> None:
        if not self._skipping():
            # A ResponseError is a bug in a script, not an outage, but it fails open the same
            # way: gateway_rate_limit_checks_total{result="unavailable"} is what to alert on.
            error_text = f"{type(error).__name__}: {error}"
            log.warning("rate_limit.unavailable", error=error_text, skip_s=RETRY_AFTER_FAILURE_S)
        self._skip_until = time.monotonic() + RETRY_AFTER_FAILURE_S


def _buckets(app_id: str, user_id: str, limits: RateLimits) -> list[_Bucket]:
    app = f"rl:{{{app_id}}}"  # the hash tag keeps all of an app's keys in one cluster slot
    buckets: list[_Bucket] = []
    if limits.rpm is not None:
        buckets.append(_Bucket("rpm", f"{app}:rpm", limits.rpm))
    if limits.tpm is not None:
        buckets.append(_Bucket("tpm", f"{app}:tpm", limits.tpm))
    if limits.user_rpm is not None:
        buckets.append(_Bucket("user_rpm", f"{app}:user_rpm:{user_id}", limits.user_rpm))
    if limits.user_tpm is not None:
        buckets.append(_Bucket("user_tpm", f"{app}:user_tpm:{user_id}", limits.user_tpm))
    return buckets


def _refusal(bucket: _Bucket, app_id: str, user_id: str, tokens: int, wait_ms: int) -> GatewayError:
    per_user = bucket.name.startswith("user")
    who = f"user {user_id!r} of app {app_id!r}" if per_user else f"app {app_id!r}"
    if wait_ms < 0:
        # Waiting can't help, so it's not a 429: the SDK and the app would retry it forever.
        return InvalidRequestError(
            f"request too large: it needs about {tokens} tokens, and {who} is limited to "
            f"{bucket.limit} tokens per minute; lower max_tokens or shorten the input",
            code="request_too_large",
        )
    unit = "tokens" if bucket.counts_tokens else "requests"
    return RateLimitError(
        f"rate limit reached: {who} is limited to {bucket.limit} {unit} per minute; "
        f"retry in {math.ceil(wait_ms / 1000)} s",
        retry_after_ms=wait_ms,
    )

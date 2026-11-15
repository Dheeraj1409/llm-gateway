"""Circuit breakers: a model that keeps failing is taken out of rotation for a while, so its
requests fall back at once instead of each one waiting out the failure (up to a 60 s timeout).

One circuit per model, not per provider: Gemini's quotas and its "model is overloaded" errors
are per model, and one Ollama model can fail to load while another still serves.

    closed     calls go through. FAILURES_TO_OPEN failures in a row open it.
    open       calls skip the model until the cooldown ends: COOLDOWN_S, doubling each time
               it reopens without a success in between, up to MAX_COOLDOWN_S.
    half-open  one trial call goes through and the rest still skip. The trial's success
               closes the circuit; its failure reopens it. A trial still running after
               TRIAL_TIMEOUT_S (a long stream, or one whose end never got reported) gives
               up its slot, so a lost trial can't keep the model out for good.

A call counts when it ends, and a stream ends after its last chunk: one that always breaks
midway must still open the circuit. Every upstream error is a failure except a 400: the
provider is up and refused this request, which says nothing about its health. A 429 with
Retry-After opens the circuit for that long at once. A call that ends without an answer
either way (its client left) counts for nothing, and so does a call that started before the
circuit opened and ends after.

Shared through Redis, but Redis is never on the hot path: each process decides from its own
circuits, publishes each opening as a key that expires with the cooldown, and reads all the
keys once a second. A model one process takes out is out for every process within a second,
and a Redis outage only stops the sharing. Half-open stays local: each process sends its own
trial call, so a gateway of N processes sends N trials per cooldown.
"""

import asyncio
import math
import time
from collections.abc import Callable
from typing import Literal

import structlog
from redis.asyncio import Redis
from redis.exceptions import RedisError

from llm_gateway.observability import metrics
from llm_gateway.providers.base import UpstreamError

log = structlog.get_logger()

FAILURES_TO_OPEN = 5
COOLDOWN_S = 10.0
MAX_COOLDOWN_S = 300.0
TRIAL_TIMEOUT_S = 60.0
SYNC_S = 1.0
# A shared opening is adopted only if it ends this much later than what the process knows:
# its own openings come back from Redis a sync later, a few ms off.
_SYNC_TOLERANCE_S = 0.5

# "trial": the one call a half-open circuit lets through.
Permit = Literal["call", "trial"]
State = Literal["closed", "open", "half_open"]
_STATE_CODES: dict[State, int] = {"closed": 0, "half_open": 1, "open": 2}

Clock = Callable[[], float]
_Publish = Callable[[str, float], None]


class Circuit:
    __slots__ = ("_clock", "_failures", "_open_until", "_publish", "_trial_since", "_trips", "key")

    def __init__(self, key: str, publish: _Publish, clock: Clock) -> None:
        self.key = key  # "provider/model"
        self._publish = publish
        self._clock = clock
        self._failures = 0  # in a row, while closed
        self._open_until = 0.0  # on the clock; 0 while closed
        self._trips = 0  # openings since the last success: each doubles the cooldown
        self._trial_since: float | None = None  # when the trial call in flight started

    @property
    def state(self) -> State:
        if not self._open_until:
            return "closed"
        return "open" if self._clock() < self._open_until else "half_open"

    def state_code(self) -> int:
        """For the gauge: 0 closed, 1 half-open, 2 open."""
        return _STATE_CODES[self.state]

    def reopens_in(self) -> float:
        """Seconds until a call may go through again."""
        return max(0.0, self._open_until - self._clock()) if self._open_until else 0.0

    def acquire(self) -> Permit | None:
        """Whether a call may go to the model now. A permit must be handed back to
        succeeded, failed or release once the call ends."""
        if not self._open_until:
            return "call"
        now = self._clock()
        if now < self._open_until:
            return None
        if self._trial_since is not None and now - self._trial_since < TRIAL_TIMEOUT_S:
            return None
        self._trial_since = now
        return "trial"

    def succeeded(self, permit: Permit) -> None:
        if permit == "trial":
            self._open_until, self._trips, self._trial_since, self._failures = 0.0, 0, None, 0
            log.info("circuit.closed", circuit=self.key)
        elif not self._open_until:
            self._failures = 0

    def failed(self, permit: Permit, error: UpstreamError) -> None:
        if error.kind == "bad_request":
            self.release(permit)
        elif permit == "trial" or not self._open_until:
            self._failures += 1
            if error.kind == "rate_limited" and error.retry_after_s:
                self._open(error.kind, error.retry_after_s)
            elif permit == "trial" or self._failures >= FAILURES_TO_OPEN:
                self._open(error.kind)

    def release(self, permit: Permit) -> None:
        """The call ended without showing whether the model works."""
        if permit == "trial":
            self._trial_since = None

    def opened_elsewhere(self, seconds: float) -> None:
        """Another process has the circuit open for `seconds` more (read from Redis)."""
        now = self._clock()
        if now + seconds <= max(self._open_until, now) + _SYNC_TOLERANCE_S:
            return  # what this process already knows
        if self.state != "open":
            log.warning("circuit.opened", circuit=self.key, source="shared", cooldown_s=seconds)
        self._open_until, self._failures = now + seconds, 0

    def _open(self, kind: str, retry_after_s: float | None = None) -> None:
        self._trips += 1
        cooldown = min(retry_after_s or COOLDOWN_S * 2 ** (self._trips - 1), MAX_COOLDOWN_S)
        self._open_until = self._clock() + cooldown
        self._failures, self._trial_since = 0, None
        log.warning("circuit.opened", circuit=self.key, error=kind, cooldown_s=cooldown)
        self._publish(self.key, cooldown)


class Circuits:
    """This process's circuits, one per model, shared with the other processes through Redis
    (none: local only, as in tests). start() begins reading the other processes' openings."""

    def __init__(
        self, redis: Redis | None = None, *, timeout_s: float = 0.25, clock: Clock = time.monotonic
    ) -> None:
        self._redis = redis
        self._timeout_s = timeout_s
        self._clock = clock
        self._circuits: dict[str, Circuit] = {}
        self._writes: set[asyncio.Task[None]] = set()
        self._sync: asyncio.Task[None] | None = None
        self._sync_failing = False

    def get(self, provider: str, model: str) -> Circuit:
        key = f"{provider}/{model}"
        if (circuit := self._circuits.get(key)) is None:
            circuit = self._circuits[key] = Circuit(key, self._publish, self._clock)
            metrics.CIRCUIT_STATE.labels(provider, model).set_function(circuit.state_code)
        return circuit

    def start(self) -> None:
        if self._redis is not None and self._sync is None:
            self._sync = asyncio.create_task(self._sync_forever())

    async def aclose(self) -> None:
        if self._sync is not None:
            self._sync.cancel()
            await asyncio.gather(self._sync, return_exceptions=True)
        await asyncio.gather(*self._writes, return_exceptions=True)

    async def pull(self) -> None:
        """Adopts the openings other processes have published."""
        if self._redis is None or not self._circuits:
            return
        circuits = list(self._circuits.values())
        try:
            async with asyncio.timeout(self._timeout_s):
                async with self._redis.pipeline(transaction=False) as pipe:
                    for circuit in circuits:
                        pipe.pttl(_redis_key(circuit.key))
                    ttls: list[int] = await pipe.execute()
        except (RedisError, OSError, TimeoutError) as e:
            self._sync_failed(e)
            return
        if self._sync_failing:
            self._sync_failing = False
            log.info("circuit.sync_restored")
        for circuit, ttl in zip(circuits, ttls, strict=True):
            if ttl > 0:  # -2: no key, so no other process has it open
                circuit.opened_elsewhere(ttl / 1000)

    def _publish(self, key: str, seconds: float) -> None:
        if self._redis is None:
            return
        task = asyncio.create_task(self._write(self._redis, key, math.ceil(seconds * 1000)))
        self._writes.add(task)
        task.add_done_callback(self._writes.discard)

    async def _write(self, redis: Redis, key: str, ms: int) -> None:
        """Sets the key, or lengthens it: never shortens another process's longer cooldown."""
        name = _redis_key(key)
        try:
            async with asyncio.timeout(self._timeout_s):
                async with redis.pipeline(transaction=False) as pipe:
                    pipe.set(name, 1, nx=True, px=ms)
                    pipe.pexpire(name, ms, gt=True)
                    await pipe.execute()
        except (RedisError, OSError, TimeoutError) as e:
            self._sync_failed(e)

    async def _sync_forever(self) -> None:
        while True:
            await asyncio.sleep(SYNC_S)
            try:
                await self.pull()
            except Exception:  # a bug here must not stop the sharing for good
                log.exception("circuit.sync_error")

    def _sync_failed(self, error: Exception) -> None:
        if not self._sync_failing:
            self._sync_failing = True
            log.warning("circuit.sync_failed", error=f"{type(error).__name__}: {error}")


def _redis_key(key: str) -> str:
    return f"circuit:{key}"

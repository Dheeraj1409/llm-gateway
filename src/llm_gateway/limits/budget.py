"""Daily and monthly spending caps per app, shared by every gateway process through Redis.

Money is counted in nano-dollars (routing/catalog.py Price.cost). A request reserves its
estimated cost (the model's price times the token estimate, as for the TPM limit) and is
refused if that would take the app's spend past a budget. When it ends, the estimate is swapped
for the real cost. Reserving, rather than only checking what has been spent, makes concurrent
requests see each other: the 200 requests in flight when a budget runs out can't all get in.
Output the client didn't cap is charged only once counted, so a period can end slightly over.

Periods are calendar days and months in BUDGET_TIMEZONE, each with its own counter. A counter
lives until a day after its period ends, so a stream admitted before midnight settles into the
period it was admitted in.

Redis isn't durable: a restart or an eviction loses counters. The record of spend is usage_daily
in Postgres (limits/ledger.py), so a counter Redis doesn't have is seeded from it before the
check. That happens at the first request of each period, and after Redis lost the counter.
A process's requests that find the same counters missing share one ledger query, so the start
of a period isn't a burst of queries per app. The ledger is written once a second, so a seed
misses at most the last second of spend.

Fail closed: when Redis fails (or Postgres, for a seed), an app with a budget is refused with a
503, which clients retry, rather than spending money nobody can count. Apps without budgets
never touch any of this. After an error that shows Redis unreachable (refused, reset), Redis is
skipped for RETRY_AFTER_FAILURE_S, so the refusals don't each wait. A timeout refuses only its
own request: in a CPU-bound process it is often the event loop resuming the call late, not
Redis (measured: 250 ms waits at saturation), and skipping on it would turn one late reply into
a second of 503s for every budgeted app.

The first time a period's counter reaches ALERT_AT of its budget, one process (whichever
settled that request) logs budget.alert and counts it in gateway_budget_alerts_total. The
counter includes requests still in flight, so a burst of large reservations can trip it early.
"""

import asyncio
import math
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Literal

import structlog
from redis.asyncio import Redis
from redis.exceptions import RedisError
from redis.exceptions import TimeoutError as RedisTimeoutError

from llm_gateway.errors import BudgetExceededError, GatewayError, ServiceUnavailableError
from llm_gateway.observability import metrics
from llm_gateway.routing.catalog import NANO_PER_USD

log = structlog.get_logger()

PeriodName = Literal["daily", "monthly"]
# "ok": admitted. Otherwise why it was refused: a period's budget, or "unavailable" (Redis or
# the ledger failed, so the spend couldn't be checked).
BudgetStatus = Literal["ok", "unavailable", "daily", "monthly"]

ALERT_AT = 0.8
KEEP_AFTER_END = timedelta(days=1)
RETRY_AFTER_FAILURE_S = 1.0
SEED_TIMEOUT_S = 1.0

_RESERVED, _REFUSED, _MISSING = 1, 0, -1

# KEYS: the app's period counters. ARGV: the request's estimated cost, then each counter's
# budget. Returns {1} once the cost is added to every counter; {0, i, spent} if counter i's
# budget can't take it (nothing is added); {-1, i, ...} listing the counters Redis doesn't
# have, which must be seeded from the ledger first.
_RESERVE = """
local cost = tonumber(ARGV[1])
local spent, missing = {}, {-1}
for i, key in ipairs(KEYS) do
  spent[i] = tonumber(redis.call('GET', key))
  if spent[i] == nil then
    missing[#missing + 1] = i
  end
end
if #missing > 1 then
  return missing
end
for i = 1, #KEYS do
  if spent[i] + cost > tonumber(ARGV[i + 1]) then
    return {0, i, spent[i]}
  end
end
for _, key in ipairs(KEYS) do
  redis.call('INCRBY', key, cost)
end
return {1}
"""

# KEYS: the counters a request reserved against, then their alert flags. ARGV: the real cost
# minus the reserved one, then each counter's alert threshold. Returns {i, spent, ...} for each
# counter that has reached its threshold for the first time in its period.
_SETTLE = """
local n = #KEYS / 2
local delta = tonumber(ARGV[1])
local alerts = {}
for i = 1, n do
  -- A counter that is gone (expired, or lost) gets seeded from the ledger, which has this
  -- request's cost. INCRBY would recreate it without an expiry.
  if redis.call('EXISTS', KEYS[i]) == 1 then
    local spent = redis.call('INCRBY', KEYS[i], delta)
    if spent >= tonumber(ARGV[i + 1]) then
      local at = redis.call('PEXPIRETIME', KEYS[i])
      if at > 0 and redis.call('SET', KEYS[n + i], 1, 'NX', 'PXAT', at) then
        alerts[#alerts + 1] = i
        alerts[#alerts + 1] = spent
      end
    end
  end
end
return alerts
"""


@dataclass(frozen=True, slots=True)
class Budgets:
    """One app's caps in nano-dollars; None means no cap."""

    daily: int | None = None
    monthly: int | None = None


def to_nano(usd: Decimal | None) -> int | None:
    return None if usd is None else int(usd * NANO_PER_USD)


def usd(nano: int) -> str:
    """For people: cents, or every digit down to the nano-dollar for amounts below a cent."""
    dollars = nano / NANO_PER_USD
    return f"${dollars:,.2f}" if dollars >= 0.01 or nano == 0 else f"${dollars:.9f}".rstrip("0")


@dataclass(frozen=True, slots=True)
class Period:
    name: PeriodName
    start: date  # its first day
    end: date  # the day after its last
    resets_at: datetime  # midnight at the start of `end`, in the budget timezone

    @property
    def label(self) -> str:
        return self.start.isoformat() if self.name == "daily" else f"{self.start:%Y-%m}"


def periods(now: datetime) -> tuple[Period, Period]:
    """The day and the month that `now` falls in, in now's timezone."""
    today = now.date()
    tomorrow = today + timedelta(days=1)
    month = today.replace(day=1)
    next_month = (month + timedelta(days=31)).replace(day=1)
    return (
        Period("daily", today, tomorrow, _midnight(tomorrow, now)),
        Period("monthly", month, next_month, _midnight(next_month, now)),
    )


def _midnight(day: date, now: datetime) -> datetime:
    return datetime.combine(day, datetime.min.time(), now.tzinfo)


# The app's recorded spend in each period, in nano-dollars: limits/ledger.py spent().
Seed = Callable[[str, Sequence[Period]], Awaitable[Sequence[int]]]


@dataclass(frozen=True, slots=True)
class _Counter:
    period: Period
    budget: int
    key: str

    @property
    def alert_key(self) -> str:
        return f"{self.key}:alerted"

    @property
    def expires_at_ms(self) -> int:
        return int((self.period.resets_at + KEEP_AFTER_END).timestamp() * 1000)


class BudgetRefused(Exception):
    """A budget refused the request, or couldn't be checked. `error` is what the client gets."""

    def __init__(self, status: BudgetStatus, error: GatewayError) -> None:
        super().__init__(error.message)
        self.status: BudgetStatus = status
        self.error = error


_Adjust = Callable[[str, tuple[_Counter, ...], int], None]


class BudgetReservation:
    """The estimated cost an admitted request holds in its app's counters until it settles."""

    __slots__ = ("_adjust", "_app_id", "_cost", "_counters", "status")

    def __init__(
        self,
        status: Literal["ok"] | None,  # None: the app has no budgets
        app_id: str = "",
        counters: tuple[_Counter, ...] = (),
        cost: int = 0,
        adjust: _Adjust | None = None,
    ) -> None:
        self.status: Literal["ok"] | None = status
        self._app_id = app_id
        self._counters = counters
        self._cost = cost
        self._adjust = adjust

    def settle(self, cost: int) -> None:
        """Swaps the reserved cost for the real one. Only the first call counts. Returns at once:
        Redis is updated in a task of its own, as for the rate limits."""
        counters, self._counters = self._counters, ()
        if counters and self._adjust is not None:
            self._adjust(self._app_id, counters, cost - self._cost)


class BudgetGuard:
    def __init__(self, redis: Redis, seed: Seed, *, timeout_s: float) -> None:
        self._redis = redis
        self._reserve_script = redis.register_script(_RESERVE)
        self._settle_script = redis.register_script(_SETTLE)
        self._spent = seed
        self._timeout_s = timeout_s
        self._skip_until = 0.0
        self._warn_after = 0.0
        self._settling: set[asyncio.Task[None]] = set()
        self._seeding: dict[tuple[str, ...], asyncio.Task[bool]] = {}  # by counter keys

    async def reserve(
        self, app_id: str, budgets: Budgets, cost: int, now: datetime
    ) -> BudgetReservation:
        """Adds `cost` (nano-dollars) to the counters of the periods `now` falls in, or raises
        BudgetRefused and adds nothing."""
        counters = _counters(app_id, budgets, now)
        if not counters:
            return BudgetReservation(None)
        for counter in counters:
            metrics.watch_budget(app_id, counter.period.name)
        if self._skipping():
            raise _unavailable()
        reply = await self._try_reserve(counters, cost)
        if reply[0] == _MISSING:
            await self._seed(app_id, [counters[i - 1] for i in reply[1:]])
            reply = await self._try_reserve(counters, cost)
        if reply[0] == _REFUSED:
            counter = counters[reply[1] - 1]
            raise BudgetRefused(counter.period.name, _refusal(app_id, counter, reply[2], cost))
        if reply[0] != _RESERVED:  # lost again since the seed
            raise _unavailable()
        return BudgetReservation("ok", app_id, tuple(counters), cost, self._adjust)

    async def drain(self) -> None:
        """Waits for the settlements and seeds in flight, each bounded by its timeout. Called at
        shutdown."""
        await asyncio.gather(*self._settling, *self._seeding.values(), return_exceptions=True)

    async def _try_reserve(self, counters: list[_Counter], cost: int) -> list[int]:
        try:
            async with asyncio.timeout(self._timeout_s):
                return await self._reserve_script(
                    keys=[c.key for c in counters], args=[cost, *(c.budget for c in counters)]
                )
        except (RedisError, OSError, TimeoutError) as e:
            self._failed(e)
            raise _unavailable() from None

    async def _seed(self, app_id: str, counters: list[_Counter]) -> None:
        """One seed per set of missing counters at a time; concurrent requests wait for it.
        Shielded: a client that leaves doesn't cancel the query other requests wait on."""
        keys = tuple(c.key for c in counters)
        task = self._seeding.get(keys)
        if task is None:
            task = asyncio.create_task(self._seed_counters(app_id, counters))
            self._seeding[keys] = task
            task.add_done_callback(lambda _: self._seeding.pop(keys, None))
        if not await asyncio.shield(task):
            raise _unavailable()

    async def _seed_counters(self, app_id: str, counters: list[_Counter]) -> bool:
        """Sets each counter to its period's spend in the ledger, unless another process has
        set it first. False if Postgres or Redis failed."""
        try:
            async with asyncio.timeout(SEED_TIMEOUT_S):
                spent = await self._spent(app_id, [c.period for c in counters])
        except Exception as e:
            log.warning("budget.seed_failed", app_id=app_id, error=f"{type(e).__name__}: {e}")
            return False
        try:
            async with asyncio.timeout(self._timeout_s):
                async with self._redis.pipeline(transaction=False) as pipe:
                    for counter, amount in zip(counters, spent, strict=True):
                        pipe.set(counter.key, amount, nx=True, pxat=counter.expires_at_ms)
                    await pipe.execute()
        except (RedisError, OSError, TimeoutError) as e:
            self._failed(e)
            return False
        log.info("budget.seeded", app_id=app_id, counters=[c.key for c in counters], spent=spent)
        return True

    def _adjust(self, app_id: str, counters: tuple[_Counter, ...], delta: int) -> None:
        if self._skipping():
            return  # the ledger still records the cost, for the next seed
        task = asyncio.create_task(self._settle(app_id, counters, delta))
        self._settling.add(task)
        task.add_done_callback(self._settling.discard)

    async def _settle(self, app_id: str, counters: tuple[_Counter, ...], delta: int) -> None:
        keys = [c.key for c in counters] + [c.alert_key for c in counters]
        args = [delta, *(math.ceil(c.budget * ALERT_AT) for c in counters)]
        try:
            async with asyncio.timeout(self._timeout_s):
                alerts = await self._settle_script(keys=keys, args=args)
        except (RedisError, OSError, TimeoutError) as e:
            self._failed(e)
            return
        for i, spent in zip(alerts[::2], alerts[1::2], strict=True):
            counter = counters[i - 1]
            period = counter.period.name
            log.warning(
                "budget.alert",
                app_id=app_id,
                period=period,
                label=counter.period.label,
                budget=usd(counter.budget),
                spent=usd(spent),
                threshold=ALERT_AT,
            )
            metrics.BUDGET_ALERTS.labels(app_id, period).inc()

    def _skipping(self) -> bool:
        return time.monotonic() < self._skip_until

    def _failed(self, error: Exception) -> None:
        now = time.monotonic()
        timeout = isinstance(error, (TimeoutError, RedisTimeoutError))
        if now >= self._warn_after:  # one warning per RETRY_AFTER_FAILURE_S at most
            self._warn_after = now + RETRY_AFTER_FAILURE_S
            log.warning(
                "budget.unavailable", error=f"{type(error).__name__}: {error}", skip=not timeout
            )
        if not timeout:
            self._skip_until = now + RETRY_AFTER_FAILURE_S


def _counters(app_id: str, budgets: Budgets, now: datetime) -> list[_Counter]:
    if budgets.daily is None and budgets.monthly is None:
        return []
    day, month = periods(now)
    counters: list[_Counter] = []
    for period, budget in ((day, budgets.daily), (month, budgets.monthly)):
        if budget is not None:
            # The hash tag keeps an app's keys in one cluster slot, as for the rate limits.
            key = f"budget:{{{app_id}}}:{period.name}:{period.label}"
            counters.append(_Counter(period, budget, key))
    return counters


def _unavailable() -> BudgetRefused:
    error = ServiceUnavailableError(
        "can't check the app's budget right now; retry shortly", code="budget_unavailable"
    )
    return BudgetRefused("unavailable", error)


def _refusal(app_id: str, counter: _Counter, spent: int, cost: int) -> BudgetExceededError:
    period = counter.period
    budget = f"{period.name} budget of {usd(counter.budget)} for app {app_id!r}"
    resets = f"it resets at {period.resets_at:%Y-%m-%d %H:%M %Z}"
    if spent >= counter.budget:
        return BudgetExceededError(f"{budget} reached; {resets}")
    return BudgetExceededError(
        f"{budget} can't cover this request: {usd(spent)} is spent or held by requests in "
        f"flight, and this one needs about {usd(cost)}; {resets}"
    )

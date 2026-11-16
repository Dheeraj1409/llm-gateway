"""The record of spend: usage_daily in Postgres, one row per app, day, feature and model. It also
counts the requests the cache answered, and what they would have cost.

The budget counters live in Redis, which can lose them (limits/budget.py); they are rebuilt
from this table, and cost reports read it. Each process adds its requests up in memory and
writes the totals every FLUSH_EVERY_S as one upsert, so the write load is one statement per
process per second however busy the gateway is. Rows are written in key order, so two
processes upserting the same rows lock them in the same order and can't deadlock.

A failed write keeps its totals for the next one. A crash loses up to a second of usage (the
Redis counters still have it), and a write that committed but whose reply was lost is counted
twice when retried. That's acceptable for cost accounting; billing would need idempotent rows.

Days are in BUDGET_TIMEZONE, like the budget periods: a request counts on the day it was
admitted. Changing the timezone leaves the days already written in the old one.

Requests the admin replays against another model (admin/replay.py) are written under the app,
as feature REPLAY_FEATURE, so reports show what evaluating the app cost. They don't count
against the app's budgets: an admin's replays must not stop the app's own traffic.
"""

import asyncio
import contextlib
from collections.abc import Sequence
from datetime import date
from typing import Any

import structlog
from sqlalchemy import ColumnElement, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from llm_gateway.db import usage_daily
from llm_gateway.limits.budget import Period

log = structlog.get_logger()

FLUSH_EVERY_S = 1.0
WRITE_TIMEOUT_S = 5.0
REPLAY_FEATURE = "_replay"  # no client can send it: features start with a letter or digit

UsageKey = tuple[date, str, str, str, str]  # day, app_id, feature, provider, model
_KEY_COLUMNS: tuple[str, ...] = ("day", "app_id", "feature", "provider", "model")
_SUM_COLUMNS: tuple[str, ...] = (
    "requests",
    "prompt_tokens",
    "completion_tokens",
    "cost_nano_usd",
    "cache_hits",
    "saved_nano_usd",
)

_insert = insert(usage_daily)
_UPSERT = _insert.on_conflict_do_update(
    index_elements=list(usage_daily.primary_key.columns),
    set_={name: usage_daily.c[name] + _insert.excluded[name] for name in _SUM_COLUMNS},
)


class UsageLedger:
    def __init__(self, engine: AsyncEngine, *, flush_every_s: float = FLUSH_EVERY_S) -> None:
        self._engine = engine
        self._flush_every_s = flush_every_s
        self._pending: dict[UsageKey, list[int]] = {}
        self._closing = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._failing = False

    def record(
        self, key: UsageKey, prompt_tokens: int, completion_tokens: int, cost_nano_usd: int
    ) -> None:
        """Adds one request that reached a model. No I/O: it is written with the next flush."""
        _add(self._pending, key, (1, prompt_tokens, completion_tokens, cost_nano_usd, 0, 0))

    def record_hit(self, key: UsageKey, *, saved_nano_usd: int) -> None:
        """Adds one request answered from the cache: it cost nothing, and saved this much."""
        _add(self._pending, key, (0, 0, 0, 0, 1, saved_nano_usd))

    def unwritten(self) -> dict[UsageKey, tuple[int, ...]]:
        """The totals waiting for the next flush: requests, prompt and completion tokens, cost,
        cache hits, saved."""
        return {key: tuple(sums) for key, sums in self._pending.items()}

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def aclose(self) -> None:
        """Stops the flush loop after one last flush. Called at shutdown."""
        self._closing.set()
        if self._task is not None:
            await self._task  # which may stop without a flush if it hadn't started yet
        await self.flush()

    async def flush(self) -> None:
        if not self._pending:
            return
        batch, self._pending = self._pending, {}
        try:
            async with asyncio.timeout(WRITE_TIMEOUT_S):
                await self._write(batch)
        except Exception as e:
            self._keep(batch)
            if not self._failing:
                self._failing = True
                log.warning("ledger.write_failed", error=f"{type(e).__name__}: {e}")
            return
        except BaseException:
            self._keep(batch)
            raise
        if self._failing:
            self._failing = False
            log.info("ledger.write_restored")

    async def _run(self) -> None:
        while not self._closing.is_set():
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(self._flush_every_s):
                    await self._closing.wait()
            await self.flush()

    async def _write(self, batch: dict[UsageKey, list[int]]) -> None:
        rows: list[dict[str, Any]] = [
            dict(zip(_KEY_COLUMNS + _SUM_COLUMNS, (*key, *sums), strict=True))
            for key, sums in sorted(batch.items())
        ]
        async with self._engine.begin() as conn:
            await conn.execute(_UPSERT, rows)

    def _keep(self, batch: dict[UsageKey, list[int]]) -> None:
        """Puts a batch that wasn't written back, for the next flush."""
        for key, sums in batch.items():
            _add(self._pending, key, sums)


def _add(totals: dict[UsageKey, list[int]], key: UsageKey, amounts: Sequence[int]) -> None:
    sums = totals.get(key)
    if sums is None:
        totals[key] = list(amounts)
    else:
        for i, amount in enumerate(amounts):
            sums[i] += amount


async def spent(engine: AsyncEngine, app_id: str, periods: Sequence[Period]) -> list[int]:
    """The app's spend against its budgets in each period, in nano-dollars: what the budget
    counters are seeded with."""
    stmt = select(*_sums(periods)).where(usage_daily.c.app_id == app_id, *_budgeted(periods))
    async with engine.connect() as conn:
        row = (await conn.execute(stmt)).one()
    return [int(amount) for amount in row]


async def spent_by_app(engine: AsyncEngine, periods: Sequence[Period]) -> dict[str, list[int]]:
    """spent() for every app with spend in the periods."""
    c = usage_daily.c
    stmt = select(c.app_id, *_sums(periods)).where(*_budgeted(periods)).group_by(c.app_id)
    async with engine.connect() as conn:
        rows = (await conn.execute(stmt)).all()
    return {row[0]: [int(amount) for amount in row[1:]] for row in rows}


def _sums(periods: Sequence[Period]) -> list[ColumnElement[Any]]:
    c = usage_daily.c
    return [
        func.coalesce(func.sum(c.cost_nano_usd).filter(c.day >= p.start, c.day < p.end), 0)
        for p in periods
    ]


def _budgeted(periods: Sequence[Period]) -> list[ColumnElement[bool]]:
    c = usage_daily.c
    return [
        c.day >= min(p.start for p in periods),
        c.day < max(p.end for p in periods),
        c.feature != REPLAY_FEATURE,
    ]

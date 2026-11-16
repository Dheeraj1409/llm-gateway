"""The request log: the chat requests of apps that keep them (apps.log_days), for the admin page,
which shows what a feature was asked and answered, and replays a request against another model.

It never holds a value the PII detectors find. The request is kept as the model got it: masked
by the input guardrails, or masked here for a feature that doesn't mask (its replay then sends
placeholders where the original sent values). The answer is kept as the model wrote it, with
every value found redacted ([PHONE_REDACTED]), the request's own included. Embeddings aren't
kept. A request or answer longer than MAX_CONTENT_CHARS keeps its row without it.

Each process collects rows in memory and writes them every FLUSH_EVERY_S as one INSERT, after
the response has gone out. At most MAX_PENDING wait: past that, rows are dropped and counted
(gateway_request_log_dropped_total), so a Postgres outage costs bounded memory. A batch that
Postgres refuses (rather than fails to take) is dropped too: it would be refused on every retry.

Rows are kept for their app's log_days. Every PRUNE_EVERY_S one process (an advisory lock)
deletes the older ones, and all the rows of an app that has stopped keeping them, in batches
small enough not to hold locks for long.
"""

import asyncio
import contextlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import structlog
from pydantic_core import to_json
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from llm_gateway.db import apps, request_log
from llm_gateway.guardrails import leaks
from llm_gateway.observability import metrics
from llm_gateway.observability.exchange import Exchange
from llm_gateway.observability.timeline import ms
from llm_gateway.pipeline import guardrails
from llm_gateway.pipeline.context import RequestContext

log = structlog.get_logger()

FLUSH_EVERY_S = 1.0
WRITE_TIMEOUT_S = 5.0
MAX_PENDING = 10_000
MAX_CONTENT_CHARS = 200_000
PRUNE_EVERY_S = 3600.0
PRUNE_TIMEOUT_S = 600.0
PRUNE_BATCH = 5000
_PRUNE_LOCK = 0x72657175_6C6F6721  # pg advisory lock id: one process prunes at a time
_NOT_KEPT = {"gateway", "stream", "stream_options"}  # in columns of their own, or irrelevant

_insert = insert(request_log).on_conflict_do_nothing(index_elements=[request_log.c.id])


class RequestLog:
    def __init__(
        self,
        engine: AsyncEngine,
        *,
        flush_every_s: float = FLUSH_EVERY_S,
        prune_every_s: float = PRUNE_EVERY_S,
        max_pending: int = MAX_PENDING,
    ) -> None:
        self._engine = engine
        self._flush_every_s = flush_every_s
        self._prune_every_s = prune_every_s
        self._max_pending = max_pending
        self._rows: list[dict[str, Any]] = []
        self._closing = asyncio.Event()
        self._tasks: list[asyncio.Task[None]] = []
        self._failing = False

    def record(self, x: Exchange) -> None:
        """Queues the request for the next flush, if its app keeps its requests. No I/O."""
        row = entry(x)
        if row is None:
            return
        if len(self._rows) >= self._max_pending:
            metrics.REQUEST_LOG_DROPPED.labels("full").inc()
            return
        self._rows.append(row)

    def pending(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def start(self) -> None:
        self._tasks = [asyncio.create_task(self._flush_loop()), asyncio.create_task(self._prune())]

    async def aclose(self) -> None:
        """Stops the loops, then writes what is still queued. Called at shutdown."""
        self._closing.set()
        flushing, *pruning = self._tasks
        for task in pruning:
            task.cancel()
        await asyncio.gather(flushing, *pruning, return_exceptions=True)
        await self.flush()

    async def flush(self) -> None:
        if not self._rows:
            return
        batch, self._rows = self._rows, []
        try:
            async with asyncio.timeout(WRITE_TIMEOUT_S):
                async with self._engine.begin() as conn:
                    await conn.execute(_insert, batch)
        except Exception as e:
            if _refused(e):
                metrics.REQUEST_LOG_DROPPED.labels("refused").inc(len(batch))
                log.warning("request_log.batch_refused", rows=len(batch), error=_error(e))
                return
            self._keep(batch)
            if not self._failing:
                self._failing = True
                log.warning("request_log.write_failed", error=_error(e))
            return
        except BaseException:
            self._keep(batch)
            raise
        if self._failing:
            self._failing = False
            log.info("request_log.write_restored")

    async def prune(self) -> int | None:
        """Deletes the rows past their app's log_days. Returns how many; None if another
        process holds the lock."""
        async with self._engine.connect() as conn:
            if not await conn.scalar(select(func.pg_try_advisory_lock(_PRUNE_LOCK))):
                return None
            try:
                return await _prune(conn)
            finally:
                await conn.rollback()  # a statement that failed leaves the transaction aborted
                await conn.execute(select(func.pg_advisory_unlock(_PRUNE_LOCK)))
                await conn.commit()

    async def _flush_loop(self) -> None:
        while not self._closing.is_set():
            await self._wait(self._flush_every_s)
            await self.flush()

    async def _prune(self) -> None:
        while not self._closing.is_set():
            try:
                async with asyncio.timeout(PRUNE_TIMEOUT_S):
                    deleted = await self.prune()
                if deleted:
                    log.info("request_log.pruned", rows=deleted)
            except Exception as e:
                log.warning("request_log.prune_failed", error=_error(e))
            await self._wait(self._prune_every_s)

    async def _wait(self, seconds: float) -> None:
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(seconds):
                await self._closing.wait()

    def _keep(self, batch: list[dict[str, Any]]) -> None:
        """Puts a batch that wasn't written back in front, dropping the oldest past the cap."""
        rows = batch + self._rows
        if (dropped := len(rows) - self._max_pending) > 0:
            metrics.REQUEST_LOG_DROPPED.labels("full").inc(dropped)
            rows = rows[dropped:]
        self._rows = rows


async def _prune(conn: AsyncConnection) -> int:
    c = request_log.c
    deleted = 0
    for app_id, days in (await conn.execute(select(apps.c.id, apps.c.log_days))).all():
        cutoff = func.now() - timedelta(days=days or 0)  # none kept: every row goes
        while True:
            batch = select(c.id).where(c.app_id == app_id, c.created_at < cutoff).limit(PRUNE_BATCH)
            result = await conn.execute(
                delete(request_log).where(c.id.in_(batch.scalar_subquery()))
            )
            await conn.commit()
            deleted += result.rowcount
            if result.rowcount < PRUNE_BATCH:
                break
    return deleted


def entry(x: Exchange) -> dict[str, Any] | None:
    """The request's row, or None if its app doesn't keep its requests."""
    ctx = x.ctx
    if ctx is None or ctx.log_days is None or ctx.endpoint != "chat":
        return None
    hit, t = ctx.cache_hit, x.timeline
    return {
        "id": UUID(hex=x.request_id),
        "app_id": ctx.app_id,
        "created_at": datetime.fromtimestamp(t.wall_start / 1e9, UTC),
        "feature": ctx.feature,
        # Sent by the client: Postgres text can't hold a NUL, and one would refuse the batch.
        "user_id": ctx.user_id.replace("\0", ""),
        "requested_model": ctx.requested_model.replace("\0", ""),
        "provider": ctx.provider if hit is None else hit.provider,
        "model": ctx.model if hit is None else hit.model,
        "stream": ctx.stream,
        "status": x.status,
        "error_code": None if x.error is None else x.error.code or x.error.type,
        "cache": ctx.cache,
        "flags": ctx.flags,
        "prompt_tokens": ctx.prompt_tokens,
        "completion_tokens": ctx.completion_tokens,
        "cost_nano_usd": 0 if hit is not None else ctx.cost,
        "duration_ms": ms(t.duration_ns()),
        "request": _request(ctx),
        "answer": _answer(ctx),
    }


def _request(ctx: RequestContext) -> str | None:
    req = ctx.checked_request
    if req is None:  # refused before the guardrails passed it: never masked, so never kept
        return None
    if ctx.guardrails.pii == "off":
        req = guardrails.masked(req)
    return _limited(req.model_dump_json(by_alias=True, exclude_unset=True, exclude=_NOT_KEPT))


def _answer(ctx: RequestContext) -> str | None:
    """Redacts ctx.answer, which is the request log's own copy."""
    answer = ctx.answer
    if answer is None:
        return None
    if answer.content:
        answer.content = redacted(answer.content)
    for call in answer.tool_calls or ():
        call.function.arguments = redacted(call.function.arguments)
    finish = "stop" if ctx.cache_hit is not None else ctx.finish_reason
    body = answer.model_dump(mode="json", exclude={"role"}) | {"finish_reason": finish}
    return _limited(to_json(body).decode())


def redacted(text: str) -> str:
    """The text with every value the detectors find redacted."""
    return leaks.redact(text, found) if (found := leaks.find(text)) else text


def _limited(text: str) -> str | None:
    return text if len(text) <= MAX_CONTENT_CHARS else None


def _refused(e: Exception) -> bool:
    """Postgres answered and refused the batch (bad data, a bug in our SQL): it would refuse it
    again. Not a connection that failed, a timeout, or a transient error (OperationalError:
    deadlock, statement timeout), which a later flush can get past."""
    if not isinstance(e, DBAPIError) or e.connection_invalidated:
        return False
    return not isinstance(e, OperationalError | InterfaceError)


def _error(e: Exception) -> str:
    return f"{type(e).__name__}: {e}"[:500]


# ---------------------------------------------------------------- reads, for the admin API

_SUMMARY = [column for column in request_log.c if column.name not in ("request", "answer")]


@dataclass(frozen=True, slots=True)
class Logged:
    """One row, with its request and answer as JSON text."""

    id: UUID
    app_id: str
    created_at: datetime
    feature: str
    user_id: str
    requested_model: str
    provider: str | None
    model: str | None
    stream: bool
    status: int | None
    error_code: str | None
    cache: str | None
    flags: list[str]
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_nano_usd: int | None
    duration_ms: float
    request: str | None
    answer: str | None


async def recent(
    engine: AsyncEngine,
    app_id: str,
    *,
    feature: str | None = None,
    user_id: str | None = None,
    before: datetime | None = None,
    limit: int = 50,
) -> Sequence[dict[str, Any]]:
    """The app's latest rows, newest first, without their request and answer. `replayable`
    says whether the request was kept. Page with `before`: the last row's created_at."""
    c = request_log.c
    stmt = (
        select(*_SUMMARY, c.request.is_not(None).label("replayable"))
        .where(c.app_id == app_id)
        .order_by(c.created_at.desc())
        .limit(limit)
    )
    if feature is not None:
        stmt = stmt.where(c.feature == feature)
    if user_id is not None:
        stmt = stmt.where(c.user_id == user_id)
    if before is not None:
        stmt = stmt.where(c.created_at < before)
    async with engine.connect() as conn:
        return [dict(row) for row in (await conn.execute(stmt)).mappings()]


async def find(engine: AsyncEngine, request_id: UUID) -> Logged | None:
    async with engine.connect() as conn:
        stmt = select(request_log).where(request_log.c.id == request_id)
        row = (await conn.execute(stmt)).mappings().one_or_none()
    return None if row is None else Logged(**row)

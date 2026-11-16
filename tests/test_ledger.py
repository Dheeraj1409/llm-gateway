"""The usage ledger. The Postgres tests are skipped unless TEST_DATABASE_URL names a throwaway
database: every test drops and recreates the tables.

    TEST_DATABASE_URL=postgresql+asyncpg://gateway:gateway@localhost:5433/gateway_test
"""

import os
from collections.abc import AsyncGenerator
from datetime import UTC, date, datetime

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from structlog.testing import capture_logs

from llm_gateway.db import metadata, usage_daily
from llm_gateway.limits import ledger
from llm_gateway.limits.budget import periods
from llm_gateway.limits.ledger import UsageLedger
from tests.fakes import idle_ledger

URL = os.environ.get("TEST_DATABASE_URL")
needs_postgres = pytest.mark.skipif(
    URL is None, reason="set TEST_DATABASE_URL to run Postgres tests"
)
pytestmark = pytest.mark.anyio

NOV_16 = date(2026, 11, 16)


def key(day: date = NOV_16, feature: str = "default", model: str = "llama3.2") -> ledger.UsageKey:
    return (day, "blog-writer", feature, "ollama", model)


@pytest.fixture
async def engine() -> AsyncGenerator[AsyncEngine]:
    assert URL is not None
    engine = create_async_engine(URL)
    async with engine.begin() as conn:
        await conn.run_sync(metadata.drop_all)
        await conn.run_sync(metadata.create_all)
    yield engine
    await engine.dispose()


async def rows(engine: AsyncEngine) -> dict[ledger.UsageKey, tuple[int, ...]]:
    c = usage_daily.c
    stmt = select(
        c.day, c.app_id, c.feature, c.provider, c.model,
        c.requests, c.prompt_tokens, c.completion_tokens, c.cost_nano_usd,
    )  # fmt: skip
    async with engine.connect() as conn:
        return {tuple(r[:5]): tuple(r[5:]) for r in (await conn.execute(stmt)).all()}


@needs_postgres
async def test_each_flush_adds_to_the_days_totals(engine: AsyncEngine) -> None:
    usage = UsageLedger(engine)
    usage.record(key(), 5, 2, 420)
    usage.record(key(), 10, 4, 840)
    usage.record(key(feature="summarize"), 1, 1, 120)
    await usage.flush()
    assert await rows(engine) == {key(): (2, 15, 6, 1260), key(feature="summarize"): (1, 1, 1, 120)}
    assert usage.unwritten() == {}

    usage.record(key(), 1, 0, 60)
    await usage.flush()
    await usage.flush()  # nothing new: no write
    assert (await rows(engine))[key()] == (3, 16, 6, 1320)


@needs_postgres
async def test_spent_sums_each_period(engine: AsyncEngine) -> None:
    usage = UsageLedger(engine)
    for day, cost in ((date(2026, 10, 31), 1), (date(2026, 11, 1), 20), (NOV_16, 300)):
        usage.record(key(day), 0, 0, cost)
    usage.record(key(NOV_16, model="gemma3:270m"), 0, 0, 4000)
    usage.record((NOV_16, "other-app", "default", "ollama", "llama3.2"), 0, 0, 50_000)
    await usage.flush()

    day, month = periods(datetime(2026, 11, 16, 9, tzinfo=UTC))
    assert await ledger.spent(engine, "blog-writer", (day, month)) == [4300, 4320]
    assert await ledger.spent(engine, "no-such-app", (day,)) == [0]


async def test_a_failed_write_keeps_the_totals_for_the_next_flush() -> None:
    usage = idle_ledger()  # Postgres unreachable
    usage.record(key(), 5, 2, 420)
    with capture_logs() as logs:
        await usage.flush()
        usage.record(key(), 1, 0, 60)
        await usage.flush()
    assert usage.unwritten() == {key(): (2, 6, 2, 480, 0, 0)}
    assert [log["event"] for log in logs] == ["ledger.write_failed"]  # once per outage


@needs_postgres
async def test_closing_writes_what_is_left(engine: AsyncEngine) -> None:
    usage = UsageLedger(engine, flush_every_s=3600)
    usage.start()
    usage.record(key(), 5, 2, 420)
    await usage.aclose()
    assert await rows(engine) == {key(): (1, 5, 2, 420)}


@needs_postgres
async def test_cache_hits_add_up_apart_from_the_requests(engine: AsyncEngine) -> None:
    usage = UsageLedger(engine)
    usage.record(key(), 5, 2, 420)
    usage.record_hit(key(), saved_nano_usd=420)
    usage.record_hit(key(), saved_nano_usd=420)
    assert usage.unwritten() == {key(): (1, 5, 2, 420, 2, 840)}
    await usage.flush()
    c = usage_daily.c
    stmt = select(c.requests, c.cost_nano_usd, c.cache_hits, c.saved_nano_usd)
    async with engine.connect() as conn:
        assert (await conn.execute(stmt)).one() == (1, 420, 2, 840)
    day, _ = periods(datetime(2026, 11, 16, 9, tzinfo=UTC))
    assert await ledger.spent(engine, "blog-writer", (day,)) == [420]  # hits cost nothing


@needs_postgres
async def test_replays_count_in_reports_but_not_against_budgets(engine: AsyncEngine) -> None:
    usage = UsageLedger(engine)
    usage.record(key(), 5, 2, 400)
    usage.record(key(feature=ledger.REPLAY_FEATURE), 5, 2, 90)
    usage.record((NOV_16, "careerpilot", "match", "ollama", "llama3.2"), 1, 1, 7)
    await usage.flush()
    current = periods(datetime(2026, 11, 16, 12, tzinfo=UTC))
    assert await ledger.spent(engine, "blog-writer", current) == [400, 400]
    assert await ledger.spent_by_app(engine, current) == {
        "blog-writer": [400, 400],
        "careerpilot": [7, 7],
    }
    assert sum(r[3] for r in (await rows(engine)).values()) == 497  # the ledger has them all

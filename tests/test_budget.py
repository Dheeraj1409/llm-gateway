"""Budgets. The Redis tests are skipped unless TEST_REDIS_URL names a throwaway database: every
test flushes it.

    TEST_REDIS_URL=redis://localhost:6379/15
"""

import os
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from typing import cast
from uuid import UUID
from zoneinfo import ZoneInfo

import anyio
import httpx2
import pytest
from fastapi import FastAPI
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind
from prometheus_client import REGISTRY
from pydantic import SecretStr
from redis.asyncio import Redis
from structlog.testing import capture_logs

from llm_gateway.auth.keys import AppKey
from llm_gateway.config import get_settings
from llm_gateway.errors import BudgetExceededError, ServiceUnavailableError
from llm_gateway.limits import budget
from llm_gateway.limits.budget import BudgetGuard, BudgetRefused, Budgets, Period, periods, usd
from llm_gateway.limits.ledger import UsageLedger
from llm_gateway.limits.rate import RateLimiter, RateLimits
from llm_gateway.main import make_redis
from llm_gateway.observability.timeline import Timeline
from llm_gateway.pipeline import chat
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.providers.base import UpstreamError
from llm_gateway.routing.catalog import ChatModel, Price
from tests.fakes import (
    AUTH_HEADER,
    TEST_KEY,
    BrokenScripts,
    FakeLookup,
    FakeProvider,
    admission,
    chat_request,
    fake_router,
    gateway_app,
    idle_ledger,
    key_store,
    unreachable_budgets,
    unreachable_cache,
    unreachable_limiter,
)

URL = os.environ.get("TEST_REDIS_URL")
needs_redis = pytest.mark.skipif(URL is None, reason="set TEST_REDIS_URL to run Redis tests")
pytestmark = pytest.mark.anyio

DOLLAR = 10**9
NO_LIMITS = RateLimits()
BODY = {"model": "standard", "messages": [{"role": "user", "content": "hi"}]}
# The fake's reply (fakes.USAGE: 5 prompt + 2 completion tokens) at llama3.2's $0.06/M.
CHAT_COST = 7 * 60
ESTIMATE = 5 * 60  # the reservation: the 5-token prompt estimate, no output cap


class FakeSeed:
    """Stands in for the ledger query. `spent` is each period's recorded spend; `meanwhile`
    runs while the query is in flight, like another process seeding at the same time."""

    def __init__(self, daily: int = 0, monthly: int = 0) -> None:
        self.spent = {"daily": daily, "monthly": monthly}
        self.calls: list[list[str]] = []
        self.error: Exception | None = None
        self.meanwhile: Callable[[], Awaitable[object]] | None = None

    async def __call__(self, app_id: str, periods: Sequence[Period]) -> list[int]:
        self.calls.append([p.name for p in periods])
        if self.meanwhile is not None:
            await self.meanwhile()
        if self.error is not None:
            raise self.error
        return [self.spent[p.name] for p in periods]


@pytest.fixture
async def redis() -> AsyncGenerator[Redis]:
    assert URL is not None
    client = Redis.from_url(URL)
    await client.flushdb()
    yield client
    await client.aclose()


@pytest.fixture
def seed() -> FakeSeed:
    return FakeSeed()


@pytest.fixture
def guard(redis: Redis, seed: FakeSeed) -> BudgetGuard:
    return BudgetGuard(redis, seed, timeout_s=1.0)


def now() -> datetime:
    return datetime.now(UTC)


def key(name: str, at: datetime | None = None) -> str:
    day, month = periods(at or now())
    return (
        f"budget:{{a}}:daily:{day.label}"
        if name == "daily"
        else f"budget:{{a}}:monthly:{month.label}"
    )


async def spent(redis: Redis, name: str) -> int | None:
    value = await redis.get(key(name))
    return None if value is None else int(value)


async def refused(guard: BudgetGuard, budgets: Budgets, cost: int) -> BudgetRefused:
    with pytest.raises(BudgetRefused) as e:
        await guard.reserve("a", budgets, cost, now())
    return e.value


# ---------------------------------------------------------------- periods and prices


def test_periods_are_the_calendar_day_and_month_in_the_budget_timezone() -> None:
    kolkata = ZoneInfo("Asia/Kolkata")
    day, month = periods(datetime(2026, 12, 31, 23, 30, tzinfo=kolkata))
    assert (day.start, day.end, day.label) == (date(2026, 12, 31), date(2027, 1, 1), "2026-12-31")
    assert (month.start, month.end, month.label) == (date(2026, 12, 1), date(2027, 1, 1), "2026-12")
    assert day.resets_at == datetime(2027, 1, 1, tzinfo=kolkata)
    assert day.resets_at.utcoffset() == timedelta(hours=5, minutes=30)
    # 23:30 in Kolkata is 18:00 UTC: still the same day there, already next year in Kolkata.
    utc_day, _ = periods(datetime(2026, 12, 31, 23, 30, tzinfo=kolkata).astimezone(UTC))
    assert utc_day.start == date(2026, 12, 31)
    _, february = periods(datetime(2028, 2, 29, 12, tzinfo=UTC))
    assert (february.start, february.end) == (date(2028, 2, 1), date(2028, 3, 1))


def test_costs_are_counted_in_nano_dollars() -> None:
    assert Price(0.06, 0.06).cost(5, 2) == CHAT_COST
    assert Price(0.008).cost(1, 0) == 8
    assert Price(2.5, 10).cost(1_000_000, 100_000) == 3_500_000_000  # $2.50 + $1.00
    assert [usd(5 * DOLLAR), usd(1234 * DOLLAR), usd(420), usd(0)] == [
        "$5.00",
        "$1,234.00",
        "$0.00000042",
        "$0.00",
    ]


# ---------------------------------------------------------------- reserving (Redis)


@needs_redis
async def test_a_request_is_refused_once_the_budget_cant_cover_it(guard: BudgetGuard) -> None:
    budgets = Budgets(daily=5 * DOLLAR)
    assert (await guard.reserve("a", budgets, 3 * DOLLAR, now())).status == "ok"

    denied = await refused(guard, budgets, 3 * DOLLAR)
    assert denied.status == "daily" and isinstance(denied.error, BudgetExceededError)
    resets = f"{periods(now())[0].end} 00:00 UTC"
    assert denied.error.message == (
        "daily budget of $5.00 for app 'a' can't cover this request: $3.00 is spent or held by "
        f"requests in flight, and this one needs about $3.00; it resets at {resets}"
    )
    await guard.reserve("a", budgets, 2 * DOLLAR, now())  # exactly what is left
    denied = await refused(guard, budgets, 1)
    assert (
        denied.error.message == f"daily budget of $5.00 for app 'a' reached; it resets at {resets}"
    )
    assert denied.error.headers() == {"x-should-retry": "false"}


@needs_redis
async def test_a_request_one_budget_refuses_adds_to_neither(
    guard: BudgetGuard, redis: Redis
) -> None:
    budgets = Budgets(daily=10 * DOLLAR, monthly=4 * DOLLAR)
    await guard.reserve("a", budgets, 3 * DOLLAR, now())
    assert (await refused(guard, budgets, 3 * DOLLAR)).status == "monthly"
    assert await spent(redis, "daily") == 3 * DOLLAR


@needs_redis
async def test_settling_swaps_the_estimate_for_the_cost_once(
    guard: BudgetGuard, redis: Redis
) -> None:
    budgets = Budgets(daily=10 * DOLLAR)
    reservation = await guard.reserve("a", budgets, 3 * DOLLAR, now())
    reservation.settle(1 * DOLLAR)
    reservation.settle(0)  # ignored: only the first settlement counts
    await guard.drain()
    assert await spent(redis, "daily") == 1 * DOLLAR

    reservation = await guard.reserve("a", budgets, 1 * DOLLAR, now())
    reservation.settle(4 * DOLLAR)  # more than reserved: the output wasn't capped
    await guard.drain()
    assert await spent(redis, "daily") == 5 * DOLLAR


@needs_redis
async def test_a_missing_counter_is_seeded_from_the_ledger_once(
    guard: BudgetGuard, seed: FakeSeed, redis: Redis
) -> None:
    seed.spent["daily"] = 4 * DOLLAR  # e.g. Redis restarted mid-day
    budgets = Budgets(daily=5 * DOLLAR)
    assert (await refused(guard, budgets, 2 * DOLLAR)).status == "daily"
    assert seed.calls == [["daily"]]
    assert await spent(redis, "daily") == 4 * DOLLAR

    await guard.reserve("a", budgets, 1 * DOLLAR, now())
    assert seed.calls == [["daily"]]  # Redis has it now
    assert await spent(redis, "daily") == 5 * DOLLAR


@needs_redis
async def test_concurrent_requests_share_one_seed(guard: BudgetGuard, seed: FakeSeed) -> None:
    seed.meanwhile = lambda: anyio.sleep(0.05)  # a slow query, as at the start of a busy day
    budgets = Budgets(daily=DOLLAR)
    async with anyio.create_task_group() as tg:
        for _ in range(20):
            tg.start_soon(guard.reserve, "a", budgets, 1, now())
    assert seed.calls == [["daily"]]


@needs_redis
async def test_only_missing_counters_are_seeded_and_never_overwritten(
    guard: BudgetGuard, seed: FakeSeed, redis: Redis
) -> None:
    await redis.set(key("monthly"), 2 * DOLLAR)
    seed.spent = {"daily": 9 * DOLLAR, "monthly": 9 * DOLLAR}
    seed.meanwhile = lambda: redis.set(key("daily"), 1 * DOLLAR)  # another process seeded it
    await guard.reserve("a", Budgets(daily=5 * DOLLAR, monthly=50 * DOLLAR), 1, now())
    assert seed.calls == [["daily"]]
    assert await spent(redis, "daily") == 1 * DOLLAR + 1
    assert await spent(redis, "monthly") == 2 * DOLLAR + 1


@needs_redis
async def test_counters_share_the_apps_hash_tag_and_outlive_their_period_by_a_day(
    guard: BudgetGuard, redis: Redis
) -> None:
    at = now()
    await guard.reserve("a", Budgets(daily=DOLLAR, monthly=DOLLAR), 1, at)
    assert sorted(await redis.keys("*")) == sorted(
        key(n, at).encode() for n in ("daily", "monthly")
    )
    for period in periods(at):
        expected = (period.resets_at + timedelta(days=1)).timestamp() * 1000
        assert await redis.pexpiretime(f"budget:{{a}}:{period.name}:{period.label}") == expected


@needs_redis
async def test_settling_into_a_lost_counter_leaves_it_to_the_next_seed(
    guard: BudgetGuard, redis: Redis
) -> None:
    reservation = await guard.reserve("a", Budgets(daily=DOLLAR), 100, now())
    await redis.delete(key("daily"))
    reservation.settle(300)
    await guard.drain()
    assert await redis.exists(key("daily")) == 0  # not recreated without an expiry


def alerts(period: str) -> float:
    labels = {"app": "a", "period": period}
    return REGISTRY.get_sample_value("gateway_budget_alerts_total", labels) or 0.0


async def test_a_budgeted_apps_alert_series_exists_at_zero_from_its_first_check() -> None:
    """The alert rule needs a sample before the first increment to see it."""
    guard = BudgetGuard(cast(Redis, BrokenScripts()), FakeSeed(), timeout_s=0.05)
    labels = {"app": "watched", "period": "monthly"}
    assert REGISTRY.get_sample_value("gateway_budget_alerts_total", labels) is None
    with pytest.raises(BudgetRefused):
        await guard.reserve("watched", Budgets(monthly=DOLLAR), 1, now())
    assert REGISTRY.get_sample_value("gateway_budget_alerts_total", labels) == 0.0
    no_daily = {"app": "watched", "period": "daily"}
    assert REGISTRY.get_sample_value("gateway_budget_alerts_total", no_daily) is None


@needs_redis
async def test_reaching_80_percent_alerts_once_per_period(guard: BudgetGuard) -> None:
    before = alerts("daily")
    budgets = Budgets(daily=10 * DOLLAR, monthly=100 * DOLLAR)
    reservation = await guard.reserve("a", budgets, 7 * DOLLAR, now())
    with capture_logs() as logs:
        reservation.settle(8 * DOLLAR)
        await guard.drain()
        for _ in range(2):  # still above 80%: no second alert
            (await guard.reserve("a", budgets, 0, now())).settle(DOLLAR // 2)
            await guard.drain()

    [alert] = [log for log in logs if log["event"] == "budget.alert"]
    assert alert == {
        "event": "budget.alert",
        "log_level": "warning",
        "app_id": "a",
        "period": "daily",
        "label": periods(now())[0].label,
        "budget": "$10.00",
        "spent": "$8.00",
        "threshold": 0.8,
    }
    assert alerts("daily") == before + 1


@needs_redis
async def test_a_burst_beyond_the_redis_pool_waits_instead_of_failing(redis: Redis) -> None:
    assert URL is not None
    settings = get_settings().model_copy(
        update={"redis_url": SecretStr(URL), "redis_max_connections": 5}
    )
    small_pool = make_redis(settings)
    guard = BudgetGuard(small_pool, FakeSeed(), timeout_s=1.0)
    statuses: list[str | None] = []

    async def reserve() -> None:
        statuses.append((await guard.reserve("a", Budgets(daily=DOLLAR), 1, now())).status)

    async with anyio.create_task_group() as tg:
        for _ in range(50):
            tg.start_soon(reserve)
    await small_pool.aclose()
    assert statuses == ["ok"] * 50


# ---------------------------------------------------------------- failing closed


async def test_an_unreachable_redis_refuses_budgeted_requests_then_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redis = BrokenScripts()
    guard = BudgetGuard(cast(Redis, redis), FakeSeed(), timeout_s=0.05)
    budgets = Budgets(daily=DOLLAR)

    denied = await refused(guard, budgets, 1)
    assert denied.status == "unavailable" and isinstance(denied.error, ServiceUnavailableError)
    assert denied.error.code == "budget_unavailable" and denied.error.status_code == 503
    await refused(guard, budgets, 1)
    assert redis.calls == 1  # the second request didn't wait on Redis

    monkeypatch.setattr(budget, "RETRY_AFTER_FAILURE_S", 0.0)
    guard = BudgetGuard(cast(Redis, redis), FakeSeed(), timeout_s=0.05)
    await refused(guard, budgets, 1)
    await refused(guard, budgets, 1)
    assert redis.calls == 3  # tried again once the skip period was over


async def test_a_timeout_refuses_only_its_own_request() -> None:
    redis = BrokenScripts(hang=True)  # or a late reply: the event loop lagging
    guard = BudgetGuard(cast(Redis, redis), FakeSeed(), timeout_s=0.05)
    with capture_logs() as logs:
        for _ in range(2):
            start = time.perf_counter()
            assert (await refused(guard, Budgets(daily=DOLLAR), 1)).status == "unavailable"
            assert time.perf_counter() - start < 0.5
    assert redis.calls == 2  # no skip: the next request tries Redis again
    assert [log["event"] for log in logs] == ["budget.unavailable"]  # warned once


@needs_redis
async def test_a_failing_ledger_refuses_a_request_that_needs_a_seed(
    guard: BudgetGuard, seed: FakeSeed, redis: Redis
) -> None:
    seed.error = OSError("postgres down")
    assert (await refused(guard, Budgets(daily=DOLLAR), 1)).status == "unavailable"
    assert await redis.keys("*") == []


async def test_an_app_without_budgets_never_calls_redis() -> None:
    redis = BrokenScripts()
    guard = BudgetGuard(cast(Redis, redis), FakeSeed(), timeout_s=0.05)
    reservation = await guard.reserve("a", Budgets(), 100, now())
    reservation.settle(500)
    assert reservation.status is None and redis.calls == 0


# ---------------------------------------------------------------- through the API


def budgeted_app(
    budgets: Budgets,
    guard: BudgetGuard,
    fake: FakeProvider | None = None,
    limits: RateLimits = NO_LIMITS,
    limiter: RateLimiter | None = None,
    usage: UsageLedger | None = None,
) -> FastAPI:
    caller = AppKey(key_id=UUID(int=1), app_id="test-app", limits=limits, budgets=budgets)
    keys = key_store(FakeLookup({TEST_KEY: caller}))
    return gateway_app(fake or FakeProvider(), keys, limiter, budgets=guard, usage=usage)


def client(app: FastAPI) -> httpx2.AsyncClient:
    transport = httpx2.ASGITransport(app=app)
    return httpx2.AsyncClient(
        transport=transport, base_url="http://testserver", headers=AUTH_HEADER
    )


def checks(result: str) -> float:
    labels = {"app": "test-app", "result": result}
    return REGISTRY.get_sample_value("gateway_budget_checks_total", labels) or 0.0


def cost_metric() -> float:
    labels = {"app": "test-app", "feature": "default", "provider": "ollama", "model": "llama3.2"}
    return REGISTRY.get_sample_value("gateway_llm_cost_usd_total", labels) or 0.0


def today() -> date:
    return now().date()


async def app_spent(redis: Redis) -> int | None:
    value = await redis.get(f"budget:{{test-app}}:daily:{today()}")
    return None if value is None else int(value)


@needs_redis
async def test_an_app_over_budget_gets_a_429_the_sdk_wont_retry(redis: Redis) -> None:
    fake = FakeProvider()
    guard = BudgetGuard(redis, FakeSeed(daily=5 * DOLLAR), timeout_s=1.0)
    limiter = RateLimiter(redis, timeout_s=1.0)
    app = budgeted_app(Budgets(daily=5 * DOLLAR), guard, fake, RateLimits(rpm=1), limiter)
    before = checks("daily")
    body = BODY | {"gateway": {"user_id": "u1"}}
    async with client(app) as http:
        # Refused before the rate limits, so it uses no quota: the second isn't a rate limit.
        assert (await http.post("/v1/chat/completions", json=body)).status_code == 429
        with capture_logs() as logs:
            response = await http.post("/v1/chat/completions", json=body)

    assert response.status_code == 429
    assert response.headers["x-should-retry"] == "false"
    assert response.json()["error"] == {
        "message": f"daily budget of $5.00 for app 'test-app' reached; it resets at "
        f"{today() + timedelta(days=1)} 00:00 UTC",
        "type": "budget_error",
        "param": None,
        "code": "budget_exceeded",
    }
    assert fake.models == []
    assert checks("daily") == before + 2
    [line] = [log for log in logs if log["event"] == "request"]
    assert line["budget"] == "daily" and line["error_code"] == "budget_exceeded"
    assert "rate_limit" not in line


@needs_redis
async def test_a_request_is_charged_its_cost(redis: Redis, spans: InMemorySpanExporter) -> None:
    guard = BudgetGuard(redis, FakeSeed(), timeout_s=1.0)
    usage = idle_ledger()
    app = budgeted_app(Budgets(daily=DOLLAR), guard, usage=usage)
    before = cost_metric()
    async with client(app) as http:
        with capture_logs() as logs:
            body = BODY | {"gateway": {"user_id": "u1"}}
            assert (await http.post("/v1/chat/completions", json=body)).status_code == 200
    await guard.drain()

    # Reserved the estimate, then settled to the cost of what the provider counted.
    assert await app_spent(redis) == CHAT_COST
    [line] = [log for log in logs if log["event"] == "request"]
    assert line["budget"] == "ok" and line["cost_usd"] == CHAT_COST / DOLLAR
    assert cost_metric() == pytest.approx(before + CHAT_COST / DOLLAR)
    key = (today(), "test-app", "default", "ollama", "llama3.2")
    assert usage.unwritten() == {key: (1, 5, 2, CHAT_COST, 0, 0)}
    by_kind = {span.kind: span.attributes or {} for span in spans.get_finished_spans()}
    assert by_kind[SpanKind.SERVER]["gateway.budget"] == "ok"
    assert by_kind[SpanKind.CLIENT]["gen_ai.usage.cost"] == CHAT_COST / DOLLAR


async def test_a_request_is_charged_once() -> None:
    usage = idle_ledger()
    ctx = RequestContext("rid", Timeline(), "chat", "standard", "test-app", "u1", "default")
    ticket = await admission(usage=usage).admit(ctx, Price(0.06, 0.06))
    ctx.calling(ChatModel("llama3.2", "ollama", 4096, Price(0.06, 0.06)))
    ctx.prompt_tokens, ctx.completion_tokens = 5, 2
    ticket.settle(ctx, generated=False)
    ticket.settle(ctx, generated=True)
    assert list(usage.unwritten().values()) == [(1, 5, 2, CHAT_COST, 0, 0)]


async def test_a_request_that_reached_no_model_is_not_recorded() -> None:
    usage = idle_ledger()
    ctx = RequestContext("rid", Timeline(), "chat", "standard", "test-app", "u1", "default")
    ticket = await admission(usage=usage).admit(ctx, Price(0.06, 0.06))
    ticket.settle(ctx, generated=False)  # e.g. every model's circuit was open
    assert ctx.cost == 0 and usage.unwritten() == {}


@needs_redis
async def test_a_request_the_rate_limits_refuse_gives_its_budget_back(redis: Redis) -> None:
    guard = BudgetGuard(redis, FakeSeed(), timeout_s=1.0)
    limiter = RateLimiter(redis, timeout_s=1.0)
    app = budgeted_app(Budgets(daily=DOLLAR), guard, limits=RateLimits(rpm=1), limiter=limiter)
    body = BODY | {"gateway": {"user_id": "u1"}}
    async with client(app) as http:
        assert (await http.post("/v1/chat/completions", json=body)).status_code == 200
        assert (await http.post("/v1/chat/completions", json=body)).status_code == 429
    await guard.drain()
    assert await app_spent(redis) == CHAT_COST


async def test_with_redis_down_budgeted_requests_are_refused() -> None:
    fake = FakeProvider()
    app = budgeted_app(Budgets(monthly=DOLLAR), unreachable_budgets(), fake)
    before = checks("unavailable")
    async with client(app) as http:
        response = await http.post(
            "/v1/chat/completions", json=BODY | {"gateway": {"user_id": "u1"}}
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "budget_unavailable"
    assert fake.models == [] and checks("unavailable") == before + 1


async def test_every_request_that_reaches_a_model_is_recorded_in_the_ledger() -> None:
    fake = FakeProvider()
    usage = idle_ledger()
    app = gateway_app(fake, usage=usage)  # TEST_CALLER: no budgets, so no Redis
    chat_body = BODY | {"gateway": {"user_id": "u1", "feature": "summarize"}}
    embed_body = {"model": "nomic-embed-text", "input": "hi", "gateway": {"user_id": "u1"}}
    async with client(app) as http:
        assert (await http.post("/v1/chat/completions", json=chat_body)).status_code == 200
        assert (await http.post("/v1/embeddings", json=embed_body)).status_code == 200
        fake.error = UpstreamError("ollama", "auth", "bad key")
        assert (await http.post("/v1/chat/completions", json=chat_body)).status_code == 502
        not_routed = BODY | {"model": "gpt-9", "gateway": {"user_id": "u1"}}
        assert (await http.post("/v1/chat/completions", json=not_routed)).status_code == 404

    assert usage.unwritten() == {
        # Two requests reached llama3.2; the failed one cost nothing.
        (today(), "test-app", "summarize", "ollama", "llama3.2"): (2, 5, 2, CHAT_COST, 0, 0),
        (today(), "test-app", "default", "ollama", "nomic-embed-text"): (1, 1, 0, 8, 0, 0),
    }


@pytest.mark.parametrize("read", [4, 2])  # the whole stream; or two events, then the client left
async def test_a_stream_is_charged_its_usage_or_an_estimate(read: int) -> None:
    usage = idle_ledger()
    ctx = RequestContext("rid", Timeline(), "chat", "standard", "test-app", "u1", "default")
    router = fake_router(FakeProvider())
    events = await chat.open_stream(
        ctx,
        chat_request(stream=True),
        router,
        admission(unreachable_limiter(), usage=usage),
        unreachable_cache(),
    )
    for _ in range(read):
        await anext(events)
    await events.aclose()
    # Cut after "Hello", " there": the 5-token prompt estimate plus 11 characters (3 tokens).
    prompt, completion = (5, 2) if read == 4 else (5, 3)
    cost = (prompt + completion) * 60
    assert ctx.cost == cost
    key = (today(), "test-app", "default", "ollama", "llama3.2")
    assert usage.unwritten() == {key: (1, prompt, completion, cost, 0, 0)}

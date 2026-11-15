"""Rate limits. Most tests need a real Redis (the logic is a Lua script) and are skipped unless
TEST_REDIS_URL names a throwaway database: every test flushes it.

    TEST_REDIS_URL=redis://localhost:6379/15
"""

import os
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any, cast
from uuid import UUID

import anyio
import httpx2
import pytest
from fastapi import FastAPI
from prometheus_client import REGISTRY
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from structlog.testing import capture_logs

from llm_gateway.auth.keys import AppKey
from llm_gateway.errors import InvalidRequestError, RateLimitError
from llm_gateway.limits import rate
from llm_gateway.limits.rate import Denied, RateLimiter, RateLimits
from llm_gateway.observability.timeline import Timeline
from llm_gateway.pipeline import chat
from llm_gateway.pipeline.admission import used_tokens
from llm_gateway.pipeline.context import RequestContext
from tests.fakes import (
    AUTH_HEADER,
    TEST_KEY,
    FakeLookup,
    FakeProvider,
    chat_request,
    fake_router,
    gateway_app,
    key_store,
    unreachable_limiter,
)

URL = os.environ.get("TEST_REDIS_URL")
needs_redis = pytest.mark.skipif(URL is None, reason="set TEST_REDIS_URL to run Redis tests")
pytestmark = pytest.mark.anyio

BODY = {"model": "standard", "messages": [{"role": "user", "content": "hi"}]}
HI_TOKENS = 5  # the prompt estimate for BODY: see test_tokens.py


@pytest.fixture
async def redis() -> AsyncGenerator[Redis]:
    assert URL is not None
    client = Redis.from_url(URL)
    await client.flushdb()
    yield client
    await client.aclose()


@pytest.fixture
def limiter(redis: Redis) -> RateLimiter:
    return RateLimiter(redis, timeout_s=1.0)


async def refused(
    limiter: RateLimiter, limits: RateLimits, user: str = "u1", tokens: int = 1
) -> Denied:
    with pytest.raises(Denied) as e:
        await limiter.acquire("a", user, limits, tokens)
    return e.value


# ---------------------------------------------------------------- the algorithm (Redis)


@needs_redis
async def test_requests_beyond_the_limit_are_refused_with_the_wait(limiter: RateLimiter) -> None:
    limits = RateLimits(rpm=3)
    for _ in range(3):
        assert (await limiter.acquire("a", "u1", limits, 1)).status == "ok"

    denied = await refused(limiter, limits)
    assert denied.limit == "rpm"
    assert isinstance(denied.error, RateLimitError)
    assert 19_000 < denied.error.retry_after_ms <= 20_000  # one request refills every 20 s
    assert denied.error.message == (
        "rate limit reached: app 'a' is limited to 3 requests per minute; retry in 20 s"
    )


@needs_redis
async def test_a_request_refused_by_one_limit_uses_none_of_the_others(
    limiter: RateLimiter,
) -> None:
    limits = RateLimits(rpm=3, user_rpm=1)
    await limiter.acquire("a", "u1", limits, 1)
    assert (await refused(limiter, limits, "u1")).limit == "user_rpm"
    # Had the refused request been charged to the app, u3 would be refused here.
    await limiter.acquire("a", "u2", limits, 1)
    await limiter.acquire("a", "u3", limits, 1)
    assert (await refused(limiter, limits, "u4")).limit == "rpm"


@needs_redis
async def test_the_longest_wait_is_reported(limiter: RateLimiter) -> None:
    limits = RateLimits(rpm=60, tpm=100)  # a request refills in 1 s, 100 tokens in 60 s
    await limiter.acquire("a", "u1", limits, 60)
    for _ in range(59):
        await limiter.acquire("a", "u1", limits, 0)
    denied = await refused(limiter, limits, tokens=60)
    assert denied.limit == "tpm" and isinstance(denied.error, RateLimitError)
    assert 11_000 < denied.error.retry_after_ms <= 12_000  # (60 + 60 - 100) tokens * 600 ms


@needs_redis
async def test_settling_refunds_unused_tokens_once(limiter: RateLimiter) -> None:
    limits = RateLimits(tpm=100)
    first = await limiter.acquire("a", "u1", limits, 60)
    assert (await refused(limiter, limits, tokens=60)).limit == "tpm"

    first.settle(10)
    first.settle(0)  # ignored: only the first settlement counts
    await limiter.drain()
    await limiter.acquire("a", "u1", limits, 60)  # 10 + 60 fit in 100
    assert (await refused(limiter, limits, tokens=40)).limit == "tpm"


@needs_redis
async def test_using_more_than_reserved_leaves_the_bucket_in_debt(limiter: RateLimiter) -> None:
    limits = RateLimits(tpm=100)
    reservation = await limiter.acquire("a", "u1", limits, 10)
    reservation.settle(150)
    await limiter.drain()

    denied = await refused(limiter, limits)
    assert isinstance(denied.error, RateLimitError)
    assert 30_000 < denied.error.retry_after_ms <= 30_600  # (150 + 1 - 100) tokens * 600 ms


@needs_redis
async def test_a_request_larger_than_a_whole_minute_is_a_400(limiter: RateLimiter) -> None:
    limits = RateLimits(rpm=5, user_tpm=100)
    denied = await refused(limiter, limits, tokens=101)
    assert denied.limit == "user_tpm"
    assert isinstance(denied.error, InvalidRequestError)
    assert denied.error.code == "request_too_large"
    assert "user 'u1' of app 'a' is limited to 100 tokens per minute" in denied.error.message


@needs_redis
async def test_buckets_refill(redis: Redis) -> None:
    limiter = RateLimiter(redis, timeout_s=1.0, window_s=0.2)
    limits = RateLimits(rpm=1)
    await limiter.acquire("a", "u1", limits, 1)
    await refused(limiter, limits)
    await anyio.sleep(0.25)
    await limiter.acquire("a", "u1", limits, 1)


@needs_redis
async def test_limits_too_high_to_reach_still_work(limiter: RateLimiter, redis: Redis) -> None:
    # One request is 0.00006 ms of a 10^9 RPM bucket: below the float resolution of the clock.
    # A script error would fail open as "unavailable". (The keys live 1 ms: don't check them.)
    limits = RateLimits(rpm=10**9, tpm=10**9)
    for _ in range(3):
        assert (await limiter.acquire("a", "u1", limits, 1)).status == "ok"


@needs_redis
async def test_keys_share_the_apps_hash_tag_and_expire(limiter: RateLimiter, redis: Redis) -> None:
    await limiter.acquire("a", "u1", RateLimits(rpm=10, tpm=1000, user_rpm=5, user_tpm=500), 100)
    keys = sorted(await redis.keys("*"))
    assert keys == [b"rl:{a}:rpm", b"rl:{a}:tpm", b"rl:{a}:user_rpm:u1", b"rl:{a}:user_tpm:u1"]
    for key in keys:
        assert 0 < await redis.pttl(key) <= 60_000


# ---------------------------------------------------------------- failing open (no Redis)


class BrokenScripts:
    """Stands in for a Redis whose every call fails, or hangs."""

    def __init__(self, hang: bool = False) -> None:
        self.calls = 0
        self.hang = hang

    def register_script(self, script: str) -> Callable[..., Awaitable[Any]]:
        async def call(**_: Any) -> Any:
            self.calls += 1
            if self.hang:
                await anyio.sleep_forever()
            raise RedisConnectionError("down")

        return call


@pytest.mark.parametrize("hang", [False, True])
async def test_a_failing_redis_lets_requests_through_then_is_skipped(
    hang: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    redis = BrokenScripts(hang)
    limiter = RateLimiter(cast(Redis, redis), timeout_s=0.05)
    limits = RateLimits(rpm=1)

    start = time.perf_counter()
    assert (await limiter.acquire("a", "u1", limits, 1)).status == "unavailable"
    assert time.perf_counter() - start < 0.5
    assert (await limiter.acquire("a", "u1", limits, 1)).status == "unavailable"
    assert redis.calls == 1  # the second request didn't wait on Redis

    monkeypatch.setattr(rate, "RETRY_AFTER_FAILURE_S", 0.0)
    limiter = RateLimiter(cast(Redis, redis), timeout_s=0.05)
    await limiter.acquire("a", "u1", limits, 1)
    await limiter.acquire("a", "u1", limits, 1)
    assert redis.calls == 3  # tried again once the skip period was over


async def test_an_app_without_limits_never_calls_redis() -> None:
    redis = BrokenScripts()
    limiter = RateLimiter(cast(Redis, redis), timeout_s=0.05)
    reservation = await limiter.acquire("a", "u1", RateLimits(), 100)
    reservation.settle(500)
    assert reservation.status is None and redis.calls == 0


def test_tokens_used_come_from_the_provider_or_the_streamed_text() -> None:
    ctx = RequestContext("rid", Timeline(), "chat", "standard", "a", "u1", "default")
    ctx.prompt_estimate = 50
    assert used_tokens(ctx, generated=False) == 0  # failed before any output
    ctx.output_chars = 41
    assert used_tokens(ctx, generated=True) == 50 + 11  # the stream ended without usage
    ctx.prompt_tokens, ctx.completion_tokens = 40, 9
    assert used_tokens(ctx, generated=True) == 49


# ---------------------------------------------------------------- through the API


def limited_app(
    limits: RateLimits, limiter: RateLimiter, fake: FakeProvider | None = None
) -> FastAPI:
    caller = AppKey(key_id=UUID(int=1), app_id="test-app", limits=limits)
    return gateway_app(fake or FakeProvider(), key_store(FakeLookup({TEST_KEY: caller})), limiter)


def client(app: FastAPI) -> httpx2.AsyncClient:
    transport = httpx2.ASGITransport(app=app)
    return httpx2.AsyncClient(
        transport=transport, base_url="http://testserver", headers=AUTH_HEADER
    )


def checks(result: str) -> float:
    labels = {"app": "test-app", "result": result}
    return REGISTRY.get_sample_value("gateway_rate_limit_checks_total", labels) or 0.0


@needs_redis
async def test_a_refused_request_is_a_429_the_sdk_can_wait_on(limiter: RateLimiter) -> None:
    fake = FakeProvider()
    app = limited_app(RateLimits(user_rpm=1), limiter, fake)
    before = checks("user_rpm")
    body = BODY | {"gateway": {"user_id": "u1"}}
    async with client(app) as http:
        assert (await http.post("/v1/chat/completions", json=body)).status_code == 200
        with capture_logs() as logs:
            response = await http.post("/v1/chat/completions", json=body)

    assert response.status_code == 429
    assert response.json() == {
        "error": {
            "message": "rate limit reached: user 'u1' of app 'test-app' is limited to 1 "
            "requests per minute; retry in 60 s",
            "type": "rate_limit_error",
            "param": None,
            "code": "rate_limit_exceeded",
        }
    }
    assert response.headers["retry-after"] == "60"
    assert 59_000 < int(response.headers["retry-after-ms"]) <= 60_000
    assert len(fake.models) == 1  # the refused request never reached the provider
    assert checks("user_rpm") == before + 1
    [line] = [log for log in logs if log["event"] == "request"]
    assert line["rate_limit"] == "user_rpm" and line["error_code"] == "rate_limit_exceeded"
    assert line["route"] == "request" and "provider" not in line  # routed, but never called


@needs_redis
async def test_a_request_is_charged_the_tokens_the_provider_counted(
    limiter: RateLimiter, redis: Redis
) -> None:
    app = limited_app(RateLimits(tpm=60), limiter)  # one token refills per second
    body = BODY | {"gateway": {"user_id": "u1"}}
    async with client(app) as http:
        assert (await http.post("/v1/chat/completions", json=body)).status_code == 200
    await limiter.drain()
    # Reserved HI_TOKENS, then settled to the 7 the provider reported (see fakes.USAGE).
    assert 6_000 < await redis.pttl("rl:{test-app}:tpm") <= 7_000


@needs_redis
@pytest.mark.parametrize("read", [4, 2])  # the whole stream; or two events, then the client left
async def test_a_stream_is_charged_its_usage_or_an_estimate(
    limiter: RateLimiter, redis: Redis, read: int
) -> None:
    ctx = RequestContext("rid", Timeline(), "chat", "standard", "test-app", "u1", "default")
    ctx.limits = RateLimits(tpm=60)
    router = fake_router(FakeProvider())
    events = await chat.open_stream(ctx, chat_request(stream=True), router, limiter)
    for _ in range(read):
        await anext(events)
    await events.aclose()
    await limiter.drain()
    # Whole stream: the reported 7. Cut after "Hello", " there": the prompt estimate plus
    # 11 streamed characters (3 tokens) = 8.
    expected = 7 if read == 4 else HI_TOKENS + 3
    assert (expected - 1) * 1000 < await redis.pttl("rl:{test-app}:tpm") <= expected * 1000


async def test_with_redis_down_limited_requests_go_through() -> None:
    before = checks("unavailable")
    app = limited_app(RateLimits(rpm=1), unreachable_limiter())
    body = BODY | {"gateway": {"user_id": "u1"}}
    async with client(app) as http:
        for _ in range(3):
            assert (await http.post("/v1/chat/completions", json=body)).status_code == 200
    assert checks("unavailable") == before + 3


async def test_a_request_the_router_refuses_spends_no_quota() -> None:
    before = checks("unavailable")
    app = limited_app(RateLimits(rpm=1), unreachable_limiter())
    body = BODY | {"model": "gpt-9", "gateway": {"user_id": "u1"}}
    async with client(app) as http:
        assert (await http.post("/v1/chat/completions", json=body)).status_code == 404
    assert checks("unavailable") == before  # the limiter was never asked

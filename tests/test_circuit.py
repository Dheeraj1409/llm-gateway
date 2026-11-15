"""Circuit breakers: when a model leaves rotation, how it comes back, and how processes share it.
The sharing tests need a throwaway Redis database (TEST_REDIS_URL): each flushes it."""

import os
from collections.abc import AsyncGenerator

import anyio
import pytest
from prometheus_client import REGISTRY
from redis.asyncio import Redis
from structlog.testing import capture_logs

from llm_gateway.config import get_settings
from llm_gateway.main import make_redis
from llm_gateway.providers.base import UpstreamError
from llm_gateway.routing import circuit as circuit_module
from llm_gateway.routing.circuit import Circuit, Circuits

URL = os.environ.get("TEST_REDIS_URL")
needs_redis = pytest.mark.skipif(URL is None, reason="set TEST_REDIS_URL to run Redis tests")

SERVER = UpstreamError("p", "server", "boom")


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def circuit(clock: Clock) -> Circuit:
    return Circuits(clock=clock).get("p", "m")


def fail(circuit: Circuit, times: int = 1, error: UpstreamError = SERVER) -> None:
    for _ in range(times):
        permit = circuit.acquire()
        assert permit is not None
        circuit.failed(permit, error)


def open_circuit(circuit: Circuit) -> None:
    fail(circuit, 5)
    assert circuit.state == "open"


def test_five_failures_in_a_row_open_it(circuit: Circuit) -> None:
    fail(circuit, 4)
    assert circuit.acquire() == "call"
    with capture_logs() as logs:
        fail(circuit)

    assert circuit.acquire() is None
    assert circuit.reopens_in() == 10
    assert logs[0]["event"] == "circuit.opened" and logs[0]["circuit"] == "p/m"


def test_a_success_resets_the_count(circuit: Circuit) -> None:
    fail(circuit, 4)
    circuit.succeeded("call")
    fail(circuit, 4)
    assert circuit.state == "closed"


def test_after_the_cooldown_one_trial_call_goes_through(circuit: Circuit, clock: Clock) -> None:
    open_circuit(circuit)
    clock.now += 10

    assert circuit.state == "half_open"
    assert circuit.acquire() == "trial"
    assert circuit.acquire() is None  # the trial is still in flight
    circuit.succeeded("trial")
    assert circuit.state == "closed" and circuit.acquire() == "call"


def test_each_failed_trial_doubles_the_cooldown_up_to_a_cap(circuit: Circuit, clock: Clock) -> None:
    open_circuit(circuit)
    cooldowns: list[float] = []
    for _ in range(7):
        clock.now += circuit.reopens_in()
        fail(circuit)  # the trial
        cooldowns.append(circuit.reopens_in())
    assert cooldowns == [20, 40, 80, 160, 300, 300, 300]

    clock.now += 300
    circuit.succeeded(circuit.acquire() or "call")
    open_circuit(circuit)
    assert circuit.reopens_in() == 10  # a success starts the doubling over


def test_a_400_says_nothing_about_health(circuit: Circuit, clock: Clock) -> None:
    bad_request = UpstreamError("p", "bad_request", "no")
    fail(circuit, 10, bad_request)
    assert circuit.state == "closed"

    open_circuit(circuit)
    clock.now += 10
    fail(circuit, 1, bad_request)  # the trial
    assert circuit.acquire() == "trial"  # the slot is free again, and the circuit not closed


def test_a_429_with_retry_after_opens_it_for_that_long(circuit: Circuit) -> None:
    fail(circuit, 1, UpstreamError("p", "rate_limited", "slow down"))
    assert circuit.state == "closed"  # without Retry-After it is an ordinary failure

    fail(circuit, 1, UpstreamError("p", "rate_limited", "slow down", retry_after_s=30))
    assert circuit.reopens_in() == 30


def test_calls_that_started_before_it_opened_count_for_nothing(circuit: Circuit) -> None:
    early = circuit.acquire()
    assert early == "call"
    open_circuit(circuit)

    circuit.failed(early, SERVER)
    circuit.failed(early, UpstreamError("p", "rate_limited", "", retry_after_s=60))
    assert circuit.reopens_in() == 10  # not reopened for longer
    circuit.succeeded(early)
    assert circuit.state == "open"  # and not closed either


def test_a_trial_whose_client_left_frees_the_slot(circuit: Circuit, clock: Clock) -> None:
    open_circuit(circuit)
    clock.now += 10
    circuit.release(circuit.acquire() or "call")
    assert circuit.acquire() == "trial"


def test_a_trial_that_never_reports_gives_up_its_slot(circuit: Circuit, clock: Clock) -> None:
    open_circuit(circuit)
    clock.now += 10
    assert circuit.acquire() == "trial"
    clock.now += 59
    assert circuit.acquire() is None
    clock.now += 1
    assert circuit.acquire() == "trial"


def test_an_opening_elsewhere_is_adopted_but_never_shortens_one(circuit: Circuit) -> None:
    with capture_logs() as logs:
        circuit.opened_elsewhere(30)
    assert circuit.acquire() is None and circuit.reopens_in() == 30
    assert logs[0]["source"] == "shared"

    circuit.opened_elsewhere(5)
    assert circuit.reopens_in() == 30


def test_its_own_opening_coming_back_from_redis_changes_nothing(circuit: Circuit) -> None:
    open_circuit(circuit)
    with capture_logs() as logs:
        circuit.opened_elsewhere(10.2)  # published a little late
    assert circuit.reopens_in() == 10 and logs == []


def test_the_gauge_shows_each_circuits_state(circuit: Circuit, clock: Clock) -> None:
    def state() -> float | None:
        return REGISTRY.get_sample_value("gateway_circuit_state", {"provider": "p", "model": "m"})

    assert state() == 0
    open_circuit(circuit)
    assert state() == 2
    clock.now += 10
    assert state() == 1


# Sharing through Redis


@pytest.fixture
async def redis() -> AsyncGenerator[Redis]:
    assert URL is not None
    client = Redis.from_url(URL)
    await client.flushdb()
    yield client
    await client.aclose()


@needs_redis
@pytest.mark.anyio
async def test_an_opening_reaches_the_other_processes(redis: Redis) -> None:
    here, there = Circuits(redis), Circuits(redis)
    mine, theirs = here.get("p", "m"), there.get("p", "m")
    open_circuit(mine)
    await here.aclose()  # waits for the write

    await there.pull()
    assert theirs.state == "open"
    assert 9 < theirs.reopens_in() <= 10


@needs_redis
@pytest.mark.anyio
@pytest.mark.parametrize("long_first", [True, False])
async def test_the_longest_opening_wins(redis: Redis, long_first: bool) -> None:
    async def publish(open_for_60_s: bool) -> None:
        circuits = Circuits(redis)
        circuit = circuits.get("p", "m")
        if open_for_60_s:
            fail(circuit, 1, UpstreamError("p", "rate_limited", "", retry_after_s=60))
        else:
            open_circuit(circuit)  # 10 s
        await circuits.aclose()

    await publish(long_first)
    await publish(not long_first)
    assert await redis.pttl("circuit:p/m") > 50_000


@needs_redis
@pytest.mark.anyio
async def test_once_started_a_process_keeps_reading_the_others_openings(
    redis: Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(circuit_module, "SYNC_S", 0.01)
    here, there = Circuits(redis), Circuits(redis)
    theirs = there.get("p", "m")
    there.start()
    open_circuit(here.get("p", "m"))
    await here.aclose()
    for _ in range(100):
        if theirs.state == "open":
            break
        await anyio.sleep(0.01)
    await there.aclose()
    assert theirs.state == "open"


@pytest.mark.anyio
async def test_without_redis_the_circuits_still_work() -> None:
    circuits = Circuits(make_redis(get_settings()))  # nothing listens there
    circuit = circuits.get("p", "m")
    with capture_logs() as logs:
        open_circuit(circuit)
        await circuits.aclose()
        await circuits.pull()
        await circuits.pull()

    assert circuit.state == "open"
    assert [e["event"] for e in logs].count("circuit.sync_failed") == 1  # once per outage

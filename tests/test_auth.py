"""App keys: the format, the cache in front of Postgres, and the HTTP errors."""

import asyncio

import anyio
import openai
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI

from llm_gateway.auth import keys, store
from llm_gateway.auth.keys import AppKey
from llm_gateway.errors import ServiceUnavailableError
from tests.fakes import (
    AUTH_HEADER,
    TEST_CALLER,
    TEST_KEY,
    FakeLookup,
    FakeProvider,
    gateway_app,
    key_store,
)

BODY = {"model": "standard", "messages": [{"role": "user", "content": "hi"}]} | {
    "gateway": {"user_id": "u1"}
}
UNKNOWN_KEY = keys.PREFIX + "u" * 43


def test_generated_keys_are_well_formed_and_distinct() -> None:
    a, b = keys.generate(), keys.generate()
    assert keys.is_well_formed(a.secret) and a.secret != b.secret
    assert a.digest == keys.digest(a.secret) and len(a.digest) == 32
    assert a.secret.startswith(a.prefix) and len(a.prefix) == 12


@pytest.mark.parametrize("secret", ["sk-proj-abc", TEST_KEY[:-1], TEST_KEY + "x", "gwk_"])
def test_foreign_or_truncated_keys_are_not_well_formed(secret: str) -> None:
    assert not keys.is_well_formed(secret)


# --- the cache ---------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(store, "time", clock)  # only the store's clock, not asyncio's
    return clock


@pytest.fixture
def lookup() -> FakeLookup:
    return FakeLookup({TEST_KEY: TEST_CALLER})


@pytest.mark.anyio
async def test_a_known_key_is_looked_up_once_per_ttl(clock: Clock, lookup: FakeLookup) -> None:
    keys_ = key_store(lookup, ttl_s=30)
    assert await keys_.find(TEST_KEY) == TEST_CALLER
    clock.now += 29
    assert await keys_.find(TEST_KEY) == TEST_CALLER
    assert lookup.calls == 1


@pytest.mark.anyio
async def test_unknown_keys_are_not_cached(lookup: FakeLookup) -> None:
    keys_ = key_store(lookup)
    assert await keys_.find(UNKNOWN_KEY) is None
    assert await keys_.find(UNKNOWN_KEY) is None
    assert lookup.calls == 2


@pytest.mark.anyio
async def test_an_expired_entry_is_served_while_it_refreshes(
    clock: Clock, lookup: FakeLookup
) -> None:
    keys_ = key_store(lookup, ttl_s=30)
    await keys_.find(TEST_KEY)
    clock.now += 31
    lookup.table.clear()  # revoked meanwhile
    assert await keys_.find(TEST_KEY) == TEST_CALLER  # no wait on the database
    await keys_.drain()
    assert lookup.calls == 2
    assert await keys_.find(TEST_KEY) is None  # the refresh saw the revocation


@pytest.mark.anyio
async def test_a_failed_refresh_keeps_the_entry_for_another_ttl(
    clock: Clock, lookup: FakeLookup
) -> None:
    keys_ = key_store(lookup, ttl_s=30)
    await keys_.find(TEST_KEY)
    clock.now += 31
    lookup.error = OSError("connection refused")
    assert await keys_.find(TEST_KEY) == TEST_CALLER
    await keys_.drain()
    clock.now += 29
    assert await keys_.find(TEST_KEY) == TEST_CALLER
    await keys_.drain()
    assert lookup.calls == 2  # no retry on every request while the database is down


@pytest.mark.anyio
async def test_a_new_key_is_503_when_the_database_fails(lookup: FakeLookup) -> None:
    lookup.error = OSError("connection refused")
    with pytest.raises(ServiceUnavailableError) as e:
        await key_store(lookup).find(TEST_KEY)
    assert (e.value.status_code, e.value.code) == (503, "auth_unavailable")


@pytest.mark.anyio
async def test_a_slow_database_times_out(lookup: FakeLookup) -> None:
    lookup.release = anyio.Event()  # never set
    keys_ = store.KeyStore(lookup, ttl_s=30, timeout_s=0.01)
    with anyio.fail_after(1), pytest.raises(ServiceUnavailableError):
        await keys_.find(TEST_KEY)


@pytest.mark.anyio
async def test_concurrent_lookups_of_one_key_share_a_query(lookup: FakeLookup) -> None:
    keys_ = key_store(lookup)
    lookup.release = anyio.Event()
    found: list[AppKey | None] = []

    async def find() -> None:
        found.append(await keys_.find(TEST_KEY))

    async with anyio.create_task_group() as tg:
        for _ in range(5):
            tg.start_soon(find)
        await anyio.wait_all_tasks_blocked()
        lookup.release.set()
    assert found == [TEST_CALLER] * 5
    assert lookup.calls == 1


@pytest.mark.anyio
async def test_a_caller_that_leaves_doesnt_cancel_a_shared_lookup(lookup: FakeLookup) -> None:
    keys_ = key_store(lookup)
    lookup.release = anyio.Event()
    leaver = asyncio.create_task(keys_.find(TEST_KEY))
    stayer = asyncio.create_task(keys_.find(TEST_KEY))
    await anyio.wait_all_tasks_blocked()
    leaver.cancel()  # the client disconnected
    lookup.release.set()
    assert await stayer == TEST_CALLER


# --- HTTP --------------------------------------------------------------------------------


@pytest.fixture
def lookup_app(lookup: FakeLookup) -> TestClient:
    return TestClient(gateway_app(FakeProvider(), key_store(lookup)))


@pytest.mark.parametrize("header", [None, "Basic dXNlcjpwdw==", "Bearer"])
def test_a_missing_key_is_401(lookup_app: TestClient, header: str | None) -> None:
    headers = {} if header is None else {"Authorization": header}
    response = lookup_app.post("/v1/chat/completions", json=BODY, headers=headers)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "missing_api_key"
    assert response.headers["www-authenticate"] == "Bearer"


def test_a_foreign_key_is_401_without_a_lookup(lookup_app: TestClient, lookup: FakeLookup) -> None:
    response = lookup_app.post(
        "/v1/chat/completions", json=BODY, headers={"Authorization": "Bearer sk-proj-abc"}
    )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"
    assert "gwk_" in response.json()["error"]["message"]
    assert lookup.calls == 0


def test_the_sdk_raises_authentication_error_for_an_unknown_key(lookup_app: TestClient) -> None:
    sdk = OpenAI(
        base_url="http://testserver/v1", api_key=UNKNOWN_KEY, http_client=lookup_app, max_retries=0
    )
    with pytest.raises(openai.AuthenticationError) as e:
        sdk.embeddings.create(model="nomic-embed-text", input="hi", extra_body=BODY["gateway"])
    assert e.value.code == "invalid_api_key"


def test_a_database_failure_is_503_not_401(lookup_app: TestClient, lookup: FakeLookup) -> None:
    lookup.error = OSError("connection refused")
    response = lookup_app.post("/v1/chat/completions", json=BODY, headers=AUTH_HEADER)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "auth_unavailable"


def test_auth_is_checked_before_the_body(lookup_app: TestClient) -> None:
    response = lookup_app.post("/v1/chat/completions", json={"model": "standard"})
    assert response.status_code == 401

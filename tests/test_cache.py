"""The response cache: what a key holds, which requests are cached, and the pipeline with an
in-memory store (MemoryStore) and embedder (FakeEmbedder). test_cache_store.py runs the Redis
store and the real embedder."""

import json
from collections.abc import Mapping
from typing import Any
from uuid import UUID

import httpx2
import pytest
from fastapi import FastAPI
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client import REGISTRY
from structlog.testing import capture_logs

from llm_gateway.auth import keys
from llm_gateway.auth.keys import AppKey
from llm_gateway.cache import match
from llm_gateway.cache.keys import Fingerprint, fingerprint
from llm_gateway.cache.policy import DEFAULT_POLICY, CachePolicy
from llm_gateway.cache.store import CacheUnavailable
from llm_gateway.limits.budget import Budgets
from llm_gateway.limits.ledger import UsageLedger
from llm_gateway.observability.timeline import Timeline
from llm_gateway.pipeline import chat
from llm_gateway.pipeline.cache import Cache
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.providers.base import UpstreamError
from llm_gateway.routing.catalog import Catalog
from tests.fakes import (
    TEST_KEY,
    FakeEmbedder,
    FakeLookup,
    FakeProvider,
    MemoryStore,
    admission,
    chat_request,
    fake_router,
    gateway_app,
    idle_ledger,
    key_store,
    unreachable_budgets,
)
from tests.test_retry import CATALOG, A, B

pytestmark = pytest.mark.anyio

QUESTION = "How do I reset my password?"
SEMANTIC = CachePolicy("semantic", similarity=0.9)

# ---------------------------------------------------------------- keys


def fp(
    policy: CachePolicy = DEFAULT_POLICY,
    *,
    app: str = "app",
    feature: str = "faq",
    user: str = "u1",
    model: str = "llama3.2",
    **fields: Any,
) -> Fingerprint:
    return fingerprint(app, feature, user, policy, chat_request(**fields), model)


def test_the_key_leaves_out_what_doesnt_change_the_answer() -> None:
    base = fp(max_tokens=50)
    assert fp(max_tokens=50, stream=True, stream_options={"include_usage": True}) == base
    assert fp(max_completion_tokens=50) == base  # the same output cap
    assert fp(max_tokens=50, gateway={"user_id": "u1", "cache": "refresh"}) == base


@pytest.mark.parametrize(
    "change",
    [
        {"model": "gemma3:270m"},
        {"user": "u2"},
        {"app": "other-app"},
        {"feature": "draft"},
        {"temperature": 0.2},
        {"top_p": 0.5},
        {"seed": 7},
        {"stop": ["\n"]},
        {"max_tokens": 10},
        {"response_format": {"type": "json_object"}},
        {"messages": [{"role": "user", "content": "hello"}]},
    ],
)
def test_the_key_holds_what_changes_the_answer(change: dict[str, Any]) -> None:
    assert fp(**change).exact != fp().exact


def test_an_app_scoped_key_is_the_same_for_every_user() -> None:
    shared = CachePolicy(scope="app")
    assert fp(shared, user="u1") == fp(shared, user="u2")


def test_the_context_is_everything_but_the_last_message() -> None:
    system = {"role": "system", "content": "Be brief."}
    asked = fp(messages=[system, {"role": "user", "content": "a"}])
    other_question = fp(messages=[system, {"role": "user", "content": "b"}])
    other_system = fp(
        messages=[{**system, "content": "Be long."}, {"role": "user", "content": "a"}]
    )
    assert asked.context == other_question.context and asked.exact != other_question.exact
    assert asked.context != other_system.context


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("How do I reset my password?", "how can i reset my password", True),
        ("What is 15% of 200?", "What is 20% of 200?", False),
        ("What does section 12 say?", "What does section 13 say?", False),
        ("Pay 1,000 rupees", "Pay 1000 rupees", True),
        ("Is it safe to fly now?", "Is it not safe to fly now?", False),
        ("Why can't I log in?", "Why can’t I log in?", True),  # typographic apostrophe
        ("Why can't I log in?", "Why can I log in?", False),
    ],
)
def test_a_semantic_match_needs_the_same_numbers_and_negations(a: str, b: str, same: bool) -> None:
    assert match.same_specifics(a, b) is same


# ---------------------------------------------------------------- the pipeline


def rig(
    policies: Mapping[str, CachePolicy] | None = None,
    *,
    embedder: FakeEmbedder | None = None,
    catalog: Catalog | None = None,
    usage: UsageLedger | None = None,
    budgets: Budgets | None = None,
) -> tuple[FastAPI, FakeProvider, MemoryStore, Cache]:
    """An app whose cache is in memory. TEST_KEY's app has `policies`; a second key, BUDGETED,
    belongs to the same app but has a budget that can't be checked (Redis is unreachable)."""
    fake, store = FakeProvider(), MemoryStore()
    cache = Cache(store, embedder)
    caching = dict(policies or {})
    caller = AppKey(key_id=UUID(int=1), app_id="test-app", caching=caching)
    budgeted = AppKey(UUID(int=2), "test-app", budgets=budgets or Budgets(daily=10**9))
    lookup = FakeLookup({TEST_KEY: caller, BUDGETED: budgeted})
    app = gateway_app(
        fake,
        key_store(lookup),
        catalog=catalog,
        budgets=unreachable_budgets(),
        usage=usage,
        cache=cache,
    )
    return app, fake, store, cache


BUDGETED = keys.PREFIX + "b" * 43


def body(question: str = QUESTION, **fields: Any) -> dict[str, Any]:
    request = {
        "model": "standard",
        "messages": [{"role": "user", "content": question}],
        "temperature": 0,
        "gateway": {"user_id": "u1", "feature": "faq"},
    }
    return request | fields


async def post(app: FastAPI, cache: Cache, json_body: dict[str, Any], key: str = TEST_KEY):
    transport = httpx2.ASGITransport(app=app)
    headers = {"Authorization": f"Bearer {key}"}
    async with httpx2.AsyncClient(
        transport=transport, base_url="http://testserver", headers=headers
    ) as http:
        response = await http.post("/v1/chat/completions", json=json_body)
    await cache.drain()  # the answer is stored in the background
    return response


def events(response: httpx2.Response) -> list[Any]:
    data = [line.removeprefix("data: ") for line in response.text.split("\n") if line]
    return [item if item == "[DONE]" else json.loads(item) for item in data]


async def test_a_repeated_request_is_answered_from_the_cache() -> None:
    app, fake, store, cache = rig()
    first = await post(app, cache, body())
    second = await post(app, cache, body())

    assert fake.models == ["llama3.2"]  # one model call
    assert first.headers["x-gateway-cache"] == "miss" and "age" not in first.headers
    assert second.headers["x-gateway-cache"] == "exact_hit" and second.headers["age"] == "0"
    a, b = first.json(), second.json()
    assert b["choices"] == a["choices"] and b["usage"] == a["usage"]
    assert b["model"] == "llama3.2"
    assert b["id"] == f"chatcmpl-{second.headers['x-request-id']}"  # this request's own id
    [(entry, ttl, _)] = store.entries.values()
    assert entry.source == first.headers["x-request-id"] and ttl == DEFAULT_POLICY.ttl_s
    assert (entry.prompt_tokens, entry.completion_tokens, entry.cost) == (5, 2, 420)


@pytest.mark.parametrize(
    ("fields", "policy", "result"),
    [
        ({"temperature": None}, DEFAULT_POLICY, "temperature"),  # the provider's default
        ({"temperature": 0.9}, DEFAULT_POLICY, "temperature"),
        ({"tools": [{"type": "function", "function": {"name": "f"}}]}, DEFAULT_POLICY, "tools"),
        (
            {"gateway": {"user_id": "u1", "feature": "faq", "cache": "off"}},
            DEFAULT_POLICY,
            "bypass",
        ),
        ({}, CachePolicy("off"), "off"),
    ],
)
async def test_requests_that_are_not_cached(
    fields: dict[str, Any], policy: CachePolicy, result: str
) -> None:
    app, fake, store, cache = rig({"faq": policy})
    request = {k: v for k, v in (body() | fields).items() if v is not None}
    for _ in range(2):
        response = await post(app, cache, request)
        assert response.headers["x-gateway-cache"] == result
    assert len(fake.models) == 2 and store.entries == {}


async def test_a_fixed_seed_makes_a_request_cacheable() -> None:
    app, fake, _, cache = rig()
    request = {k: v for k, v in body(seed=42).items() if k != "temperature"}
    await post(app, cache, request)
    assert (await post(app, cache, request)).headers["x-gateway-cache"] == "exact_hit"
    assert len(fake.models) == 1


async def test_refresh_skips_the_cached_answer_and_replaces_it() -> None:
    app, fake, store, cache = rig()
    first = await post(app, cache, body())
    refresh = body(gateway={"user_id": "u1", "feature": "faq", "cache": "refresh"})
    second = await post(app, cache, refresh)
    assert second.headers["x-gateway-cache"] == "refresh" and len(fake.models) == 2
    [(entry, _, _)] = store.entries.values()
    assert entry.source == second.headers["x-request-id"] != first.headers["x-request-id"]


async def test_users_get_only_their_own_answers_unless_the_feature_shares() -> None:
    other_user = body(gateway={"user_id": "u2", "feature": "faq"})
    app, _, _, cache = rig()
    await post(app, cache, body())
    assert (await post(app, cache, other_user)).headers["x-gateway-cache"] == "miss"

    app, _, _, cache = rig({"faq": CachePolicy(scope="app")})
    await post(app, cache, body())
    assert (await post(app, cache, other_user)).headers["x-gateway-cache"] == "exact_hit"


@pytest.mark.parametrize("include_usage", [False, True])
async def test_a_streamed_answer_is_stored_and_replayed(include_usage: bool) -> None:
    app, fake, _, cache = rig()
    streamed = body(stream=True, stream_options={"include_usage": include_usage})
    await post(app, cache, streamed)
    replay = await post(app, cache, streamed)

    assert replay.headers["x-gateway-cache"] == "exact_hit" and len(fake.models) == 1
    assert replay.headers["content-type"].startswith("text/event-stream")
    chunks = events(replay)
    assert chunks[-1] == "[DONE]"
    content = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks[:2])
    assert content == "Hello there"
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[1]["choices"][0]["finish_reason"] == "stop"
    assert {c["id"] for c in chunks[:-1]} == {f"chatcmpl-{replay.headers['x-request-id']}"}
    if include_usage:
        assert chunks[2]["choices"] == [] and chunks[2]["usage"]["total_tokens"] == 7
    assert len(chunks) == (4 if include_usage else 3)
    # Streaming isn't part of the key: the same request without it gets the same answer.
    plain = await post(app, cache, body())
    assert plain.json()["choices"][0]["message"]["content"] == "Hello there"


@pytest.mark.parametrize("read", [1, 3])  # after the first chunk; after the finish chunk
async def test_an_interrupted_stream_is_not_stored(read: int) -> None:
    """Even with the whole text, the usage chunk never came: the entry's cost would be wrong."""
    store = MemoryStore()
    cache = Cache(store, None)
    ctx = RequestContext("rid", Timeline(), "chat", "standard", "test-app", "u1", "faq")
    req = chat_request(stream=True, temperature=0)
    events_ = await chat.open_stream(ctx, req, fake_router(FakeProvider()), admission(), cache)
    for _ in range(read):
        await anext(events_)
    await events_.aclose()  # the client left
    await cache.drain()
    assert ctx.cache == "miss" and store.entries == {}


@pytest.mark.parametrize("stream", [False, True])
async def test_an_answer_cut_short_is_not_stored(stream: bool) -> None:
    app, fake, store, cache = rig()
    fake.finish_reason = "length"
    await post(app, cache, body(stream=stream))
    assert store.entries == {}


async def test_a_hit_needs_no_budget_check() -> None:
    """The second key's app has a budget, and Redis is down: budgets fail closed."""
    app, _, _, cache = rig()
    assert (await post(app, cache, body(), key=BUDGETED)).status_code == 503
    await post(app, cache, body())  # stored by the key without a budget
    response = await post(app, cache, body(), key=BUDGETED)
    assert response.status_code == 200 and response.headers["x-gateway-cache"] == "exact_hit"


async def test_a_hit_is_counted_on_the_ledger_as_saved_money() -> None:
    usage = idle_ledger()
    app, _, _, cache = rig(usage=usage)
    await post(app, cache, body())
    await post(app, cache, body())
    [(key, sums)] = usage.unwritten().items()
    assert key[1:] == ("test-app", "faq", "ollama", "llama3.2")
    assert sums == (1, 5, 2, 420, 1, 420)  # one model call, one hit that saved its cost


async def test_a_fallback_answer_is_filed_under_the_model_that_wrote_it() -> None:
    app, fake, _, cache = rig(catalog=CATALOG)
    fake.failures[A] = [UpstreamError("ollama", "bad_request", "no")]  # falls back at once
    await post(app, cache, body())
    assert fake.models == [A, B]
    # Asked for the tier again, A answers: B's answer isn't served for it.
    assert (await post(app, cache, body())).headers["x-gateway-cache"] == "miss"
    # Asked for B by name, it is.
    assert (await post(app, cache, body(model=B))).headers["x-gateway-cache"] == "exact_hit"
    assert fake.models == [A, B, A]


async def test_the_cache_fails_open() -> None:
    app, fake, store, cache = rig()
    store.error = CacheUnavailable("down")
    response = await post(app, cache, body())
    assert response.status_code == 200 and response.headers["x-gateway-cache"] == "unavailable"
    assert fake.models == ["llama3.2"]


# ---------------------------------------------------------------- semantic matching

RESET = (1.0, 0.0)
RESET_CLOSE = (0.95, 0.31)  # similarity 0.95
RESET_FAR = (0.8, 0.6)  # similarity 0.8


async def semantic_hit(
    question: str, vectors: Mapping[str, tuple[float, ...]], logs: list[Any] | None = None
) -> httpx2.Response:
    """The response to `question`, after QUESTION's answer was stored."""
    app, _, _, cache = rig({"faq": SEMANTIC}, embedder=FakeEmbedder(vectors))
    await post(app, cache, body())
    with capture_logs() as captured:  # after the app: creating it resets logging
        response = await post(app, cache, body(question))
    if logs is not None:
        logs.extend(captured)
    return response


async def test_a_close_enough_question_gets_the_stored_answer() -> None:
    close = "How can I reset my password?"
    logs: list[Any] = []
    response = await semantic_hit(close, {QUESTION: RESET, close: RESET_CLOSE}, logs)
    assert response.headers["x-gateway-cache"] == "semantic_hit"
    assert response.json()["choices"][0]["message"]["content"] == "Hello there"
    line = [log for log in logs if log["event"] == "request"][-1]
    assert line["cache_semantic"] == "searched"
    assert line["cache_similarity"] == pytest.approx(0.95, abs=0.01)


async def test_a_question_below_the_threshold_is_a_miss() -> None:
    far = "How do I change my password?"
    response = await semantic_hit(far, {QUESTION: RESET, far: RESET_FAR})
    assert response.headers["x-gateway-cache"] == "miss"


async def test_a_close_question_with_other_numbers_is_a_miss() -> None:
    q1, q2 = "What is 15% of 200?", "What is 20% of 200?"
    app, _, _, cache = rig({"faq": SEMANTIC}, embedder=FakeEmbedder({q1: RESET, q2: RESET}))
    await post(app, cache, body(q1))
    response = await post(app, cache, body(q2))
    assert response.headers["x-gateway-cache"] == "miss"


async def test_questions_in_other_conversations_never_match() -> None:
    other = "How can I reset my password?"
    app, _, _, cache = rig(
        {"faq": SEMANTIC}, embedder=FakeEmbedder({QUESTION: RESET, other: RESET})
    )
    await post(app, cache, body())
    with_system = body(
        messages=[{"role": "system", "content": "Be brief."}, {"role": "user", "content": other}]
    )
    assert (await post(app, cache, with_system)).headers["x-gateway-cache"] == "miss"


async def test_an_exact_hit_needs_no_embedding() -> None:
    embedder = FakeEmbedder()
    app, _, _, cache = rig({"faq": SEMANTIC}, embedder=embedder)
    await post(app, cache, body())
    assert (await post(app, cache, body())).headers["x-gateway-cache"] == "exact_hit"
    assert embedder.texts == [QUESTION]  # the miss's search; the store reused its vector


@pytest.mark.parametrize(
    ("setup", "question", "semantic"),
    [
        ({}, "x" * 201, "too_long"),
        ({"busy": True}, QUESTION, "shed"),
        ({"error": RuntimeError("onnx")}, QUESTION, "failed"),
    ],
)
async def test_without_a_vector_the_request_is_still_matched_exactly(
    setup: dict[str, Any], question: str, semantic: str
) -> None:
    embedder = FakeEmbedder()
    app, fake, _, cache = rig({"faq": SEMANTIC}, embedder=embedder)
    for name, value in setup.items():
        setattr(embedder, name, value)
    with capture_logs() as logs:
        await post(app, cache, body(question))
        response = await post(app, cache, body(question))
    assert response.headers["x-gateway-cache"] == "exact_hit" and len(fake.models) == 1
    first = next(log for log in logs if log["event"] == "request")
    assert first["cache_semantic"] == semantic


async def test_without_an_embedder_a_semantic_feature_matches_exactly() -> None:
    app, _, _, cache = rig({"faq": SEMANTIC})
    with capture_logs() as logs:
        await post(app, cache, body())
        assert (await post(app, cache, body())).headers["x-gateway-cache"] == "exact_hit"
    assert {log["cache_semantic"] for log in logs if log["event"] == "request"} == {"no_embedder"}


async def test_only_the_users_own_last_message_is_matched_on_meaning() -> None:
    embedder = FakeEmbedder()
    app, _, _, cache = rig({"faq": SEMANTIC}, embedder=embedder)
    prefill = [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": "Sure"}]
    await post(app, cache, body(messages=prefill))
    assert embedder.texts == []


# ---------------------------------------------------------------- telemetry


def sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


async def test_a_hit_is_logged_metered_and_traced(spans: InMemorySpanExporter) -> None:
    app, _, _, cache = rig()
    labels = {"app": "test-app", "feature": "faq"}
    hits = sample("gateway_cache_requests_total", **labels, result="exact_hit")
    saved = sample("gateway_cache_saved_usd_total", **labels, provider="ollama", model="llama3.2")
    overhead = sample(
        "gateway_overhead_seconds_count", endpoint="chat", stream="false", cache="hit"
    )
    first = await post(app, cache, body())
    with capture_logs() as logs:
        await post(app, cache, body())

    [line] = [log for log in logs if log["event"] == "request"]
    assert (line["cache"], line["cache_source"]) == ("exact_hit", first.headers["x-request-id"])
    assert (line["model"], line["cost_usd"], line["saved_usd"]) == ("llama3.2", 0.0, 4.2e-07)
    assert line["overhead_ms"] <= line["duration_ms"] and "upstream_ms" not in line
    assert sample("gateway_cache_requests_total", **labels, result="exact_hit") == hits + 1
    assert sample(
        "gateway_cache_saved_usd_total", **labels, provider="ollama", model="llama3.2"
    ) == pytest.approx(saved + 4.2e-07)
    assert (
        sample("gateway_overhead_seconds_count", endpoint="chat", stream="false", cache="hit")
        == overhead + 1
    )
    root = [s for s in spans.get_finished_spans() if s.name.startswith("POST")][-1]
    assert root.attributes is not None and root.attributes["gateway.cache"] == "exact_hit"
    names = {s.name for s in spans.get_finished_spans() if s.parent == root.get_span_context()}
    assert "cache" in names and not any(n.startswith("chat ") for n in names)  # no model call


async def test_a_miss_counts_toward_the_miss_overhead() -> None:
    app, _, _, cache = rig()
    before = sample("gateway_overhead_seconds_count", endpoint="chat", stream="false", cache="miss")
    await post(app, cache, body())
    after = sample("gateway_overhead_seconds_count", endpoint="chat", stream="false", cache="miss")
    assert after == before + 1


async def test_semantic_searches_record_the_nearest_similarity() -> None:
    labels = {"app": "test-app", "feature": "faq", "result": "miss"}
    before = sample("gateway_cache_similarity_count", **labels)
    far = "How do I change my password?"
    await semantic_hit(far, {QUESTION: RESET, far: RESET_FAR})
    assert sample("gateway_cache_similarity_count", **labels) == before + 1

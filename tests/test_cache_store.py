"""The Redis cache store and the real embedder.

The store tests need TEST_REDIS_URL. RediSearch indexes database 0 only, so they use database
0 of that server, under a prefix of their own, and delete only what they wrote. The embedder
tests need the model in CACHE_EMBEDDER_DIR (`gateway-admin fetch-embedder`).
"""

import asyncio
import os
import uuid
from collections.abc import AsyncGenerator
from typing import Any, cast

import anyio
import numpy as np
import pytest
from redis.asyncio import Redis

from llm_gateway.cache.embedder import MAX_TOKENS, Embedder
from llm_gateway.cache.entry import Entry
from llm_gateway.cache.store import CacheStore, CacheUnavailable
from llm_gateway.config import get_settings
from llm_gateway.main import make_redis

pytestmark = pytest.mark.anyio

URL = os.environ.get("TEST_REDIS_URL")
needs_redis = pytest.mark.skipif(URL is None, reason="set TEST_REDIS_URL to run Redis tests")
MODEL_DIR = get_settings().cache_embedder_dir
needs_model = pytest.mark.skipif(
    not (MODEL_DIR / "model.onnx").is_file(), reason="run gateway-admin fetch-embedder"
)

ENTRY = Entry(
    content="Use the reset link.",
    provider="ollama",
    model="llama3.2",
    prompt_tokens=5,
    completion_tokens=4,
    cost=540,
    source="rid-1",
    created=1_700_000_000,
)


def unit(*values: float) -> bytes:
    vector = np.array(values, dtype=np.float32)
    return (vector / np.linalg.norm(vector)).astype(np.float32).tobytes()


@pytest.fixture
async def redis() -> AsyncGenerator[Redis]:
    assert URL is not None
    client = Redis.from_url(URL.rsplit("/", 1)[0] + "/0")
    yield client
    await client.aclose()


@pytest.fixture
async def store(redis: Redis) -> AsyncGenerator[CacheStore]:
    prefix = f"test-cache-{uuid.uuid4().hex[:8]}"
    store = CacheStore(redis, timeout_s=1, embedder="e3", dim=3, prefix=prefix)
    await store.ensure_index()
    yield store
    await redis.execute_command("FT.DROPINDEX", f"{prefix}-idx:e3")
    async for key in redis.scan_iter(match=f"{prefix}:*"):
        await redis.unlink(key)


@needs_redis
async def test_an_entry_comes_back_by_its_key_until_it_expires(
    store: CacheStore, redis: Redis
) -> None:
    key = store.key("app", "faq", "abc", semantic=False)
    assert await store.get(key) is None
    await store.put(key, ENTRY, 60)
    assert await store.get(key) == ENTRY
    assert 0 < await redis.pttl(key) <= 60_000


@needs_redis
async def test_the_search_finds_the_nearest_questions_in_the_same_context(
    store: CacheStore,
) -> None:
    def key(name: str) -> str:
        return store.key("app", "faq", name, semantic=True)

    await store.put(key("a"), ENTRY, 60, context="c1", vector=unit(1, 0, 0), text="reset?")
    far = ENTRY.model_copy(update={"source": "rid-2"})
    await store.put(key("b"), far, 60, context="c1", vector=unit(0, 1, 0), text="cancel?")
    await store.put(key("c"), ENTRY, 60, context="c2", vector=unit(1, 0, 0), text="other")
    await store.put(key("d"), ENTRY, 60, context="c1", text="no vector")  # exact key only
    await anyio.sleep(0.05)  # indexing is asynchronous

    found = await store.search("c1", unit(1, 0.1, 0), 3)
    assert [n.text for n in found] == ["reset?", "cancel?"]
    assert found[0].similarity == pytest.approx(0.995, abs=0.001) and found[0].entry == ENTRY
    assert found[1].entry.source == "rid-2"
    assert await store.search("c3", unit(1, 0, 0), 3) == []
    assert await store.get(key("d")) == ENTRY


@needs_redis
async def test_a_purge_deletes_only_that_apps_entries(store: CacheStore, redis: Redis) -> None:
    keys = {
        (app, feature, semantic): store.key(app, feature, "h", semantic=semantic)
        for app in ("app", "other")
        for feature in ("faq", "app")  # a feature named like an app: must not confuse the purge
        for semantic in (False, True)
    }
    for key in keys.values():
        await store.put(key, ENTRY, 60, context="c", vector=unit(1, 0, 0), text="q")
    assert await store.purge("app", "faq") == 2
    assert await store.purge("app") == 2
    left = {k for k, key in keys.items() if await redis.exists(key)}
    assert left == {k for k in keys if k[0] == "other"}


def test_an_embedder_name_cannot_hold_a_colon() -> None:
    with pytest.raises(ValueError, match="no ':'"):
        CacheStore(cast(Redis, None), timeout_s=1, embedder="m:app", dim=3)


@needs_redis
async def test_a_lost_index_is_recreated(store: CacheStore, redis: Redis, monkeypatch: Any) -> None:
    from llm_gateway.cache import store as store_module

    monkeypatch.setattr(store_module, "RECREATE_INDEX_EVERY_S", 0.0)
    key = store.key("app", "faq", "h", semantic=True)
    await store.put(key, ENTRY, 60, context="c", vector=unit(1, 0, 0), text="q")
    await redis.execute_command("FT.DROPINDEX", store._index)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(CacheUnavailable):
        await store.search("c", unit(1, 0, 0), 1)
    await anyio.sleep(0.05)  # the new index scans the existing keys
    assert [n.text for n in await store.search("c", unit(1, 0, 0), 1)] == ["q"]


@needs_redis
async def test_an_entry_in_another_shape_is_a_miss(store: CacheStore, redis: Redis) -> None:
    key = store.key("app", "faq", "h", semantic=False)
    await redis.hset(key, "entry", '{"content": "old shape"}')
    assert await store.get(key) is None


async def test_an_unreachable_redis_is_skipped_for_a_while() -> None:
    redis = make_redis(get_settings())  # conftest: nothing listens there
    store = CacheStore(redis, timeout_s=1)
    with pytest.raises(CacheUnavailable):
        await store.get("k")
    with pytest.raises(CacheUnavailable, match="skipped"):
        await store.get("k")
    await redis.aclose()


class HangingRedis:
    def __init__(self) -> None:
        self.calls = 0

    async def hget(self, *_: Any) -> None:
        self.calls += 1
        await anyio.sleep_forever()


async def test_a_timeout_fails_only_its_own_lookup() -> None:
    redis = HangingRedis()
    store = CacheStore(cast(Redis, redis), timeout_s=0.01)
    for _ in range(2):
        with pytest.raises(CacheUnavailable):
            await store.get("k")
    assert redis.calls == 2  # not skipped: a late reply isn't an outage


# ---------------------------------------------------------------- the embedder


@pytest.fixture(scope="module")
def embedder() -> Embedder:
    return Embedder(MODEL_DIR, workers=1)


def similarity(embedder: Embedder, a: str, b: str) -> float:
    va = np.frombuffer(embedder.embed_now(a), dtype=np.float32)
    vb = np.frombuffer(embedder.embed_now(b), dtype=np.float32)
    return float(va @ vb)


@needs_model
def test_paraphrases_are_closer_than_different_questions(embedder: Embedder) -> None:
    vector = np.frombuffer(embedder.embed_now("How do I reset my password?"), dtype=np.float32)
    assert vector.shape == (embedder.dim,) == (384,)
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-5)
    same = similarity(embedder, "How do I reset my password?", "How can I reset my password?")
    other = similarity(embedder, "How do I cancel my order?", "How do I track my order?")
    assert same > 0.95 > 0.7 > other


@needs_model
def test_texts_over_the_limit_are_not_embedded(embedder: Embedder) -> None:
    assert embedder.tokens("word " * (MAX_TOKENS - 2)) is not None
    assert embedder.tokens("word " * MAX_TOKENS) is None
    assert embedder.tokens("x" * 5000) is None  # not even tokenized


@needs_model
async def test_a_busy_embedder_sheds_new_calls(embedder: Embedder) -> None:
    ids = embedder.tokens("How do I reset my password?")
    assert ids is not None
    # One worker: one call runs, one waits, the third is shed.
    results = await asyncio.gather(*(embedder.embed(ids) for _ in range(3)))
    assert [r is None for r in results] == [False, False, True]
    assert results[0] == results[1] == embedder.embed_now("How do I reset my password?")


@needs_model
async def test_a_cancelled_call_counts_until_it_ends(embedder: Embedder) -> None:
    ids = embedder.tokens("How do I reset my password?")
    assert ids is not None
    task = asyncio.create_task(embedder.embed(ids))
    await asyncio.sleep(0)
    task.cancel()
    assert embedder._in_flight == 1  # pyright: ignore[reportPrivateUsage]
    pool = embedder._pool  # pyright: ignore[reportPrivateUsage]
    await asyncio.get_running_loop().run_in_executor(pool, lambda: None)  # after the call ends
    assert embedder._in_flight == 0  # pyright: ignore[reportPrivateUsage]

"""The request log: what it keeps of a request (masked), through the app; and against a real
Postgres (TEST_DATABASE_URL, tables recreated), how it writes, prunes and reads."""

import json
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import UUID, uuid4

import anyio
import anyio.lowlevel
import httpx2
import pytest
from prometheus_client import REGISTRY
from sqlalchemy import func, insert, select
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from llm_gateway.auth.keys import AppKey
from llm_gateway.cache.policy import CachePolicy
from llm_gateway.config import get_settings
from llm_gateway.db import apps, make_engine, metadata, request_log
from llm_gateway.guardrails.policy import GuardrailPolicy
from llm_gateway.observability import request_log as request_log_module
from llm_gateway.observability.exchange import Exchange
from llm_gateway.observability.request_log import RequestLog, find, recent
from llm_gateway.observability.timeline import Timeline
from llm_gateway.pipeline.cache import Cache
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.pipeline.output import Checks, StreamGuard
from llm_gateway.schemas.chat import (
    ChunkChoice,
    Delta,
    FunctionCall,
    FunctionCallDelta,
    ToolCall,
    ToolCallDelta,
)
from tests.fakes import TEST_KEY, FakeLookup, FakeProvider, MemoryStore, gateway_app, key_store

pytestmark = pytest.mark.anyio

USER_PHONE = "98765 43210"
LEAK = "+91 91234 56789"  # a number the model makes up
URL = os.environ.get("TEST_DATABASE_URL")
needs_postgres = pytest.mark.skipif(URL is None, reason="set TEST_DATABASE_URL")


class Rig:
    """An app whose TEST_KEY keeps its requests for `log_days`, with feature "support" under
    `guardrails` and `cache`, and a request log (on `engine`, or never written)."""

    def __init__(
        self,
        *,
        log_days: int | None = 7,
        guardrails: GuardrailPolicy | None = None,
        cache: CachePolicy | None = None,
        engine: AsyncEngine | None = None,
        max_pending: int = 100,
    ) -> None:
        self.fake = FakeProvider()
        caller = AppKey(
            key_id=UUID(int=1),
            app_id="test-app",
            guardrails={} if guardrails is None else {"support": guardrails},
            caching={} if cache is None else {"support": cache},
            log_days=log_days,
        )
        self.cache = Cache(MemoryStore(), None)
        keys = key_store(FakeLookup({TEST_KEY: caller}))
        self.app = gateway_app(self.fake, keys, cache=self.cache)
        self.log = RequestLog(engine or make_engine(get_settings()), max_pending=max_pending)
        self.app.state.request_log = self.log

    async def post(self, path: str = "/v1/chat/completions", **fields: Any) -> httpx2.Response:
        transport = httpx2.ASGITransport(app=self.app)
        headers = {"Authorization": f"Bearer {TEST_KEY}"}
        async with httpx2.AsyncClient(
            transport=transport, base_url="http://testserver", headers=headers
        ) as http:
            response = await http.post(path, json=body(**fields))
        await self.cache.drain()
        return response

    def rows(self) -> list[dict[str, Any]]:
        return self.log.pending()


def body(content: str = f"My number is {USER_PHONE}. Reply.", **fields: Any) -> dict[str, Any]:
    return {
        "model": "standard",
        "messages": [{"role": "user", "content": content}],
        "gateway": {"user_id": "u1", "feature": "support"},
    } | fields


def loads(text: str | None) -> Any:
    assert text is not None
    return json.loads(text)


# ---------------------------------------------------------------- what is kept


async def test_a_request_is_kept_as_the_model_got_it_and_the_answer_as_it_wrote_it() -> None:
    rig = Rig()
    rig.fake.pieces = ["Noted: [PHONE_1]"]
    response = await rig.post(temperature=0.2)
    assert response.json()["choices"][0]["message"]["content"] == f"Noted: {USER_PHONE}"

    [row] = rig.rows()
    assert row["id"] == UUID(hex=response.headers["x-request-id"])
    assert (row["app_id"], row["feature"], row["user_id"]) == ("test-app", "support", "u1")
    assert (row["requested_model"], row["provider"], row["model"]) == (
        "standard",
        "ollama",
        "llama3.2",
    )
    assert (row["status"], row["error_code"], row["stream"], row["flags"]) == (200, None, False, [])
    assert (row["prompt_tokens"], row["completion_tokens"], row["cost_nano_usd"]) == (5, 2, 420)
    assert loads(row["request"]) == {
        "model": "standard",
        "messages": [{"role": "user", "content": "My number is [PHONE_1]. Reply."}],
        "temperature": 0.2,
    }
    assert loads(row["answer"]) == {
        "content": "Noted: [PHONE_1]",
        "tool_calls": None,
        "finish_reason": "stop",
    }
    assert USER_PHONE not in row["request"] + row["answer"]


async def test_a_leak_the_feature_only_flags_is_redacted_in_the_log() -> None:
    rig = Rig()
    rig.fake.pieces = [f"Call {LEAK} today"]
    response = await rig.post()
    assert LEAK in response.json()["choices"][0]["message"]["content"]  # flag lets it through
    [row] = rig.rows()
    assert loads(row["answer"])["content"] == "Call [PHONE_REDACTED] today"
    assert row["flags"] == ["pii_leak"]


async def test_a_feature_that_doesnt_mask_is_masked_in_the_log() -> None:
    rig = Rig(guardrails=GuardrailPolicy(pii="off"))
    rig.fake.pieces = [f"Your number {USER_PHONE} is saved"]
    await rig.post()
    assert USER_PHONE in str(rig.fake.requests[-1].messages[0].content)  # the model needs it
    [row] = rig.rows()
    assert loads(row["request"])["messages"][0]["content"] == "My number is [PHONE_1]. Reply."
    assert loads(row["answer"])["content"] == "Your number [PHONE_REDACTED] is saved"


async def test_tool_calls_in_an_answer_are_kept_redacted() -> None:
    rig = Rig()
    arguments = f'{{"to": "{LEAK}"}}'
    rig.fake.tool_calls = [
        ToolCall(id="c1", type="function", function=FunctionCall(name="sms", arguments=arguments))
    ]
    await rig.post()
    [row] = rig.rows()
    [call] = loads(row["answer"])["tool_calls"]
    assert call["function"] == {"name": "sms", "arguments": '{"to": "[PHONE_REDACTED]"}'}


async def test_a_stream_is_kept_whole() -> None:
    rig = Rig()
    await rig.post(stream=True)
    [row] = rig.rows()
    assert row["stream"] is True
    assert loads(row["answer"]) == {
        "content": "Hello there",
        "tool_calls": None,
        "finish_reason": "stop",
    }
    assert "stream" not in loads(row["request"])


async def test_a_streams_tool_calls_are_joined_up() -> None:
    ctx = RequestContext("r", Timeline(), "chat", "standard", "a", "u", "f")
    guard = StreamGuard(ctx, Checks("off", frozenset(), None, reprompt=False), None)
    pieces = [
        ToolCallDelta(index=0, id="c1", type="function", function=FunctionCallDelta(name="sms")),
        ToolCallDelta(index=1, id="c2", function=FunctionCallDelta(name="log", arguments="{}")),
        ToolCallDelta(index=0, function=FunctionCallDelta(arguments='{"to": ')),
        ToolCallDelta(index=0, function=FunctionCallDelta(arguments='"x"}')),
    ]
    assert guard.tool_calls() is None
    for piece in pieces:
        guard(ctx, ChunkChoice(delta=Delta(tool_calls=[piece])))
    calls = guard.tool_calls()
    assert calls is not None
    assert [(c.id, c.function.name, c.function.arguments) for c in calls] == [
        ("c1", "sms", '{"to": "x"}'),
        ("c2", "log", "{}"),
    ]


async def test_a_cache_hit_is_kept_under_the_model_that_wrote_it() -> None:
    rig = Rig(cache=CachePolicy())
    await rig.post(temperature=0)
    await rig.post(temperature=0)
    first, hit = rig.rows()
    assert (first["cache"], hit["cache"]) == ("miss", "exact_hit")
    assert (hit["model"], hit["cost_nano_usd"], hit["prompt_tokens"]) == ("llama3.2", 0, None)
    assert loads(hit["answer"])["content"] == "Hello there"


async def test_a_streamed_cache_hit_is_kept_too() -> None:
    rig = Rig(cache=CachePolicy())
    await rig.post(temperature=0)
    await rig.post(temperature=0, stream=True)
    hit = rig.rows()[1]
    assert (hit["cache"], hit["stream"]) == ("exact_hit", True)
    assert loads(hit["answer"])["content"] == "Hello there"


async def test_a_refused_request_keeps_its_row_but_none_of_its_text() -> None:
    rig = Rig(guardrails=GuardrailPolicy(deny=("my number",)))
    response = await rig.post()
    assert response.status_code == 400
    [row] = rig.rows()
    assert (row["status"], row["error_code"]) == (400, "disallowed_request")
    assert (row["request"], row["answer"], row["model"]) == (None, None, None)


async def test_apps_without_a_request_log_and_embeddings_are_not_kept() -> None:
    off = Rig(log_days=None)
    await off.post()
    assert off.rows() == []
    rig = Rig()
    embedding = {"model": "nomic-embed-text", "input": "hi", "gateway": {"user_id": "u1"}}
    transport = httpx2.ASGITransport(app=rig.app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as http:
        headers = {"Authorization": f"Bearer {TEST_KEY}"}
        assert (await http.post("/v1/embeddings", json=embedding, headers=headers)).is_success
    assert rig.rows() == []


async def test_text_too_long_to_keep_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(request_log_module, "MAX_CONTENT_CHARS", 80)
    rig = Rig()
    await rig.post(content="x" * 100)
    [row] = rig.rows()
    assert row["request"] is None and row["answer"] is not None


async def test_a_nul_from_the_client_is_left_out_of_the_row() -> None:
    rig = Rig()
    await rig.post(gateway={"user_id": "u\x001", "feature": "support"})
    assert rig.rows()[0]["user_id"] == "u1"


async def test_rows_past_the_cap_are_dropped_and_counted() -> None:
    rig = Rig(max_pending=1)
    before = dropped("full")
    await rig.post()
    await rig.post()
    assert len(rig.rows()) == 1
    assert dropped("full") == before + 1


async def test_a_failed_write_keeps_the_newest_rows_up_to_the_cap() -> None:
    rig = Rig(max_pending=2)  # Postgres at the conftest URL: nothing listens
    for _ in range(2):
        await rig.post()
    first = rig.rows()[0]["id"]
    await rig.log.flush()
    assert len(rig.rows()) == 2  # kept for the next flush
    await rig.post()  # refused at the cap
    assert rig.rows()[0]["id"] == first


class StalledEngine:
    """An engine whose writes wait for `release`, then fail as if Postgres were down."""

    def __init__(self) -> None:
        self.release = anyio.Event()

    @asynccontextmanager
    async def begin(self) -> AsyncGenerator[None]:
        await self.release.wait()
        raise OSError("connection refused")
        yield


async def test_rows_that_arrive_during_a_failed_write_push_out_the_oldest() -> None:
    engine = StalledEngine()
    rig = Rig(engine=cast(AsyncEngine, engine), max_pending=2)
    await rig.post()
    oldest = rig.rows()[0]["id"]
    before = dropped("full")
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(rig.log.flush)  # takes the row, then waits
        await anyio.lowlevel.checkpoint()
        await rig.post()
        await rig.post()
        engine.release.set()
    ids = [row["id"] for row in rig.rows()]
    assert len(ids) == 2 and oldest not in ids
    assert dropped("full") == before + 1


def dropped(reason: str) -> float:
    return REGISTRY.get_sample_value("gateway_request_log_dropped_total", {"reason": reason}) or 0


# ---------------------------------------------------------------- Postgres


@pytest.fixture
async def engine() -> AsyncGenerator[AsyncEngine]:
    assert URL is not None
    engine = create_async_engine(URL)
    async with engine.begin() as conn:
        await conn.run_sync(metadata.drop_all)
        await conn.run_sync(metadata.create_all)
        await conn.execute(
            insert(apps), [{"id": "test-app", "log_days": 7}, {"id": "quiet", "log_days": None}]
        )
    yield engine
    await engine.dispose()


@needs_postgres
async def test_a_flush_writes_the_rows_and_writing_one_again_is_harmless(
    engine: AsyncEngine,
) -> None:
    rig = Rig(engine=engine)
    response = await rig.post()
    rows = rig.rows()
    await rig.log.flush()
    assert rig.rows() == []
    logged = await find(engine, UUID(hex=response.headers["x-request-id"]))
    assert logged is not None and logged.request is not None and "[PHONE_1]" in logged.request
    assert logged.flags == [] and logged.duration_ms > 0
    async with engine.begin() as conn:  # e.g. a retried batch whose commit had gone through
        await conn.execute(request_log_module._insert, rows)  # pyright: ignore[reportPrivateUsage]


@needs_postgres
async def test_a_batch_postgres_refuses_is_dropped_and_the_next_one_written(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = Rig(engine=engine)
    real = request_log_module.entry

    def poisoned(x: Exchange) -> dict[str, Any] | None:
        row = real(x)
        return None if row is None else row | {"feature": "bad\x00"}

    monkeypatch.setattr(request_log_module, "entry", poisoned)
    await rig.post()
    before = dropped("refused")
    await rig.log.flush()
    assert dropped("refused") == before + 1 and rig.rows() == []
    monkeypatch.setattr(request_log_module, "entry", real)
    await rig.post()
    await rig.log.flush()
    assert len(await recent(engine, "test-app")) == 1


async def insert_rows(engine: AsyncEngine, *rows: tuple[str, int, str | None]) -> list[UUID]:
    """(app, age in days, request) each; returns their ids."""
    now = datetime.now(UTC)
    values: list[dict[str, Any]] = [
        {
            "id": uuid4(),
            "app_id": app,
            "created_at": now - timedelta(days=age, minutes=i),
            "feature": "f" if i % 2 else "g",
            "user_id": f"u{i % 2}",
            "requested_model": "standard",
            "stream": False,
            "flags": [],
            "duration_ms": 1.0,
            "request": request,
        }
        for i, (app, age, request) in enumerate(rows)
    ]
    async with engine.begin() as conn:
        await conn.execute(insert(request_log), values)
    return [v["id"] for v in values]


@needs_postgres
async def test_pruning_keeps_each_apps_rows_for_its_days(engine: AsyncEngine) -> None:
    kept = await insert_rows(engine, ("test-app", 1, "{}"), ("test-app", 6, None))
    await insert_rows(engine, ("test-app", 8, "{}"), ("quiet", 0, "{}"), ("quiet", 3, "{}"))
    log = RequestLog(engine)
    assert await log.prune() == 3
    async with engine.connect() as conn:
        left = set((await conn.scalars(select(request_log.c.id))).all())
    assert left == set(kept)


@needs_postgres
async def test_pruning_deletes_in_batches(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(request_log_module, "PRUNE_BATCH", 2)
    await insert_rows(engine, *[("test-app", 9, None)] * 5)
    assert await RequestLog(engine).prune() == 5


@needs_postgres
async def test_one_process_prunes_at_a_time(engine: AsyncEngine) -> None:
    await insert_rows(engine, ("quiet", 1, None))
    async with engine.connect() as other:
        lock = request_log_module._PRUNE_LOCK  # pyright: ignore[reportPrivateUsage]
        assert await other.scalar(select(func.pg_try_advisory_lock(lock)))
        assert await RequestLog(engine).prune() is None
        await other.scalar(select(func.pg_advisory_unlock(lock)))
    assert await RequestLog(engine).prune() == 1


@needs_postgres
async def test_recent_rows_come_newest_first_filtered_and_paged(engine: AsyncEngine) -> None:
    ids = await insert_rows(
        engine,
        ("test-app", 0, "{}"),
        ("test-app", 0, None),
        ("test-app", 0, "{}"),
        ("quiet", 0, None),
    )
    rows = await recent(engine, "test-app", limit=2)
    assert [r["id"] for r in rows] == ids[:2]
    assert [r["replayable"] for r in rows] == [True, False]
    assert "request" not in rows[0]
    older = await recent(engine, "test-app", before=rows[-1]["created_at"])
    assert [r["id"] for r in older] == [ids[2]]
    assert [r["id"] for r in await recent(engine, "test-app", feature="g")] == [ids[0], ids[2]]
    assert [r["id"] for r in await recent(engine, "test-app", user_id="u1")] == [ids[1]]
    assert await find(engine, uuid4()) is None

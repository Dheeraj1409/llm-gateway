"""The admin service: its API and page. Auth, headers, the page and replay need no services; the
rest runs against a real Postgres (TEST_DATABASE_URL, tables recreated)."""

import json
import os
import re
from collections.abc import AsyncGenerator, Mapping
from dataclasses import asdict
from datetime import UTC, date, datetime
from typing import Any
from uuid import UUID, uuid4

import anyio
import httpx2
import pytest
from fastapi import FastAPI
from sqlalchemy import insert
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from structlog.testing import capture_logs

from llm_gateway.admin import auth as admin_auth
from llm_gateway.admin import queries as admin_queries
from llm_gateway.admin.app import STATIC, create_admin_app
from llm_gateway.admin.queries import AdminKey
from llm_gateway.admin.replay import replay
from llm_gateway.auth import keys, queries
from llm_gateway.config import get_settings
from llm_gateway.db import make_engine, metadata, request_log, usage_daily
from llm_gateway.errors import CircuitOpenError, ConflictError, NotFoundError
from llm_gateway.limits.ledger import REPLAY_FEATURE, UsageLedger
from llm_gateway.observability.request_log import Logged
from llm_gateway.observability.timeline import Timeline
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.providers.base import UpstreamError
from llm_gateway.routing.catalog import build_catalog
from llm_gateway.schemas.chat import FinishReason
from tests.fakes import FakeProvider, chat_request, fake_router, idle_ledger

pytestmark = pytest.mark.anyio

ADMIN_KEY = keys.ADMIN_PREFIX + "a" * 43
ADMIN = {"Authorization": f"Bearer {ADMIN_KEY}"}
LEAK = "+91 91234 56789"
URL = os.environ.get("TEST_DATABASE_URL")
needs_postgres = pytest.mark.skipif(URL is None, reason="set TEST_DATABASE_URL")


class FakeAdmins:
    def __init__(self, table: Mapping[str, AdminKey]) -> None:
        self.table = {keys.digest(secret): admin for secret, admin in table.items()}
        self.calls = 0

    async def __call__(self, digest: bytes) -> AdminKey | None:
        self.calls += 1
        return self.table.get(digest)


class FakePurge:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    async def purge(self, app_id: str, feature: str | None = None) -> int:
        self.calls.append((app_id, feature))
        return 3


def admin_app(
    engine: AsyncEngine | None = None,
    fake: FakeProvider | None = None,
    ledger: UsageLedger | None = None,
) -> FastAPI:
    """The admin app without its lifespan: ADMIN_KEY belongs to "ana"; Postgres is `engine`
    (by default the conftest URL, where nothing listens); the models are `fake`."""
    app = create_admin_app()
    app.state.db = engine or make_engine(get_settings())
    app.state.find_admin = FakeAdmins({ADMIN_KEY: AdminKey(UUID(int=7), "ana")})
    app.state.timezone = UTC
    app.state.catalog = build_catalog(get_settings())
    app.state.router = fake_router(fake or FakeProvider())
    app.state.ledger = ledger or idle_ledger()
    app.state.cache_store = FakePurge()
    return app


def client(app: FastAPI, headers: Mapping[str, str] = ADMIN) -> httpx2.AsyncClient:
    transport = httpx2.ASGITransport(app=app)
    return httpx2.AsyncClient(transport=transport, base_url="http://testserver", headers=headers)


# ---------------------------------------------------------------- auth, headers, the page


async def test_the_api_needs_an_admin_key() -> None:
    app = admin_app()
    admins: FakeAdmins = app.state.find_admin
    async with client(app, {}) as http:
        missing = await http.get("/api/me")
        assert missing.status_code == 401 and missing.headers["www-authenticate"] == "Bearer"
        assert missing.json()["error"]["code"] == "missing_api_key"
        app_key = await http.get(
            "/api/me", headers={"Authorization": f"Bearer {keys.PREFIX}{'a' * 43}"}
        )
        assert app_key.status_code == 401 and admins.calls == 0  # refused by its shape
        unknown = await http.get("/api/me", headers={"Authorization": f"Bearer {ADMIN_KEY[:-1]}b"})
        assert unknown.status_code == 401 and admins.calls == 1
        me = await http.get("/api/me", headers=ADMIN)
    assert me.json() == {"name": "ana", "applies_within_s": get_settings().auth_cache_ttl_s}


@pytest.mark.parametrize("path", ["/", "/static/admin.js", "/static/admin.css", "/api/me"])
async def test_every_response_carries_the_security_headers(path: str) -> None:
    async with client(admin_app(), {}) as http:
        response = await http.get(path)
    policy = response.headers["content-security-policy"]
    assert "default-src 'none'" in policy and "script-src 'self'" in policy
    assert "frame-ancestors 'none'" in policy
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "x-request-id" in response.headers


async def test_the_page_runs_no_inline_script_and_never_parses_html() -> None:
    page = (STATIC / "index.html").read_text()
    assert re.findall(r"<script[^>]*>", page) == ['<script src="/static/admin.js" defer>']
    assert not re.search(r"\son[a-z]+=", page)  # no inline handlers: the policy refuses them
    script = (STATIC / "admin.js").read_text()
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert sink not in script


async def test_the_api_has_no_unauthenticated_docs() -> None:
    async with client(admin_app(), {}) as http:
        for path in ("/docs", "/redoc", "/openapi.json"):
            assert (await http.get(path)).status_code == 404


async def test_postgres_down_is_a_503() -> None:
    async with client(admin_app()) as http:
        response = await http.get("/api/apps")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"


async def test_a_hung_postgres_is_a_503_not_a_hang(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(admin_auth, "LOOKUP_TIMEOUT_S", 0.01)
    app = admin_app()

    async def hang(digest: bytes) -> AdminKey | None:
        await anyio.sleep_forever()

    app.state.find_admin = hang
    async with client(app) as http:
        response = await http.get("/api/me")
    assert response.status_code == 503


async def test_models_name_what_rules_and_replays_can_use() -> None:
    async with client(admin_app()) as http:
        models = (await http.get("/api/models")).json()
    assert models["tiers"] == ["lite", "standard", "pro", "reasoning"]
    assert "llama3.2" in models["rule"] and "standard" in models["replay"]


# ---------------------------------------------------------------- replay


def logged(request: dict[str, Any] | None, **fields: Any) -> Logged:
    values: dict[str, Any] = {
        "id": uuid4(),
        "app_id": "blog-writer",
        "created_at": datetime.now(UTC),
        "feature": "summarize",
        "user_id": "u1",
        "requested_model": "lite",
        "provider": "ollama",
        "model": "gemma3:270m",
        "stream": True,
        "status": 200,
        "error_code": None,
        "cache": "miss",
        "flags": [],
        "prompt_tokens": 5,
        "completion_tokens": 2,
        "cost_nano_usd": 70,
        "duration_ms": 12.5,
        "request": None if request is None else json.dumps(request),
        "answer": None,
    }
    return Logged(**(values | fields))


MASKED = {"model": "lite", "messages": [{"role": "user", "content": "Call [PHONE_1] back."}]}


async def test_a_replay_sends_the_kept_request_to_the_model_and_charges_replay() -> None:
    fake = FakeProvider()
    fake.pieces = [f"Calling [PHONE_1] from {LEAK}"]
    ledger = idle_ledger()
    result = await replay(fake_router(fake), ledger, UTC, logged(MASKED), "standard")
    sent = fake.requests[-1]
    assert sent.messages[0].content == "Call [PHONE_1] back." and not sent.stream
    assert fake.models == ["llama3.2"]  # standard's model, not the rule's or the original's
    assert (result.provider, result.model, result.finish_reason) == ("ollama", "llama3.2", "stop")
    assert result.answer.content == "Calling [PHONE_1] from [PHONE_REDACTED]"
    assert (result.prompt_tokens, result.completion_tokens, result.cost_nano_usd) == (5, 2, 420)
    assert result.format_error is None
    [(day, app, feature, _, model)] = ledger.unwritten()
    assert (app, feature, model) == ("blog-writer", REPLAY_FEATURE, "llama3.2")
    assert day == datetime.now(UTC).date()


@pytest.mark.parametrize(
    ("answer", "finish", "error"),
    [
        ('{"a": 1}', "stop", None),
        ("not json", "stop", "invalid_json"),
        ("[1]", "stop", "not_object"),
        ("{", "length", None),
    ],
)
async def test_a_replay_checks_the_format_the_request_asked_for(
    answer: str, finish: FinishReason, error: str | None
) -> None:
    fake = FakeProvider()
    fake.pieces, fake.finish_reason = [answer], finish
    request = MASKED | {"response_format": {"type": "json_object"}}
    result = await replay(fake_router(fake), idle_ledger(), UTC, logged(request), "lite")
    assert result.format_error == error


async def test_a_request_that_wasnt_kept_or_no_longer_validates_cant_be_replayed() -> None:
    router, ledger = fake_router(FakeProvider()), idle_ledger()
    with pytest.raises(ConflictError, match="wasn't kept"):
        await replay(router, ledger, UTC, logged(None), "lite")
    with pytest.raises(ConflictError, match="no longer passes"):
        await replay(router, ledger, UTC, logged(MASKED | {"logprobs": True}), "lite")
    with pytest.raises(NotFoundError):
        await replay(router, ledger, UTC, logged(MASKED), "gpt-9")
    assert ledger.unwritten() == {}


async def test_a_replay_respects_open_circuits() -> None:
    router = fake_router(FakeProvider())
    ctx = RequestContext("r", Timeline(), "chat", "lite", "blog-writer", "u1", "f")
    circuit = router.chat(ctx, chat_request(model="lite")).routes[0].circuit
    for _ in range(5):
        permit = circuit.acquire()
        assert permit is not None
        circuit.failed(permit, UpstreamError("ollama", "server", "down"))
    with pytest.raises(CircuitOpenError):
        await replay(router, idle_ledger(), UTC, logged(MASKED), "lite")


# ---------------------------------------------------------------- against Postgres


@pytest.fixture
async def engine() -> AsyncGenerator[AsyncEngine]:
    assert URL is not None
    engine = create_async_engine(URL)
    async with engine.begin() as conn:
        await conn.run_sync(metadata.drop_all)
        await conn.run_sync(metadata.create_all)
    await queries.create_app(engine, "blog-writer")
    yield engine
    await engine.dispose()


@needs_postgres
async def test_apps_are_created_listed_and_changed(engine: AsyncEngine) -> None:
    async with client(admin_app(engine)) as http:
        created = await http.post("/api/apps", json={"id": "careerpilot"})
        assert created.status_code == 201 and created.json()["log_days"] is None
        again = await http.post("/api/apps", json={"id": "careerpilot"})
        assert again.status_code == 409 and "'careerpilot' already exists" in again.text
        assert (await http.post("/api/apps", json={"id": "Career Pilot"})).status_code == 400

        changes = {"rpm_limit": 600, "daily_budget_usd": "0.5", "log_days": 7}
        changed = (await http.patch("/api/apps/careerpilot", json=changes)).json()
        assert (changed["rpm_limit"], changed["daily_budget_usd"], changed["log_days"]) == (
            600,
            "0.5",
            7,
        )
        # Only the fields sent change; null removes.
        changed = (await http.patch("/api/apps/careerpilot", json={"rpm_limit": None})).json()
        assert (changed["rpm_limit"], changed["daily_budget_usd"]) == (None, "0.5")
        listed = (await http.get("/api/apps")).json()
    assert [a["id"] for a in listed] == ["blog-writer", "careerpilot"]
    assert listed[1]["monthly_budget_usd"] is None and listed[1]["active_keys"] == 0


@needs_postgres
@pytest.mark.parametrize(
    "changes",
    [
        {"daily_budget_usd": "0.0000001"},
        {"daily_budget_usd": 0},
        {"monthly_budget_usd": "1e10"},
        {"log_days": 31},
        {"log_days": 0},
        {"rpm_limit": 0},
        {"tpm_limit": 2**31},
        {"colour": "red"},
    ],
)
async def test_bad_settings_are_refused(engine: AsyncEngine, changes: dict[str, Any]) -> None:
    async with client(admin_app(engine)) as http:
        response = await http.patch("/api/apps/blog-writer", json=changes)
    assert response.status_code == 400, response.text


@needs_postgres
async def test_an_unknown_app_is_a_404(engine: AsyncEngine) -> None:
    async with client(admin_app(engine)) as http:
        for response in (
            await http.get("/api/apps/nope"),
            await http.patch("/api/apps/nope", json={"log_days": 1}),
            await http.post("/api/apps/nope/keys", json={"name": "prod"}),
            await http.put("/api/apps/nope/routing/f", json={"model": "lite"}),
            await http.put("/api/apps/nope/cache/f", json={"mode": "off"}),
        ):
            assert response.status_code == 404, response.text
            assert response.json()["error"]["code"] == "app_not_found"


@needs_postgres
async def test_keys_are_shown_once_and_revoked(engine: AsyncEngine) -> None:
    async with client(admin_app(engine)) as http:
        created = (await http.post("/api/apps/blog-writer/keys", json={"name": "prod"})).json()
        secret = created["key"]
        assert await queries.find_active_key(engine, keys.digest(secret)) is not None
        detail = (await http.get("/api/apps/blog-writer")).json()
        assert [k["prefix"] for k in detail["keys"]] == [secret[:12]]
        assert secret not in json.dumps(detail)
        revoked = await http.post(f"/api/keys/{created['id']}/revoke")
        assert revoked.status_code == 200
        assert (await http.post(f"/api/keys/{created['id']}/revoke")).status_code == 404
    assert await queries.find_active_key(engine, keys.digest(secret)) is None


@needs_postgres
async def test_rules_are_checked_set_shown_and_deleted(engine: AsyncEngine) -> None:
    async with client(admin_app(engine)) as http:
        rule = {"model": "lite", "experiment": {"model": "llama3.2", "percent": 10}}
        assert (await http.put("/api/apps/blog-writer/routing/summarize", json=rule)).is_success
        unknown = await http.put("/api/apps/blog-writer/routing/x", json={"model": "gpt-9"})
        assert unknown.status_code == 400 and unknown.json()["error"]["param"] == "model"
        bad = {"model": None, "experiment": {"model": "gpt-9", "percent": 5}}
        assert (await http.put("/api/apps/blog-writer/routing/x", json=bad)).status_code == 400
        assert (await http.put("/api/apps/blog-writer/routing/Bad", json=rule)).status_code == 400

        semantic: dict[str, Any] = {"mode": "semantic", "scope": "app"}
        assert (await http.put("/api/apps/blog-writer/cache/faq", json=semantic)).status_code == 400
        semantic["similarity"] = 0.93
        assert (await http.put("/api/apps/blog-writer/cache/faq", json=semantic)).is_success

        deny = {"deny": ["Salary  OF", "salary of", "competitor x"], "leaks": "redact"}
        saved = await http.put("/api/apps/blog-writer/guardrails/draft", json=deny)
        assert saved.json()["deny"] == ["salary of", "competitor x"]
        too_long = {"deny": ["x" * 201]}
        assert (
            await http.put("/api/apps/blog-writer/guardrails/d", json=too_long)
        ).status_code == 400

        detail = (await http.get("/api/apps/blog-writer")).json()
        assert detail["routing"] == {"summarize": rule}
        assert detail["cache"]["faq"]["similarity"] == 0.93
        assert detail["guardrails"]["draft"]["leaks"] == "redact"
        assert detail["features"] == ["draft", "faq", "summarize"]
        assert detail["defaults"]["cache"]["mode"] == "exact"

        for kind, feature in (("routing", "summarize"), ("cache", "faq"), ("guardrails", "draft")):
            deleted = await http.delete(f"/api/apps/blog-writer/{kind}/{feature}")
            assert deleted.status_code == 204
        detail = (await http.get("/api/apps/blog-writer")).json()
    assert (detail["routing"], detail["cache"], detail["guardrails"]) == ({}, {}, {})


@needs_postgres
async def test_purging_the_cache_names_the_app_and_feature(engine: AsyncEngine) -> None:
    app = admin_app(engine)
    async with client(app) as http:
        assert (await http.post("/api/apps/blog-writer/purge-cache", json={})).json() == {
            "deleted": 3
        }
        await http.post("/api/apps/blog-writer/purge-cache", json={"feature": "faq"})
    assert app.state.cache_store.calls == [("blog-writer", None), ("blog-writer", "faq")]


@needs_postgres
async def test_changes_are_logged_with_the_admins_name(engine: AsyncEngine) -> None:
    app = admin_app(engine)
    with capture_logs() as logs:
        async with client(app) as http:
            await http.patch("/api/apps/blog-writer", json={"daily_budget_usd": "2.5"})
            await http.put("/api/apps/blog-writer/routing/summarize", json={"model": "lite"})
    changes = [entry for entry in logs if entry["event"] == "admin.change"]
    assert [c["action"] for c in changes] == ["app_settings", "routing_rule"]
    assert changes[0]["changes"] == {"daily_budget_usd": "2.5"}
    assert changes[1]["now"] == {"model": "lite", "experiment": None}


async def spend_rows(engine: AsyncEngine, *rows: tuple[str, str, int]) -> None:
    today = datetime.now(UTC).date()
    values = [
        {
            "app_id": app,
            "day": today,
            "feature": feature,
            "provider": "ollama",
            "model": "llama3.2",
            "requests": 10,
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "cost_nano_usd": cost,
            "cache_hits": 2,
            "saved_nano_usd": 5,
        }
        for app, feature, cost in rows
    ]
    async with engine.begin() as conn:
        await conn.execute(insert(usage_daily), values)


@needs_postgres
async def test_spend_ranks_features_and_budgets_leave_replays_out(engine: AsyncEngine) -> None:
    await spend_rows(
        engine, ("blog-writer", "draft", 3000), ("blog-writer", REPLAY_FEATURE, 9000), ("x", "y", 1)
    )
    async with client(admin_app(engine)) as http:
        spend = (await http.get("/api/spend?days=1")).json()
        assert (await http.get("/api/spend?days=0")).status_code == 400
        [app] = (await http.get("/api/apps")).json()
        detail = (await http.get("/api/apps/blog-writer")).json()
    assert [(f["app_id"], f["feature"]) for f in spend["features"]] == [
        ("blog-writer", REPLAY_FEATURE),
        ("blog-writer", "draft"),
        ("x", "y"),
    ]
    assert spend["features"][1] == {
        "app_id": "blog-writer",
        "feature": "draft",
        "requests": 10,
        "cache_hits": 2,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "cost_usd": 3e-6,
        "saved_usd": 5e-9,
    }
    assert app["spent_today_usd"] == 3e-6 == detail["spent_month_usd"]
    assert detail["features"] == [REPLAY_FEATURE, "draft"]


@needs_postgres
async def test_logged_requests_are_listed_shown_and_replayed(engine: AsyncEngine) -> None:
    kept, refused = logged(MASKED, feature="support"), logged(None, status=400)
    async with engine.begin() as conn:
        await conn.execute(insert(request_log), [asdict(kept), asdict(refused)])
    fake = FakeProvider()
    ledger = UsageLedger(engine)
    async with client(admin_app(engine, fake, ledger)) as http:
        listed = (await http.get("/api/apps/blog-writer/requests")).json()
        assert {r["id"] for r in listed} == {str(kept.id), str(refused.id)}
        only = (await http.get("/api/apps/blog-writer/requests?feature=support")).json()
        assert [(r["id"], r["replayable"], r["cost_usd"]) for r in only] == [
            (str(kept.id), True, 7e-8)
        ]
        detail = (await http.get(f"/api/requests/{kept.id}")).json()
        assert detail["request"] == MASKED and detail["replayable"] is True
        replayed = await http.post(f"/api/requests/{kept.id}/replay", json={"model": "standard"})
        assert replayed.status_code == 200, replayed.text
        assert replayed.json()["answer"]["content"] == "Hello there"
        assert replayed.json()["cost_usd"] == 4.2e-7
        not_kept = await http.post(f"/api/requests/{refused.id}/replay", json={"model": "lite"})
        assert not_kept.status_code == 409
        missing = await http.get(f"/api/requests/{uuid4()}")
        assert missing.status_code == 404
    await ledger.flush()
    spent = await admin_queries.top_features(engine, date.today(), date.today())
    assert [(r["feature"], r["cost_nano_usd"]) for r in spent] == [(REPLAY_FEATURE, 420)]

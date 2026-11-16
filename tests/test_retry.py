"""Retries and fallback, through the real app: a fake provider serves a tier of two models,
model-a then model-b, and fails the calls each test asks it to."""

import asyncio
import json
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind
from prometheus_client import REGISTRY
from structlog.testing import capture_logs
from structlog.typing import EventDict

from llm_gateway.observability.timeline import Timeline
from llm_gateway.pipeline import chat, retry
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.providers.base import UpstreamError, UpstreamErrorKind
from llm_gateway.providers.registry import Providers
from llm_gateway.routing.catalog import Catalog, ChatModel, EmbeddingModel, Price
from llm_gateway.routing.circuit import Circuit, Circuits, Permit
from llm_gateway.routing.router import Router
from tests.fakes import (
    AUTH_HEADER,
    FakeProvider,
    admission,
    chat_request,
    gateway_app,
    unreachable_cache,
)

FREE = Price(0)
CATALOG = Catalog(
    chat=(ChatModel("model-a", "ollama", 4096, FREE), ChatModel("model-b", "ollama", 4096, FREE)),
    tiers={
        "lite": ("model-a",),
        "standard": ("model-a", "model-b"),
        "pro": ("model-a",),
        "reasoning": ("model-a",),
    },
    embedding=(EmbeddingModel("embed", "ollama", FREE),),
)
A, B = "model-a", "model-b"
CHAT = {
    "model": "standard",
    "messages": [{"role": "user", "content": "hi"}],
    "gateway": {"user_id": "u1"},
}
ONE_MODEL = CHAT | {"model": "lite"}


@pytest.fixture
def fake() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def http(fake: FakeProvider) -> TestClient:
    app = gateway_app(fake, catalog=CATALOG)
    return TestClient(app, headers=AUTH_HEADER, raise_server_exceptions=False)


def errors(kind: UpstreamErrorKind, times: int = 1) -> list[UpstreamError | None]:
    return [UpstreamError("ollama", kind, f"{kind} from the provider") for _ in range(times)]


def request_line(logs: list[EventDict]) -> EventDict:
    [line] = [entry for entry in logs if entry["event"] == "request"]
    return line


# Which model each attempt goes to


def test_a_dropped_connection_is_retried_twice_on_the_same_model(
    http: TestClient, fake: FakeProvider
) -> None:
    fake.failures = {A: errors("connection", 2)}
    assert http.post("/v1/chat/completions", json=CHAT).status_code == 200
    fake.failures = {A: errors("connection", 3)}
    assert http.post("/v1/chat/completions", json=CHAT).status_code == 200
    assert fake.models == [A, A, A] + [A, A, A, B]


def test_a_5xx_is_retried_twice_then_falls_back(http: TestClient, fake: FakeProvider) -> None:
    fake.failures = {A: errors("server", 3)}
    response = http.post("/v1/chat/completions", json=CHAT)
    assert (response.status_code, response.json()["model"]) == (200, B)
    assert fake.models == [A, A, A, B]


def test_an_unusable_reply_is_retried_once(http: TestClient, fake: FakeProvider) -> None:
    fake.failures = {A: errors("bad_response", 2)}
    assert http.post("/v1/chat/completions", json=CHAT).status_code == 200
    assert fake.models == [A, A, B]


@pytest.mark.parametrize("kind", ["timeout", "rate_limited", "auth", "not_found", "bad_request"])
def test_other_errors_fall_back_at_once(
    http: TestClient, fake: FakeProvider, kind: UpstreamErrorKind
) -> None:
    fake.failures = {A: errors(kind)}
    assert http.post("/v1/chat/completions", json=CHAT).status_code == 200
    assert fake.models == [A, B]


def test_the_client_gets_the_last_attempts_error(http: TestClient, fake: FakeProvider) -> None:
    fake.failures = {A: errors("server", 3), B: errors("timeout")}
    response = http.post("/v1/chat/completions", json=CHAT)
    assert (response.status_code, response.json()["error"]["code"]) == (504, "provider_timeout")
    assert fake.models == [A, A, A, B]


def test_a_model_that_keeps_failing_is_skipped(http: TestClient, fake: FakeProvider) -> None:
    fake.failures = {A: errors("server", 5)}
    http.post("/v1/chat/completions", json=CHAT)  # model-a fails 3 times, model-b answers
    http.post("/v1/chat/completions", json=CHAT)  # 2 more: model-a's circuit opens
    with capture_logs() as logs:
        assert http.post("/v1/chat/completions", json=CHAT).status_code == 200

    assert fake.models == [A, A, A, B, A, A, B, B]
    assert request_line(logs)["circuit_open"] == ["ollama/model-a"]


def test_a_success_in_between_keeps_the_model_in_rotation(
    http: TestClient, fake: FakeProvider
) -> None:
    fake.failures = {A: (errors("server", 2) + [None]) * 3}
    for _ in range(3):
        http.post("/v1/chat/completions", json=CHAT)
    assert fake.models == [A, A, A] * 3  # 6 failures, never 5 in a row


def test_no_back_off_once_the_model_is_out_of_rotation(
    http: TestClient, fake: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retry, "backoff_s", lambda retry: 0.05)  # pyright: ignore[reportUnknownLambdaType]
    fake.failures = {A: errors("server", 5)}
    http.post("/v1/chat/completions", json=CHAT)  # 3 failures
    with capture_logs() as logs:
        http.post("/v1/chat/completions", json=CHAT)  # the 5th opens the circuit

    line = request_line(logs)
    assert line["attempts"] == 3  # model-a twice, then model-b
    assert line["retry_wait_ms"] < 100  # one wait, not two
    assert "circuit_open" not in line  # model-a was tried, not skipped


def test_with_every_model_out_of_rotation_the_request_fails_fast(
    http: TestClient, fake: FakeProvider
) -> None:
    fake.failures = {A: errors("server", 5)}
    assert http.post("/v1/chat/completions", json=ONE_MODEL).status_code == 502
    assert http.post("/v1/chat/completions", json=ONE_MODEL).status_code == 502

    response = http.post("/v1/chat/completions", json=ONE_MODEL)
    assert (response.status_code, response.json()["error"]["code"]) == (503, "circuit_open")
    assert response.headers["retry-after"] == "10"
    assert len(fake.models) == 5  # the last request called nothing


# Streams and embeddings


def test_a_stream_falls_back_before_its_first_chunk(http: TestClient, fake: FakeProvider) -> None:
    fake.failures = {A: errors("timeout")}
    response = http.post("/v1/chat/completions", json=CHAT | {"stream": True})
    assert response.status_code == 200 and response.text.endswith("data: [DONE]\n\n")
    assert fake.models == [A, B]


def test_a_stream_is_never_retried_midway_but_its_failure_counts(
    http: TestClient, fake: FakeProvider
) -> None:
    fake.error, fake.fail_at = errors("connection")[0], 2
    for _ in range(5):
        response = http.post("/v1/chat/completions", json=CHAT | {"stream": True})
        assert '"code":"provider_error"' in response.text  # the error event
    fake.error = None
    http.post("/v1/chat/completions", json=CHAT)

    assert fake.models == [A] * 5 + [B]  # five mid-stream failures opened model-a's circuit


def test_embeddings_are_retried_but_never_fall_back(http: TestClient, fake: FakeProvider) -> None:
    body = {"model": "embed", "input": "hi", "gateway": {"user_id": "u1"}}
    fake.failures = {"embed": errors("server")}
    assert http.post("/v1/embeddings", json=body).status_code == 200
    fake.failures = {"embed": errors("timeout")}
    assert http.post("/v1/embeddings", json=body).status_code == 504
    assert fake.models == ["embed"] * 3


# What a retried request leaves behind


def test_a_retried_request_logs_each_attempt_and_its_wait(
    http: TestClient, fake: FakeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retry, "backoff_s", lambda retry: 0.05)  # pyright: ignore[reportUnknownLambdaType]
    fake.failures = {A: errors("server")}
    with capture_logs() as logs:
        http.post("/v1/chat/completions", json=CHAT)

    line = request_line(logs)
    assert (line["outcome"], line["upstream_error"], line["model"]) == ("ok", None, A)
    assert line["attempts"] == 2
    assert line["attempt_errors"] == ["ollama server: server from the provider"]
    assert line["retry_wait_ms"] >= 50
    assert line["overhead_ms"] < 50  # the back-off isn't gateway overhead
    parts = [line[k] for k in ("read_body_ms", "upstream_ms", "retry_wait_ms", "overhead_ms")]
    assert sum(parts) == pytest.approx(line["duration_ms"], abs=0.05)


def test_each_attempt_is_counted_and_traced(
    http: TestClient, fake: FakeProvider, spans: InMemorySpanExporter
) -> None:
    def attempts(outcome: str) -> float:
        labels = {"endpoint": "chat", "provider": "ollama", "model": A, "outcome": outcome}
        return REGISTRY.get_sample_value("gateway_llm_attempts_total", labels) or 0.0

    failed, ok = attempts("server"), attempts("ok")
    fake.failures = {A: errors("server")}
    http.post("/v1/chat/completions", json=CHAT)

    assert (attempts("server"), attempts("ok")) == (failed + 1, ok + 1)
    calls = [s for s in spans.get_finished_spans() if s.kind == SpanKind.CLIENT]
    assert [s.name for s in calls] == [f"chat {A}", f"chat {A}"]
    first, last = (dict(s.attributes or {}) for s in calls)
    assert first["error.type"] == "server" and "gen_ai.usage.input_tokens" not in first
    assert last["gateway.outcome"] == "ok" and last["gen_ai.usage.input_tokens"] == 5
    names = [s.name for s in spans.get_finished_spans()]
    assert "retry_wait" in names


# The loop itself


def test_the_back_off_is_exponential_with_full_jitter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retry, "BACKOFF_S", 0.5)
    first = [retry.backoff_s(1) for _ in range(1000)]
    second = [retry.backoff_s(2) for _ in range(1000)]
    assert 0 <= min(first) and max(first) <= 0.5
    assert max(second) <= 1.0 and max(second) > 0.5  # P(fail) = 2**-1000


@dataclass(frozen=True)
class _Route:
    circuit: Circuit


@pytest.mark.anyio
async def test_a_trial_call_whose_client_left_frees_the_slot() -> None:
    clock = [0.0]
    circuit = Circuits(clock=lambda: clock[0]).get("p", "m")
    circuit.opened_elsewhere(10)
    clock[0] = 10  # half-open
    ctx = RequestContext("rid", Timeline(), "chat", "standard", "app", "u1", "default")

    async def leave(route: _Route, permit: Permit) -> None:
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await retry.with_fallback(ctx, [_Route(circuit)], leave)
    assert circuit.acquire() == "trial"


@pytest.mark.anyio
async def test_a_trial_stream_holds_its_slot_until_the_client_leaves() -> None:
    clock = [0.0]
    fake, circuits = FakeProvider(), Circuits(clock=lambda: clock[0])
    router = Router(CATALOG, Providers(chat={"ollama": fake}, embedding={}), circuits)
    circuit = circuits.get("ollama", A)
    circuit.opened_elsewhere(10)
    clock[0] = 10
    ctx = RequestContext("rid", Timeline(), "chat", "standard", "app", "u1", "default")
    req = chat_request(stream=True)

    events = await chat.open_stream(ctx, req, router, admission(), unreachable_cache())
    await anext(events)
    assert circuit.acquire() is None  # the trial is this stream, still going
    await events.aclose()  # the client left
    assert circuit.acquire() == "trial"


def test_upstream_details_never_reach_the_client(http: TestClient, fake: FakeProvider) -> None:
    fake.failures = {A: errors("server", 3), B: errors("server", 3)}
    response = http.post("/v1/chat/completions", json=CHAT)
    assert response.status_code == 502
    assert "from the provider" not in json.dumps(response.json())

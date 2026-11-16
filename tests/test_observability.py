"""What a request leaves behind once it ends: one log line, metrics, and a trace."""

import json
from collections.abc import AsyncGenerator

import anyio
import pytest
from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode, format_trace_id
from prometheus_client import REGISTRY
from starlette.background import BackgroundTask
from starlette.types import Message
from structlog.contextvars import merge_contextvars
from structlog.testing import capture_logs
from structlog.typing import EventDict

from llm_gateway.observability import metrics
from llm_gateway.observability.middleware import ObservabilityMiddleware
from llm_gateway.observability.timeline import Step, Timeline
from llm_gateway.observability.tracing import parse_headers
from llm_gateway.providers.base import UpstreamError
from tests.fakes import AUTH_HEADER, FakeProvider, gateway_app
from tests.test_streaming import http_scope

CHAT = {
    "model": "standard",
    "messages": [{"role": "user", "content": "hi"}],
    "gateway": {"user_id": "u1", "feature": "match"},
}
LLM_LABELS = {"endpoint": "chat", "app": "test-app", "feature": "match", "provider": "ollama"}


@pytest.fixture
def fake() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def http(fake: FakeProvider) -> TestClient:
    return TestClient(gateway_app(fake), headers=AUTH_HEADER, raise_server_exceptions=False)


def request_lines(logs: list[EventDict]) -> list[EventDict]:
    return [entry for entry in logs if entry["event"] == "request"]


def sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def by_name(spans: InMemorySpanExporter) -> dict[str, ReadableSpan]:
    return {span.name: span for span in spans.get_finished_spans()}


# The log line


def test_a_request_logs_one_line_with_its_model_call(http: TestClient) -> None:
    with capture_logs(processors=[merge_contextvars]) as logs:
        response = http.post("/v1/chat/completions", json=CHAT)

    [line] = request_lines(logs)
    assert line["request_id"] == response.headers["x-request-id"]
    assert (line["app_id"], line["status"], line["provider"]) == ("test-app", 200, "ollama")
    assert (line["model"], line["outcome"], line["feature"]) == ("llama3.2", "ok", "match")
    assert (line["prompt_tokens"], line["completion_tokens"]) == (5, 2)
    assert line["route"] == "request" and "experiment" not in line
    parts = line["read_body_ms"] + line["upstream_ms"] + line["overhead_ms"]
    assert parts == pytest.approx(line["duration_ms"], abs=0.03)
    assert "ttft_ms" not in line


def test_a_stream_logs_its_time_to_first_token(http: TestClient) -> None:
    with capture_logs() as logs:
        http.post("/v1/chat/completions", json=CHAT | {"stream": True})

    [line] = request_lines(logs)
    assert line["outcome"] == "ok" and line["stream"] is True
    assert 0 < line["ttft_ms"] <= line["duration_ms"]


def test_a_rejected_request_logs_why(http: TestClient) -> None:
    with capture_logs() as logs:
        http.post("/v1/chat/completions", json=CHAT, headers={"Authorization": ""})

    [line] = request_lines(logs)
    assert (line["status"], line["error_code"]) == (401, "missing_api_key")
    assert "provider" not in line


def test_an_unrouted_request_logs_the_model_it_asked_for(http: TestClient) -> None:
    with capture_logs() as logs:
        http.post("/v1/chat/completions", json=CHAT | {"model": "gpt-9"})

    [line] = request_lines(logs)
    assert (line["error_code"], line["error_param"]) == ("model_not_found", "model")
    assert line["requested_model"] == "gpt-9" and "outcome" not in line


def test_an_upstream_failure_is_a_warning_with_the_provider_detail(
    http: TestClient, fake: FakeProvider
) -> None:
    fake.error = UpstreamError("ollama", "timeout", "read timed out")
    with capture_logs() as logs:
        http.post("/v1/chat/completions", json=CHAT)

    [line] = request_lines(logs)
    assert (line["log_level"], line["status"], line["outcome"]) == ("warning", 504, "error")
    assert line["upstream_error"] == "timeout"
    assert "read timed out" in line["upstream_detail"]


def test_probes_and_scrapes_are_not_logged(http: TestClient) -> None:
    with capture_logs() as logs:
        assert http.get("/health/live").status_code == 200
        assert http.get("/metrics").status_code == 200

    assert request_lines(logs) == []


def test_a_bug_is_a_500_with_a_request_id_logged_once(fake: FakeProvider) -> None:
    app = gateway_app(fake)

    @app.get("/bug")
    async def bug() -> None:
        raise RuntimeError("boom")

    with capture_logs(processors=[merge_contextvars]) as logs:
        response = TestClient(app, raise_server_exceptions=False).get("/bug")

    assert response.status_code == 500
    assert response.json()["error"]["type"] == "server_error"
    [crash] = [entry for entry in logs if entry["event"] == "unhandled_error"]
    assert crash["request_id"] == response.headers["x-request-id"]
    [line] = request_lines(logs)
    assert (line["status"], line["error_type"]) == (500, "server_error")


@pytest.mark.anyio
async def test_a_bug_mid_response_is_left_to_the_server() -> None:
    """Once the 200 is out, only dropping the connection tells the client it failed."""

    async def broken() -> AsyncGenerator[bytes]:
        yield b"data: 1\n\n"
        raise RuntimeError("boom")

    app = FastAPI()
    app.add_middleware(ObservabilityMiddleware)
    app.get("/stream")(lambda: StreamingResponse(broken()))
    sent: list[Message] = []

    async def receive() -> Message:
        await anyio.sleep_forever()
        raise AssertionError("unreachable")

    async def send(message: Message) -> None:
        sent.append(message)

    scope = {**http_scope("/stream"), "method": "GET"}
    with capture_logs() as logs, pytest.raises(RuntimeError):
        await app(scope, receive, send)

    assert sent[0]["status"] == 200
    [line] = request_lines(logs)
    assert line["status"] == 200


def test_the_clock_stops_at_the_last_byte() -> None:
    """Work after the response is sent (here a background task) doesn't delay the client."""
    app = FastAPI()
    app.add_middleware(ObservabilityMiddleware)

    @app.get("/slow-cleanup")
    async def slow_cleanup() -> Response:
        return Response("ok", background=BackgroundTask(anyio.sleep, 0.05))

    with capture_logs() as logs:
        TestClient(app).get("/slow-cleanup")

    [line] = request_lines(logs)
    assert line["duration_ms"] < 50


# Metrics


def test_a_chat_request_updates_the_metrics(http: TestClient) -> None:
    labels = LLM_LABELS | {"model": "llama3.2"}
    token_labels = {k: v for k, v in labels.items() if k != "endpoint"} | {"type": "completion"}
    calls = sample("gateway_llm_requests_total", **labels, outcome="ok")
    tokens = sample("gateway_llm_tokens_total", **token_labels)
    overhead = sample(
        "gateway_overhead_seconds_count", endpoint="chat", stream="false", cache="none"
    )

    http.post("/v1/chat/completions", json=CHAT)

    assert sample("gateway_llm_requests_total", **labels, outcome="ok") == calls + 1
    assert sample("gateway_llm_tokens_total", **token_labels) == tokens + 2
    assert (
        sample("gateway_overhead_seconds_count", endpoint="chat", stream="false", cache="none")
        == overhead + 1
    )


def test_an_upstream_failure_counts_by_kind_and_stays_out_of_latency(
    http: TestClient, fake: FakeProvider
) -> None:
    labels = LLM_LABELS | {"model": "llama3.2"}
    fake.error = UpstreamError("ollama", "connection", "refused")
    errors = sample("gateway_llm_requests_total", **labels, outcome="connection")
    overhead = sample(
        "gateway_overhead_seconds_count", endpoint="chat", stream="false", cache="none"
    )

    http.post("/v1/chat/completions", json=CHAT)

    assert sample("gateway_llm_requests_total", **labels, outcome="connection") == errors + 1
    assert (
        sample("gateway_overhead_seconds_count", endpoint="chat", stream="false", cache="none")
        == overhead
    )


def test_a_blocked_request_counts_by_reason(http: TestClient) -> None:
    labels = {"route": "/v1/chat/completions", "status": "401", "error": "missing_api_key"}
    before = sample("gateway_requests_total", **labels)

    http.post("/v1/chat/completions", json=CHAT, headers={"Authorization": ""})

    assert sample("gateway_requests_total", **labels) == before + 1


def test_metrics_are_served_in_prometheus_format(http: TestClient) -> None:
    http.post("/v1/chat/completions", json=CHAT)
    response = http.get("/metrics")

    assert response.headers["content-type"].startswith("text/plain")
    assert 'gateway_requests_total{error="",route="/v1/chat/completions",status="200"}' in (
        response.text
    )
    assert 'route="/metrics"' not in response.text


def test_each_app_gets_a_bounded_number_of_feature_labels() -> None:
    app = "feature-cap-test"
    for i in range(metrics.MAX_FEATURES_PER_APP):
        assert metrics.feature_label(app, f"f{i}") == f"f{i}"

    with capture_logs() as logs:
        assert metrics.feature_label(app, "one-too-many") == metrics.OTHER_FEATURE
        assert metrics.feature_label(app, "another") == metrics.OTHER_FEATURE
    assert metrics.feature_label(app, "f0") == "f0"
    assert metrics.feature_label("other-app", "one-too-many") == "one-too-many"
    assert [entry["event"] for entry in logs] == ["metrics.feature_limit"]


# The trace


def test_a_request_is_one_trace_with_a_span_per_step(
    http: TestClient, spans: InMemorySpanExporter
) -> None:
    with capture_logs() as logs:
        response = http.post("/v1/chat/completions", json=CHAT)

    named = by_name(spans)
    steps = {"read_body", "auth", "guardrails", "budget", "rate_limit", "route", "chat llama3.2"}
    assert set(named) == {"POST /v1/chat/completions"} | steps
    root, llm = named["POST /v1/chat/completions"], named["chat llama3.2"]
    assert root.kind == SpanKind.SERVER and llm.kind == SpanKind.CLIENT
    assert root.attributes is not None and llm.attributes is not None
    assert root.attributes["gateway.request_id"] == response.headers["x-request-id"]
    assert root.attributes["http.response.status_code"] == 200
    assert root.attributes["gateway.route"] == "request"
    assert dict(llm.attributes) | {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "ollama",
        "gen_ai.request.model": "llama3.2",
        "gen_ai.usage.input_tokens": 5,
        "gen_ai.usage.output_tokens": 2,
        "gen_ai.response.finish_reasons": ("stop",),
        "gateway.requested_model": "standard",
        "user.id": "u1",
        "langfuse.trace.metadata.app_id": "test-app",
    } == dict(llm.attributes)

    assert root.context is not None and root.start_time and root.end_time
    for child in (named[name] for name in steps):
        assert child.parent is not None and child.parent.span_id == root.context.span_id
        assert child.start_time and child.end_time
        assert root.start_time <= child.start_time <= child.end_time <= root.end_time
    [line] = request_lines(logs)
    assert line["trace_id"] == format_trace_id(root.context.trace_id)


def test_a_callers_traceparent_continues_its_trace(
    http: TestClient, spans: InMemorySpanExporter
) -> None:
    trace_id, span_id = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
    headers = {"traceparent": f"00-{trace_id}-{span_id}-01"}
    http.post("/v1/chat/completions", json=CHAT, headers=headers)

    root = by_name(spans)["POST /v1/chat/completions"]
    assert root.context is not None and root.parent is not None
    assert format_trace_id(root.context.trace_id) == trace_id
    assert root.parent.span_id == int(span_id, 16)


def test_a_failed_model_call_marks_its_span(
    http: TestClient, fake: FakeProvider, spans: InMemorySpanExporter
) -> None:
    fake.error = UpstreamError("ollama", "timeout", "read timed out")
    http.post("/v1/chat/completions", json=CHAT)

    named = by_name(spans)
    llm, root = named["chat llama3.2"], named["POST /v1/chat/completions"]
    assert llm.status.status_code == StatusCode.ERROR
    assert llm.attributes is not None and llm.attributes["error.type"] == "timeout"
    assert root.status.status_code == StatusCode.ERROR  # a 504


def test_a_stream_span_records_when_the_first_token_went_out(
    http: TestClient, spans: InMemorySpanExporter
) -> None:
    http.post("/v1/chat/completions", json=CHAT | {"stream": True})

    llm = by_name(spans)["chat llama3.2"]
    assert llm.attributes is not None
    assert "langfuse.observation.completion_start_time" in llm.attributes


# Timeline and config


def test_overhead_excludes_waiting_on_the_client_and_the_model() -> None:
    t = Timeline()
    t.start, t.end = 0, 1_500
    t.steps = [
        Step("read_body", 0, 50),
        Step("auth", 50, 60),
        Step("llm", 100, 1_100),
        Step("llm", 1_200, 1_300),
    ]

    assert (t.step_ns("llm"), t.overhead_ns()) == (1_100, 350)


@pytest.mark.anyio
async def test_a_slow_request_body_is_not_counted_as_overhead(fake: FakeProvider) -> None:
    body = json.dumps(CHAT).encode()
    chunks = [body[:10], body[10:]]

    async def receive() -> Message:
        if not chunks:
            await anyio.sleep_forever()
        await anyio.sleep(0.05 if len(chunks) == 1 else 0)  # the second part arrives late
        return {"type": "http.request", "body": chunks.pop(0), "more_body": bool(chunks)}

    async def send(message: Message) -> None:
        pass

    app = gateway_app(fake)  # before capture_logs: creating the app reconfigures logging
    with capture_logs() as logs:
        await app(http_scope("/v1/chat/completions"), receive, send)

    [line] = request_lines(logs)
    assert line["status"] == 200
    assert line["read_body_ms"] >= 50 > line["overhead_ms"]


def test_a_failed_step_records_its_error() -> None:
    t = Timeline()
    with pytest.raises(ValueError), t.step("auth"):
        raise ValueError

    [step] = t.steps
    assert (step.name, step.error) == ("auth", "ValueError")
    assert step.start <= step.end


def test_otlp_headers_keep_base64_padding() -> None:
    raw = "Authorization=Basic cGs6c2s=, x-langfuse-ingestion-version=4"
    assert parse_headers(raw) == {
        "Authorization": "Basic cGs6c2s=",
        "x-langfuse-ingestion-version": "4",
    }

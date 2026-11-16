"""The output guardrails step, through the app: what the client, the cache, the provider and the
telemetry see of an answer that leaks personal data or isn't the JSON asked for."""

import asyncio
import json
from collections.abc import AsyncGenerator, Mapping
from typing import Any
from uuid import UUID

import httpx2
import pytest
from fastapi import FastAPI
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client import REGISTRY
from structlog.testing import capture_logs
from structlog.typing import EventDict

from llm_gateway.auth.keys import AppKey
from llm_gateway.cache.policy import CachePolicy
from llm_gateway.guardrails.policy import GuardrailPolicy, LeakAction
from llm_gateway.observability import metrics
from llm_gateway.observability.exchange import Exchange
from llm_gateway.observability.timeline import LLM_STEP, Timeline
from llm_gateway.pipeline.cache import Cache
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.providers.base import UpstreamError
from llm_gateway.routing.catalog import Catalog, ChatModel, EmbeddingModel, Price
from llm_gateway.schemas.chat import (
    AssistantMessage,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChunkChoice,
    Delta,
    FunctionCall,
    FunctionCallDelta,
    ToolCall,
    ToolCallDelta,
    UserMessage,
)
from tests.fakes import (
    TEST_KEY,
    USAGE,
    FakeLookup,
    FakeProvider,
    MemoryStore,
    gateway_app,
    key_store,
)

pytestmark = pytest.mark.anyio

LEAK = "+91 91234 56789"  # a number the model makes up
USER_PHONE = "98765 43210"
JSON_ONLY = {"response_format": {"type": "json_object"}}
LABELS = {"app": "test-app", "feature": "support"}


class Rig:
    """An app whose TEST_KEY has `guardrails` (and `cache`) rules for feature "support"."""

    def __init__(
        self,
        guardrails: GuardrailPolicy | None = None,
        cache: CachePolicy | None = None,
        catalog: Catalog | None = None,
        fake: FakeProvider | None = None,
    ) -> None:
        self.fake, self.store = fake or FakeProvider(), MemoryStore()
        caller = AppKey(
            key_id=UUID(int=1),
            app_id="test-app",
            guardrails={} if guardrails is None else {"support": guardrails},
            caching={} if cache is None else {"support": cache},
        )
        self.cache = Cache(self.store, None)
        keys = key_store(FakeLookup({TEST_KEY: caller}))
        self.app: FastAPI = gateway_app(self.fake, keys, catalog=catalog, cache=self.cache)

    async def post(self, **fields: Any) -> httpx2.Response:
        transport = httpx2.ASGITransport(app=self.app)
        headers = {"Authorization": f"Bearer {TEST_KEY}"}
        async with httpx2.AsyncClient(
            transport=transport, base_url="http://testserver", headers=headers
        ) as http:
            response = await http.post("/v1/chat/completions", json=body(**fields))
        await self.cache.drain()
        return response


def body(content: str = f"My number is {USER_PHONE}. Reply.", **fields: Any) -> dict[str, Any]:
    return {
        "model": "standard",
        "messages": [{"role": "user", "content": content}],
        "gateway": {"user_id": "u1", "feature": "support"},
        "temperature": 0,
    } | fields


def message(response: httpx2.Response) -> dict[str, Any]:
    return response.json()["choices"][0]["message"]


def events(response: httpx2.Response) -> list[dict[str, Any]]:
    data = [line.removeprefix("data: ") for line in response.text.split("\n") if line]
    assert data[-1] == "[DONE]"
    return [json.loads(item) for item in data[:-1]]


def streamed(response: httpx2.Response) -> tuple[str, list[str | None]]:
    """The streamed text and each chunk's finish_reason."""
    chunks = [c["choices"][0] for c in events(response) if c["choices"]]
    text = "".join(c["delta"].get("content") or "" for c in chunks)
    return text, [c["finish_reason"] for c in chunks]


class ToolStreamer(FakeProvider):
    """Streams one tool call ("sms"), its arguments in `fragments`."""

    def __init__(self, *fragments: str) -> None:
        super().__init__()
        self.fragments = fragments

    async def chat_stream(
        self, req: ChatCompletionRequest, model: str
    ) -> AsyncGenerator[ChatCompletionChunk]:
        self.requests.append(req)

        def chunk(delta: Delta, finish: str | None = None) -> ChatCompletionChunk:
            choice = ChunkChoice.model_validate({"delta": delta, "finish_reason": finish})
            return ChatCompletionChunk(id="u", created=0, model=model, choices=[choice])

        function = FunctionCallDelta(name="sms", arguments="")
        call = ToolCallDelta(index=0, id="c1", type="function", function=function)
        yield chunk(Delta(role="assistant", tool_calls=[call]))
        for fragment in self.fragments:
            function = FunctionCallDelta(arguments=fragment)
            yield chunk(Delta(tool_calls=[ToolCallDelta(index=0, function=function)]))
        yield chunk(Delta(), "tool_calls")
        yield ChatCompletionChunk(id="u", created=0, model=model, choices=[], usage=USAGE)


class SlowStart(FakeProvider):
    """Pauses 50 ms after its first chunk."""

    async def chat_stream(
        self, req: ChatCompletionRequest, model: str
    ) -> AsyncGenerator[ChatCompletionChunk]:
        for i, chunk in enumerate([c async for c in super().chat_stream(req, model)]):
            if i == 1:
                await asyncio.sleep(0.05)
            yield chunk


def streamed_arguments(response: httpx2.Response) -> str:
    chunks = [c["choices"][0] for c in events(response) if c["choices"]]
    calls = [call for c in chunks for call in c["delta"].get("tool_calls") or ()]
    return "".join((call.get("function") or {}).get("arguments") or "" for call in calls)


def request_line(logs: list[EventDict]) -> EventDict:
    [line] = [entry for entry in logs if entry["event"] == "request"]
    return line


def sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


# ---------------------------------------------------------------- leaks, not streamed


async def test_a_flagged_leak_goes_out_as_written_and_says_so() -> None:
    rig = Rig(cache=CachePolicy())
    rig.fake.pieces = [f"I'll call [PHONE_1], or try {LEAK}."]
    before = sample("gateway_guardrail_output_total", **LABELS, model="llama3.2", check="pii_leak",
                    action="flagged")  # fmt: skip
    with capture_logs() as logs:
        response = await rig.post()
    assert message(response)["content"] == f"I'll call {USER_PHONE}, or try {LEAK}."
    assert response.headers["x-gateway-flagged"] == "pii_leak"
    line = request_line(logs)
    assert line["pii_leaked"] == {"phone": 1} and line["leak_action"] == "flagged"
    assert LEAK not in json.dumps(line) and USER_PHONE not in json.dumps(line)
    after = sample("gateway_guardrail_output_total", **LABELS, model="llama3.2", check="pii_leak",
                   action="flagged")  # fmt: skip
    assert after == before + 1
    assert rig.store.entries == {}  # never cached


async def test_a_redacted_leak_keeps_the_users_own_values() -> None:
    rig = Rig(GuardrailPolicy(leaks="redact"))
    rig.fake.pieces = [f"I'll call [PHONE_1], or try {LEAK} or ravi@gmail.com."]
    response = await rig.post()
    assert message(response)["content"] == (
        f"I'll call {USER_PHONE}, or try [PHONE_REDACTED] or [EMAIL_REDACTED]."
    )
    assert "x-gateway-flagged" not in response.headers


async def test_leaks_in_tool_call_arguments_are_redacted_and_stay_json() -> None:
    rig = Rig(GuardrailPolicy(leaks="redact"))
    arguments = json.dumps({"to": LEAK, "from": "[PHONE_1]"})
    call = ToolCall(
        id="c1", type="function", function=FunctionCall(name="sms", arguments=arguments)
    )
    rig.fake.tool_calls, rig.fake.pieces = [call], [""]
    [got] = message(await rig.post())["tool_calls"]
    assert json.loads(got["function"]["arguments"]) == {
        "to": "[PHONE_REDACTED]",
        "from": USER_PHONE,
    }


async def test_a_leak_in_a_tool_call_blocks_the_tool_calls_too() -> None:
    rig = Rig(GuardrailPolicy(leaks="block"))
    arguments = json.dumps({"to": LEAK})
    call = ToolCall(
        id="c1", type="function", function=FunctionCall(name="sms", arguments=arguments)
    )
    rig.fake.tool_calls, rig.fake.finish_reason = [call], "tool_calls"
    choice = (await rig.post()).json()["choices"][0]
    assert choice["finish_reason"] == "content_filter" and choice["message"]["tool_calls"] is None


async def test_a_blocked_leak_withholds_the_answer() -> None:
    rig = Rig(GuardrailPolicy(leaks="block"))
    rig.fake.pieces = [f"Try {LEAK}."]
    with capture_logs() as logs:
        response = await rig.post()
    choice = response.json()["choices"][0]
    assert response.status_code == 200
    assert choice["finish_reason"] == "content_filter"
    assert choice["message"] == {"role": "assistant", "content": "", "tool_calls": None}
    assert request_line(logs)["leak_action"] == "blocked"
    AssistantMessage.model_validate(choice["message"])  # can go back as history


async def test_an_answer_without_leaks_is_untouched_and_cached() -> None:
    rig = Rig(GuardrailPolicy(leaks="block"), cache=CachePolicy())
    rig.fake.pieces = ["Write to help@example.com, or call [PHONE_1]."]
    response = await rig.post()
    assert message(response)["content"] == f"Write to help@example.com, or call {USER_PHONE}."
    assert len(rig.store.entries) == 1


async def test_without_masking_the_requests_own_values_are_not_leaks() -> None:
    rig = Rig(GuardrailPolicy(pii="off", leaks="redact"))
    rig.fake.pieces = [f"Formatted: +91-98765-43210. Also {LEAK}."]
    response = await rig.post()
    assert message(response)["content"] == "Formatted: +91-98765-43210. Also [PHONE_REDACTED]."


async def test_leak_checks_can_be_off() -> None:
    rig = Rig(GuardrailPolicy(leaks="off"))
    rig.fake.pieces = [f"Try {LEAK}."]
    with capture_logs() as logs:
        response = await rig.post()
    assert message(response)["content"] == f"Try {LEAK}." and "pii_leaked" not in request_line(logs)


# ---------------------------------------------------------------- leaks, streamed


async def test_a_streamed_leak_is_redacted_across_chunks() -> None:
    rig = Rig(GuardrailPolicy(leaks="redact"))
    rig.fake.pieces = ["Call [PHO", "NE_1] or +91 91", "234 567", "89 today", "."]
    text, finishes = streamed(await rig.post(stream=True))
    assert text == f"Call {USER_PHONE} or [PHONE_REDACTED] today."
    assert finishes[-1] == "stop"


async def test_a_streamed_leak_stops_the_stream_before_the_value() -> None:
    rig = Rig(GuardrailPolicy(leaks="block"), cache=CachePolicy())
    rig.fake.pieces = ["Sure, call ", "+91 912", "34 56789", " now", " please"]
    with capture_logs() as logs:
        response = await rig.post(stream=True)
    text, finishes = streamed(response)
    assert text == "Sure, call "
    assert finishes == [None, None, None, "content_filter"]  # nothing after the leak's chunk
    assert rig.fake.stream_closed
    line = request_line(logs)
    assert line["leak_action"] == "blocked" and line["outcome"] == "ok"
    assert line["finish_reason"] == "content_filter"
    assert line["completion_tokens"] is None  # the model was stopped before its usage chunk
    assert rig.store.entries == {}


async def test_a_flagged_stream_is_checked_at_the_end_without_holding_anything_back() -> None:
    rig = Rig(cache=CachePolicy())
    rig.fake.pieces = ["Hello", f" {LEAK}", " bye"]
    with capture_logs() as logs:
        response = await rig.post(stream=True)
    chunks = [c["choices"][0]["delta"].get("content") for c in events(response) if c["choices"]]
    assert chunks[:3] == ["Hello", f" {LEAK}", " bye"]  # as they came
    assert request_line(logs)["pii_leaked"] == {"phone": 1}
    assert "x-gateway-flagged" not in response.headers  # sent before the answer
    assert rig.store.entries == {}


async def test_streamed_tool_call_arguments_are_redacted_across_chunks() -> None:
    fake = ToolStreamer('{"to": "+91 912', "34 567", '89", "from": "[PHONE', '_1]"}')
    rig = Rig(GuardrailPolicy(leaks="redact"), fake=fake)
    response = await rig.post(stream=True)
    assert json.loads(streamed_arguments(response)) == {
        "to": "[PHONE_REDACTED]",
        "from": USER_PHONE,
    }


async def test_streamed_tool_call_arguments_are_checked_when_flagging() -> None:
    rig = Rig(fake=ToolStreamer('{"to": "+91 912', '34 56789"}'))
    with capture_logs() as logs:
        response = await rig.post(stream=True, **JSON_ONLY)
    assert json.loads(streamed_arguments(response)) == {"to": LEAK}
    line = request_line(logs)
    assert line["pii_leaked"] == {"phone": 1}
    assert "format_error" not in line  # tool calls aren't the answer's format


@pytest.mark.parametrize(("leaks", "held"), [("redact", True), ("flag", False)])
async def test_time_to_first_token_is_when_the_first_word_goes_out(
    leaks: LeakAction, held: bool
) -> None:
    rig = Rig(GuardrailPolicy(leaks=leaks), fake=SlowStart())
    with capture_logs() as logs:
        await rig.post(stream=True)
    assert (request_line(logs)["ttft_ms"] >= 50) is held  # "Hello" waits for " there"


async def test_a_stream_without_leaks_is_cached_whole() -> None:
    rig = Rig(GuardrailPolicy(leaks="redact"), cache=CachePolicy())
    rig.fake.pieces = ["Hello", " there", ", call [PHONE_1]"]
    text, _ = streamed(await rig.post(stream=True))
    assert text == f"Hello there, call {USER_PHONE}"
    [(entry, _, _)] = rig.store.entries.values()
    assert entry.content == "Hello there, call [PHONE_1]"


# ---------------------------------------------------------------- format


async def test_a_wrong_format_is_asked_for_once_more() -> None:
    rig = Rig(cache=CachePolicy())
    rig.fake.answers = [["Sure! Here it is: {}"], ['{"ok": true}']]
    with capture_logs() as logs:
        response = await rig.post(**JSON_ONLY)
    assert message(response)["content"] == '{"ok": true}'
    assert "x-gateway-flagged" not in response.headers
    first, again = rig.fake.requests
    assert again.messages[:-2] == first.messages
    answer, ask = again.messages[-2:]
    assert isinstance(answer, AssistantMessage) and answer.content == "Sure! Here it is: {}"
    assert isinstance(ask, UserMessage) and isinstance(ask.content, str)
    assert ask.content.startswith("Your reply must be a JSON object, but it is not valid JSON")
    assert response.json()["usage"] == {"prompt_tokens": 10, "completion_tokens": 4,
                                        "total_tokens": 14}  # fmt: skip
    line = request_line(logs)
    assert line["format_error"] == "invalid_json" and line["reprompt"] == "fixed"
    assert line["attempts"] == 2 and line["attempt_errors"] == []
    assert line["prompt_tokens"] == 10 and line["completion_tokens"] == 4
    [(entry, _, _)] = rig.store.entries.values()  # the fixed answer, under the first request
    assert entry.content == '{"ok": true}' and entry.completion_tokens == 4


async def test_a_cached_fixed_answer_needs_no_second_call() -> None:
    rig = Rig(cache=CachePolicy())
    rig.fake.answers = [["no"], ['{"ok": true}']]
    await rig.post(**JSON_ONLY)
    response = await rig.post(**JSON_ONLY)
    assert response.headers["x-gateway-cache"] == "exact_hit"
    assert message(response)["content"] == '{"ok": true}' and len(rig.fake.requests) == 2


async def test_an_answer_still_wrong_after_the_reprompt_goes_out_flagged() -> None:
    rig = Rig(cache=CachePolicy())
    rig.fake.answers = [["no"], ["still no"]]
    with capture_logs() as logs:
        response = await rig.post(**JSON_ONLY)
    assert message(response)["content"] == "still no"
    assert response.headers["x-gateway-flagged"] == "invalid_format"
    assert request_line(logs)["reprompt"] == "unfixed"
    assert rig.store.entries == {}


async def test_if_the_reprompt_fails_the_first_answer_goes_out() -> None:
    rig = Rig()
    rig.fake.answers = [["no"]]
    error = UpstreamError("ollama", "server", "boom")
    rig.fake.failures = {"llama3.2": [None, error, error, error]}  # the re-prompt, its retries
    with capture_logs() as logs:
        response = await rig.post(**JSON_ONLY)
    assert response.status_code == 200 and message(response)["content"] == "no"
    assert response.headers["x-gateway-flagged"] == "invalid_format"
    line = request_line(logs)
    assert line["reprompt"] == "failed" and line["outcome"] == "ok"
    assert line["upstream_error"] is None and line["attempts"] == 4
    assert line["prompt_tokens"] == 5  # the first call's


async def test_the_reprompt_goes_to_the_model_that_answered() -> None:
    free = Price(0)
    catalog = Catalog(
        chat=(
            ChatModel("model-a", "ollama", 4096, free),
            ChatModel("model-b", "ollama", 4096, free),
        ),
        tiers={
            "lite": ("model-a",),
            "standard": ("model-a", "model-b"),
            "pro": ("model-a",),
            "reasoning": ("model-a",),
        },  # fmt: skip
        embedding=(EmbeddingModel("embed", "ollama", free),),
    )
    rig = Rig(catalog=catalog)
    rig.fake.answers = [["no"], ['{"ok": 1}']]
    rig.fake.failures = {"model-a": [UpstreamError("ollama", "bad_request", "nope")]}
    response = await rig.post(**JSON_ONLY)
    assert message(response)["content"] == '{"ok": 1}'
    assert rig.fake.models == ["model-a", "model-b", "model-b"]


async def test_format_flag_mode_makes_no_second_call() -> None:
    rig = Rig(GuardrailPolicy(format="flag"))
    rig.fake.pieces = ["no"]
    response = await rig.post(**JSON_ONLY)
    assert response.headers["x-gateway-flagged"] == "invalid_format"
    assert len(rig.fake.requests) == 1


async def test_format_checks_can_be_off() -> None:
    rig = Rig(GuardrailPolicy(format="off"))
    rig.fake.pieces = ["no"]
    response = await rig.post(**JSON_ONLY)
    assert "x-gateway-flagged" not in response.headers and len(rig.fake.requests) == 1


async def test_an_answer_cut_by_the_output_cap_is_not_reasked() -> None:
    rig = Rig()
    rig.fake.pieces, rig.fake.finish_reason = ['{"ok": tr'], "length"
    response = await rig.post(**JSON_ONLY)
    assert "x-gateway-flagged" not in response.headers and len(rig.fake.requests) == 1


async def test_a_schema_mismatch_is_reasked_with_where_it_is_wrong() -> None:
    rig = Rig()
    schema = {"type": "object", "properties": {"qty": {"type": "integer"}}, "required": ["qty"]}
    rig.fake.answers = [['{"qty": "2"}'], ['{"qty": 2}']]
    response_format = {"type": "json_schema", "json_schema": {"name": "order", "schema": schema}}
    response = await rig.post(response_format=response_format)
    assert message(response)["content"] == '{"qty": 2}'
    ask = rig.fake.requests[1].messages[-1]
    assert isinstance(ask.content, str) and 'at qty: "2" is not of type "integer"' in ask.content


@pytest.mark.parametrize("ref", ["http://169.254.169.254/latest/meta-data", "#/$defs/missing"])
async def test_a_schema_the_gateway_cant_use_is_a_400_before_any_call(ref: str) -> None:
    rig = Rig()
    response_format = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"$ref": ref}}}
    response = await rig.post(response_format=response_format)
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "response_format.json_schema.schema"
    assert rig.fake.requests == []


async def test_a_streamed_wrong_format_is_flagged_in_the_log_only() -> None:
    rig = Rig(cache=CachePolicy())
    rig.fake.pieces = ["Sure", ": {}"]
    with capture_logs() as logs:
        response = await rig.post(stream=True, **JSON_ONLY)
    assert streamed(response)[0] == "Sure: {}"
    line = request_line(logs)
    assert line["format_error"] == "invalid_json" and "reprompt" not in line
    assert len(rig.fake.requests) == 1 and rig.store.entries == {}


# ---------------------------------------------------------------- telemetry


async def test_output_checks_are_metered_and_traced(spans: InMemorySpanExporter) -> None:
    rig = Rig()
    rig.fake.answers = [["no"], ['{"phone": "' + LEAK + '"}']]
    labels: Mapping[str, str] = LABELS | {"model": "llama3.2"}
    fixed = sample("gateway_guardrail_output_total", **labels, check="format", action="fixed")
    leaked = sample("gateway_pii_leaked_total", **LABELS, type="phone")
    attempt = {"endpoint": "chat", "provider": "ollama", "model": "llama3.2", "outcome": "ok"}
    attempts = sample("gateway_llm_attempts_total", **attempt)
    response = await rig.post(**JSON_ONLY)
    assert sample("gateway_llm_attempts_total", **attempt) == attempts + 2
    assert response.headers["x-gateway-flagged"] == "pii_leak"
    assert sample("gateway_guardrail_output_total", **labels, check="format", action="fixed") == (
        fixed + 1
    )
    assert sample("gateway_pii_leaked_total", **LABELS, type="phone") == leaked + 1
    [root] = [s for s in spans.get_finished_spans() if s.name == "POST /v1/chat/completions"]
    attributes = root.attributes or {}
    assert attributes["gateway.pii_leaked"] == 1 and attributes["gateway.leak_action"] == "flagged"
    assert attributes["gateway.reprompt"] == "fixed"
    assert attributes["gateway.format_error"] == "invalid_json"


def test_an_answer_before_a_reprompt_counts_as_an_ok_attempt() -> None:
    """Even when the request ends otherwise, e.g. the client left during the re-prompt."""
    timeline = Timeline()
    for _ in range(2):
        timeline.add(LLM_STEP, Timeline.now(), provider="ollama", model="reprompted")
    timeline.close()
    ctx = RequestContext("r1", timeline, "chat", "standard", "test-app", "u1", "support")
    ctx.provider, ctx.model = "ollama", "reprompted"
    labels = {"endpoint": "chat", "provider": "ollama", "model": "reprompted"}
    before = {
        o: sample("gateway_llm_attempts_total", **labels, outcome=o) for o in ("ok", "interrupted")
    }
    metrics.record(
        Exchange(
            "r1", "POST", "/v1/chat/completions", None, None, None, None, timeline, ctx, None, None
        )
    )
    assert sample("gateway_llm_attempts_total", **labels, outcome="ok") == before["ok"] + 1
    after = sample("gateway_llm_attempts_total", **labels, outcome="interrupted")
    assert after == before["interrupted"] + 1

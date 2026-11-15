"""The Gemini adapter against a fake upstream. The replies are hand-written from Google's API
reference (2026-11-15), not recorded: replace them with real ones after the first live call."""

import json
from typing import Any

import httpx2
import pytest

from llm_gateway.providers.base import UpstreamError
from llm_gateway.providers.gemini import BYPASS_SIGNATURE, GeminiAdapter, build_body
from tests.fakes import Upstream, chat_request, collect, sse

pytestmark = pytest.mark.anyio

WEATHER_PARAMS = {"type": "object", "properties": {"city": {"type": "string"}}}
WEATHER_TOOL = {
    "type": "function",
    "function": {"name": "weather", "description": "Current weather", "parameters": WEATHER_PARAMS},
}


def adapter_for(upstream: Upstream) -> GeminiAdapter:
    return GeminiAdapter("gemini", upstream.client("https://gemini.test/v1beta"))


def tool_call(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def reply(parts: list[dict[str, Any]], finish: str = "STOP", **usage: int) -> dict[str, Any]:
    candidate = {"content": {"role": "model", "parts": parts}, "finishReason": finish}
    return {"candidates": [candidate], "usageMetadata": usage}


# ---------------------------------------------------------------- request translation


def test_unset_fields_are_not_sent() -> None:
    assert build_body(chat_request()) == {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}


def test_system_and_developer_messages_become_the_system_instruction() -> None:
    req = chat_request(
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hi"},
            {"role": "developer", "content": "Use metric units."},
            {"role": "assistant", "content": "Hello!"},
            {
                "role": "user",
                "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
            },
        ]
    )

    body = build_body(req)

    assert body["systemInstruction"] == {
        "parts": [{"text": "Be brief."}, {"text": "Use metric units."}]
    }
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "hi"}]},
        {"role": "model", "parts": [{"text": "Hello!"}]},
        {"role": "user", "parts": [{"text": "a"}, {"text": "b"}]},
    ]


def test_parallel_tool_loop_keeps_calls_then_results_with_names_and_one_signature() -> None:
    req = chat_request(
        messages=[
            {"role": "user", "content": "Weather and time in Pune?"},
            {
                "role": "assistant",
                "tool_calls": [
                    tool_call("c1", "weather", '{"city": "Pune"}'),
                    tool_call("c2", "clock", '{"city": "Pune"}'),
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "31C"},
            {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": "14:05"}]},
        ]
    )

    model_turn, results_turn = build_body(req)["contents"][1:]

    assert model_turn == {
        "role": "model",
        "parts": [
            {
                "functionCall": {"name": "weather", "args": {"city": "Pune"}},
                "thoughtSignature": BYPASS_SIGNATURE,
            },
            {"functionCall": {"name": "clock", "args": {"city": "Pune"}}},
        ],
    }
    assert results_turn == {
        "role": "user",
        "parts": [
            {"functionResponse": {"name": "weather", "response": {"output": "31C"}}},
            {"functionResponse": {"name": "clock", "response": {"output": "14:05"}}},
        ],
    }


@pytest.mark.parametrize("arguments", ["not json", "[1, 2]"])
def test_arguments_that_are_not_a_json_object_are_wrapped(arguments: str) -> None:
    req = chat_request(
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "tool_calls": [tool_call("c1", "weather", arguments)]},
        ]
    )

    part = build_body(req)["contents"][1]["parts"][0]

    assert part["functionCall"]["args"] == {"arguments": arguments}


def test_tools_become_function_declarations() -> None:
    bare = {"type": "function", "function": {"name": "ping"}}

    body = build_body(chat_request(tools=[WEATHER_TOOL, bare], parallel_tool_calls=False))

    assert body["tools"] == [
        {
            "functionDeclarations": [
                {
                    "name": "weather",
                    "description": "Current weather",
                    "parametersJsonSchema": WEATHER_PARAMS,
                },
                {"name": "ping", "description": "ping"},
            ]
        }
    ]
    assert "parallel" not in json.dumps(body)


@pytest.mark.parametrize(
    ("tool_choice", "config"),
    [
        ("auto", {"mode": "AUTO"}),
        ("none", {"mode": "NONE"}),
        ("required", {"mode": "ANY"}),
        (
            {"type": "function", "function": {"name": "weather"}},
            {"mode": "ANY", "allowedFunctionNames": ["weather"]},
        ),
    ],
)
def test_tool_choice_maps_to_a_calling_mode(tool_choice: Any, config: dict[str, Any]) -> None:
    body = build_body(chat_request(tools=[WEATHER_TOOL], tool_choice=tool_choice))

    assert body["toolConfig"] == {"functionCallingConfig": config}


def test_sampling_limits_and_json_schema_go_in_generation_config() -> None:
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    req = chat_request(
        temperature=0.3,
        top_p=0.9,
        max_completion_tokens=100,
        stop="END",
        seed=7,
        response_format={"type": "json_schema", "json_schema": {"name": "a", "schema": schema}},
    )

    assert build_body(req)["generationConfig"] == {
        "temperature": 0.3,
        "topP": 0.9,
        "maxOutputTokens": 100,
        "stopSequences": ["END"],
        "seed": 7,
        "responseMimeType": "application/json",
        "responseJsonSchema": schema,
    }


# ---------------------------------------------------------------- replies


async def test_chat_reads_text_and_counts_thinking_as_completion_tokens() -> None:
    parts = [{"text": "Hello"}, {"text": " there", "thoughtSignature": "c2ln"}]
    upstream = Upstream(
        httpx2.Response(
            200,
            json=reply(parts, promptTokenCount=10, candidatesTokenCount=5, thoughtsTokenCount=20),
        )
    )

    result = await adapter_for(upstream).chat(chat_request(), "gemini-3.8-flash")

    assert upstream.requests[0].url.path == "/v1beta/models/gemini-3.8-flash:generateContent"
    assert result.model == "gemini-3.8-flash"
    assert result.choices[0].message.content == "Hello there"
    assert result.choices[0].finish_reason == "stop"
    assert result.usage.model_dump() == {
        "prompt_tokens": 10,
        "completion_tokens": 25,
        "total_tokens": 35,
    }


async def test_function_calls_become_tool_calls_with_json_string_arguments() -> None:
    parts = [
        {"functionCall": {"name": "weather", "args": {"city": "पुणे"}}, "thoughtSignature": "c2ln"},
        {"functionCall": {"id": "g-7", "name": "clock", "args": {}}},
    ]
    upstream = Upstream(httpx2.Response(200, json=reply(parts)))

    result = await adapter_for(upstream).chat(chat_request(), "gemini-3.8-flash")

    choice = result.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.tool_calls is not None
    first, second = choice.message.tool_calls
    assert first.id.startswith("call_")
    assert first.function.arguments == '{"city":"पुणे"}'  # UTF-8, not \u escapes
    assert (second.id, second.function.arguments) == ("g-7", "{}")


@pytest.mark.parametrize(
    ("gemini", "ours"),
    [("STOP", "stop"), ("MAX_TOKENS", "length"), ("SAFETY", "content_filter")],
)
async def test_finish_reasons_map(gemini: str, ours: str) -> None:
    upstream = Upstream(httpx2.Response(200, json=reply([{"text": "x"}], gemini)))

    result = await adapter_for(upstream).chat(chat_request(), "gemini-3.8-flash")

    assert result.choices[0].finish_reason == ours


@pytest.mark.parametrize(
    "gemini", ["MALFORMED_FUNCTION_CALL", "MISSING_THOUGHT_SIGNATURE", "OTHER", "SOMETHING_NEW"]
)
async def test_finish_reasons_without_a_usable_answer_raise(gemini: str) -> None:
    upstream = Upstream(httpx2.Response(200, json=reply([], gemini)))

    with pytest.raises(UpstreamError, match=gemini) as caught:
        await adapter_for(upstream).chat(chat_request(), "gemini-3.8-flash")

    assert caught.value.kind == "bad_response"


async def test_blocked_prompt_is_an_empty_content_filter_reply() -> None:
    blocked = {
        "promptFeedback": {"blockReason": "SAFETY"},
        "usageMetadata": {"promptTokenCount": 8},
    }
    upstream = Upstream(httpx2.Response(200, json=blocked))

    result = await adapter_for(upstream).chat(chat_request(), "gemini-3.8-flash")

    assert result.choices[0].message.content is None
    assert result.choices[0].finish_reason == "content_filter"
    assert result.usage.prompt_tokens == 8


async def test_quota_error_is_rate_limited() -> None:
    error = {
        "error": {"code": 429, "message": "Resource exhausted", "status": "RESOURCE_EXHAUSTED"}
    }
    upstream = Upstream(httpx2.Response(429, json=error))

    with pytest.raises(UpstreamError, match="Resource exhausted") as caught:
        await adapter_for(upstream).chat(chat_request(), "gemini-3.8-flash")

    assert caught.value.kind == "rate_limited"


# ---------------------------------------------------------------- streams


async def test_stream_translates_text_and_ends_with_finish_and_usage_chunks() -> None:
    events = [
        {"candidates": [{"content": {"parts": [{"text": "Hel"}]}}]},
        {"candidates": [{"content": {"parts": [{"text": "lo"}]}}]},
        reply(
            [{"text": "", "thoughtSignature": "c2ln"}],  # the signature alone: no chunk
            promptTokenCount=4,
            candidatesTokenCount=2,
            thoughtsTokenCount=3,
        ),
    ]
    upstream = Upstream(httpx2.Response(200, content=sse(*map(json.dumps, events))))

    chunks = await collect(adapter_for(upstream).chat_stream(chat_request(), "gemini-3.8-flash"))

    request = upstream.requests[0]
    assert request.url.path == "/v1beta/models/gemini-3.8-flash:streamGenerateContent"
    assert request.url.params["alt"] == "sse"
    assert len({c.id for c in chunks}) == 1
    assert [c.choices[0].delta.content for c in chunks[:2]] == ["Hel", "lo"]
    assert chunks[0].choices[0].delta.role == "assistant"
    assert chunks[1].choices[0].delta.role is None
    assert chunks[2].choices[0].finish_reason == "stop"
    assert chunks[3].choices == []
    assert chunks[3].usage is not None
    assert chunks[3].usage.model_dump() == {
        "prompt_tokens": 4,
        "completion_tokens": 5,
        "total_tokens": 9,
    }


async def test_stream_sends_each_function_call_whole() -> None:
    parts = [
        {"functionCall": {"name": "weather", "args": {"city": "Pune"}}},
        {"functionCall": {"name": "clock", "args": {}}},
    ]
    upstream = Upstream(httpx2.Response(200, content=sse(json.dumps(reply(parts)))))

    chunks = await collect(adapter_for(upstream).chat_stream(chat_request(), "gemini-3.8-flash"))

    calls = chunks[0].choices[0].delta.tool_calls
    assert calls is not None
    assert [(c.index, c.function and c.function.name) for c in calls] == [
        (0, "weather"),
        (1, "clock"),
    ]
    assert calls[0].function is not None
    assert calls[0].function.arguments == '{"city":"Pune"}'
    assert chunks[1].choices[0].finish_reason == "tool_calls"


async def test_stream_that_ends_before_a_finish_reason_is_a_connection_error() -> None:
    event = {"candidates": [{"content": {"parts": [{"text": "Hel"}]}}]}
    upstream = Upstream(httpx2.Response(200, content=sse(json.dumps(event))))

    with pytest.raises(UpstreamError) as caught:
        await collect(adapter_for(upstream).chat_stream(chat_request(), "gemini-3.8-flash"))

    assert caught.value.kind == "connection"


async def test_error_event_mid_stream_is_a_server_error() -> None:
    error = {"error": {"code": 500, "message": "Internal error", "status": "INTERNAL"}}
    upstream = Upstream(httpx2.Response(200, content=sse(json.dumps(error))))

    with pytest.raises(UpstreamError, match="Internal error") as caught:
        await collect(adapter_for(upstream).chat_stream(chat_request(), "gemini-3.8-flash"))

    assert caught.value.kind == "server"

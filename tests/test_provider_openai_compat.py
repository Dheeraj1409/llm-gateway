"""The OpenAI-compatible adapter against a fake upstream. The replies are real Ollama 0.40
output, recorded on 2026-11-15."""

from collections.abc import AsyncIterator
from typing import Any

import httpx2
import pytest

from llm_gateway.providers.base import UpstreamError
from llm_gateway.providers.openai_compat import OpenAICompatAdapter
from llm_gateway.schemas.chat import AssistantMessage
from llm_gateway.schemas.embeddings import EmbeddingRequest
from tests.fakes import Upstream, chat_request, collect, sse

pytestmark = pytest.mark.anyio

# `index` inside tool_calls, system_fingerprint and prompt_tokens_details are Ollama extras.
TOOL_REPLY: dict[str, Any] = {
    "id": "chatcmpl-244",
    "object": "chat.completion",
    "created": 1794737645,
    "model": "llama3.2",
    "system_fingerprint": "fp_ollama",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_i4gm6xbs",
                        "index": 0,
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city":"Pune"}'},
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
    "usage": {
        "prompt_tokens": 155,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens": 17,
        "total_tokens": 172,
    },
}

_CHUNK = '{"id":"chatcmpl-805","object":"chat.completion.chunk","created":1794737645,"model":"llama3.2","system_fingerprint":"fp_ollama",'  # noqa: E501
STREAM_EVENTS = [
    _CHUNK
    + '"choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"},"finish_reason":null}]}',  # noqa: E501
    _CHUNK + '"choices":[{"index":0,"delta":{"content":" there"},"finish_reason":null}]}',
    _CHUNK + '"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}',
    _CHUNK
    + '"choices":[],"usage":{"prompt_tokens":31,"prompt_tokens_details":{"cached_tokens":15},"completion_tokens":4,"total_tokens":35},"timings":{"prompt_n":31}}',  # noqa: E501
]


def adapter_for(upstream: Upstream) -> OpenAICompatAdapter:
    return OpenAICompatAdapter("ollama", upstream.client("http://ollama.test/v1"))


async def test_chat_sends_the_concrete_model_and_only_fields_the_client_set() -> None:
    upstream = Upstream(httpx2.Response(200, json=TOOL_REPLY))

    await adapter_for(upstream).chat(chat_request(temperature=0.2), "llama3.2")

    assert upstream.requests[0].url.path == "/v1/chat/completions"
    assert upstream.body() == {
        "model": "llama3.2",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.2,
    }


async def test_chat_ignores_fields_the_provider_adds() -> None:
    upstream = Upstream(httpx2.Response(200, json=TOOL_REPLY))

    reply = await adapter_for(upstream).chat(chat_request(), "llama3.2")

    choice = reply.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.tool_calls is not None
    assert choice.message.tool_calls[0].function.arguments == '{"city":"Pune"}'
    assert reply.usage.total_tokens == 172
    # The client can send the reply back as history: Ollama's extra `index` is gone.
    AssistantMessage.model_validate(choice.message.model_dump(exclude_none=True))


async def test_stream_always_asks_for_usage() -> None:
    upstream = Upstream(httpx2.Response(200, content=sse(*STREAM_EVENTS, "[DONE]")))
    req = chat_request(stream=True, stream_options={"include_usage": False})

    chunks = await collect(adapter_for(upstream).chat_stream(req, "llama3.2"))

    body = upstream.body()
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert [c.choices[0].delta.content for c in chunks[:2]] == ["Hi", " there"]
    assert chunks[2].choices[0].finish_reason == "stop"
    assert chunks[3].choices == []
    assert chunks[3].usage is not None and chunks[3].usage.total_tokens == 35


async def test_stream_that_closes_before_done_is_a_connection_error() -> None:
    upstream = Upstream(httpx2.Response(200, content=sse(*STREAM_EVENTS[:2])))
    stream = adapter_for(upstream).chat_stream(chat_request(), "llama3.2")

    with pytest.raises(UpstreamError) as caught:
        await collect(stream)

    assert caught.value.kind == "connection"


async def test_stream_reset_midway_raises_after_the_chunks_already_sent() -> None:
    async def body() -> AsyncIterator[bytes]:
        yield sse(STREAM_EVENTS[0])
        raise httpx2.ReadError("connection reset by peer")

    stream = adapter_for(Upstream(httpx2.Response(200, content=body()))).chat_stream(
        chat_request(), "llama3.2"
    )

    first = await anext(stream)
    with pytest.raises(UpstreamError) as caught:
        await anext(stream)

    assert first.choices[0].delta.content == "Hi"
    assert caught.value.kind == "connection"


async def test_error_event_mid_stream_is_a_server_error() -> None:
    error = '{"error": {"message": "model runner crashed"}}'
    upstream = Upstream(httpx2.Response(200, content=sse(STREAM_EVENTS[0], error)))

    with pytest.raises(UpstreamError, match="model runner crashed") as caught:
        await collect(adapter_for(upstream).chat_stream(chat_request(), "llama3.2"))

    assert caught.value.kind == "server"


@pytest.mark.parametrize(
    ("status", "headers", "kind"),
    [
        (400, {}, "bad_request"),
        (401, {}, "auth"),
        (404, {}, "not_found"),
        (408, {}, "timeout"),
        (429, {"retry-after": "2"}, "rate_limited"),
        (503, {}, "server"),
    ],
)
async def test_http_errors_map_to_a_kind(status: int, headers: dict[str, str], kind: str) -> None:
    body = {"error": {"message": "model 'nope' not found", "type": "not_found_error"}}
    upstream = Upstream(httpx2.Response(status, json=body, headers=headers))

    with pytest.raises(UpstreamError, match="model 'nope' not found") as caught:
        await adapter_for(upstream).chat(chat_request(), "nope")

    assert caught.value.kind == kind
    assert caught.value.status == status
    assert caught.value.retry_after_s == (2.0 if headers else None)


async def test_stream_http_error_raises_before_the_first_chunk() -> None:
    upstream = Upstream(httpx2.Response(503, text="overloaded"))
    stream = adapter_for(upstream).chat_stream(chat_request(), "llama3.2")

    with pytest.raises(UpstreamError, match="overloaded") as caught:
        await anext(stream)

    assert caught.value.kind == "server"


@pytest.mark.parametrize(
    ("failure", "kind"),
    [
        (httpx2.ConnectError("connection refused"), "connection"),
        (httpx2.RemoteProtocolError("server disconnected"), "connection"),
        (httpx2.ConnectTimeout("connect timed out"), "timeout"),
        (httpx2.ReadTimeout("read timed out"), "timeout"),
        (httpx2.PoolTimeout("no free connection"), "timeout"),
    ],
)
async def test_transport_failures_map_to_a_kind(failure: Exception, kind: str) -> None:
    with pytest.raises(UpstreamError) as caught:
        await adapter_for(Upstream(failure)).chat(chat_request(), "llama3.2")

    assert caught.value.kind == kind


async def test_unparseable_reply_is_a_bad_response() -> None:
    upstream = Upstream(httpx2.Response(200, text="<html>gateway timeout</html>"))

    with pytest.raises(UpstreamError) as caught:
        await adapter_for(upstream).chat(chat_request(), "llama3.2")

    assert caught.value.kind == "bad_response"


async def test_embed_forwards_the_format_and_concrete_model() -> None:
    reply = {
        "object": "list",
        "data": [{"object": "embedding", "embedding": "UaiSPA==", "index": 0}],
        "model": "nomic-embed-text",
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    }
    upstream = Upstream(httpx2.Response(200, json=reply))
    req = EmbeddingRequest.model_validate(
        {
            "model": "embed",
            "input": "hello",
            "encoding_format": "base64",
            "gateway": {"user_id": "u1"},
        }
    )

    result = await adapter_for(upstream).embed(req, "nomic-embed-text")

    assert upstream.requests[0].url.path == "/v1/embeddings"
    assert upstream.body() == {
        "model": "nomic-embed-text",
        "input": "hello",
        "encoding_format": "base64",
    }
    assert result.data[0].embedding == "UaiSPA=="

"""Streaming at the ASGI level, where a client disconnect can be simulated."""

import json
from collections.abc import AsyncGenerator

import anyio
import pytest
from starlette.types import Message, Scope

from llm_gateway.api.v1 import EventStreamResponse
from llm_gateway.observability.timeline import Timeline
from llm_gateway.pipeline import chat
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.providers.registry import Providers
from tests.fakes import TEST_KEY, FakeProvider, chat_request, gateway_app, unreachable_limiter

pytestmark = pytest.mark.anyio


def http_scope(path: str) -> Scope:
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},  # what uvicorn reports
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", f"Bearer {TEST_KEY}".encode()),
        ],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }


async def test_client_disconnect_closes_the_upstream_stream() -> None:
    fake = FakeProvider()
    fake.hang_at = 2  # the provider stalls after two chunks
    body = {"model": "standard", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    request = json.dumps(body | {"gateway": {"user_id": "u1"}}).encode()
    sent: list[Message] = []
    first_chunk_sent = anyio.Event()
    request_read = False

    async def receive() -> Message:
        nonlocal request_read
        if not request_read:
            request_read = True
            return {"type": "http.request", "body": request, "more_body": False}
        await first_chunk_sent.wait()
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        sent.append(message)
        if message["type"] == "http.response.body":
            first_chunk_sent.set()

    with anyio.fail_after(2):
        await gateway_app(fake)(http_scope("/v1/chat/completions"), receive, send)

    assert fake.stream_closed
    assert sent[0]["status"] == 200
    streamed = b"".join(m.get("body", b"") for m in sent[1:])
    assert b"Hello" in streamed and b"[DONE]" not in streamed


async def test_event_stream_response_closes_its_body_when_a_write_fails() -> None:
    closed = False

    async def events() -> AsyncGenerator[bytes]:
        nonlocal closed
        try:
            yield b"data: 1\n\n"
            yield b"data: 2\n\n"
        finally:
            closed = True

    async def receive() -> Message:
        await anyio.sleep_forever()
        raise AssertionError("unreachable")

    async def send(message: Message) -> None:
        if message["type"] == "http.response.body":
            raise OSError("client went away")

    with pytest.raises(OSError):
        await EventStreamResponse(events())(http_scope("/"), receive, send)
    assert closed


async def test_closing_the_relay_early_closes_the_upstream_stream() -> None:
    fake = FakeProvider()
    providers = Providers(chat={"ollama": fake}, embedding={})
    ctx = RequestContext("rid", Timeline(), "chat", "standard", "test-app", "u1", "default")
    events = await chat.open_stream(
        ctx, chat_request(stream=True), providers, unreachable_limiter()
    )
    await anext(events)
    await events.aclose()  # what the response does when the client leaves mid-write
    assert fake.stream_closed
    assert ctx.outcome == "interrupted"

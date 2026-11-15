"""The /v1 routes driven by the real OpenAI SDK: what it accepts, the apps will accept."""

from uuid import UUID

import openai
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from llm_gateway.auth.keys import AppKey
from llm_gateway.providers.base import UpstreamError
from llm_gateway.routing.rules import RoutingRule
from tests.fakes import AUTH_HEADER, TEST_KEY, FakeLookup, FakeProvider, gateway_app, key_store

GATEWAY = {"gateway": {"user_id": "u1"}}
MESSAGES: list[ChatCompletionMessageParam] = [{"role": "user", "content": "hi"}]
STREAM_BODY = {"model": "standard", "messages": MESSAGES, "stream": True} | GATEWAY


@pytest.fixture
def fake() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def http(fake: FakeProvider) -> TestClient:
    return TestClient(gateway_app(fake), headers=AUTH_HEADER)


@pytest.fixture
def sdk(http: TestClient) -> OpenAI:
    return OpenAI(
        base_url="http://testserver/v1", api_key=TEST_KEY, http_client=http, max_retries=0
    )


def test_chat_completion(sdk: OpenAI, fake: FakeProvider) -> None:
    raw = sdk.chat.completions.with_raw_response.create(
        model="standard", messages=MESSAGES, extra_body=GATEWAY
    )
    reply = raw.parse()
    assert reply.choices[0].message.content == "Hello there"
    assert reply.id == f"chatcmpl-{raw.headers['x-request-id']}"
    assert reply.usage is not None and reply.usage.total_tokens == 7
    assert fake.models == ["llama3.2"]


@pytest.mark.parametrize(("model", "routed"), [("lite", "gemma3:270m"), ("llama3.2", "llama3.2")])
def test_tier_aliases_and_concrete_ids_are_routed(
    sdk: OpenAI, fake: FakeProvider, model: str, routed: str
) -> None:
    reply = sdk.chat.completions.create(model=model, messages=MESSAGES, extra_body=GATEWAY)
    assert reply.model == routed
    assert fake.models == [routed]


def test_a_feature_rule_routes_that_features_requests(fake: FakeProvider) -> None:
    routing = {"summarize": RoutingRule(model="lite")}
    caller = AppKey(key_id=UUID(int=1), app_id="test-app", routing=routing)
    http = TestClient(gateway_app(fake, key_store(FakeLookup({TEST_KEY: caller}))))
    for feature in ("summarize", "default"):
        gateway = {"user_id": "u1", "feature": feature}
        body = {"model": "standard", "messages": MESSAGES, "gateway": gateway}
        assert http.post("/v1/chat/completions", json=body, headers=AUTH_HEADER).is_success
    assert fake.models == ["gemma3:270m", "llama3.2"]


def test_a_prompt_over_the_context_window_is_refused_before_the_call(
    sdk: OpenAI, fake: FakeProvider
) -> None:
    long = "word " * 4_000  # about 5,000 tokens; Ollama would silently drop the start
    with pytest.raises(openai.BadRequestError) as e:
        sdk.chat.completions.create(
            model="standard", messages=[{"role": "user", "content": long}], extra_body=GATEWAY
        )
    assert (e.value.code, e.value.param) == ("context_length_exceeded", "messages")
    assert fake.models == []


def test_unknown_model_is_404(sdk: OpenAI, fake: FakeProvider) -> None:
    with pytest.raises(openai.NotFoundError) as e:
        sdk.chat.completions.create(model="gpt-9", messages=MESSAGES, extra_body=GATEWAY)
    assert (e.value.code, e.value.param) == ("model_not_found", "model")
    assert fake.models == []


def test_stream_relays_chunks_under_one_id(sdk: OpenAI) -> None:
    raw = sdk.chat.completions.with_raw_response.create(
        model="standard", messages=MESSAGES, stream=True, extra_body=GATEWAY
    )
    chunks = list(raw.parse())
    assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Hello there"
    assert {c.id for c in chunks} == {f"chatcmpl-{raw.headers['x-request-id']}"}
    assert chunks[-1].choices[0].finish_reason == "stop"
    assert all(c.usage is None for c in chunks)  # the client didn't ask for usage


def test_stream_sends_usage_when_asked(sdk: OpenAI) -> None:
    stream = sdk.chat.completions.create(
        model="standard",
        messages=MESSAGES,
        stream=True,
        stream_options={"include_usage": True},
        extra_body=GATEWAY,
    )
    last = list(stream)[-1]
    assert last.choices == []
    assert last.usage is not None and last.usage.total_tokens == 7


def test_complete_stream_ends_with_done(http: TestClient) -> None:
    response = http.post("/v1/chat/completions", json=STREAM_BODY)
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.endswith("data: [DONE]\n\n")


@pytest.mark.parametrize("stream", [False, True])
def test_failure_before_the_first_chunk_is_an_http_error(
    sdk: OpenAI, fake: FakeProvider, stream: bool
) -> None:
    fake.error = UpstreamError("ollama", "timeout", "provider's own text")
    with pytest.raises(openai.APIStatusError) as e:
        sdk.chat.completions.create(
            model="standard", messages=MESSAGES, stream=stream, extra_body=GATEWAY
        )
    assert (e.value.status_code, e.value.code) == (504, "provider_timeout")
    assert "provider's own text" not in e.value.message


def test_failure_mid_stream_is_an_error_event(sdk: OpenAI, fake: FakeProvider) -> None:
    fake.error, fake.fail_at = UpstreamError("ollama", "connection", "reset"), 2
    received: list[object] = []
    with pytest.raises(openai.APIError) as e:
        for chunk in sdk.chat.completions.create(
            model="standard", messages=MESSAGES, stream=True, extra_body=GATEWAY
        ):
            received.append(chunk)
    assert len(received) == 2
    assert e.value.code == "provider_error"
    assert fake.stream_closed


def test_failed_stream_ends_without_done(http: TestClient, fake: FakeProvider) -> None:
    fake.error, fake.fail_at = UpstreamError("ollama", "server", "boom"), 1
    response = http.post("/v1/chat/completions", json=STREAM_BODY)
    assert response.status_code == 200  # already sent before the failure
    assert response.text.rstrip().splitlines()[-1].startswith('data: {"error":')
    assert "[DONE]" not in response.text


def test_embeddings(sdk: OpenAI, fake: FakeProvider) -> None:
    reply = sdk.embeddings.create(model="nomic-embed-text", input="hi", extra_body=GATEWAY)
    assert reply.data[0].embedding == [0.5, -0.25]
    assert fake.models == ["nomic-embed-text"]


def test_embeddings_take_no_tier_alias(sdk: OpenAI) -> None:
    with pytest.raises(openai.NotFoundError):
        sdk.embeddings.create(model="standard", input="hi", extra_body=GATEWAY)

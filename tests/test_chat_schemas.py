from typing import Any

import pytest
from pydantic import ValidationError

from llm_gateway.schemas.chat import (
    AssistantMessage,
    ChatCompletion,
    ChatCompletionRequest,
    JsonSchemaFormat,
)

HELLO = [{"role": "user", "content": "hi"}]


def request(**fields: Any) -> ChatCompletionRequest:
    body = {"model": "standard", "messages": HELLO, "gateway": {"user_id": "u1"}}
    return ChatCompletionRequest.model_validate(body | fields)


def test_fields_the_client_did_not_send_stay_unset() -> None:
    req = request()

    assert req.model_fields_set == {"model", "messages", "gateway"}
    assert req.temperature is None
    assert req.max_tokens is None
    assert req.n == 1
    assert req.stream is False
    assert req.gateway.feature == "default"


@pytest.mark.parametrize("field", ["logit_bias", "user", "reasoning_effort", "metadata"])
def test_fields_outside_the_allowlist_are_rejected(field: str) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        request(**{field: None})


def test_tool_call_conversation_is_accepted() -> None:
    req = request(
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "Weather in Pune?"}]},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city": "Pune"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "31C"},
        ],
        tools=[{"type": "function", "function": {"name": "weather", "parameters": {}}}],
        tool_choice="auto",
    )

    assert [m.role for m in req.messages] == ["system", "user", "assistant", "tool"]


def test_image_parts_are_rejected_with_a_clear_message() -> None:
    image = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}

    with pytest.raises(ValidationError, match="only text content parts are supported"):
        request(messages=[{"role": "user", "content": [image]}])


def test_assistant_message_needs_content_or_tool_calls() -> None:
    with pytest.raises(ValidationError, match="needs content or tool_calls"):
        request(messages=[{"role": "assistant"}])


def test_tool_message_needs_tool_call_id() -> None:
    with pytest.raises(ValidationError, match="tool_call_id"):
        request(messages=[{"role": "tool", "content": "31C"}])


@pytest.mark.parametrize(
    "fields",
    [
        {"messages": []},
        {"n": 2},
        {"temperature": 2.5},
        {"max_tokens": 10, "max_completion_tokens": 10},
        {"stop": ["a", "b", "c", "d", "e"]},
        {"gateway": {}},
        {"gateway": {"user_id": "u1", "feature": "Resume Review"}},
        {"tools": [{"type": "custom", "custom": {"name": "x"}}]},
    ],
)
def test_invalid_values_are_rejected(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        request(**fields)


def test_json_schema_format_reads_the_schema_key() -> None:
    req = request(
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": {"type": "object"}},
        }
    )

    assert isinstance(req.response_format, JsonSchemaFormat)
    assert req.response_format.json_schema.schema_ == {"type": "object"}


def test_our_reply_is_valid_history_on_the_next_turn() -> None:
    """Clients append the reply to their messages and send it back, so it must be valid input."""
    completion = ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "created": 0,
            "model": "some-model",
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "weather", "arguments": "{}"},
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }
    )

    reply = completion.model_dump(mode="json")["choices"][0]["message"]

    assert AssistantMessage.model_validate(reply).tool_calls


def test_tool_result_must_answer_an_earlier_tool_call() -> None:
    with pytest.raises(ValidationError, match="does not match an earlier assistant tool call"):
        request(
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "tool", "tool_call_id": "call_9", "content": "31C"},
            ]
        )

from llm_gateway.limits import tokens
from llm_gateway.schemas.embeddings import EmbeddingRequest
from tests.fakes import chat_request


def test_prompt_estimate_counts_text_tool_calls_and_tool_schemas() -> None:
    assert tokens.chat_prompt(chat_request()) == 1 + 4  # "hi", plus one message's overhead

    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}" * 10}}
    tool = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
    req = chat_request(
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "a" * 40}]},
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": "b" * 8},
        ],
        tools=[tool],
    )
    tool_chars = len(
        '[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]'
    )
    assert tokens.chat_prompt(req) == tokens.from_chars(40 + 21 + 8 + tool_chars) + 3 * 4


def test_output_cap_is_what_the_client_set_or_zero() -> None:
    assert tokens.output_cap(chat_request()) == 0
    assert tokens.output_cap(chat_request(max_tokens=300)) == 300
    assert tokens.output_cap(chat_request(max_completion_tokens=500)) == 500


def test_embedding_estimate_counts_each_input() -> None:
    def request(value: str | list[str]) -> EmbeddingRequest:
        return EmbeddingRequest.model_validate(
            {"model": "m", "input": value, "gateway": {"user_id": "u1"}}
        )

    assert tokens.embedding_input(request("abcdefgh")) == 2
    assert tokens.embedding_input(request(["a", "abcde"])) == 1 + 2

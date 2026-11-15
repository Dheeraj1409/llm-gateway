from typing import Any

import pytest
from pydantic import ValidationError

from llm_gateway.schemas.embeddings import EmbeddingRequest


def request(**fields: Any) -> EmbeddingRequest:
    body = {"model": "embed", "input": "hello", "gateway": {"user_id": "u1"}}
    return EmbeddingRequest.model_validate(body | fields)


@pytest.mark.parametrize("value", ["hello", ["a", "b"]])
def test_accepts_one_text_or_a_list(value: str | list[str]) -> None:
    assert request(input=value).input == value


def test_accepts_base64_which_the_openai_sdk_sends_by_default() -> None:
    assert request(encoding_format="base64").encoding_format == "base64"


@pytest.mark.parametrize("value", ["", [], [1, 2, 3], [[1, 2]]])
def test_rejects_empty_input_and_token_ids(value: Any) -> None:
    with pytest.raises(ValidationError):
        request(input=value)

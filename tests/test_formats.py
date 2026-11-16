"""Whether an answer is the JSON its response_format asked for."""

import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from llm_gateway.guardrails import formats
from llm_gateway.guardrails.formats import Format, InvalidSchema
from llm_gateway.schemas.chat import ChatCompletionRequest
from tests.fakes import chat_request

ORDER = {
    "type": "object",
    "properties": {
        "sku": {"type": "string"},
        "qty": {"type": "integer", "minimum": 1},
        "items": {"type": "array", "items": {"$ref": "#/$defs/item"}},
    },
    "required": ["sku", "qty"],
    "additionalProperties": False,
    "$defs": {"item": {"type": "object", "required": ["id"]}},
}


def with_schema(schema: dict[str, Any] | None) -> ChatCompletionRequest:
    spec: dict[str, Any] = {"name": "order"}
    if schema is not None:
        spec["schema"] = schema
    return chat_request(response_format={"type": "json_schema", "json_schema": spec})


def required(req: ChatCompletionRequest) -> Format:
    found = formats.required(req.response_format)
    assert found is not None
    return found


def test_text_or_no_response_format_asks_for_nothing() -> None:
    assert formats.required(None) is None
    assert formats.required(chat_request(response_format={"type": "text"}).response_format) is None


@pytest.mark.parametrize(
    ("answer", "kind"),
    [
        ('{"a": 1}', None),
        ('  {"a": 1}\n', None),
        ("[1, 2]", "not_object"),
        ('"just a string"', "not_object"),
        ('```json\n{"a": 1}\n```', "invalid_json"),
        ('Here it is: {"a": 1}', "invalid_json"),
        ('{"a": 1} and more', "invalid_json"),
        ('{"a": NaN}', "invalid_json"),
        ("", "invalid_json"),
    ],
)
def test_json_object_needs_one_json_object(answer: str, kind: str | None) -> None:
    problem = required(chat_request(response_format={"type": "json_object"})).check(answer)
    assert (problem and problem.kind) == kind


def test_a_schema_checks_the_answer_and_says_where_it_is_wrong() -> None:
    order = required(with_schema(ORDER))
    assert order.check('{"sku": "A1", "qty": 2, "items": [{"id": 1}]}') is None
    problem = order.check('{"sku": "A1", "qty": "2"}')
    assert problem is not None and problem.kind == "schema"
    assert problem.detail == 'at qty: "2" is not of type "integer"'
    problem = order.check('{"sku": "A1", "qty": 1, "items": [{}]}')
    assert problem is not None and problem.detail == 'at items/0: "id" is a required property'
    problem = order.check('{"qty": 1}')
    assert problem is not None and problem.detail.startswith("at the top level: ")


def test_a_schema_less_json_schema_needs_a_json_object() -> None:
    assert required(with_schema(None)).check("[1]") is not None
    assert required(with_schema(None)).check("{}") is None


def test_the_reprompt_names_the_format_and_the_problem() -> None:
    order = required(with_schema(ORDER))
    problem = order.check("{}")
    assert problem is not None
    assert order.reprompt(problem) == (
        'Your reply must be JSON that matches the schema "order", but at the top level: "sku" '
        "is a required property. Reply again with only the corrected JSON: no other text, no "
        "code fences."
    )


def test_a_long_problem_is_cut_short() -> None:
    problem = required(chat_request(response_format={"type": "json_object"})).check("x" * 5000)
    assert problem is not None and len(problem.detail) < 400


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "strin"},
        {"type": "string", "pattern": "("},
        {"$ref": "#/$defs/missing"},
        {"$ref": "http://127.0.0.1:1/schema.json"},
        {"$ref": "file:///etc/hostname"},
        {"$id": "https://schemas.internal/order", "$ref": "line.json"},
    ],
)
def test_a_schema_the_gateway_cant_use_is_refused(schema: dict[str, Any]) -> None:
    with pytest.raises(InvalidSchema):
        formats.required(with_schema(schema).response_format)


@pytest.fixture
def schema_server() -> Iterator[tuple[str, list[str]]]:
    """A server that would hand out a valid schema to anyone who fetched it."""
    fetched: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            fetched.append(self.path)
            payload = json.dumps({"type": "object"}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/schema+json")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", fetched
    server.shutdown()


def test_a_schema_is_never_fetched_even_when_it_could_be(
    schema_server: tuple[str, list[str]],
) -> None:
    url, fetched = schema_server
    with pytest.raises(InvalidSchema, match="Retrieval is disabled"):
        formats.required(with_schema({"$ref": f"{url}/order.json"}).response_format)
    assert fetched == []


def test_a_schema_is_compiled_once() -> None:
    first = required(with_schema(ORDER)).validator
    assert required(with_schema(dict(ORDER))).validator is first


def test_a_backtracking_pattern_cant_stall_the_check() -> None:
    evil = required(with_schema({"type": "object", "properties": {"s": {"pattern": "^(a+)+$"}}}))
    start = time.perf_counter()
    assert evil.check('{"s": "' + "a" * 40 + '!"}') is not None
    assert time.perf_counter() - start < 0.1

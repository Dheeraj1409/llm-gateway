"""Whether an answer is the JSON its request's response_format asked for.

    json_object   a JSON object
    json_schema   JSON that the schema accepts (a JSON object, if the request sent no schema)

Schemas are checked with jsonschema-rs (Rust): ~1 us for a small answer, where the Python
jsonschema package took ~170 us, and its regex engine bounds backtracking, so a schema's
`pattern` can't stall the event loop on a crafted answer. Each schema is compiled once. One the
gateway can't use is refused before anything else happens (InvalidSchema, a 400): invalid, or
with a $ref outside itself, which the gateway won't fetch (retrieval is off: a URL in a schema
would otherwise make it send requests on the client's behalf).
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import jsonschema_rs
from pydantic_core import from_json, to_json

from llm_gateway.schemas.chat import JsonObjectFormat, JsonSchemaFormat, ResponseFormat

FormatError = Literal["invalid_json", "not_object", "schema"]

_MAX_DETAIL = 300  # characters of the parser's or validator's message in a re-prompt


class InvalidSchema(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Problem:
    kind: FormatError
    # What's wrong, said to the model in the re-prompt. It can quote the answer, so it's never
    # logged.
    detail: str


@dataclass(frozen=True, slots=True)
class Format:
    """The JSON an answer must be."""

    name: str  # how the re-prompt names it
    validator: jsonschema_rs.Validator | None  # None: any JSON object

    def check(self, text: str) -> Problem | None:
        try:
            value = from_json(text, allow_inf_nan=False)
        except ValueError as e:
            return Problem("invalid_json", f"it is not valid JSON ({_short(str(e))})")
        if self.validator is None:
            return None if isinstance(value, dict) else Problem("not_object", "it is not an object")
        error = next(self.validator.iter_errors(value), None)
        if error is None:
            return None
        where = "/".join(str(part) for part in error.instance_path)
        return Problem("schema", _short(f"at {where or 'the top level'}: {error.message}"))

    def reprompt(self, problem: Problem) -> str:
        """The message that asks the model once more."""
        return (
            f"Your reply must be {self.name}, but {problem.detail}. Reply again with only the "
            "corrected JSON: no other text, no code fences."
        )


def required(response_format: ResponseFormat | None) -> Format | None:
    """The format the request asks for, if any. Raises InvalidSchema."""
    match response_format:
        case JsonObjectFormat():
            return Format("a JSON object", None)
        case JsonSchemaFormat(json_schema=spec) if spec.schema_ is not None:
            name = f'JSON that matches the schema "{spec.name}"'
            return Format(name, _compiled(to_json(spec.schema_).decode()))
        case JsonSchemaFormat():
            return Format("a JSON object", None)
        case _:
            return None


@lru_cache(maxsize=256)
def _compiled(schema: str) -> jsonschema_rs.Validator:
    try:
        return jsonschema_rs.validator_for(schema, offline=True)
    except (ValueError, jsonschema_rs.ReferencingError) as e:
        raise InvalidSchema(_short(str(e).partition("\n")[0])) from None


def _short(text: str) -> str:
    return text if len(text) <= _MAX_DETAIL else text[: _MAX_DETAIL - 1] + "…"

"""Google Gemini through its native generateContent API.

generateContent, not Google's newer Interactions API: like our contract it is stateless and
takes the whole history on every call, which caching, replay and fallback all rely on.

Translation, OpenAI -> Gemini:
- system and developer messages, wherever they appear, become `systemInstruction`.
- assistant is "model"; tool results are functionResponse parts in a "user" turn. Adjacent
  turns with the same role merge, so parallel results follow their calls (FC1, FC2, FR1, FR2).
- functionResponse needs the function name, which OpenAI's tool message lacks: it is looked
  up by tool_call_id (the request schema guarantees the id matches an earlier tool call).
- Call ids are never sent back. Google's examples pair calls and results by order, and once a
  fallback mixes histories there is no telling which ids Gemini issued.
- Gemini 3+ rejects a replayed function call without its thought signature, and our contract
  has no field to carry one. Every replayed call gets Google's documented bypass value.
  TODO(after the live smoke test): keep real signatures in Redis by tool-call id; bypass
  only on a miss.
"""

import time
import uuid
from collections.abc import AsyncGenerator
from typing import Any

import httpx2
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel
from pydantic_core import from_json, to_json

from llm_gateway.providers.base import UpstreamError
from llm_gateway.providers.http import (
    JSON_HEADERS,
    iter_sse_data,
    raise_for_status,
    upstream_errors,
)
from llm_gateway.schemas.chat import (
    AssistantMessage,
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionRequest,
    Choice,
    ChunkChoice,
    Content,
    Delta,
    DeveloperMessage,
    FinishReason,
    FunctionCall,
    FunctionCallDelta,
    JsonObjectFormat,
    JsonSchemaFormat,
    NamedToolChoice,
    ResponseMessage,
    SystemMessage,
    Tool,
    ToolCall,
    ToolCallDelta,
    ToolMessage,
    Usage,
    UserMessage,
)

BYPASS_SIGNATURE = "skip_thought_signature_validator"

_TOOL_CHOICE_MODES = {"auto": "AUTO", "none": "NONE", "required": "ANY"}

# Finish reasons that come with a usable answer. Anything else (MALFORMED_FUNCTION_CALL,
# MISSING_THOUGHT_SIGNATURE, OTHER, a value added later, ...) means there is nothing usable.
_FINISH_REASONS: dict[str, FinishReason] = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "CONTINUATION": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
    "ESCALATION": "content_filter",
}


class GeminiAdapter:
    def __init__(self, name: str, client: httpx2.AsyncClient) -> None:
        self.name = name
        self._client = client

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat(self, req: ChatCompletionRequest, model: str) -> ChatCompletion:
        body = to_json(build_body(req))
        async with upstream_errors(self.name):
            response = await self._client.post(
                f"models/{model}:generateContent", content=body, headers=JSON_HEADERS
            )
            await raise_for_status(self.name, response)
            reply = _Reply.model_validate_json(response.content)
        text, calls, reason = _read(reply)
        finish = _finish(self.name, reason, blocked=_blocked(reply), tool_calls=bool(calls))
        message = ResponseMessage(
            content=text or None, tool_calls=[_tool_call(c) for c in calls] or None
        )
        return ChatCompletion(
            id=_new_id("chatcmpl-"),
            created=int(time.time()),
            model=model,
            choices=[Choice(message=message, finish_reason=finish)],
            usage=_usage(reply.usage_metadata),
        )

    async def chat_stream(
        self, req: ChatCompletionRequest, model: str
    ) -> AsyncGenerator[ChatCompletionChunk]:
        body = to_json(build_body(req))
        stream = _Stream(self.name, model)
        async with (
            upstream_errors(self.name),
            self._client.stream(
                "POST",
                f"models/{model}:streamGenerateContent",
                params={"alt": "sse"},
                content=body,
                headers=JSON_HEADERS,
            ) as response,
        ):
            await raise_for_status(self.name, response)
            async for data in iter_sse_data(response):
                chunk = stream.feed(_Reply.model_validate_json(data))
                if chunk is not None:
                    yield chunk
        for chunk in stream.finish():
            yield chunk


# ---------------------------------------------------------------- request


def build_body(req: ChatCompletionRequest) -> dict[str, Any]:
    system: list[dict[str, Any]] = []
    contents: list[dict[str, Any]] = []
    tool_names: dict[str, str] = {}
    for message in req.messages:
        match message:
            case SystemMessage() | DeveloperMessage():
                system.extend(_text_parts(message.content))
            case UserMessage():
                _append(contents, "user", _text_parts(message.content))
            case AssistantMessage():
                parts = _text_parts(message.content)
                for i, call in enumerate(message.tool_calls or []):
                    tool_names[call.id] = call.function.name
                    part: dict[str, Any] = {
                        "functionCall": {
                            "name": call.function.name,
                            "args": _args(call.function.arguments),
                        }
                    }
                    if i == 0:  # Gemini signs only the first call of a step
                        part["thoughtSignature"] = BYPASS_SIGNATURE
                    parts.append(part)
                _append(contents, "model", parts)
            case ToolMessage():
                result = {
                    "name": tool_names[message.tool_call_id],
                    "response": {"output": _text(message.content)},
                }
                _append(contents, "user", [{"functionResponse": result}])

    body: dict[str, Any] = {"contents": contents}
    if system:
        body["systemInstruction"] = {"parts": system}
    if req.tools:
        body["tools"] = [{"functionDeclarations": [_declaration(t) for t in req.tools]}]
    if req.tool_choice is not None:
        body["toolConfig"] = {"functionCallingConfig": _calling_config(req.tool_choice)}
    if config := _generation_config(req):
        body["generationConfig"] = config
    return body


def _append(contents: list[dict[str, Any]], role: str, parts: list[dict[str, Any]]) -> None:
    if not parts:
        return
    if contents and contents[-1]["role"] == role:
        contents[-1]["parts"].extend(parts)
    else:
        contents.append({"role": role, "parts": parts})


def _text_parts(content: Content | None) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"text": content}] if content else []
    return [{"text": part.text} for part in content if part.text]


def _text(content: Content) -> str:
    return content if isinstance(content, str) else "".join(part.text for part in content)


def _args(arguments: str) -> dict[str, Any]:
    """Gemini wants an object; OpenAI's arguments are a JSON string the model wrote, which may
    not be one (e.g. written by another model before a fallback)."""
    try:
        value = from_json(arguments)
    except ValueError:
        value = None
    return value if isinstance(value, dict) else {"arguments": arguments}


def _declaration(tool: Tool) -> dict[str, Any]:
    fn = tool.function
    # Gemini requires a description; ours is optional.
    declaration: dict[str, Any] = {"name": fn.name, "description": fn.description or fn.name}
    if fn.parameters:
        declaration["parametersJsonSchema"] = fn.parameters  # JSON Schema as-is
    return declaration


def _calling_config(choice: str | NamedToolChoice) -> dict[str, Any]:
    if isinstance(choice, NamedToolChoice):
        return {"mode": "ANY", "allowedFunctionNames": [choice.function.name]}
    return {"mode": _TOOL_CHOICE_MODES[choice]}


def _generation_config(req: ChatCompletionRequest) -> dict[str, Any]:
    """Only what the client set. `n` is always 1, Gemini's default; `parallel_tool_calls` and
    tool `strict` have no equivalent. Gemini 4 / 3.6+ ignore temperature and top_p."""
    config: dict[str, Any] = {}
    if req.temperature is not None:
        config["temperature"] = req.temperature
    if req.top_p is not None:
        config["topP"] = req.top_p
    # Includes thinking tokens, the same meaning as OpenAI's max_completion_tokens.
    if (limit := req.max_completion_tokens or req.max_tokens) is not None:
        config["maxOutputTokens"] = limit
    if req.stop is not None:
        config["stopSequences"] = [req.stop] if isinstance(req.stop, str) else req.stop
    if req.seed is not None:
        config["seed"] = req.seed
    match req.response_format:
        case JsonObjectFormat():
            config["responseMimeType"] = "application/json"
        case JsonSchemaFormat(json_schema=spec):
            config["responseMimeType"] = "application/json"
            if spec.schema_ is not None:
                config["responseJsonSchema"] = spec.schema_
        case _:
            pass
    return config


# ---------------------------------------------------------------- response


class _Wire(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, extra="ignore")


class _FunctionCall(_Wire):
    name: str
    args: dict[str, Any] = {}
    id: str | None = None


class _Part(_Wire):
    text: str | None = None
    thought: bool = False  # a thinking summary, never shown as the answer
    function_call: _FunctionCall | None = None


class _Content(_Wire):
    parts: list[_Part] = []


class _Candidate(_Wire):
    content: _Content | None = None
    finish_reason: str | None = None


class _PromptFeedback(_Wire):
    block_reason: str | None = None


class _UsageMetadata(_Wire):
    # Google leaves zero counts out of its JSON.
    prompt_token_count: int = 0
    tool_use_prompt_token_count: int = 0
    candidates_token_count: int = 0
    thoughts_token_count: int = 0


class _Error(_Wire):
    message: str = ""


class _Reply(_Wire):
    """A whole reply, or one stream event (same shape, carrying only the new parts)."""

    candidates: list[_Candidate] = []
    prompt_feedback: _PromptFeedback = _PromptFeedback()
    usage_metadata: _UsageMetadata | None = None
    error: _Error | None = None  # only seen mid-stream


def _read(reply: _Reply) -> tuple[str, list[_FunctionCall], str | None]:
    """The answer text, function calls and Gemini's finish reason."""
    if not reply.candidates:
        return "", [], None
    candidate = reply.candidates[0]
    parts = candidate.content.parts if candidate.content else []
    text = "".join(p.text for p in parts if p.text and not p.thought)
    calls = [p.function_call for p in parts if p.function_call is not None]
    return text, calls, candidate.finish_reason


def _blocked(reply: _Reply) -> bool:
    """The prompt itself was blocked: no candidates at all, and a reason why."""
    return not reply.candidates and reply.prompt_feedback.block_reason is not None


def _finish(provider: str, reason: str | None, *, blocked: bool, tool_calls: bool) -> FinishReason:
    if blocked:
        return "content_filter"
    if reason is None:
        raise UpstreamError(provider, "bad_response", "reply has no finishReason")
    if (finish := _FINISH_REASONS.get(reason)) is None:
        raise UpstreamError(provider, "bad_response", f"finishReason {reason}")
    # Gemini has no finish reason for "called a tool"; the parts say so.
    return "tool_calls" if tool_calls else finish


def _tool_call(call: _FunctionCall) -> ToolCall:
    function = FunctionCall(name=call.name, arguments=to_json(call.args).decode())
    return ToolCall(id=call.id or _new_id("call_"), type="function", function=function)


def _usage(meta: _UsageMetadata | None) -> Usage:
    meta = meta or _UsageMetadata()
    prompt = meta.prompt_token_count + meta.tool_use_prompt_token_count
    # Thinking tokens are billed as output, and OpenAI counts reasoning inside completion_tokens.
    completion = meta.candidates_token_count + meta.thoughts_token_count
    return Usage(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
    )


def _new_id(prefix: str) -> str:
    return prefix + uuid.uuid4().hex[:24]


class _Stream:
    """Turns Gemini stream events into our chunks. Gemini has no [DONE]: the stream just ends,
    and the last event carries finishReason and the final usage."""

    def __init__(self, provider: str, model: str) -> None:
        self._provider = provider
        self._model = model
        self._id = _new_id("chatcmpl-")
        self._created = int(time.time())
        self._role_sent = False
        self._calls = 0
        self._reason: str | None = None
        self._blocked = False
        self._usage: _UsageMetadata | None = None

    def feed(self, event: _Reply) -> ChatCompletionChunk | None:
        if event.error is not None:
            raise UpstreamError(self._provider, "server", event.error.message or "error event")
        self._usage = event.usage_metadata or self._usage
        self._blocked = self._blocked or _blocked(event)
        text, calls, reason = _read(event)
        self._reason = reason or self._reason
        deltas = [
            ToolCallDelta(
                index=self._calls + i,
                id=call.id or _new_id("call_"),
                type="function",
                function=FunctionCallDelta(name=call.name, arguments=to_json(call.args).decode()),
            )
            for i, call in enumerate(calls)
        ]
        self._calls += len(deltas)
        # A thought signature can arrive alone in a part with empty text: nothing to send.
        if not text and not deltas:
            return None
        return self._chunk(Delta(content=text or None, tool_calls=deltas or None))

    def finish(self) -> list[ChatCompletionChunk]:
        if self._reason is None and not self._blocked:
            raise UpstreamError(self._provider, "connection", "stream ended before finishReason")
        finish = _finish(
            self._provider, self._reason, blocked=self._blocked, tool_calls=self._calls > 0
        )
        usage = ChatCompletionChunk(
            id=self._id,
            created=self._created,
            model=self._model,
            choices=[],
            usage=_usage(self._usage),
        )
        return [self._chunk(Delta(), finish), usage]

    def _chunk(self, delta: Delta, finish: FinishReason | None = None) -> ChatCompletionChunk:
        if not self._role_sent:
            delta.role = "assistant"
            self._role_sent = True
        return ChatCompletionChunk(
            id=self._id,
            created=self._created,
            model=self._model,
            choices=[ChunkChoice(delta=delta, finish_reason=finish)],
        )

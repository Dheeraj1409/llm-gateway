"""POST /v1/chat/completions, in OpenAI's shape.

Request fields are an explicit allowlist (see `StrictModel`). Optional fields default to
None, meaning "not sent": adapters forward only what the client set, so each provider
applies its own default.
"""

from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, BeforeValidator, Field, model_validator

from llm_gateway.schemas.common import GatewayOptions, StrictModel

FinishReason = Literal["stop", "length", "tool_calls", "content_filter"]

# ---------------------------------------------------------------- messages


class TextPart(StrictModel):
    type: Literal["text"]
    text: str


def _text_parts_only(value: Any) -> Any:
    """Images are out of scope. Without this check, an image part fails both union branches
    and the client sees "Input should be a valid string", which hides the real problem."""
    if isinstance(value, list):
        for part in value:
            if isinstance(part, dict) and part.get("type") != "text":
                raise ValueError(f"only text content parts are supported, got {part.get('type')!r}")
    return value


Content = Annotated[str | list[TextPart], BeforeValidator(_text_parts_only)]


class SystemMessage(StrictModel):
    role: Literal["system"]
    content: Content


class DeveloperMessage(StrictModel):
    role: Literal["developer"]
    content: Content


class UserMessage(StrictModel):
    role: Literal["user"]
    content: Content


class FunctionCall(StrictModel):
    name: str
    # JSON written by the model. It can be invalid JSON, so it stays a string.
    arguments: str


class ToolCall(StrictModel):
    id: str
    type: Literal["function"]
    function: FunctionCall


class AssistantMessage(StrictModel):
    """An earlier model reply that the client sends back as history."""

    role: Literal["assistant"]
    content: Content | None = None
    tool_calls: list[ToolCall] | None = None

    @model_validator(mode="after")
    def _has_content_or_tool_calls(self) -> Self:
        if self.content is None and not self.tool_calls:
            raise ValueError("an assistant message needs content or tool_calls")
        return self


class ToolMessage(StrictModel):
    """The result of running a tool the model asked for."""

    role: Literal["tool"]
    content: Content
    tool_call_id: str


Message = Annotated[
    SystemMessage | DeveloperMessage | UserMessage | AssistantMessage | ToolMessage,
    Field(discriminator="role"),
]

# ---------------------------------------------------------------- tools

ToolName = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]


class FunctionDefinition(StrictModel):
    name: ToolName
    description: str | None = None
    parameters: dict[str, Any] | None = None  # JSON Schema of the arguments
    strict: bool | None = None


class Tool(StrictModel):
    type: Literal["function"]
    function: FunctionDefinition


class ToolChoiceFunction(StrictModel):
    name: ToolName


class NamedToolChoice(StrictModel):
    """Forces the model to call this one tool."""

    type: Literal["function"]
    function: ToolChoiceFunction


# ---------------------------------------------------------------- response_format


class TextFormat(StrictModel):
    type: Literal["text"]


class JsonObjectFormat(StrictModel):
    type: Literal["json_object"]


class JsonSchema(StrictModel):
    name: ToolName
    description: str | None = None
    # `schema` would shadow a BaseModel attribute, hence the alias.
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    strict: bool | None = None


class JsonSchemaFormat(StrictModel):
    type: Literal["json_schema"]
    json_schema: JsonSchema


ResponseFormat = Annotated[
    TextFormat | JsonObjectFormat | JsonSchemaFormat, Field(discriminator="type")
]

# ---------------------------------------------------------------- request


class StreamOptions(StrictModel):
    # Adds one final chunk carrying token usage, after the last content chunk.
    include_usage: bool = False


class ChatCompletionRequest(StrictModel):
    # A tier alias (lite / standard / pro / reasoning) or a concrete model id.
    # The router resolves it.
    model: str = Field(min_length=1)
    messages: list[Message] = Field(min_length=1)
    gateway: GatewayOptions

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stop: str | Annotated[list[str], Field(max_length=4)] | None = None
    seed: int | None = None
    # n > 1 multiplies cost and would give the cache several answers for one key.
    n: Literal[1] = 1
    stream: bool = False
    stream_options: StreamOptions | None = None
    tools: list[Tool] | None = None
    tool_choice: Literal["none", "auto", "required"] | NamedToolChoice | None = None
    parallel_tool_calls: bool | None = None
    response_format: ResponseFormat | None = None

    @model_validator(mode="after")
    def _one_output_limit(self) -> Self:
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            raise ValueError("send max_tokens or max_completion_tokens, not both")
        return self

    @model_validator(mode="after")
    def _tool_results_answer_earlier_calls(self) -> Self:
        """OpenAI rejects these too. Adapters rely on it: Gemini needs the function name,
        which only the matching tool call carries."""
        call_ids: set[str] = set()
        for i, message in enumerate(self.messages):
            if isinstance(message, AssistantMessage):
                call_ids.update(call.id for call in message.tool_calls or [])
            elif isinstance(message, ToolMessage) and message.tool_call_id not in call_ids:
                raise ValueError(
                    f"messages.{i}.tool_call_id {message.tool_call_id!r} does not match "
                    "an earlier assistant tool call"
                )
        return self


# ---------------------------------------------------------------- response (stream=false)


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ResponseMessage(BaseModel):
    # Every field here must also be accepted by AssistantMessage, because clients append
    # this message to their history and send it back on the next turn.
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: list[ToolCall] | None = None


class Choice(BaseModel):
    index: int = 0
    message: ResponseMessage
    finish_reason: FinishReason


class ChatCompletion(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int  # unix seconds
    model: str  # the concrete model that answered, never the tier alias
    choices: list[Choice]
    usage: Usage


# ---------------------------------------------------------------- stream chunks (stream=true)
# Sent as SSE events `data: <chunk json>`, ended by `data: [DONE]`. Every delta field is
# optional because each chunk carries only the new piece.


class FunctionCallDelta(BaseModel):
    name: str | None = None
    arguments: str | None = None  # a fragment; the client concatenates fragments


class ToolCallDelta(BaseModel):
    index: int  # which tool call this fragment belongs to
    id: str | None = None  # only on the first fragment of each tool call
    type: Literal["function"] | None = None
    function: FunctionCallDelta | None = None


class Delta(BaseModel):
    role: Literal["assistant"] | None = None  # only on the first chunk
    content: str | None = None
    tool_calls: list[ToolCallDelta] | None = None


class ChunkChoice(BaseModel):
    index: int = 0
    delta: Delta
    finish_reason: FinishReason | None = None  # set on the last content chunk


class ChatCompletionChunk(BaseModel):
    id: str  # the same on every chunk of one response
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    # Empty on the usage chunk.
    choices: list[ChunkChoice]
    # Only on the final chunk, and only when stream_options.include_usage is true.
    usage: Usage | None = None

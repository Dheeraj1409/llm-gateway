"""The input guardrails step of the chat pipeline: the first step, before routing.

    scan    the new turn (the messages after the model's last reply): users' messages and tool
            results for signs of prompt injection (guardrails/scan.py), users' messages for the
            feature's deny phrases. Earlier turns were scanned when they were new; scanning them
            again would flag (or block) a conversation on every later turn for one old message
    mask    every message: personal data becomes placeholders (guardrails/pii.py)

Everything after this step sees the masked request only: the router's token estimate, the cache
key and the stored answer, the provider, the logs. So the cache holds masked answers, and a hit
is restored with the values of the request it answers: two users who ask the same question with
their own phone numbers can share an answer, and neither sees the other's number.

System and developer messages are the app's own: masked, not scanned. Tool results are scanned
for injection, since that is where text from outside (web pages, documents, emails) enters a
conversation; deny phrases are about what users ask, so only their messages are checked.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from llm_gateway.errors import GuardrailError
from llm_gateway.guardrails import pii, scan
from llm_gateway.guardrails.pii import Masker, StreamRestorer
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.schemas.chat import (
    AssistantMessage,
    ChatCompletion,
    ChatCompletionRequest,
    ChunkChoice,
    Content,
    FunctionCallDelta,
    Message,
    TextPart,
    ToolCall,
    ToolCallDelta,
    ToolMessage,
    UserMessage,
)


@dataclass(frozen=True, slots=True)
class Checked:
    req: ChatCompletionRequest  # masked: what the rest of the pipeline sees
    values: Mapping[str, str] | None  # placeholder -> value, put back into the answer; or None


def check(ctx: RequestContext, req: ChatCompletionRequest) -> Checked:
    """Raises GuardrailError if the feature refuses the request. Sets ctx's guardrail fields."""
    policy = ctx.guardrails
    with ctx.timeline.step("guardrails"):
        _scan(ctx, req)
        if policy.pii == "off":
            return Checked(req, None)
        masker = Masker()
        messages = [_masked(m, masker) for m in req.messages]
    if not masker.values:
        return Checked(req, None)
    ctx.pii_masked = masker.counts
    masked = req.model_copy(update={"messages": messages})
    return Checked(masked, masker.values if policy.restore else None)


def masked(req: ChatCompletionRequest) -> ChatCompletionRequest:
    """The request with every value masked, whatever the feature's policy: for copies kept after
    the request has ended, like the request log's."""
    masker = Masker()
    messages = [_masked(m, masker) for m in req.messages]
    return req.model_copy(update={"messages": messages}) if masker.values else req


def _scan(ctx: RequestContext, req: ChatCompletionRequest) -> None:
    policy = ctx.guardrails
    if policy.injection == "off" and not policy.deny:
        return
    for i in range(_new_turn(req.messages), len(req.messages)):
        message = req.messages[i]
        if not isinstance(message, UserMessage | ToolMessage):
            continue
        text = scan.normalize(_text(message.content))
        param = f"messages.{i}.content"
        if policy.deny and isinstance(message, UserMessage):
            if (phrase := scan.denied(text, policy.deny)) is not None:
                ctx.denied = phrase
                raise GuardrailError(
                    "the request was refused by the app's guardrails: it asks for something "
                    "this feature doesn't allow",
                    param=param,
                    code="disallowed_request",
                )
        if policy.injection != "off" and ctx.injection is None:
            ctx.injection = scan.injection(text)
            if ctx.injection is not None and policy.injection == "block":
                raise GuardrailError(
                    "the request was refused by the app's guardrails: it looks like a prompt "
                    "injection",
                    param=param,
                    code="prompt_injection",
                )


def _new_turn(messages: list[Message]) -> int:
    """The index of the first message after the model's last reply."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], AssistantMessage):
            return i + 1
    return 0


def _text(content: Content) -> str:
    return content if isinstance(content, str) else "\n".join(part.text for part in content)


def _masked(message: Message, masker: Masker) -> Message:
    """The message with its values masked; the same object if it held none."""
    update: dict[str, object] = {}
    if message.content is not None:
        content = _masked_content(message.content, masker)
        if content is not message.content:
            update["content"] = content
    if isinstance(message, AssistantMessage) and message.tool_calls:
        calls = [_masked_call(call, masker) for call in message.tool_calls]
        if any(new is not old for new, old in zip(calls, message.tool_calls, strict=True)):
            update["tool_calls"] = calls
    return message.model_copy(update=update) if update else message


def _masked_content(content: Content, masker: Masker) -> Content:
    if isinstance(content, str):
        return masker.mask(content)
    parts = [_masked_part(part, masker) for part in content]
    return (
        parts if any(new is not old for new, old in zip(parts, content, strict=True)) else content
    )


def _masked_part(part: TextPart, masker: Masker) -> TextPart:
    text = masker.mask(part.text)
    return part if text is part.text else part.model_copy(update={"text": text})


def _masked_call(call: ToolCall, masker: Masker) -> ToolCall:
    """Arguments are JSON; no value holds a quote or a backslash, so they stay valid JSON."""
    arguments = masker.mask(call.function.arguments)
    if arguments is call.function.arguments:
        return call
    return call.model_copy(
        update={"function": call.function.model_copy(update={"arguments": arguments})}
    )


def restore(reply: ChatCompletion, values: Mapping[str, str]) -> ChatCompletion:
    """Puts the values back into the answer and its tool calls' arguments, in place."""
    message = reply.choices[0].message
    if message.content:
        message.content = pii.restore(message.content, values)
    for call in message.tool_calls or ():
        call.function.arguments = pii.restore(call.function.arguments, values)
    return reply


class ChunkRestorer:
    """restore() for a stream's chunks. Text that could be the start of a placeholder is held
    back until the next chunk shows whether it is; the last chunk (with finish_reason) gets
    whatever is still held."""

    __slots__ = ("_calls", "_content", "_values")

    def __init__(self, values: Mapping[str, str]) -> None:
        self._values = values
        self._content = StreamRestorer(values)
        self._calls: dict[int, StreamRestorer] = {}  # by tool call index

    def __call__(self, choice: ChunkChoice) -> None:
        """Restores the choice's delta in place."""
        delta = choice.delta
        if delta.content:
            delta.content = self._content.feed(delta.content)
        for call in delta.tool_calls or ():
            if call.function is not None and call.function.arguments:
                arguments = self._calls.setdefault(call.index, StreamRestorer(self._values))
                call.function.arguments = arguments.feed(call.function.arguments)
        if choice.finish_reason is None:
            return
        if held := self._content.flush():
            delta.content = (delta.content or "") + held
        for index, arguments in self._calls.items():
            if held := arguments.flush():
                rest = ToolCallDelta(index=index, function=FunctionCallDelta(arguments=held))
                delta.tool_calls = [*(delta.tool_calls or ()), rest]

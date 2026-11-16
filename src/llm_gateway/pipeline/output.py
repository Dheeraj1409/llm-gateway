"""The output guardrails step of the chat pipeline: after the provider call, before the cache
stores the answer and before the masked values are put back.

    format  for requests with a response_format: the answer must be the JSON asked for
            (guardrails/formats.py). If it isn't, the model that wrote it is asked once more,
            with its answer and what is wrong with it; the second answer goes out
    leaks   personal data in the answer that the request didn't hold (guardrails/leaks.py):
            flagged, redacted or blocked, as the feature says

Both look at the answer as the model wrote it, masked: the request's values are placeholders
there, so a value found is one the model brought. The cache stores only answers that passed
both, or weren't checked, so a cache hit needs no checks.

Streams can't take back what has gone out. Features that redact or block are checked as the
answer streams, holding back what could still be part of a value (about one token); features
that flag are checked once the stream ends, which costs the stream nothing. The format is checked
at the end too, and flagged: re-asking would need the whole answer held back, which takes away
what streaming is for.
"""

from collections.abc import Iterator
from dataclasses import dataclass

from llm_gateway.errors import InvalidRequestError
from llm_gateway.guardrails import formats, leaks, pii
from llm_gateway.guardrails.formats import Format, Problem
from llm_gateway.guardrails.leaks import StreamScanner, Tally
from llm_gateway.guardrails.policy import LeakAction
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.pipeline.guardrails import ChunkRestorer
from llm_gateway.schemas.chat import (
    AssistantMessage,
    ChatCompletion,
    ChatCompletionRequest,
    ChunkChoice,
    FunctionCall,
    FunctionCallDelta,
    Message,
    ToolCall,
    ToolCallDelta,
    UserMessage,
)


@dataclass(frozen=True, slots=True)
class Checks:
    """What this request's answer is checked for."""

    leaks: LeakAction
    known: frozenset[str]  # the request's own values, for features that don't mask them
    format: Format | None  # None: not checked
    reprompt: bool  # whether a wrong format is asked for once more


def prepare(ctx: RequestContext, req: ChatCompletionRequest) -> Checks:
    """Raises InvalidRequestError for a response_format schema the gateway can't check. `req`
    is the request as the input guardrails left it."""
    policy = ctx.guardrails
    required = None
    if policy.format != "off":
        try:
            required = formats.required(req.response_format)
        except formats.InvalidSchema as e:
            param = "response_format.json_schema.schema"
            raise InvalidRequestError(f"{param}: {e}", param=param) from None
    known = frozenset[str]()
    if policy.leaks != "off" and policy.pii == "off":
        known = frozenset(_values(req.messages))
    return Checks(policy.leaks, known, required, policy.format == "reprompt")


def _values(messages: list[Message]) -> Iterator[str]:
    for message in messages:
        texts: list[str] = []
        if isinstance(message.content, str):
            texts.append(message.content)
        elif message.content is not None:
            texts += (part.text for part in message.content)
        if isinstance(message, AssistantMessage):
            texts += (call.function.arguments for call in message.tool_calls or ())
        for text in texts:
            for start, end, kind in pii.find(text):
                yield pii.value_key(kind, text[start:end])


def format_problem(checks: Checks, reply: ChatCompletion) -> Problem | None:
    """What is wrong with a complete answer's format. Answers cut short by the output cap
    (finish_reason "length") aren't checked: asking again with the same cap won't help, and
    the client can see why."""
    choice = reply.choices[0]
    if checks.format is None or choice.finish_reason != "stop" or choice.message.tool_calls:
        return None
    return checks.format.check(choice.message.content or "")


def reprompt_request(
    req: ChatCompletionRequest, checks: Checks, reply: ChatCompletion, problem: Problem
) -> ChatCompletionRequest:
    """The request again, with the wrong answer and what is wrong with it."""
    assert checks.format is not None
    answer = AssistantMessage(role="assistant", content=reply.choices[0].message.content or "")
    ask = UserMessage(role="user", content=checks.format.reprompt(problem))
    return req.model_copy(update={"messages": [*req.messages, answer, ask]})


def check_leaks(ctx: RequestContext, checks: Checks, reply: ChatCompletion) -> None:
    """Checks the answer's text and its tool calls' arguments; redacts or blocks in place."""
    if checks.leaks == "off":
        return
    choice = reply.choices[0]
    message, tally, redact = choice.message, Tally(ctx.leaks), checks.leaks == "redact"
    if message.content and (found := leaks.find(message.content, checks.known)):
        tally.add(message.content, found)
        if redact:
            message.content = leaks.redact(message.content, found)
    for call in message.tool_calls or ():
        arguments = call.function.arguments
        if found := leaks.find(arguments, checks.known):
            tally.add(arguments, found)
            if redact:
                call.function.arguments = leaks.redact(arguments, found)
    if ctx.leaks and checks.leaks == "block":
        message.content, message.tool_calls = "", None
        choice.finish_reason = ctx.finish_reason = "content_filter"


class StreamGuard:
    """The output checks and the restore for one stream. Call it with each chunk's choice, and
    call finish() once the stream has ended, however it ended. `blocked` is set on the chunk a
    leak stopped the stream at: its last."""

    __slots__ = ("_calls", "_checks", "_leaks", "_restorer", "blocked")

    def __init__(self, ctx: RequestContext, checks: Checks, restorer: ChunkRestorer | None) -> None:
        self._checks = checks
        self._restorer = restorer
        self._leaks = None
        if checks.leaks in ("redact", "block"):
            self._leaks = _LeakFilter(checks.known, Tally(ctx.leaks), block=checks.leaks == "block")
        self._calls: dict[int, _Call] = {}  # tool calls as they came, by index
        self.blocked = False

    def __call__(self, ctx: RequestContext, choice: ChunkChoice) -> None:
        """Changes the choice in place to what the client gets."""
        for delta in choice.delta.tool_calls or ():
            call = self._calls.setdefault(delta.index, _Call())
            call.id = call.id or delta.id
            if (function := delta.function) is not None:
                call.name = call.name or function.name
                if function.arguments:
                    call.arguments.append(function.arguments)
        if self._leaks is not None:
            self._leaks(choice)
            if self._leaks.blocked:
                self.blocked = True
                choice.finish_reason = ctx.finish_reason = "content_filter"
        if self._restorer is not None:
            self._restorer(choice)

    def finish(self, ctx: RequestContext) -> None:
        """The checks that wait for the whole answer: leaks, for features that flag, and the
        format of a complete answer."""
        checks, answer = self._checks, "".join(ctx.output_text)
        if checks.leaks == "flag":
            tally = Tally(ctx.leaks)
            for text in (answer, *("".join(c.arguments) for c in self._calls.values())):
                tally.add(text, leaks.find(text, checks.known))
        if checks.format is None or ctx.outcome != "ok" or ctx.finish_reason != "stop":
            return
        if not self._calls and (problem := checks.format.check(answer)):
            ctx.format_error = problem.kind

    def tool_calls(self) -> list[ToolCall] | None:
        """The stream's tool calls as the model wrote them, joined up; None if there were none."""
        if not self._calls:
            return None
        return [
            ToolCall(
                id=call.id or "",
                type="function",
                function=FunctionCall(name=call.name or "", arguments="".join(call.arguments)),
            )
            for _, call in sorted(self._calls.items())
        ]


class _Call:
    __slots__ = ("arguments", "id", "name")

    def __init__(self) -> None:
        self.id: str | None = None
        self.name: str | None = None
        self.arguments: list[str] = []


class _LeakFilter:
    """StreamScanner for a choice's texts: its content and each tool call's arguments. `blocked`
    is set once a leak has stopped the stream."""

    __slots__ = ("_block", "_calls", "_content", "_known", "_tally", "blocked")

    def __init__(self, known: frozenset[str], tally: Tally, *, block: bool) -> None:
        self._known, self._tally, self._block = known, tally, block
        self._content = self._scanner()
        self._calls: dict[int, StreamScanner] = {}  # by tool call index
        self.blocked = False

    def __call__(self, choice: ChunkChoice) -> None:
        """Changes the choice's delta in place."""
        delta = choice.delta
        if delta.content:
            delta.content = self._out(self._content, self._content.feed(delta.content))
        for call in delta.tool_calls or ():
            if call.function is not None and call.function.arguments:
                if (scanner := self._calls.get(call.index)) is None:
                    scanner = self._calls[call.index] = self._scanner()
                call.function.arguments = self._out(scanner, scanner.feed(call.function.arguments))
        if self.blocked or choice.finish_reason is None:
            return
        if held := self._out(self._content, self._content.flush()):
            delta.content = (delta.content or "") + held
        for index, scanner in self._calls.items():
            if held := self._out(scanner, scanner.flush()):
                rest = ToolCallDelta(index=index, function=FunctionCallDelta(arguments=held))
                delta.tool_calls = [*(delta.tool_calls or ()), rest]

    def _out(self, scanner: StreamScanner, text: str) -> str:
        self.blocked |= scanner.blocked
        return text

    def _scanner(self) -> StreamScanner:
        return StreamScanner(self._known, self._tally, block=self._block)

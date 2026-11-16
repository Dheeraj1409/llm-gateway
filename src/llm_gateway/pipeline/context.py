from dataclasses import dataclass, field
from typing import Literal

from llm_gateway.cache.entry import Entry
from llm_gateway.cache.policy import DEFAULT_POLICY, CachePolicy
from llm_gateway.cache.policy import Option as CacheOption
from llm_gateway.cache.policy import Result as CacheResult
from llm_gateway.cache.policy import Semantic as CacheSemantic
from llm_gateway.guardrails.formats import FormatError
from llm_gateway.guardrails.policy import DEFAULT_GUARDRAILS, GuardrailPolicy
from llm_gateway.limits.budget import Budgets, BudgetStatus
from llm_gateway.limits.rate import LimitName, RateLimits, Status
from llm_gateway.observability.timeline import LLM_STEP, Timeline
from llm_gateway.providers.base import UpstreamError, UpstreamErrorKind
from llm_gateway.routing.catalog import ChatModel, EmbeddingModel, Price
from llm_gateway.routing.rules import Arm, RouteSource, RoutingRule
from llm_gateway.schemas.chat import ChatCompletionRequest, FinishReason, ResponseMessage

Outcome = Literal["ok", "error", "interrupted"]
# fixed: the second answer is the JSON asked for. unfixed: it isn't either. failed: the second
# call failed, so the first answer went out.
Reprompt = Literal["fixed", "unfixed", "failed"]
_LEAK_ACTIONS = {"flag": "flagged", "redact": "redacted", "block": "blocked"}


@dataclass(slots=True)
class RequestContext:
    """One request's state. The steps fill it in. The middleware turns it into the log line,
    the metrics and the trace once the response has been sent."""

    request_id: str
    timeline: Timeline
    endpoint: Literal["chat", "embeddings"]
    requested_model: str  # as sent: a tier alias or a concrete id
    app_id: str
    user_id: str
    feature: str
    stream: bool = False
    limits: RateLimits = RateLimits()  # the app's, cached with its key
    budgets: Budgets = Budgets()  # the app's, cached with its key
    rule: RoutingRule | None = None  # the app's rule for this feature, cached with its key
    cache_policy: CachePolicy = DEFAULT_POLICY  # the feature's, cached with the app's key
    cache_option: CacheOption = "auto"  # the request's gateway.cache
    guardrails: GuardrailPolicy = DEFAULT_GUARDRAILS  # the feature's, cached with the app's key
    log_days: int | None = None  # the app's: None if request_log doesn't keep its requests

    # Input guardrails (pipeline/guardrails.py). Never the values themselves: this is logged.
    pii_masked: dict[str, int] = field(default_factory=dict[str, int])  # values masked, by type
    injection: str | None = None  # the kind of prompt-injection sign found in the new turn
    denied: str | None = None  # the feature's deny phrase found, which refused the request

    prompt_estimate: int = 0  # our count before the call (limits/tokens.py): routing, limits
    route: RouteSource | None = None  # set once routed: whether the rule or the request chose
    experiment: Arm | None = None
    # None: the app has no rate limits. Else the check's status, or the limit that refused it.
    rate_limit: Status | LimitName | None = None
    # None: the app has no budgets. Else "ok", or why it was refused.
    budget: BudgetStatus | None = None

    # None: not a chat request, or it didn't get as far as the cache. See cache/policy.py.
    cache: CacheResult | None = None
    cache_semantic: CacheSemantic | None = None  # semantic features: searched, or why not
    cache_similarity: float | None = None  # the served entry's, or else the nearest one's
    cache_hit: Entry | None = None  # the answer served

    circuit_open: list[str] = field(default_factory=list)  # models skipped: out of rotation
    attempt_errors: list[str] = field(default_factory=list)  # each failed attempt's detail

    # From here on: the latest attempt, which is the one that answered if any did.
    provider: str | None = None  # set when a call starts: without one, no model was called
    model: str | None = None  # the concrete model called
    price: Price | None = None  # that model's
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: FinishReason | None = None
    # Stays "interrupted" if the call never finished: the client left, or the server stopped.
    outcome: Outcome = "interrupted"
    upstream_error: UpstreamErrorKind | None = None
    upstream_detail: str | None = None  # can hold the provider's own message, so logs only
    output_chars: int = 0  # streamed so far: the output estimate if no usage chunk arrives
    output_text: list[str] = field(default_factory=list[str])  # streamed content, in pieces
    cost: int | None = None  # nano-dollars charged; set once the request has settled

    # For request_log (observability/request_log.py). The request as the input guardrails passed
    # it: what the model is sent. The answer as the model wrote it (masked, before the values
    # go back in), set only for apps that keep their requests.
    checked_request: ChatCompletionRequest | None = None
    answer: ResponseMessage | None = None

    # Output guardrails (pipeline/output.py), on the answer that went out. Never values.
    leaks: dict[str, int] = field(default_factory=dict[str, int])  # values the model brought
    format_error: FormatError | None = None  # what was wrong with the (first) answer's format
    reprompt: Reprompt | None = None  # set if the model was asked once more

    @property
    def flagged(self) -> bool:
        """A prompt injection was found, and the request went through."""
        return self.injection is not None and self.guardrails.injection == "flag"

    @property
    def leak_action(self) -> str | None:
        """What was done about the leaks found: flagged, redacted or blocked."""
        return _LEAK_ACTIONS.get(self.guardrails.leaks) if self.leaks else None

    @property
    def format_failed(self) -> bool:
        """The answer that went out isn't the JSON the request asked for."""
        return self.format_error is not None and self.reprompt != "fixed"

    @property
    def answer_clean(self) -> bool:
        """The answer passed the output checks, or wasn't checked: the cache may store it."""
        return not self.leaks and not self.format_failed

    @property
    def flags(self) -> list[str]:
        """What the checks found and let through, for x-gateway-flagged."""
        flags: list[str] = []
        if self.flagged:
            flags.append("prompt_injection")
        if self.leak_action == "flagged":
            flags.append("pii_leak")
        if self.format_failed:
            flags.append("invalid_format")
        return flags

    @property
    def completion_id(self) -> str:
        """The response id, so an id a client reports leads straight to our logs."""
        return f"chatcmpl-{self.request_id}"

    def calling(self, model: ChatModel | EmbeddingModel) -> None:
        """Set when an attempt starts, not when routed: a request the limits refuse never
        reached a model, and a fallback changes the model between attempts."""
        self.provider, self.model, self.price = model.provider, model.id, model.price
        self.outcome, self.upstream_error, self.upstream_detail = "interrupted", None, None

    def fail(self, error: UpstreamError) -> None:
        self.outcome = "error"
        self.upstream_error = error.kind
        self.upstream_detail = str(error)
        self.attempt_errors.append(self.upstream_detail)

    def end_call(self, start: int) -> None:
        """Records the attempt that started at `start` as an LLM step on the timeline."""
        self.timeline.add(
            LLM_STEP, start, error=self.upstream_error, provider=self.provider, model=self.model
        )

import time
from dataclasses import dataclass
from typing import Literal

import structlog

from llm_gateway.schemas.chat import FinishReason

log = structlog.get_logger()

Outcome = Literal["ok", "error", "interrupted"]


@dataclass(slots=True)
class RequestContext:
    """One request's state: the steps fill it in, and it is logged once when the call ends."""

    request_id: str
    started: float  # perf_counter() when the request reached the gateway
    endpoint: Literal["chat", "embeddings"]
    requested_model: str  # as sent: a tier alias or a concrete id
    app_id: str
    user_id: str
    feature: str
    stream: bool = False

    provider: str | None = None
    model: str | None = None  # the concrete model it was routed to
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: FinishReason | None = None
    ttft_ms: float | None = None
    # Stays "interrupted" if the call never finished: the client left, or the server stopped.
    outcome: Outcome = "interrupted"
    error: str | None = None  # internal: can hold the provider's own message, so logs only

    @property
    def completion_id(self) -> str:
        """The response id, so an id a client reports leads straight to our logs."""
        return f"chatcmpl-{self.request_id}"

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.started) * 1000, 2)

    def fail(self, detail: str) -> None:
        self.outcome = "error"
        self.error = detail

    def log_finished(self) -> None:
        log.info(
            "llm_call",
            endpoint=self.endpoint,
            requested_model=self.requested_model,
            provider=self.provider,
            model=self.model,
            stream=self.stream,
            app_id=self.app_id,
            user_id=self.user_id,
            feature=self.feature,
            outcome=self.outcome,
            error=self.error,
            finish_reason=self.finish_reason,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            ttft_ms=self.ttft_ms,
            duration_ms=self.elapsed_ms(),
        )

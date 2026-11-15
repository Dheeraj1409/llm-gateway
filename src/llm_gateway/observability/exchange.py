from dataclasses import dataclass

from llm_gateway.errors import ErrorBody
from llm_gateway.observability.timeline import Timeline
from llm_gateway.pipeline.context import RequestContext


@dataclass(frozen=True, slots=True)
class Exchange:
    """One finished HTTP request: what its log line, metrics and trace are built from."""

    request_id: str
    method: str
    path: str
    route: str | None  # the matched route's template, e.g. "/v1/chat/completions"
    status: int | None  # None if no response started
    error: ErrorBody | None  # the error the client got, if any
    crash: Exception | None  # an unhandled exception: a bug
    timeline: Timeline
    ctx: RequestContext | None  # set once the route has the body and the caller
    traceparent: str | None  # the caller's W3C trace context, to join its trace
    tracestate: str | None

    @property
    def routed(self) -> RequestContext | None:
        """The context, if the request reached the routing step and got a model."""
        return self.ctx if self.ctx is not None and self.ctx.provider is not None else None

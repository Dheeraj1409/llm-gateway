import uuid
from typing import Any

import structlog
from pydantic_core import to_json
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from llm_gateway.errors import INTERNAL_ERROR
from llm_gateway.observability import metrics, tracing
from llm_gateway.observability.exchange import Exchange
from llm_gateway.observability.logging import log_request
from llm_gateway.observability.timeline import READ_BODY_STEP, Timeline

log = structlog.get_logger()

# Probes and scrapes: no log line, metrics or trace, or they would drown out real traffic.
UNOBSERVED = frozenset({"/health/live", "/health/ready", "/metrics"})

_INTERNAL_ERROR_BODY = to_json(INTERNAL_ERROR)


class ObservabilityMiddleware:
    """Gives every request an id (bound to its log lines, returned as X-Request-Id) and a
    timeline. When the request ends it writes the request's one log line, updates the
    metrics, exports the trace and queues the request log's row, all after the last byte has
    been sent.

    It also answers unhandled errors itself. Starlette's ServerErrorMiddleware sits outside
    every user middleware, so its 500 would go out without X-Request-Id, and it re-raises,
    so the server would log the traceback a second time.

    Pure ASGI rather than BaseHTTPMiddleware so streaming responses pass through untouched.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        timeline = Timeline()
        request_id = uuid.uuid4().hex
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        # The routes read these as request.state.*, and leave ctx and error there.
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        state["timeline"] = timeline

        status: int | None = None
        body_read = False

        async def receive_timed() -> Message:
            nonlocal body_read
            message = await receive()
            if not body_read and message["type"] == "http.request" and not message.get("more_body"):
                body_read = True
                timeline.add(READ_BODY_STEP, timeline.start)
            return message

        async def send_with_request_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message).append("X-Request-Id", request_id)
                await send(message)
                return
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                # The client has the whole response. What runs after (a stream's teardown,
                # this middleware's own work) doesn't delay it, so the clock stops here.
                timeline.close()

        crash: Exception | None = None
        try:
            await self.app(scope, receive_timed, send_with_request_id)
        except Exception as e:
            crash = e
            log.error("unhandled_error", exc_info=e)
            if status is not None:
                raise  # mid-response: only the server can end it, by dropping the connection
            state["error"] = INTERNAL_ERROR.error
            await send_with_request_id(
                {
                    "type": "http.response.start",
                    "status": 500,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(_INTERNAL_ERROR_BODY)).encode()),
                    ],
                }
            )
            await send_with_request_id({"type": "http.response.body", "body": _INTERNAL_ERROR_BODY})
        finally:
            if not timeline.end:  # no complete response: the client left, or the send failed
                timeline.close()
            if scope["path"] not in UNOBSERVED:
                _finish(scope, state, status, crash, timeline, request_id)


def _finish(
    scope: Scope,
    state: dict[str, Any],
    status: int | None,
    crash: Exception | None,
    timeline: Timeline,
    request_id: str,
) -> None:
    """Telemetry never fails a request: by now the response is sent anyway."""
    try:
        exchange = Exchange(
            request_id=request_id,
            method=scope["method"],
            path=scope["path"],
            route=getattr(scope.get("route"), "path", None),  # set by FastAPI on a match
            status=status,
            error=state.get("error"),
            crash=crash,
            timeline=timeline,
            ctx=state.get("ctx"),
            traceparent=_header(scope, b"traceparent"),
            tracestate=_header(scope, b"tracestate"),
        )
        trace_id = tracing.export(exchange)
        metrics.record(exchange)
        log_request(exchange, trace_id)
        # The gateway's lifespan sets it up (observability/request_log.py); other apps have none.
        app = scope.get("app")
        if (request_log := getattr(getattr(app, "state", None), "request_log", None)) is not None:
            request_log.record(exchange)
    except Exception:
        log.exception("observability_failed")


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope["headers"]:
        if key == name:
            return value.decode("latin-1")
    return None

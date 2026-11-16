"""Every error leaves the gateway in OpenAI's envelope: {"error": {message, type, param, code}}.

The OpenAI SDK picks its exception class from the HTTP status (400 BadRequestError,
401 AuthenticationError, 404 NotFoundError, 429 RateLimitError, 5xx InternalServerError)
and reads `error.message`. It retries 408/409/429/5xx on its own unless the response
carries `x-should-retry: false`.
"""

import math
from collections.abc import Mapping

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException

from llm_gateway.providers.base import UpstreamError


class ErrorBody(BaseModel):
    message: str
    type: str  # groups errors: one value per error class below
    param: str | None = None  # the request field at fault, e.g. "messages.0.content"
    code: str | None = None  # the specific reason, for clients that branch on it


class ErrorResponse(BaseModel):
    error: ErrorBody


class GatewayError(Exception):
    status_code = 500
    error_type = "server_error"
    default_code: str | None = None

    def __init__(self, message: str, *, param: str | None = None, code: str | None = None):
        super().__init__(message)
        self.message = message
        self.param = param
        self.code = code or self.default_code

    def headers(self) -> dict[str, str]:
        return {}

    def to_body(self) -> ErrorResponse:
        return ErrorResponse(
            error=ErrorBody(
                message=self.message, type=self.error_type, param=self.param, code=self.code
            )
        )


class InvalidRequestError(GatewayError):
    status_code = 400
    error_type = "invalid_request_error"


class GuardrailError(InvalidRequestError):
    """The feature's input guardrails refused the request. The same request gets the same answer,
    and a 400 stops the SDK retrying it."""

    error_type = "guardrail_error"


class AuthenticationError(GatewayError):
    status_code = 401
    error_type = "authentication_error"
    default_code = "invalid_api_key"

    def headers(self) -> dict[str, str]:
        return {"WWW-Authenticate": "Bearer"}  # required on a 401 (RFC 9110)


class NotFoundError(GatewayError):
    status_code = 404
    error_type = "not_found_error"


class ConflictError(GatewayError):
    """Admin API: the request clashes with what is stored, e.g. an app that already exists."""

    status_code = 409
    error_type = "conflict_error"


class RateLimitError(GatewayError):
    """Retrying after the wait will work, so the SDK's automatic retry is welcome. The OpenAI
    SDK waits for retry-after-ms (or Retry-After, whole seconds) when it is at most 60 s."""

    status_code = 429
    error_type = "rate_limit_error"
    default_code = "rate_limit_exceeded"

    def __init__(self, message: str, *, retry_after_ms: int):
        super().__init__(message)
        self.retry_after_ms = retry_after_ms

    def headers(self) -> dict[str, str]:
        seconds = max(1, math.ceil(self.retry_after_ms / 1000))
        return {"Retry-After": str(seconds), "retry-after-ms": str(self.retry_after_ms)}


class BudgetExceededError(GatewayError):
    """Retrying cannot help until the budget period resets, so tell the SDK not to retry."""

    status_code = 429
    error_type = "budget_error"
    default_code = "budget_exceeded"

    def headers(self) -> dict[str, str]:
        return {"x-should-retry": "false"}


class ServiceUnavailableError(GatewayError):
    """A store the gateway itself depends on is down. Transient, so the SDK's retry is welcome."""

    status_code = 503
    default_code = "service_unavailable"


class ProviderError(GatewayError):
    """The provider failed after all retries and fallbacks. The message is ours: the
    provider's own error body is never forwarded, since its shape differs per provider and
    it can contain our account details."""

    status_code = 502
    error_type = "provider_error"
    default_code = "provider_error"


class ProviderUnavailableError(ProviderError):
    """The model can't take the request right now: the provider is at capacity, or (subclass)
    every model for it is out of rotation."""

    status_code = 503
    default_code = "provider_unavailable"


class CircuitOpenError(ProviderUnavailableError):
    """Every model that could serve the request is out of rotation after repeated failures, so
    none was called. Retry-After says when the first one gets a trial call again."""

    default_code = "circuit_open"

    def __init__(self, message: str, *, retry_after_s: float):
        super().__init__(message)
        self.retry_after_s = retry_after_s

    def headers(self) -> dict[str, str]:
        return {"Retry-After": str(max(1, math.ceil(self.retry_after_s)))}


class ProviderTimeoutError(ProviderError):
    status_code = 504
    default_code = "provider_timeout"


def from_upstream(error: UpstreamError) -> GatewayError:
    """What the client sees once the last attempt has failed (pipeline/retry.py)."""
    match error.kind:
        case "timeout":
            return ProviderTimeoutError("the model provider timed out")
        case "rate_limited":
            # Our provider account hit its limit, not the client. A 429 would read as "you are
            # over your rate limit" and blur with our own limits; a 503 is still retried.
            return ProviderUnavailableError("the model provider is at capacity; retry shortly")
        case "bad_request":
            # Our validation passed, so the input is beyond what the provider takes (context
            # length, a schema feature) or our translation is wrong. Retrying fixes neither,
            # and a 400 stops the SDK retrying. A spike in this code means a translation bug.
            return InvalidRequestError(
                "the model provider rejected the request", code="provider_rejected_request"
            )
        case "auth" | "not_found" | "server" | "connection" | "bad_response":
            # auth and not_found mean our key or catalog is wrong, never the client's request.
            return ProviderError("the model provider failed")


def _json(status_code: int, body: ErrorResponse, headers: Mapping[str, str] | None) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=body.model_dump(), headers=headers)


async def _gateway_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, GatewayError)
    body = exc.to_body()
    request.state.error = body.error  # for the request's log line and metrics
    return _json(exc.status_code, body, exc.headers())


async def _validation_error(request: Request, exc: Exception) -> JSONResponse:
    """FastAPI's default is 422 with {"detail": [...]}. OpenAI answers a bad request with 400
    in its envelope, and reports one error naming the field."""
    assert isinstance(exc, RequestValidationError)
    first = exc.errors()[0]
    if first["type"] == "json_invalid":
        error = InvalidRequestError("request body is not valid JSON")
    else:
        param = ".".join(str(part) for part in first["loc"][1:]) or None  # [0] is "body"
        message = first["msg"].removeprefix("Value error, ")
        error = InvalidRequestError(f"{param or 'body'}: {message}", param=param)
    return await _gateway_error(request, error)


async def _http_error(request: Request, exc: Exception) -> JSONResponse:
    """Starlette's own errors, e.g. 404 for an unknown path or 405 for a wrong method."""
    assert isinstance(exc, HTTPException)
    error_type = "invalid_request_error" if exc.status_code < 500 else "server_error"
    body = ErrorResponse(error=ErrorBody(message=str(exc.detail), type=error_type))
    request.state.error = body.error
    return _json(exc.status_code, body, exc.headers)


# What the client gets for a bug: the details stay in our logs. Sent by the middleware
# (observability/middleware.py), which catches unhandled errors so the 500 carries the
# X-Request-Id and the traceback is logged once.
INTERNAL_ERROR = ErrorResponse(
    error=ErrorBody(message="internal server error", type="server_error")
)


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(GatewayError, _gateway_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(HTTPException, _http_error)

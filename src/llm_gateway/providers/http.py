"""HTTP plumbing shared by the adapters: one pooled client per provider, error mapping, SSE."""

from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

import httpx2
from pydantic import ValidationError

from llm_gateway.config import Settings
from llm_gateway.providers.base import UpstreamError, UpstreamErrorKind

JSON_HEADERS = {"content-type": "application/json"}


def make_client(
    base_url: str, settings: Settings, headers: Mapping[str, str] | None = None
) -> httpx2.AsyncClient:
    """One client per provider for the whole process, so connections and TLS sessions are reused.

    Timeouts: connecting, writing the request and waiting for a free pooled connection all get
    the short timeout. The read timeout bounds a whole non-streamed reply; on a stream it
    bounds the wait for the first token and every gap between chunks.

    Pool: calls in flight = rate x latency, so 200 req/s at ~2.5 s per LLM call is ~500
    connections (HTTP/1.1 carries one call per connection). All of them stay alive between calls.
    """
    size = settings.provider_max_connections
    return httpx2.AsyncClient(
        base_url=base_url,
        headers=headers,
        timeout=httpx2.Timeout(
            settings.provider_connect_timeout_s, read=settings.provider_read_timeout_s
        ),
        limits=httpx2.Limits(max_connections=size, max_keepalive_connections=size),
    )


@asynccontextmanager
async def upstream_errors(provider: str) -> AsyncGenerator[None]:
    """Turns transport and parsing failures into UpstreamError, so nothing httpx2- or
    provider-specific escapes an adapter."""
    try:
        yield
    except httpx2.TimeoutException as e:
        raise UpstreamError(provider, "timeout", type(e).__name__) from e
    except httpx2.TransportError as e:  # refused, reset, a stream cut off midway
        raise UpstreamError(provider, "connection", f"{type(e).__name__}: {e}") from e
    except httpx2.DecodingError as e:
        raise UpstreamError(provider, "bad_response", str(e)) from e
    except ValidationError as e:
        # Without the input: a reply can hold user content, and this message is logged.
        first = e.errors(include_input=False)[0]
        where = ".".join(str(part) for part in first["loc"]) or "body"
        raise UpstreamError(provider, "bad_response", f"{e.title} {where}: {first['msg']}") from e


async def raise_for_status(provider: str, response: httpx2.Response) -> None:
    if response.is_success:
        return
    await response.aread()  # a streamed response has not read its error body yet
    raise UpstreamError(
        provider,
        _kind_for(response.status_code),
        _message(response),
        status=response.status_code,
        retry_after_s=_retry_after(response),
    )


async def iter_sse_data(response: httpx2.Response) -> AsyncIterator[str]:
    """The `data` of each server-sent event. Other fields (event:, id:, comments) are unused."""
    data: list[str] = []
    async for line in response.aiter_lines():
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line and data:  # a blank line ends the event
            yield "\n".join(data)
            data = []
    if data:
        yield "\n".join(data)


def error_message(body: Any) -> str | None:
    """The message from an `{"error": ...}` body. OpenAI-format servers and Google both put it
    at error.message; some servers send a bare string."""
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        error = error.get("message")
    return error[:500] if isinstance(error, str) else None


def _kind_for(status: int) -> UpstreamErrorKind:
    if status == 408:
        return "timeout"
    if status == 429:
        return "rate_limited"
    if status in (401, 403):
        return "auth"
    if status == 404:
        return "not_found"
    return "server" if status >= 500 else "bad_request"


def _message(response: httpx2.Response) -> str:
    try:
        message = error_message(response.json())
    except ValueError:
        message = None
    return message or response.text[:500] or response.reason_phrase


def _retry_after(response: httpx2.Response) -> float | None:
    value = response.headers.get("retry-after")
    try:
        return float(value) if value else None
    except ValueError:  # the HTTP-date form; rare from LLM APIs
        return None

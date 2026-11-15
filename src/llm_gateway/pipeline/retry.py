"""Retries and fallback around the provider call.

The router's plan lists the models a request may go to, best first. Each is tried in turn:

    skip       a model whose circuit is open (routing/circuit.py)
    retry      the same model after a back-off, on errors likely gone a moment later: a
               dropped connection or a 5xx (twice), an unusable reply (once)
    fall back  to the next model on any other error, and once the retries are spent

A timeout isn't retried on the same model: it has already cost up to the read timeout (60 s),
and a provider that slow is overloaded, so the next model is the faster way to an answer. A
provider's 400 isn't retried either (the same request gets the same answer), but another model
may take it. The client gets the last attempt's error.

The back-off is exponential with full jitter (a random wait up to 0.5 s, then up to 1 s), so
requests that failed together don't retry together.

Only up to the first byte: a stream that fails midway can't be replayed into a response that
has already started. Worst case, each model of the tier is called three times; the circuit
breaker takes a model that fails five times in a row out of rotation, which bounds the extra
load retries put on it.
"""

import asyncio
import math
import random
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Protocol

from llm_gateway.errors import CircuitOpenError, from_upstream
from llm_gateway.observability.timeline import RETRY_WAIT_STEP
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.providers.base import UpstreamError, UpstreamErrorKind
from llm_gateway.routing.circuit import Circuit, Permit

RETRIES: Mapping[UpstreamErrorKind, int] = {"connection": 2, "server": 2, "bad_response": 1}
BACKOFF_S = 0.5  # the most the first retry waits; each later one may wait twice as long


class Route(Protocol):
    @property
    def circuit(self) -> Circuit: ...


async def with_fallback[R: Route, T](
    ctx: RequestContext, routes: Sequence[R], call: Callable[[R, Permit], Awaitable[T]]
) -> T:
    """`call` makes one attempt with the route's circuit permit, and raises UpstreamError if
    it fails. Once it returns, the permit is the caller's: it reports the outcome when the
    call ends, which for a stream is after the last chunk. Raises the client's error once
    every route has failed or been skipped."""
    error: UpstreamError | None = None
    for route in routes:
        circuit, retries = route.circuit, 0
        while (permit := circuit.acquire()) is not None:
            try:
                return await call(route, permit)
            except UpstreamError as e:
                circuit.failed(permit, e)
                error = e
                if retries == RETRIES.get(e.kind, 0) or circuit.state != "closed":
                    break  # retries spent, or the model is now out of rotation: no wait
            except BaseException:  # the client left, or a bug: says nothing about the model
                circuit.release(permit)
                raise
            retries += 1
            with ctx.timeline.step(RETRY_WAIT_STEP):
                await asyncio.sleep(backoff_s(retries))
        else:
            ctx.circuit_open.append(circuit.key)
    if error is None:
        raise _all_open(routes)
    raise from_upstream(error) from error


def backoff_s(retry: int) -> float:
    """The wait before retry number `retry` (1, 2, ...)."""
    return random.uniform(0, BACKOFF_S * 2 ** (retry - 1))


def _all_open(routes: Sequence[Route]) -> CircuitOpenError:
    wait = min(route.circuit.reopens_in() for route in routes)
    return CircuitOpenError(
        "every model that can serve this request is out of rotation after repeated failures; "
        f"retry in {max(1, math.ceil(wait))} s",
        retry_after_s=wait,
    )

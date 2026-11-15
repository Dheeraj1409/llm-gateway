"""The embeddings pipeline: route, rate limits, then the provider call. Topic 10 adds budgets
next to the limits. No cache, guardrails or routing rules, and the call may be retried but
never falls back to another model: vectors from different models don't mix (see
routing/catalog.py)."""

from functools import partial

from llm_gateway.limits import tokens
from llm_gateway.limits.rate import RateLimiter
from llm_gateway.observability.timeline import Timeline
from llm_gateway.pipeline.admission import admit, used_tokens
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.pipeline.retry import with_fallback
from llm_gateway.providers.base import UpstreamError
from llm_gateway.routing.circuit import Permit
from llm_gateway.routing.router import EmbeddingRoute, Router
from llm_gateway.schemas.embeddings import EmbeddingRequest, EmbeddingResponse


async def embed(
    ctx: RequestContext, req: EmbeddingRequest, router: Router, limiter: RateLimiter
) -> EmbeddingResponse:
    ctx.prompt_estimate = tokens.embedding_input(req)
    with ctx.timeline.step("route"):
        route = router.embedding(req.model)
    reservation = await admit(ctx, limiter)
    try:
        return await with_fallback(ctx, (route,), partial(_embed, ctx, req))
    finally:
        reservation.settle(used_tokens(ctx, generated=False))


async def _embed(
    ctx: RequestContext, req: EmbeddingRequest, route: EmbeddingRoute, permit: Permit
) -> EmbeddingResponse:
    ctx.calling(route.model.provider, route.model.id)
    start = Timeline.now()
    try:
        reply = await route.provider.embed(req, route.model.id)
    except UpstreamError as e:
        ctx.fail(e)
        raise
    finally:
        ctx.end_call(start)
    ctx.prompt_tokens = reply.usage.prompt_tokens
    ctx.outcome = "ok"
    route.circuit.succeeded(permit)
    return reply

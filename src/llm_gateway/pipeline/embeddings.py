"""The embeddings pipeline: route, rate limits, then one provider call. Topic 10 adds budgets
next to the limits. No cache, guardrails, routing rules or fallback across models: vectors
from different models don't mix (see routing/catalog.py)."""

from llm_gateway.errors import from_upstream
from llm_gateway.limits import tokens
from llm_gateway.limits.rate import RateLimiter
from llm_gateway.observability.timeline import LLM_STEP, Timeline
from llm_gateway.pipeline.admission import admit, used_tokens
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.providers.base import UpstreamError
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
        return await _embed(ctx, req, route)
    finally:
        reservation.settle(used_tokens(ctx, generated=False))


async def _embed(
    ctx: RequestContext, req: EmbeddingRequest, route: EmbeddingRoute
) -> EmbeddingResponse:
    ctx.provider, ctx.model = route.model.provider, route.model.id
    start = Timeline.now()
    try:
        reply = await route.provider.embed(req, route.model.id)
    except UpstreamError as e:
        ctx.fail(e)
        raise from_upstream(e) from e
    finally:
        ctx.timeline.add(LLM_STEP, start, error=ctx.upstream_error)
    ctx.prompt_tokens = reply.usage.prompt_tokens
    ctx.outcome = "ok"
    return reply

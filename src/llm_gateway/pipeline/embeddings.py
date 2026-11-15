"""The embeddings pipeline: rate limits, route, then one provider call. Topic 10 adds budgets
next to the limits. No cache, guardrails or fallback across models: see the router."""

from llm_gateway.errors import from_upstream
from llm_gateway.limits import tokens
from llm_gateway.limits.rate import RateLimiter
from llm_gateway.observability.timeline import LLM_STEP, Timeline
from llm_gateway.pipeline.admission import admit, used_tokens
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.pipeline.router import embedding_route
from llm_gateway.providers.base import UpstreamError
from llm_gateway.providers.registry import Providers
from llm_gateway.schemas.embeddings import EmbeddingRequest, EmbeddingResponse


async def embed(
    ctx: RequestContext, req: EmbeddingRequest, providers: Providers, limiter: RateLimiter
) -> EmbeddingResponse:
    reservation = await admit(ctx, limiter, tokens.embedding_input(req))
    try:
        return await _embed(ctx, req, providers)
    finally:
        reservation.settle(used_tokens(ctx, generated=False))


async def _embed(
    ctx: RequestContext, req: EmbeddingRequest, providers: Providers
) -> EmbeddingResponse:
    with ctx.timeline.step("route"):
        route = embedding_route(req.model)
    ctx.provider, ctx.model = route.provider, route.model
    start = Timeline.now()
    try:
        reply = await providers.embedding[route.provider].embed(req, route.model)
    except UpstreamError as e:
        ctx.fail(e)
        raise from_upstream(e) from e
    finally:
        ctx.timeline.add(LLM_STEP, start, error=ctx.upstream_error)
    ctx.prompt_tokens = reply.usage.prompt_tokens
    ctx.outcome = "ok"
    return reply

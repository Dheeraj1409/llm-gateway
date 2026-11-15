"""The embeddings pipeline: route, then one provider call. Later topics add auth, limits and
budgets in front, as for chat. No cache, guardrails or fallback across models: see the router."""

from llm_gateway.errors import from_upstream
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.pipeline.router import embedding_route
from llm_gateway.providers.base import UpstreamError
from llm_gateway.providers.registry import Providers
from llm_gateway.schemas.embeddings import EmbeddingRequest, EmbeddingResponse


async def embed(
    ctx: RequestContext, req: EmbeddingRequest, providers: Providers
) -> EmbeddingResponse:
    route = embedding_route(req.model)
    ctx.provider, ctx.model = route.provider, route.model
    try:
        reply = await providers.embedding[route.provider].embed(req, route.model)
        ctx.prompt_tokens = reply.usage.prompt_tokens
        ctx.outcome = "ok"
        return reply
    except UpstreamError as e:
        ctx.fail(str(e))
        raise from_upstream(e) from e
    finally:
        ctx.log_finished()

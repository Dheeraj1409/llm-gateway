"""The limits step, before routing: admit the request against its app's rate limits, and settle
its tokens when it ends. Topic 10 adds the budget check here."""

from llm_gateway.limits import tokens
from llm_gateway.limits.rate import Denied, RateLimiter, Reservation
from llm_gateway.pipeline.context import RequestContext


async def admit(
    ctx: RequestContext, limiter: RateLimiter, prompt_tokens: int, max_output_tokens: int = 0
) -> Reservation:
    """Reserves the prompt estimate plus the output cap the client set, or raises the
    client's error if a limit refuses the request."""
    ctx.prompt_estimate = prompt_tokens
    with ctx.timeline.step("rate_limit"):
        try:
            reservation = await limiter.acquire(
                ctx.app_id, ctx.user_id, ctx.limits, prompt_tokens + max_output_tokens
            )
        except Denied as e:
            ctx.rate_limit = e.limit
            raise e.error from None
    ctx.rate_limit = reservation.status
    return reservation


def used_tokens(ctx: RequestContext, *, generated: bool) -> int:
    """What the request is charged once it ends: the provider's count, if it sent one. A stream
    that ended without one (the client left, or the provider failed mid-way) is estimated as the
    prompt plus what was streamed. A call that failed before any output is charged nothing."""
    if ctx.prompt_tokens is not None:
        return ctx.prompt_tokens + (ctx.completion_tokens or 0)
    if not generated:
        return 0
    return ctx.prompt_estimate + tokens.from_chars(ctx.output_chars)

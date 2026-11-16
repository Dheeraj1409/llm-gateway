"""The limits step, after routing: a request must fit its app's budgets, then its rate limits.
When it ends it is charged what it used: tokens to the rate limits, money to the budgets and
to the ledger.

Budgets go first. A request they refuse (the app is out of money, which waiting a minute won't
fix) then uses no rate-limit quota; one the rate limits refuse gives its budget back.

A cache hit is never admitted: it costs no money and no provider capacity. It is only recorded
in the ledger, with what it saved.
"""

from datetime import date, datetime, tzinfo

from llm_gateway.cache.entry import Entry
from llm_gateway.limits import tokens
from llm_gateway.limits.budget import BudgetGuard, BudgetRefused, BudgetReservation
from llm_gateway.limits.ledger import UsageLedger
from llm_gateway.limits.rate import Denied, RateLimiter, Reservation
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.routing.catalog import Price


class Ticket:
    """An admitted request's hold on its app's quotas, until it settles."""

    __slots__ = ("_budget", "_day", "_ledger", "_rate", "_settled")

    def __init__(
        self, ledger: UsageLedger, rate: Reservation, budget: BudgetReservation, day: date
    ) -> None:
        self._ledger = ledger
        self._rate = rate
        self._budget = budget
        self._day = day  # in the budget timezone: the ledger day the request counts on
        self._settled = False

    def settle(self, ctx: RequestContext, *, generated: bool) -> None:
        """Charges what the request used, once (see used_tokens for `generated`). Returns at
        once: Redis and Postgres are updated in the background."""
        if self._settled:
            return
        self._settled = True
        prompt, completion = used_tokens(ctx, generated=generated)
        self._rate.settle(prompt + completion)
        ctx.cost = 0 if ctx.price is None else ctx.price.cost(prompt, completion)
        self._budget.settle(ctx.cost)
        if ctx.provider is not None and ctx.model is not None:
            key = (self._day, ctx.app_id, ctx.feature, ctx.provider, ctx.model)
            self._ledger.record(key, prompt, completion, ctx.cost)


class Admission:
    def __init__(
        self, limiter: RateLimiter, budgets: BudgetGuard, ledger: UsageLedger, timezone: tzinfo
    ) -> None:
        self._limiter = limiter
        self._budgets = budgets
        self._ledger = ledger
        self._timezone = timezone  # of the budget periods

    async def admit(self, ctx: RequestContext, price: Price, max_output_tokens: int = 0) -> Ticket:
        """Reserves the prompt estimate (ctx.prompt_estimate) plus the output cap the client set,
        in tokens and, at `price` (the first model the request may go to), in money. Raises the
        client's error if a budget or a limit refuses the request."""
        now = datetime.now(self._timezone)
        with ctx.timeline.step("budget"):
            budget = await self._reserve(
                ctx, price.cost(ctx.prompt_estimate, max_output_tokens), now
            )
        try:
            with ctx.timeline.step("rate_limit"):
                rate = await self._acquire(ctx, ctx.prompt_estimate + max_output_tokens)
        except BaseException:
            budget.settle(0)
            raise
        return Ticket(self._ledger, rate, budget, now.date())

    def record_cache_hit(self, ctx: RequestContext, entry: Entry) -> None:
        """Counts the hit on the ledger day it is served, under the model that wrote the
        answer, as saving what that call cost."""
        day = datetime.now(self._timezone).date()
        key = (day, ctx.app_id, ctx.feature, entry.provider, entry.model)
        self._ledger.record_hit(key, saved_nano_usd=entry.cost)

    async def drain(self) -> None:
        """Waits for the settlements in flight. Called at shutdown."""
        await self._limiter.drain()
        await self._budgets.drain()

    async def _reserve(self, ctx: RequestContext, cost: int, now: datetime) -> BudgetReservation:
        try:
            reservation = await self._budgets.reserve(ctx.app_id, ctx.budgets, cost, now)
        except BudgetRefused as e:
            ctx.budget = e.status
            raise e.error from None
        ctx.budget = reservation.status
        return reservation

    async def _acquire(self, ctx: RequestContext, tokens: int) -> Reservation:
        try:
            reservation = await self._limiter.acquire(ctx.app_id, ctx.user_id, ctx.limits, tokens)
        except Denied as e:
            ctx.rate_limit = e.limit
            raise e.error from None
        ctx.rate_limit = reservation.status
        return reservation


def used_tokens(ctx: RequestContext, *, generated: bool) -> tuple[int, int]:
    """Prompt and completion tokens the request is charged once it ends: the provider's count,
    if it sent one. A stream that ended without one (the client left, or the provider failed
    mid-way) is estimated as the prompt plus what was streamed. A call that failed before any
    output is charged nothing."""
    if ctx.prompt_tokens is not None:
        return ctx.prompt_tokens, ctx.completion_tokens or 0
    if not generated:
        return 0, 0
    return ctx.prompt_estimate, tokens.from_chars(ctx.output_chars)

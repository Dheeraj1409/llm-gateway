"""Picks the models a request may go to, in order: the first is called, and the rest are its
fallbacks (Topic 9). No I/O: the catalog is in code, and the rules come cached with the key.

    target   the feature's rule if it names a model, else the request's `model`
    models   a tier's models in order; a model id means that model only
    filter   drop models the request can't run on: too long for the context window, or
             tools sent to a model without them. None left: 400, with our own message
    split    a user in the feature's experiment gets its models first, then the target's

Provider health isn't checked here. It can change between attempts, so the call loop
(pipeline/retry.py) skips a model whose circuit is open. Each route carries its model's
circuit, so that check is one attribute away.
"""

from dataclasses import dataclass

import structlog

from llm_gateway.errors import GatewayError, InvalidRequestError, NotFoundError
from llm_gateway.limits import tokens
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.providers.base import ChatProvider, EmbeddingProvider
from llm_gateway.providers.registry import Providers
from llm_gateway.routing.catalog import TIERS, Catalog, ChatModel, EmbeddingModel
from llm_gateway.routing.circuit import Circuit, Circuits
from llm_gateway.routing.rules import Arm, RouteSource, RoutingRule, in_treatment
from llm_gateway.schemas.chat import ChatCompletionRequest

log = structlog.get_logger()

_NO_RULE = RoutingRule()


@dataclass(frozen=True, slots=True)
class ChatRoute:
    model: ChatModel
    provider: ChatProvider
    circuit: Circuit


@dataclass(frozen=True, slots=True)
class ChatPlan:
    routes: tuple[ChatRoute, ...]  # never empty
    source: RouteSource
    # None: the feature has no experiment, or this request can't run on the experiment's model.
    experiment: Arm | None


@dataclass(frozen=True, slots=True)
class EmbeddingRoute:
    model: EmbeddingModel
    provider: EmbeddingProvider
    circuit: Circuit


@dataclass(frozen=True, slots=True)
class _Need:
    tokens: int  # the prompt estimate plus the output cap the client set
    tools: bool

    def fits(self, model: ChatModel) -> bool:
        return self.tokens <= model.context_window and (model.tools or not self.tools)


class Router:
    def __init__(self, catalog: Catalog, providers: Providers, circuits: Circuits) -> None:
        """A model whose provider isn't configured (Gemini without a key) is left out, as if
        it weren't in the catalog."""
        chat = {
            m.id: ChatRoute(m, providers.chat[m.provider], circuits.get(m.provider, m.id))
            for m in catalog.chat
            if m.provider in providers.chat
        }
        # Every name a request can send, resolved once: a tier, or a single model.
        self._chat: dict[str, tuple[ChatRoute, ...]] = {name: (r,) for name, r in chat.items()}
        for tier, members in catalog.tiers.items():
            self._chat[tier] = tuple(chat[m] for m in members if m in chat)
        self._embedding = {
            m.id: EmbeddingRoute(m, providers.embedding[m.provider], circuits.get(m.provider, m.id))
            for m in catalog.embedding
            if m.provider in providers.embedding
        }
        disabled = [m.id for m in catalog.chat if m.id not in chat]
        disabled += [m.id for m in catalog.embedding if m.id not in self._embedding]
        if disabled:
            log.info("routing.models_disabled", models=disabled, reason="provider not configured")
        self._ignored: set[tuple[str, str, str]] = set()  # rule targets already warned about

    def chat(self, ctx: RequestContext, req: ChatCompletionRequest) -> ChatPlan:
        """Needs ctx.prompt_estimate. Raises the client's error if no model can take it."""
        rule = ctx.rule or _NO_RULE
        target, source = ctx.requested_model, "request"
        if rule.model is not None and self._usable(ctx, rule.model):
            target, source = rule.model, "rule"
        need = _Need(ctx.prompt_estimate + tokens.output_cap(req), tools=bool(req.tools))
        candidates = self._candidates(target)
        routes = _fitting(candidates, need)
        arm: Arm | None = None
        experiment = rule.experiment
        if experiment is not None and self._usable(ctx, experiment.model):
            if not in_treatment(experiment, ctx.app_id, ctx.feature, ctx.user_id):
                arm = "control"
            elif trial := _fitting(self._candidates(experiment.model), need):
                routes = trial + tuple(r for r in routes if r not in trial)
                arm = "treatment"
            # Otherwise the experiment's model can't take this request, so it's left out of
            # the experiment rather than counted as control: control would get the hard ones.
        if not routes:
            raise _unfit(target, candidates, need)
        return ChatPlan(routes, source, arm)

    def chat_names(self) -> list[str]:
        """What a chat request can name in this deployment: tiers and models with a provider."""
        return sorted(name for name, routes in self._chat.items() if routes)

    def embedding(self, model: str) -> EmbeddingRoute:
        route = self._embedding.get(model)
        if route is None:
            raise _not_found(model)
        return route

    def _candidates(self, name: str) -> tuple[ChatRoute, ...]:
        routes = self._chat.get(name)
        if not routes:
            raise _not_found(name)
        return routes

    def _usable(self, ctx: RequestContext, name: str) -> bool:
        """A rule naming a model this deployment doesn't have (removed from the catalog, or
        its provider unconfigured) is skipped, so a stale rule doesn't fail the feature."""
        if self._chat.get(name):
            return True
        if (key := (ctx.app_id, ctx.feature, name)) not in self._ignored:
            self._ignored.add(key)
            log.warning("routing.rule_ignored", app_id=ctx.app_id, feature=ctx.feature, model=name)
        return False


def _fitting(routes: tuple[ChatRoute, ...], need: _Need) -> tuple[ChatRoute, ...]:
    return tuple(r for r in routes if need.fits(r.model))


def _not_found(name: str) -> NotFoundError:
    message = (
        f"no model serves tier {name!r} in this deployment"
        if name in TIERS
        else f"model {name!r} does not exist"
    )
    return NotFoundError(message, param="model", code="model_not_found")


def _unfit(target: str, candidates: tuple[ChatRoute, ...], need: _Need) -> GatewayError:
    if need.tools and not any(r.model.tools for r in candidates):
        return InvalidRequestError(
            f"tools: {target!r} has no model that supports tools",
            param="tools",
            code="unsupported_parameter",
        )
    window = max(r.model.context_window for r in candidates if r.model.tools or not need.tools)
    return InvalidRequestError(
        f"messages: the request needs about {need.tokens} tokens (prompt and max_tokens), "
        f"more than the {window}-token context window of {target!r}",
        param="messages",
        code="context_length_exceeded",
    )

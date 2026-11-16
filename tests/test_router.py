"""The router against a small catalog of two providers: tiers, rules, fits, experiments."""

from typing import Any

import pytest
from structlog.testing import capture_logs

from llm_gateway.errors import GatewayError, InvalidRequestError, NotFoundError
from llm_gateway.observability.timeline import Timeline
from llm_gateway.pipeline.context import RequestContext
from llm_gateway.providers.registry import Providers
from llm_gateway.routing.catalog import Catalog, ChatModel, EmbeddingModel, Price
from llm_gateway.routing.circuit import Circuits
from llm_gateway.routing.router import ChatPlan, Router
from llm_gateway.routing.rules import Experiment, RoutingRule, in_treatment
from tests.fakes import FakeProvider, chat_request

FREE = Price(0)
SMALL = ChatModel("a-small", "a", context_window=1_000, price=FREE, tools=False)
MID = ChatModel("a-mid", "a", context_window=8_000, price=FREE)
BIG = ChatModel("b-big", "b", context_window=100_000, price=FREE)
TIERS = {
    "lite": ("a-small", "a-mid"),
    "standard": ("a-mid", "b-big"),
    "pro": ("b-big",),
    "reasoning": (),
}
CATALOG = Catalog(
    chat=(SMALL, MID, BIG), tiers=TIERS, embedding=(EmbeddingModel("embed-a", "a", FREE),)
)
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]


def make_router(*providers: str) -> tuple[Router, dict[str, FakeProvider]]:
    fakes = {name: FakeProvider() for name in providers or ("a", "b")}
    return Router(CATALOG, Providers(chat={**fakes}, embedding={**fakes}), Circuits()), fakes


ROUTER, FAKES = make_router()


def route(
    model: str = "standard",
    rule: RoutingRule | None = None,
    *,
    user: str = "u1",
    prompt: int = 10,
    router: Router = ROUTER,
    **fields: Any,
) -> ChatPlan:
    ctx = RequestContext("rid", Timeline(), "chat", model, "app", user, "feat", rule=rule)
    ctx.prompt_estimate = prompt
    return router.chat(ctx, chat_request(model=model, **fields))


def ids(plan: ChatPlan) -> list[str]:
    return [r.model.id for r in plan.routes]


def refused(error: type[GatewayError], **kwargs: Any) -> GatewayError:
    with pytest.raises(error) as e:
        route(**kwargs)
    return e.value


# ---------------------------------------------------------------- the request's model


def test_a_tier_routes_to_its_models_in_order() -> None:
    plan = route("standard")
    assert ids(plan) == ["a-mid", "b-big"]
    assert plan.routes[1].provider is FAKES["b"]
    assert (plan.source, plan.experiment) == ("request", None)


def test_a_model_id_routes_to_that_model_only() -> None:
    assert ids(route("a-mid")) == ["a-mid"]


@pytest.mark.parametrize(
    ("model", "message"),
    [
        ("gpt-9", "model 'gpt-9' does not exist"),
        ("reasoning", "no model serves tier 'reasoning' in this deployment"),
        ("embed-a", "model 'embed-a' does not exist"),  # an embedding model isn't a chat model
    ],
)
def test_an_unknown_model_or_an_empty_tier_is_404(model: str, message: str) -> None:
    error = refused(NotFoundError, model=model)
    assert (error.message, error.code, error.param) == (message, "model_not_found", "model")


def test_models_of_an_unconfigured_provider_are_left_out() -> None:
    router, _ = make_router("a")
    assert ids(route("standard", router=router)) == ["a-mid"]
    with pytest.raises(NotFoundError):
        route("b-big", router=router)
    with pytest.raises(NotFoundError):
        route("pro", router=router)


# ---------------------------------------------------------------- what the request needs


def test_models_too_small_for_the_request_are_skipped() -> None:
    assert ids(route("lite", prompt=1_000)) == ["a-small", "a-mid"]  # exactly fits
    assert ids(route("lite", prompt=1_001)) == ["a-mid"]
    assert ids(route("lite", prompt=900, max_tokens=200)) == ["a-mid"]  # output counts too


def test_a_request_no_model_of_the_target_can_hold_is_400() -> None:
    error = refused(InvalidRequestError, model="lite", prompt=2_000, max_completion_tokens=6_001)
    assert (error.code, error.param) == ("context_length_exceeded", "messages")
    assert error.message == (
        "messages: the request needs about 8001 tokens (prompt and max_tokens), "
        "more than the 8000-token context window of 'lite'"
    )


def test_tools_skip_models_without_them() -> None:
    assert ids(route("lite", tools=TOOLS)) == ["a-mid"]
    error = refused(InvalidRequestError, model="a-small", tools=TOOLS)
    assert (error.code, error.param) == ("unsupported_parameter", "tools")
    assert error.message == "tools: 'a-small' has no model that supports tools"


# ---------------------------------------------------------------- rules


@pytest.mark.parametrize("requested", ["lite", "a-small", "gpt-9"])
def test_a_rule_replaces_whatever_the_request_names(requested: str) -> None:
    plan = route(requested, RoutingRule(model="pro"))
    assert (ids(plan), plan.source) == (["b-big"], "rule")


def test_a_rule_naming_a_missing_model_is_skipped_with_one_warning() -> None:
    router, _ = make_router("a")
    rule = RoutingRule(model="b-big")  # its provider isn't configured
    with capture_logs() as logs:
        plans = [route("lite", rule, router=router) for _ in range(2)]
    assert [(ids(p), p.source) for p in plans] == [(["a-small", "a-mid"], "request")] * 2
    assert [e["event"] for e in logs] == ["routing.rule_ignored"]
    assert (logs[0]["app_id"], logs[0]["feature"], logs[0]["model"]) == ("app", "feat", "b-big")


# ---------------------------------------------------------------- experiments


def users_in(experiment: Experiment, n: int = 10_000) -> set[str]:
    return {u for u in map(str, range(n)) if in_treatment(experiment, "app", "feat", u)}


def test_an_experiment_takes_its_share_of_users() -> None:
    assert 900 <= len(users_in(Experiment("pro", 10))) <= 1_100


def test_ramping_up_keeps_the_users_already_in() -> None:
    assert users_in(Experiment("pro", 10)) < users_in(Experiment("pro", 30))


def test_a_new_experiment_model_draws_new_users() -> None:
    a, b = users_in(Experiment("pro", 10)), users_in(Experiment("lite", 10))
    assert len(a & b) < 300  # independent draws overlap by about 10% of 10%


def test_the_treatment_gets_the_experiment_first_then_the_target() -> None:
    experiment = Experiment("pro", 50)
    rule = RoutingRule(experiment=experiment)
    inside = users_in(experiment, 50)
    treated = min(inside)
    control = min(set(map(str, range(50))) - inside)

    plan = route("standard", rule, user=treated)
    assert (ids(plan), plan.source, plan.experiment) == (["b-big", "a-mid"], "request", "treatment")
    plan = route("standard", rule, user=control)
    assert (ids(plan), plan.experiment) == (["a-mid", "b-big"], "control")
    assert route("standard", rule, user=treated).experiment == "treatment"  # sticky


def test_a_request_the_experiments_model_cant_take_stays_out_of_it() -> None:
    rule = RoutingRule(experiment=Experiment("a-small", 99))
    user = next(iter(users_in(Experiment("a-small", 99), 10)))
    plan = route("standard", rule, user=user, tools=TOOLS)
    assert (ids(plan), plan.experiment) == (["a-mid", "b-big"], None)


def test_an_experiment_naming_a_missing_model_is_skipped() -> None:
    with capture_logs():
        plan = route("lite", RoutingRule(experiment=Experiment("gone", 99)))
    assert (ids(plan), plan.experiment) == (["a-small", "a-mid"], None)


# ---------------------------------------------------------------- catalog and embeddings


@pytest.mark.parametrize(
    ("tiers", "chat", "error"),
    [
        (TIERS | {"lite": ("nope",)}, (SMALL, MID, BIG), "tier 'lite' lists unknown models"),
        ({"lite": ()}, (SMALL,), "exactly the tiers"),
        (TIERS, (SMALL, MID, BIG, ChatModel("pro", "a", 1, FREE)), "are tier names"),
        (TIERS, (SMALL, SMALL, MID, BIG), "duplicate"),
    ],
)
def test_a_broken_catalog_fails_at_startup(
    tiers: dict[str, tuple[str, ...]], chat: tuple[ChatModel, ...], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        Catalog(chat=chat, tiers=tiers, embedding=())


def test_embeddings_route_by_model_id_only() -> None:
    assert ROUTER.embedding("embed-a").provider is FAKES["a"]
    for name in ("standard", "a-mid", "nope"):
        with pytest.raises(NotFoundError):
            ROUTER.embedding(name)

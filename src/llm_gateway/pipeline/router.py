"""Placeholder until Topic 8: a fixed catalog of local models, with no rules, health or splits."""

from dataclasses import dataclass

from llm_gateway.errors import NotFoundError

_TIERS = {"lite": "gemma3:270m", "standard": "llama3.2", "pro": "llama3.2", "reasoning": "llama3.2"}
_CHAT_MODELS = {"gemma3:270m": "ollama", "llama3.2": "ollama"}  # concrete id -> provider
# No tier aliases: vectors from different models don't mix, so an app pins the model its
# index was built with, and an embedding call is never rerouted to another model.
_EMBEDDING_MODELS = {"nomic-embed-text": "ollama"}


@dataclass(frozen=True, slots=True)
class Route:
    provider: str
    model: str


def chat_route(model: str) -> Route:
    return _lookup(_CHAT_MODELS, _TIERS.get(model, model), requested=model)


def embedding_route(model: str) -> Route:
    return _lookup(_EMBEDDING_MODELS, model, requested=model)


def _lookup(catalog: dict[str, str], model: str, *, requested: str) -> Route:
    provider = catalog.get(model)
    if provider is None:
        raise NotFoundError(
            f"model {requested!r} does not exist", param="model", code="model_not_found"
        )
    return Route(provider, model)

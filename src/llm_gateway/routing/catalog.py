"""Every model the gateway can route to, and the tiers that alias them.

The catalog changes together with the code that talks to the models (an adapter, a model's
quirks), so it lives in code. Which tier or model a feature uses changes at runtime, so that
is a routing rule, kept in Postgres (routing/rules.py).

A tier lists its models in order of preference: a request goes to the first that can take
it, and the ones after it are its fallbacks (Topic 9).
"""

from collections.abc import Mapping
from dataclasses import dataclass

from llm_gateway.config import Settings

TIERS = ("lite", "standard", "pro", "reasoning")
NANO_PER_USD = 10**9  # money is counted in nano-dollars: see Price.cost


@dataclass(frozen=True, slots=True)
class Price:
    """US dollars per million tokens, the unit providers publish prices in."""

    input: float
    output: float = 0.0

    def cost(self, prompt_tokens: int, completion_tokens: int) -> int:
        """In nano-dollars (10^-9 USD). A short request to a cheap model costs a few millionths
        of a dollar, so cents would round it away; integers add up exactly in the counters."""
        per_token = NANO_PER_USD / 1_000_000
        return round((prompt_tokens * self.input + completion_tokens * self.output) * per_token)


@dataclass(frozen=True, slots=True)
class ChatModel:
    id: str  # the provider's name for it, which a client may also send as `model`
    provider: str
    # Prompt plus output tokens the serving endpoint accepts. For Ollama that's the server's
    # context length, usually below the model's own (see Settings.ollama_context_window).
    context_window: int
    price: Price  # required: a model without one would be free to every budget
    tools: bool = True  # accepts `tools`


@dataclass(frozen=True, slots=True)
class EmbeddingModel:
    id: str
    provider: str
    price: Price


@dataclass(frozen=True, slots=True)
class Catalog:
    chat: tuple[ChatModel, ...]
    tiers: Mapping[str, tuple[str, ...]]  # tier -> chat model ids, most preferred first
    embedding: tuple[EmbeddingModel, ...]

    def __post_init__(self) -> None:
        ids = [m.id for m in self.chat]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate chat model id")
        if set(self.tiers) != set(TIERS):
            raise ValueError(f"the catalog must define exactly the tiers {TIERS}")
        if clash := set(ids) & set(TIERS):
            raise ValueError(f"model ids {sorted(clash)} are tier names")
        for tier, members in self.tiers.items():
            if unknown := set(members) - set(ids):
                raise ValueError(f"tier {tier!r} lists unknown models {sorted(unknown)}")

    def names(self) -> frozenset[str]:
        """What a request or a routing rule may send as a chat `model`."""
        return frozenset(TIERS) | {m.id for m in self.chat}


def build_catalog(settings: Settings) -> Catalog:
    """Gemini models join once the live smoke test has passed (notes/gemini-mapping.md).

    Ollama runs on our own hardware and bills nothing per token. Its models are priced at what
    a hosted API charges for the same model, so budgets, cost reports and the cost-saved metric
    treat them like any other: llama3.2 at Together AI's $0.06/M, nomic-embed-text at
    Fireworks' $0.008/M (aggregator listings, 2026-11; check before quoting them). No host lists
    gemma3:270m; $0.01/M is our guess for a model a tenth the size of llama3.2."""
    ollama = settings.ollama_context_window
    return Catalog(
        chat=(
            # Ollama refuses `tools` (400) for a model without the capability (`ollama show`).
            ChatModel("gemma3:270m", "ollama", min(ollama, 32_768), Price(0.01, 0.01), tools=False),
            ChatModel("llama3.2", "ollama", min(ollama, 131_072), Price(0.06, 0.06)),
        ),
        tiers={
            "lite": ("gemma3:270m",),
            "standard": ("llama3.2",),
            "pro": ("llama3.2",),
            "reasoning": ("llama3.2",),
        },
        # No tier aliases: vectors from different models don't mix, so an app names the
        # model its index was built with, and an embedding call never goes to another.
        embedding=(EmbeddingModel("nomic-embed-text", "ollama", Price(0.008)),),
    )

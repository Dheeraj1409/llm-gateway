from dataclasses import dataclass

from llm_gateway.config import Settings
from llm_gateway.providers.base import ChatProvider, EmbeddingProvider
from llm_gateway.providers.gemini import GeminiAdapter
from llm_gateway.providers.http import make_client
from llm_gateway.providers.openai_compat import OpenAICompatAdapter


@dataclass(frozen=True, slots=True)
class Providers:
    """Every configured adapter, by provider name. One adapter can serve both maps."""

    chat: dict[str, ChatProvider]
    embedding: dict[str, EmbeddingProvider]

    async def aclose(self) -> None:
        adapters = {id(a): a for a in (*self.chat.values(), *self.embedding.values())}
        for adapter in adapters.values():
            await adapter.aclose()


def build_providers(settings: Settings) -> Providers:
    """Clients connect lazily, so a provider that is down doesn't stop the gateway starting."""
    ollama = OpenAICompatAdapter("ollama", make_client(settings.ollama_base_url, settings))
    chat: dict[str, ChatProvider] = {"ollama": ollama}
    if settings.gemini_api_key is not None:
        # A header rather than Google's `?key=` examples, so the key never sits in a logged URL.
        headers = {"x-goog-api-key": settings.gemini_api_key.get_secret_value()}
        client = make_client(settings.gemini_base_url, settings, headers)
        chat["gemini"] = GeminiAdapter("gemini", client)
    return Providers(chat=chat, embedding={"ollama": ollama})

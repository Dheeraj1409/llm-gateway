from llm_gateway.config import Settings
from llm_gateway.providers.base import ChatProvider
from llm_gateway.providers.gemini import GeminiAdapter
from llm_gateway.providers.http import make_client
from llm_gateway.providers.openai_compat import OpenAICompatAdapter


def build_providers(settings: Settings) -> dict[str, ChatProvider]:
    """Every configured provider, by name. Clients connect lazily, so a provider that is down
    doesn't stop the gateway from starting."""
    providers: dict[str, ChatProvider] = {
        "ollama": OpenAICompatAdapter("ollama", make_client(settings.ollama_base_url, settings)),
    }
    if settings.gemini_api_key is not None:
        # A header rather than Google's `?key=` examples, so the key never sits in a logged URL.
        headers = {"x-goog-api-key": settings.gemini_api_key.get_secret_value()}
        client = make_client(settings.gemini_base_url, settings, headers)
        providers["gemini"] = GeminiAdapter("gemini", client)
    return providers

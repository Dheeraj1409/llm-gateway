from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    log_level: str = "INFO"
    log_json: bool = False

    database_url: SecretStr
    redis_url: SecretStr
    # Longer than Redis needs (< 1 ms): the wait includes event-loop lag, tens of ms when the
    # process is CPU-bound, and 50 ms switched the rate limits off under overload. A failure
    # makes the limiter skip Redis for a second, so even a hung Redis costs little.
    redis_timeout_s: float = 0.25
    # Per process. Calls beyond it wait for a free connection (main.make_redis). Mind Redis'
    # maxclients (10000 by default) across all gateway processes.
    redis_max_connections: int = Field(default=200, gt=0)

    # Budget periods are calendar days and months in this zone, e.g. "Asia/Kolkata"; see
    # limits/budget.py. Changing it moves the ledger's day boundaries from then on.
    budget_timezone: str = "UTC"

    # A revoked key keeps working for up to this long; see auth/store.py.
    auth_cache_ttl_s: float = 30.0
    auth_lookup_timeout_s: float = 1.0

    ollama_base_url: str = "http://localhost:11434/v1"
    # Must equal OLLAMA_CONTEXT_LENGTH on the Ollama server (4096 if unset, whatever the model
    # supports). Ollama answers a longer prompt with 200 after silently dropping its start
    # (measured: 13k tokens in, 2051 counted, wrong answer), so the router refuses requests
    # that clearly don't fit. Ollama's OpenAI-compatible API can't set num_ctx per request.
    ollama_context_window: int = Field(default=4096, gt=0)
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_api_key: SecretStr | None = None  # Gemini is only enabled when set
    provider_connect_timeout_s: float = 5.0
    provider_read_timeout_s: float = 60.0
    provider_max_connections: int = 500  # per provider; see providers/http.py

    # The semantic cache's embedding model (cache/embedder.py), fetched with
    # `gateway-admin fetch-embedder`. Without it, semantic features are matched exactly.
    # Its directory name names the cache's vector index: a new model gets a new name.
    cache_embedder_dir: Path = Path("models/all-minilm-l6-v2-quint8")
    # Embeddings run at once, one CPU core each; as many more may wait, the rest skip the search.
    cache_embed_workers: int = Field(default=2, gt=0)

    # Traces go out over OTLP/HTTP only when the endpoint is set. See .env.example for Langfuse.
    otlp_traces_endpoint: str | None = None
    otlp_traces_headers: SecretStr | None = None  # "k1=v1,k2=v2", e.g. the auth header
    trace_sample_ratio: float = Field(default=1.0, ge=0, le=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # required fields come from env

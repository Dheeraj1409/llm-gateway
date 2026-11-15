from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    log_level: str = "INFO"
    log_json: bool = False

    database_url: SecretStr
    redis_url: SecretStr

    # A revoked key keeps working for up to this long; see auth/store.py.
    auth_cache_ttl_s: float = 30.0
    auth_lookup_timeout_s: float = 1.0

    ollama_base_url: str = "http://localhost:11434/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_api_key: SecretStr | None = None  # Gemini is only enabled when set
    provider_connect_timeout_s: float = 5.0
    provider_read_timeout_s: float = 60.0
    provider_max_connections: int = 500  # per provider; see providers/http.py


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # required fields come from env

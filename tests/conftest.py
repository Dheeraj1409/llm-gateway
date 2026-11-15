import os

import pytest

# Point at ports where nothing listens, so tests never depend on (or touch) real services.
# Env vars take precedence over .env, and must be set before llm_gateway.main is imported.
os.environ["DATABASE_URL"] = "postgresql+asyncpg://test:test@127.0.0.1:1/test"
os.environ["REDIS_URL"] = "redis://127.0.0.1:1/0"


@pytest.fixture
def anyio_backend() -> str:
    """Async tests run on asyncio only, like the app (anyio's plugin would add trio too)."""
    return "asyncio"

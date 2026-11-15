import os

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

# Point at ports where nothing listens, so tests never depend on (or touch) real services.
# Env vars take precedence over .env, and must be set before llm_gateway.main is imported.
os.environ["DATABASE_URL"] = "postgresql+asyncpg://test:test@127.0.0.1:1/test"
os.environ["REDIS_URL"] = "redis://127.0.0.1:1/0"


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retries go at once in tests; test_retry.py checks the back-off itself."""
    from llm_gateway.pipeline import retry

    monkeypatch.setattr(retry, "BACKOFF_S", 0.0)


@pytest.fixture
def anyio_backend() -> str:
    """Async tests run on asyncio only, like the app (anyio's plugin would add trio too)."""
    return "asyncio"


# The app exports spans through the global tracer provider, which can be set once per process.
# Here it keeps them in memory; the `spans` fixture hands them to a test.
_spans = InMemorySpanExporter()
_tracer_provider = TracerProvider()
_tracer_provider.add_span_processor(SimpleSpanProcessor(_spans))
trace.set_tracer_provider(_tracer_provider)


@pytest.fixture
def spans() -> InMemorySpanExporter:
    _spans.clear()
    return _spans

"""The real gateway (lifespan: Postgres keys, Redis limits/budgets/cache/circuits, guardrails,
metrics) with its catalog pointed at two stub providers, stub-a on :9001 and stub-b on :9002.
Every tier lists one model on each, so taking a stub down makes the tier fall back to the other.

    LOG_JSON=true .venv/bin/uvicorn loadtest.app:app --port 8000 --workers 2 --no-access-log

Prices are list prices of real model sizes (USD per million tokens), so cost numbers mean
something; the stubs answer with canned tokens whatever the model.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from llm_gateway.config import get_settings
from llm_gateway.main import create_app, lifespan
from llm_gateway.providers.http import make_client
from llm_gateway.providers.openai_compat import OpenAICompatAdapter
from llm_gateway.providers.registry import Providers
from llm_gateway.routing.catalog import Catalog, ChatModel, EmbeddingModel, Price
from llm_gateway.routing.router import Router

SIZES = {"small": Price(0.10, 0.40), "mid": Price(0.40, 1.60), "large": Price(2.00, 8.00)}
CATALOG = Catalog(
    chat=tuple(
        ChatModel(f"{p}-{size}", f"stub-{p}", 128_000, price)
        for p in ("a", "b")
        for size, price in SIZES.items()
    ),
    tiers={
        "lite": ("a-small", "b-small"),
        "standard": ("a-mid", "b-mid"),
        "pro": ("a-large", "b-large"),
        "reasoning": ("b-large", "a-large"),
    },
    embedding=(EmbeddingModel("a-embed", "stub-a", Price(0.02)),),
)

app = create_app()


@asynccontextmanager
async def stub_lifespan(app: FastAPI) -> AsyncGenerator[None]:
    async with lifespan(app):
        s = get_settings()
        a = OpenAICompatAdapter("stub-a", make_client("http://127.0.0.1:9001/v1", s))
        b = OpenAICompatAdapter("stub-b", make_client("http://127.0.0.1:9002/v1", s))
        providers = Providers(chat={"stub-a": a, "stub-b": b}, embedding={"stub-a": a})
        app.state.router = Router(CATALOG, providers, app.state.circuits)
        try:
            yield
        finally:
            await a.aclose()
            await b.aclose()


app.router.lifespan_context = stub_lifespan

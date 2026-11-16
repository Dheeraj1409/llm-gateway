"""The auth SQL against a real Postgres. Skipped unless TEST_DATABASE_URL names a throwaway
database: every test drops and recreates the tables.

    TEST_DATABASE_URL=postgresql+asyncpg://gateway:gateway@localhost:5433/gateway_test
"""

import os
from collections.abc import AsyncGenerator
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from llm_gateway.auth import keys, queries
from llm_gateway.cache import queries as caching
from llm_gateway.cache.policy import CachePolicy
from llm_gateway.db import cache_rules, guardrail_rules, metadata
from llm_gateway.guardrails import queries as guarding
from llm_gateway.guardrails.policy import GuardrailPolicy
from llm_gateway.limits.budget import Budgets
from llm_gateway.limits.rate import RateLimits
from llm_gateway.routing import queries as routing
from llm_gateway.routing.rules import Experiment, RoutingRule

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(URL is None, reason="set TEST_DATABASE_URL to run Postgres tests"),
]


@pytest.fixture
async def engine() -> AsyncGenerator[AsyncEngine]:
    assert URL is not None
    engine = create_async_engine(URL)
    async with engine.begin() as conn:
        await conn.run_sync(metadata.drop_all)
        await conn.run_sync(metadata.create_all)
    await queries.create_app(engine, "blog-writer")
    yield engine
    await engine.dispose()


async def test_a_created_key_is_found_and_its_use_recorded(engine: AsyncEngine) -> None:
    key_id, secret = await queries.create_key(engine, "blog-writer", "prod")
    found = await queries.find_active_key(engine, keys.digest(secret))
    assert found == keys.AppKey(key_id=key_id, app_id="blog-writer")
    [info] = await queries.list_keys(engine)
    assert info.last_used_at is not None and info.prefix == secret[:12]


async def test_a_revoked_key_is_not_found(engine: AsyncEngine) -> None:
    key_id, secret = await queries.create_key(engine, "blog-writer", "prod")
    assert await queries.revoke_key(engine, key_id)
    assert not await queries.revoke_key(engine, key_id)  # already revoked
    assert await queries.find_active_key(engine, keys.digest(secret)) is None


async def test_unknown_keys_are_not_found(engine: AsyncEngine) -> None:
    assert await queries.find_active_key(engine, keys.digest(keys.generate().secret)) is None
    assert not await queries.revoke_key(engine, uuid4())


async def test_an_app_can_hold_several_keys_for_rotation(engine: AsyncEngine) -> None:
    await queries.create_app(engine, "careerpilot")
    _, old = await queries.create_key(engine, "blog-writer", "old")
    _, new = await queries.create_key(engine, "blog-writer", "new")
    await queries.create_key(engine, "careerpilot", "prod")
    for secret in (old, new):
        assert await queries.find_active_key(engine, keys.digest(secret)) is not None
    assert [k.name for k in await queries.list_keys(engine, "blog-writer")] == ["old", "new"]


@pytest.mark.parametrize("app_id", ["blog-writer", "Blog Writer", "-x", ""])
async def test_app_ids_are_unique_slugs(engine: AsyncEngine, app_id: str) -> None:
    with pytest.raises(IntegrityError):
        await queries.create_app(engine, app_id)


async def test_a_key_needs_an_existing_app(engine: AsyncEngine) -> None:
    with pytest.raises(IntegrityError):
        await queries.create_key(engine, "nope", "prod")


async def test_the_key_lookup_returns_the_apps_limits(engine: AsyncEngine) -> None:
    _, secret = await queries.create_key(engine, "blog-writer", "prod")
    assert await queries.set_limits(engine, "blog-writer", {}) == RateLimits()

    limits = await queries.set_limits(engine, "blog-writer", {"rpm": 600, "user_tpm": 40_000})
    assert limits == RateLimits(rpm=600, user_tpm=40_000)
    found = await queries.find_active_key(engine, keys.digest(secret))
    assert found is not None and found.limits == limits

    removed = await queries.set_limits(engine, "blog-writer", {"rpm": None})
    assert removed == RateLimits(user_tpm=40_000)
    assert await queries.set_limits(engine, "no-such-app", {"rpm": 1}) is None
    with pytest.raises(IntegrityError):
        await queries.set_limits(engine, "blog-writer", {"tpm": 0})


async def test_the_key_lookup_returns_the_apps_budgets(engine: AsyncEngine) -> None:
    _, secret = await queries.create_key(engine, "blog-writer", "prod")
    assert await queries.set_budgets(engine, "blog-writer", {}) == Budgets()

    changes = {"daily": Decimal("5"), "monthly": Decimal("0.000001")}
    budgets = await queries.set_budgets(engine, "blog-writer", changes)
    assert budgets == Budgets(daily=5_000_000_000, monthly=1_000)  # nano-dollars
    found = await queries.find_active_key(engine, keys.digest(secret))
    assert found is not None and found.budgets == budgets and found.limits == RateLimits()

    removed = await queries.set_budgets(engine, "blog-writer", {"daily": None})
    assert removed == Budgets(monthly=1_000)
    assert await queries.set_budgets(engine, "no-such-app", {"daily": Decimal(1)}) is None
    with pytest.raises(IntegrityError):
        await queries.set_budgets(engine, "blog-writer", {"monthly": Decimal(0)})


async def test_a_key_brings_its_apps_routing_rules_only(engine: AsyncEngine) -> None:
    await queries.create_app(engine, "careerpilot")
    summarize = RoutingRule(model="lite", experiment=Experiment("pro", 10))
    await routing.set_rule(engine, "blog-writer", "summarize", summarize)
    await routing.set_rule(engine, "blog-writer", "outline", RoutingRule(model="pro"))
    await routing.set_rule(engine, "careerpilot", "match", RoutingRule(model="lite"))
    _, secret = await queries.create_key(engine, "blog-writer", "prod")
    found = await queries.find_active_key(engine, keys.digest(secret))
    assert found is not None
    assert found.routing == {"summarize": summarize, "outline": RoutingRule(model="pro")}


async def test_setting_a_rule_replaces_it_and_an_empty_one_deletes_it(engine: AsyncEngine) -> None:
    ramped = RoutingRule(experiment=Experiment("pro", 20))
    await routing.set_rule(engine, "blog-writer", "summarize", RoutingRule(model="lite"))
    await routing.set_rule(engine, "blog-writer", "summarize", ramped)
    assert await routing.list_rules(engine, "blog-writer") == {"summarize": ramped}
    await routing.set_rule(engine, "blog-writer", "summarize", RoutingRule())
    assert await routing.list_rules(engine, "blog-writer") == {}


@pytest.mark.parametrize(
    ("app_id", "feature", "rule"),
    [
        ("nope", "summarize", RoutingRule(model="lite")),  # no such app
        ("blog-writer", "Not.A.Slug", RoutingRule(model="lite")),
        ("blog-writer", "summarize", RoutingRule(experiment=Experiment("pro", 100))),
    ],
)
async def test_the_schema_rejects_a_bad_rule(
    engine: AsyncEngine, app_id: str, feature: str, rule: RoutingRule
) -> None:
    with pytest.raises(IntegrityError):
        await routing.set_rule(engine, app_id, feature, rule)


async def test_a_key_brings_its_apps_cache_rules_only(engine: AsyncEngine) -> None:
    await queries.create_app(engine, "careerpilot")
    faq = CachePolicy("semantic", "app", 0.95, 600)
    await caching.set_policy(engine, "blog-writer", "faq", faq)
    await caching.set_policy(engine, "blog-writer", "draft", CachePolicy("off"))
    await caching.set_policy(engine, "careerpilot", "match", CachePolicy(scope="app"))
    _, secret = await queries.create_key(engine, "blog-writer", "prod")
    found = await queries.find_active_key(engine, keys.digest(secret))
    assert found is not None
    assert found.caching == {"faq": faq, "draft": CachePolicy("off")}
    assert found.routing == {} and found.limits == RateLimits()  # columns still line up


async def test_setting_a_cache_rule_replaces_it_and_none_deletes_it(engine: AsyncEngine) -> None:
    await caching.set_policy(engine, "blog-writer", "faq", CachePolicy(ttl_s=60))
    await caching.set_policy(engine, "blog-writer", "faq", CachePolicy("semantic", similarity=0.9))
    expected = {"faq": CachePolicy("semantic", similarity=0.9)}
    assert await caching.list_policies(engine, "blog-writer") == expected
    await caching.set_policy(engine, "blog-writer", "faq", None)
    assert await caching.list_policies(engine, "blog-writer") == {}


@pytest.mark.parametrize(
    "values",
    [
        {"app_id": "nope"},  # no such app
        {"feature": "Not.A.Slug"},
        {"mode": "fuzzy"},
        {"scope": "everyone"},
        {"mode": "semantic", "similarity": None},
        {"similarity": 1.5},
        {"ttl_s": 0},
        {"ttl_s": 31 * 24 * 3600},
    ],
)
async def test_the_schema_rejects_a_bad_cache_rule(
    engine: AsyncEngine, values: dict[str, object]
) -> None:
    row = {"app_id": "blog-writer", "feature": "faq", "mode": "semantic", "scope": "user"}
    row |= {"similarity": 0.9, "ttl_s": 60}
    with pytest.raises(IntegrityError):
        async with engine.begin() as conn:
            await conn.execute(insert(cache_rules).values(row | values))


async def test_a_key_brings_its_apps_guardrail_rules_only(engine: AsyncEngine) -> None:
    await queries.create_app(engine, "careerpilot")
    draft = GuardrailPolicy(restore=False, injection="block", deny=("salary of", "competitor x"))
    await guarding.set_policy(engine, "blog-writer", "draft", draft)
    parse = GuardrailPolicy(pii="off", leaks="redact", format="flag")
    await guarding.set_policy(engine, "blog-writer", "parse", parse)
    await guarding.set_policy(engine, "careerpilot", "match", GuardrailPolicy(injection="off"))
    await caching.set_policy(engine, "blog-writer", "faq", CachePolicy(ttl_s=60))
    _, secret = await queries.create_key(engine, "blog-writer", "prod")
    found = await queries.find_active_key(engine, keys.digest(secret))
    assert found is not None
    assert found.guardrails == {"draft": draft, "parse": parse}
    assert found.caching == {"faq": CachePolicy(ttl_s=60)}  # columns still line up
    assert found.limits == RateLimits() and found.budgets == Budgets()


async def test_setting_a_guardrail_rule_replaces_it_and_none_deletes_it(
    engine: AsyncEngine,
) -> None:
    await guarding.set_policy(engine, "blog-writer", "draft", GuardrailPolicy(deny=("kill",)))
    await guarding.set_policy(engine, "blog-writer", "draft", GuardrailPolicy(injection="block"))
    expected = {"draft": GuardrailPolicy(injection="block")}
    assert await guarding.list_policies(engine, "blog-writer") == expected
    await guarding.set_policy(engine, "blog-writer", "draft", None)
    assert await guarding.list_policies(engine, "blog-writer") == {}


@pytest.mark.parametrize(
    "values",
    [
        {"app_id": "nope"},  # no such app
        {"feature": "Not.A.Slug"},
        {"pii": "hash"},
        {"injection": "warn"},
        {"deny": ["x"] * 101},
        {"leaks": "mask"},
        {"format": "repair"},
    ],
)
async def test_the_schema_rejects_a_bad_guardrail_rule(
    engine: AsyncEngine, values: dict[str, object]
) -> None:
    row = {"app_id": "blog-writer", "feature": "draft", "pii": "mask", "restore": True}
    row |= {"injection": "flag", "deny": []}
    with pytest.raises(IntegrityError):
        async with engine.begin() as conn:
            await conn.execute(insert(guardrail_rules).values(row | values))


async def test_the_key_lookup_returns_how_long_the_app_keeps_requests(engine: AsyncEngine) -> None:
    from llm_gateway.admin import queries as admin_queries

    _, secret = await queries.create_key(engine, "blog-writer", "prod")
    found = await queries.find_active_key(engine, keys.digest(secret))
    assert found is not None and found.log_days is None
    await admin_queries.app_settings(engine, "blog-writer", {"log_days": 7})
    found = await queries.find_active_key(engine, keys.digest(secret))
    assert found is not None and found.log_days == 7
    with pytest.raises(IntegrityError):
        await admin_queries.app_settings(engine, "blog-writer", {"log_days": 31})

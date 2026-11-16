"""The Postgres schema (SQLAlchemy Core) and engine. Migrations are written against these tables;
`alembic check` fails if the two drift apart."""

from sqlalchemy import (
    ARRAY,
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Integer,
    LargeBinary,
    MetaData,
    Numeric,
    SmallInteger,
    Table,
    Text,
    Uuid,
    func,
    text,
)
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from llm_gateway.cache.policy import MAX_TTL_S
from llm_gateway.config import Settings
from llm_gateway.guardrails.policy import MAX_DENY_PHRASES

# Constraint names are fixed, so a migration can always name the constraint it changes.
metadata = MetaData(
    naming_convention={
        "pk": "pk_%(table_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
        "uq": "uq_%(table_name)s_%(column_0_name)s",
        "ck": "ck_%(table_name)s_%(constraint_name)s",
        "ix": "ix_%(table_name)s_%(column_0_label)s",
    }
)

SLUG = "^[a-z0-9][a-z0-9-]{0,63}$"
FEATURE = "^[a-z0-9][a-z0-9_-]{0,63}$"  # as in GatewayOptions.feature

# NULL passes a CHECK, so this only rejects a limit of 0 or less.
LIMITS_POSITIVE = "rpm_limit > 0 AND tpm_limit > 0 AND user_rpm_limit > 0 AND user_tpm_limit > 0"
BUDGETS_POSITIVE = "daily_budget_usd > 0 AND monthly_budget_usd > 0"

apps = Table(
    "apps",
    metadata,
    # A slug, e.g. "blog-writer". It never changes: it goes into Redis keys, metrics labels
    # and log lines, where a uuid would be unreadable.
    Column("id", Text, primary_key=True),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    # Rate limits (limits/rate.py); NULL means no limit. user_* apply to each user of the app.
    Column("rpm_limit", Integer),
    Column("tpm_limit", Integer),
    Column("user_rpm_limit", Integer),
    Column("user_tpm_limit", Integer),
    # Budgets in US dollars (limits/budget.py); NULL means no budget.
    Column("daily_budget_usd", Numeric(16, 6)),
    Column("monthly_budget_usd", Numeric(16, 6)),
    CheckConstraint(f"id ~ '{SLUG}'", name="id_is_slug"),
    CheckConstraint(LIMITS_POSITIVE, name="limits_positive"),
    CheckConstraint(BUDGETS_POSITIVE, name="budgets_positive"),
)

app_keys = Table(
    "app_keys",
    metadata,
    Column("id", Uuid, primary_key=True, server_default=text("gen_random_uuid()")),
    Column("app_id", Text, ForeignKey("apps.id"), nullable=False),
    # SHA-256 of the whole key. The key itself is never stored.
    Column("key_hash", LargeBinary, nullable=False, unique=True),
    Column("prefix", Text, nullable=False),  # the key's first characters, to tell keys apart
    Column("name", Text, nullable=False),  # e.g. "prod", "ci"
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    # Updated when a gateway process refreshes its cached copy of the key, so it lags real use
    # by up to the cache TTL. Enough to see that an old key went quiet before revoking it.
    Column("last_used_at", DateTime(timezone=True)),
    Column("revoked_at", DateTime(timezone=True)),
)

# The admin's routing for one feature of an app (routing/rules.py), read with the app's keys.
# Model names aren't checked against the catalog here: it lives in code, and a rule left
# naming a model a later deploy removed is skipped by the router.
routing_rules = Table(
    "routing_rules",
    metadata,
    Column("app_id", Text, ForeignKey("apps.id"), primary_key=True),
    Column("feature", Text, primary_key=True),
    Column("model", Text),  # a tier alias or model id; NULL: the model the request names
    Column("experiment_model", Text),
    Column("experiment_percent", SmallInteger),  # share of the feature's users
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint(f"feature ~ '{FEATURE}'", name="feature_is_slug"),
    CheckConstraint("model IS NOT NULL OR experiment_model IS NOT NULL", name="not_empty"),
    CheckConstraint(
        "(experiment_model IS NULL) = (experiment_percent IS NULL)", name="experiment_complete"
    ),
    CheckConstraint("experiment_percent BETWEEN 1 AND 99", name="experiment_percent_range"),
)

# Spend per app, day (in BUDGET_TIMEZONE), feature and model, written by limits/ledger.py. No
# foreign key or checks: a row that failed one would fail the whole batch it is written in,
# every second, and stop the ledger.
usage_daily = Table(
    "usage_daily",
    metadata,
    Column("app_id", Text, primary_key=True),
    Column("day", Date, primary_key=True),
    Column("feature", Text, primary_key=True),
    Column("provider", Text, primary_key=True),
    Column("model", Text, primary_key=True),
    Column("requests", BigInteger, nullable=False),  # that reached a model, failed ones too
    Column("prompt_tokens", BigInteger, nullable=False),
    Column("completion_tokens", BigInteger, nullable=False),
    Column("cost_nano_usd", BigInteger, nullable=False),  # 10^-9 USD
    # Answered from the cache: not in `requests`, and free. Saved: what the original calls cost.
    Column("cache_hits", BigInteger, nullable=False, server_default="0"),
    Column("saved_nano_usd", BigInteger, nullable=False, server_default="0"),
)

# The admin's cache rule for one feature of an app (cache/policy.py), read with the app's keys.
cache_rules = Table(
    "cache_rules",
    metadata,
    Column("app_id", Text, ForeignKey("apps.id"), primary_key=True),
    Column("feature", Text, primary_key=True),
    Column("mode", Text, nullable=False),  # off, exact, semantic
    Column("scope", Text, nullable=False),  # user, app
    Column("similarity", Double),  # cosine; semantic only
    Column("ttl_s", Integer, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint(f"feature ~ '{FEATURE}'", name="feature_is_slug"),
    CheckConstraint("mode IN ('off', 'exact', 'semantic')", name="mode_known"),
    CheckConstraint("scope IN ('user', 'app')", name="scope_known"),
    CheckConstraint("similarity > 0 AND similarity <= 1", name="similarity_range"),
    CheckConstraint("mode <> 'semantic' OR similarity IS NOT NULL", name="semantic_threshold"),
    CheckConstraint(f"ttl_s BETWEEN 1 AND {MAX_TTL_S}", name="ttl_range"),
)

# The admin's guardrails for one feature of an app (guardrails/policy.py), read with the app's
# keys.
guardrail_rules = Table(
    "guardrail_rules",
    metadata,
    Column("app_id", Text, ForeignKey("apps.id"), primary_key=True),
    Column("feature", Text, primary_key=True),
    Column("pii", Text, nullable=False),  # mask, off
    Column("restore", Boolean, nullable=False),
    Column("injection", Text, nullable=False),  # off, flag, block
    Column("deny", ARRAY(Text), nullable=False, server_default=text("'{}'")),  # normalized
    Column("leaks", Text, nullable=False, server_default="flag"),  # off, flag, redact, block
    Column("format", Text, nullable=False, server_default="reprompt"),  # off, flag, reprompt
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint(f"feature ~ '{FEATURE}'", name="feature_is_slug"),
    CheckConstraint("pii IN ('mask', 'off')", name="pii_known"),
    CheckConstraint("injection IN ('off', 'flag', 'block')", name="injection_known"),
    CheckConstraint(f"cardinality(deny) <= {MAX_DENY_PHRASES}", name="deny_limit"),
    CheckConstraint("leaks IN ('off', 'flag', 'redact', 'block')", name="leaks_known"),
    CheckConstraint("format IN ('off', 'flag', 'reprompt')", name="format_known"),
)


def make_engine(settings: Settings) -> AsyncEngine:
    # pre_ping: a connection that died while pooled (e.g. Postgres restarted) is replaced
    # instead of failing the request that checks it out.
    return create_async_engine(settings.database_url.get_secret_value(), pool_pre_ping=True)

"""The Postgres schema (SQLAlchemy Core) and engine. Migrations are written against these tables;
`alembic check` fails if the two drift apart."""

from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    LargeBinary,
    MetaData,
    Table,
    Text,
    Uuid,
    func,
    text,
)
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from llm_gateway.config import Settings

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

# NULL passes a CHECK, so this only rejects a limit of 0 or less.
LIMITS_POSITIVE = "rpm_limit > 0 AND tpm_limit > 0 AND user_rpm_limit > 0 AND user_tpm_limit > 0"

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
    CheckConstraint(r"id ~ '^[a-z0-9][a-z0-9-]{0,63}$'", name="id_is_slug"),
    CheckConstraint(LIMITS_POSITIVE, name="limits_positive"),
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


def make_engine(settings: Settings) -> AsyncEngine:
    # pre_ping: a connection that died while pooled (e.g. Postgres restarted) is replaced
    # instead of failing the request that checks it out.
    return create_async_engine(settings.database_url.get_secret_value(), pool_pre_ping=True)

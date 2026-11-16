"""cache rules, and cache hits in the usage ledger

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-16
"""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

LEDGER_COLUMNS = ("cache_hits", "saved_nano_usd")


def upgrade() -> None:
    for column in LEDGER_COLUMNS:
        op.add_column(
            "usage_daily",
            sa.Column(column, sa.BigInteger(), server_default="0", nullable=False),
        )
    op.create_table(
        "cache_rules",
        sa.Column("app_id", sa.Text(), nullable=False),
        sa.Column("feature", sa.Text(), nullable=False),
        sa.Column("mode", sa.Text(), nullable=False),
        sa.Column("scope", sa.Text(), nullable=False),
        sa.Column("similarity", sa.Double(), nullable=True),
        sa.Column("ttl_s", sa.Integer(), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "feature ~ '^[a-z0-9][a-z0-9_-]{0,63}$'", name=op.f("ck_cache_rules_feature_is_slug")
        ),
        sa.CheckConstraint(
            "mode IN ('off', 'exact', 'semantic')", name=op.f("ck_cache_rules_mode_known")
        ),
        sa.CheckConstraint("scope IN ('user', 'app')", name=op.f("ck_cache_rules_scope_known")),
        sa.CheckConstraint(
            "similarity > 0 AND similarity <= 1", name=op.f("ck_cache_rules_similarity_range")
        ),
        sa.CheckConstraint(
            "mode <> 'semantic' OR similarity IS NOT NULL",
            name=op.f("ck_cache_rules_semantic_threshold"),
        ),
        sa.CheckConstraint("ttl_s BETWEEN 1 AND 2592000", name=op.f("ck_cache_rules_ttl_range")),
        sa.ForeignKeyConstraint(["app_id"], ["apps.id"], name=op.f("fk_cache_rules_app_id_apps")),
        sa.PrimaryKeyConstraint("app_id", "feature", name=op.f("pk_cache_rules")),
    )


def downgrade() -> None:
    op.drop_table("cache_rules")
    for column in reversed(LEDGER_COLUMNS):
        op.drop_column("usage_daily", column)

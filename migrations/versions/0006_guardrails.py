"""guardrail rules

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-16
"""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "guardrail_rules",
        sa.Column("app_id", sa.Text(), nullable=False),
        sa.Column("feature", sa.Text(), nullable=False),
        sa.Column("pii", sa.Text(), nullable=False),
        sa.Column("restore", sa.Boolean(), nullable=False),
        sa.Column("injection", sa.Text(), nullable=False),
        sa.Column("deny", sa.ARRAY(sa.Text()), server_default=sa.text("'{}'"), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "feature ~ '^[a-z0-9][a-z0-9_-]{0,63}$'",
            name=op.f("ck_guardrail_rules_feature_is_slug"),
        ),
        sa.CheckConstraint("pii IN ('mask', 'off')", name=op.f("ck_guardrail_rules_pii_known")),
        sa.CheckConstraint(
            "injection IN ('off', 'flag', 'block')",
            name=op.f("ck_guardrail_rules_injection_known"),
        ),
        sa.CheckConstraint("cardinality(deny) <= 100", name=op.f("ck_guardrail_rules_deny_limit")),
        sa.ForeignKeyConstraint(
            ["app_id"], ["apps.id"], name=op.f("fk_guardrail_rules_app_id_apps")
        ),
        sa.PrimaryKeyConstraint("app_id", "feature", name=op.f("pk_guardrail_rules")),
    )


def downgrade() -> None:
    op.drop_table("guardrail_rules")

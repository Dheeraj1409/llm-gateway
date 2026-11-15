"""routing rules

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-15
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "routing_rules",
        sa.Column("app_id", sa.Text(), nullable=False),
        sa.Column("feature", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=True),
        sa.Column("experiment_model", sa.Text(), nullable=True),
        sa.Column("experiment_percent", sa.SmallInteger(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "feature ~ '^[a-z0-9][a-z0-9_-]{0,63}$'", name=op.f("ck_routing_rules_feature_is_slug")
        ),
        sa.CheckConstraint(
            "(experiment_model IS NULL) = (experiment_percent IS NULL)",
            name=op.f("ck_routing_rules_experiment_complete"),
        ),
        sa.CheckConstraint(
            "experiment_percent BETWEEN 1 AND 99",
            name=op.f("ck_routing_rules_experiment_percent_range"),
        ),
        sa.CheckConstraint(
            "model IS NOT NULL OR experiment_model IS NOT NULL",
            name=op.f("ck_routing_rules_not_empty"),
        ),
        sa.ForeignKeyConstraint(["app_id"], ["apps.id"], name=op.f("fk_routing_rules_app_id_apps")),
        sa.PrimaryKeyConstraint("app_id", "feature", name=op.f("pk_routing_rules")),
    )


def downgrade() -> None:
    op.drop_table("routing_rules")

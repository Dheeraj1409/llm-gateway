"""budgets and the usage ledger

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-16
"""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

COLUMNS = ("daily_budget_usd", "monthly_budget_usd")


def upgrade() -> None:
    for column in COLUMNS:
        op.add_column("apps", sa.Column(column, sa.Numeric(16, 6), nullable=True))
    op.create_check_constraint(
        op.f("ck_apps_budgets_positive"),
        "apps",
        "daily_budget_usd > 0 AND monthly_budget_usd > 0",
    )
    op.create_table(
        "usage_daily",
        sa.Column("app_id", sa.Text(), nullable=False),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("feature", sa.Text(), nullable=False),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("requests", sa.BigInteger(), nullable=False),
        sa.Column("prompt_tokens", sa.BigInteger(), nullable=False),
        sa.Column("completion_tokens", sa.BigInteger(), nullable=False),
        sa.Column("cost_nano_usd", sa.BigInteger(), nullable=False),
        sa.PrimaryKeyConstraint(
            "app_id", "day", "feature", "provider", "model", name=op.f("pk_usage_daily")
        ),
    )


def downgrade() -> None:
    op.drop_table("usage_daily")
    op.drop_constraint(op.f("ck_apps_budgets_positive"), "apps", type_="check")
    for column in reversed(COLUMNS):
        op.drop_column("apps", column)

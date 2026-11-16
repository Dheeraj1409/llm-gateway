"""output guardrails: leaks and format per feature

Revision ID: 0007
Revises: 0006
Create Date: 2026-11-16
"""

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Existing rules get the defaults, as features without a rule do.
    op.add_column(
        "guardrail_rules", sa.Column("leaks", sa.Text(), server_default="flag", nullable=False)
    )
    op.add_column(
        "guardrail_rules",
        sa.Column("format", sa.Text(), server_default="reprompt", nullable=False),
    )
    op.create_check_constraint(
        op.f("ck_guardrail_rules_leaks_known"),
        "guardrail_rules",
        "leaks IN ('off', 'flag', 'redact', 'block')",
    )
    op.create_check_constraint(
        op.f("ck_guardrail_rules_format_known"),
        "guardrail_rules",
        "format IN ('off', 'flag', 'reprompt')",
    )


def downgrade() -> None:
    op.drop_constraint(op.f("ck_guardrail_rules_format_known"), "guardrail_rules")
    op.drop_constraint(op.f("ck_guardrail_rules_leaks_known"), "guardrail_rules")
    op.drop_column("guardrail_rules", "format")
    op.drop_column("guardrail_rules", "leaks")

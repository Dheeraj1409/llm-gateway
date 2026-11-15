"""app rate limits

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-15
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

COLUMNS = ("rpm_limit", "tpm_limit", "user_rpm_limit", "user_tpm_limit")


def upgrade() -> None:
    for column in COLUMNS:
        op.add_column("apps", sa.Column(column, sa.Integer(), nullable=True))
    op.create_check_constraint(
        op.f("ck_apps_limits_positive"),
        "apps",
        "rpm_limit > 0 AND tpm_limit > 0 AND user_rpm_limit > 0 AND user_tpm_limit > 0",
    )


def downgrade() -> None:
    op.drop_constraint(op.f("ck_apps_limits_positive"), "apps", type_="check")
    for column in reversed(COLUMNS):
        op.drop_column("apps", column)

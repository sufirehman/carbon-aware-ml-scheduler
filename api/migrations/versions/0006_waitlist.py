"""waitlist: beta sign-ups from the landing page (spec v2, Phase V)

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-14

One row per email (lower-cased); signing up again updates the answers. The IP address is never
stored: only a salted SHA-256 hash, used to rate-limit sign-ups. See /privacy.
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "waitlist",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("email", sa.String(254), nullable=False),
        sa.Column("gpus", sa.String(200), nullable=False),
        sa.Column("tariff", sa.String(16), nullable=False),
        sa.Column("monthly_bill", sa.String(200), nullable=False),
        sa.Column("would_pay", sa.String(8), nullable=False),
        sa.Column("consent_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ip_hash", sa.String(64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("email", name="uq_waitlist_email"),
    )
    op.create_index("ix_waitlist_ip_hash_updated", "waitlist", ["ip_hash", "updated_at"])


def downgrade() -> None:
    op.drop_index("ix_waitlist_ip_hash_updated", table_name="waitlist")
    op.drop_table("waitlist")

"""generation_mix: GB generation mix by fuel at each logger run

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-11
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "generation_mix",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("region", sa.String(64), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("fuel", sa.String(32), nullable=False),
        sa.Column("percent", sa.Float(), nullable=False),
        sa.UniqueConstraint("region", "fetched_at", "fuel", name="uq_generation_mix_fetch_fuel"),
    )
    op.create_index("ix_generation_mix_region_fetched", "generation_mix", ["region", "fetched_at"])


def downgrade() -> None:
    op.drop_index("ix_generation_mix_region_fetched", table_name="generation_mix")
    op.drop_table("generation_mix")

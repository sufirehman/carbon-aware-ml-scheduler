"""regions + history: nullable lead_minutes, history slot key, provider index

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-12
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

HISTORY = sa.text("provider = 'neso-history'")


def upgrade() -> None:
    with op.batch_alter_table("forecast_log") as batch:
        batch.alter_column("lead_minutes", existing_type=sa.Integer(), nullable=True)
    op.create_index("ix_forecast_log_provider_region_fetched", "forecast_log", ["provider", "region", "fetched_at"])
    op.create_index("uq_forecast_log_history_slot", "forecast_log", ["region", "slot_from"], unique=True,
                    postgresql_where=HISTORY, sqlite_where=HISTORY)


def downgrade() -> None:
    op.drop_index("uq_forecast_log_history_slot", table_name="forecast_log")
    op.drop_index("ix_forecast_log_provider_region_fetched", table_name="forecast_log")
    op.execute("DELETE FROM forecast_log WHERE lead_minutes IS NULL")
    with op.batch_alter_table("forecast_log") as batch:
        batch.alter_column("lead_minutes", existing_type=sa.Integer(), nullable=False)

"""initial schema: forecast_log, hardware, jobs, job_events

Revision ID: 0001
Revises:
Create Date: 2026-12-11
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

JSONType = sa.JSON().with_variant(JSONB(), "postgresql")

# Vendor board-power ratings (TDP), frozen here so the migration never changes meaning.
HARDWARE_SEED = [
    ("cpu", "CPU workstation", "generic", "cpu", 65.0),
    ("t4", "NVIDIA T4", "NVIDIA", "gpu", 70.0),
    ("l4", "NVIDIA L4", "NVIDIA", "gpu", 72.0),
    ("rtx4090", "NVIDIA RTX 4090", "NVIDIA", "gpu", 450.0),
    ("a100", "NVIDIA A100 SXM", "NVIDIA", "gpu", 400.0),
    ("h100", "NVIDIA H100 SXM", "NVIDIA", "gpu", 700.0),
]


def upgrade() -> None:
    op.create_table(
        "forecast_log",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("region", sa.String(64), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("slot_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("slot_to", sa.DateTime(timezone=True), nullable=False),
        sa.Column("lead_minutes", sa.Integer(), nullable=False),
        sa.Column("forecast", sa.Float(), nullable=True),
        sa.Column("actual", sa.Float(), nullable=True),
        sa.Column("intensity_index", sa.String(16), nullable=True),
        sa.UniqueConstraint("region", "fetched_at", "slot_from", name="uq_forecast_log_fetch_slot"),
    )
    op.create_index("ix_forecast_log_region_slot", "forecast_log", ["region", "slot_from"])

    hardware = op.create_table(
        "hardware",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("key", sa.String(64), nullable=False, unique=True),
        sa.Column("label", sa.String(128), nullable=False),
        sa.Column("vendor", sa.String(64), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("power_w", sa.Float(), nullable=False),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.bulk_insert(hardware, [
        {"key": k, "label": label, "vendor": vendor, "kind": kind, "power_w": w, "source": "vendor_rating"}
        for k, label, vendor, kind, w in HARDWARE_SEED
    ])

    op.create_table(
        "jobs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("region", sa.String(64), nullable=False),
        sa.Column("hardware_key", sa.String(64),
                  sa.ForeignKey("hardware.key", ondelete="SET NULL"), nullable=True),
        sa.Column("gpu_count", sa.Integer(), nullable=False),
        sa.Column("power_kw", sa.Float(), nullable=False),
        sa.Column("compute_hours", sa.Float(), nullable=False),
        sa.Column("deadline", sa.DateTime(timezone=True), nullable=True),
        sa.Column("interruptible", sa.Boolean(), nullable=False),
        sa.Column("min_chunk_min", sa.Integer(), nullable=False),
        sa.Column("resume_overhead_min", sa.Integer(), nullable=False),
        sa.Column("max_intensity", sa.Float(), nullable=True),
        sa.Column("plan", JSONType, nullable=True),
        sa.Column("energy_kwh", sa.Float(), nullable=True),
        sa.Column("emissions_g", sa.Float(), nullable=True),
        sa.Column("cost_gbp", sa.Float(), nullable=True),
        sa.Column("run_now_emissions_g", sa.Float(), nullable=True),
        sa.Column("energy_basis", sa.String(16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_jobs_status", "jobs", ["status"])

    op.create_table(
        "job_events",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("job_id", sa.String(36), sa.ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("kind", sa.String(24), nullable=False),
        sa.Column("intensity", sa.Float(), nullable=True),
        sa.Column("power_kw", sa.Float(), nullable=True),
        sa.Column("energy_kwh", sa.Float(), nullable=True),
        sa.Column("message", sa.Text(), nullable=True),
        sa.Column("data", JSONType, nullable=True),
    )
    op.create_index("ix_job_events_job_at", "job_events", ["job_id", "at"])


def downgrade() -> None:
    op.drop_index("ix_job_events_job_at", table_name="job_events")
    op.drop_table("job_events")
    op.drop_index("ix_jobs_status", table_name="jobs")
    op.drop_table("jobs")
    op.drop_table("hardware")
    op.drop_index("ix_forecast_log_region_slot", table_name="forecast_log")
    op.drop_table("forecast_log")

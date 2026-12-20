"""SQLAlchemy models. Schema changes go through Alembic (api/migrations)."""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base

JSONType = JSON().with_variant(JSONB(), "postgresql")


def _uuid() -> str:
    return str(uuid.uuid4())


class ForecastLog(Base):
    """Every forecast slot we fetch, with its fetch time.

    provider "neso": a live 48h forecast as fetched (one row per slot per fetch). Comparing
    `forecast` against the later `actual` by lead time gives the measured forecast-error
    profile σ(h) used for whole-run confidence. Regional fetches are kept 3 days.
    provider "neso-portal": the same, fetched from the NESO Data Portal while the Carbon
    Intensity API was down (no generation mix; regional rows have no index).
    provider "neso-history": one row per slot from NESO's historical endpoint (its final
    forecast and, nationally, the actual), refreshed in place; lead_minutes is NULL because
    NESO does not say how far ahead that forecast was made. Feeds the heatmap and the band.
    """

    __tablename__ = "forecast_log"
    __table_args__ = (
        UniqueConstraint("region", "fetched_at", "slot_from", name="uq_forecast_log_fetch_slot"),
        Index("ix_forecast_log_region_slot", "region", "slot_from"),
        Index("ix_forecast_log_provider_region_fetched", "provider", "region", "fetched_at"),
        Index("uq_forecast_log_history_slot", "region", "slot_from", unique=True,
              postgresql_where=text("provider = 'neso-history'"), sqlite_where=text("provider = 'neso-history'")),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider: Mapped[str] = mapped_column(String(32), default="neso")
    region: Mapped[str] = mapped_column(String(64))  # "national", "region:13", "postcode:SW1"
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    slot_from: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    slot_to: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    lead_minutes: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)  # slot_from - fetched_at, >= 0
    forecast: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    actual: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    intensity_index: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)


class GenerationMix(Base):
    """Generation mix by fuel at each logger run: national (NESO /generation) and each
    region (first slot of NESO's regional forecast; kept 3 days)."""

    __tablename__ = "generation_mix"
    __table_args__ = (
        UniqueConstraint("region", "fetched_at", "fuel", name="uq_generation_mix_fetch_fuel"),
        Index("ix_generation_mix_region_fetched", "region", "fetched_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider: Mapped[str] = mapped_column(String(32), default="neso")
    region: Mapped[str] = mapped_column(String(64))  # "national" or "region:13"
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    fuel: Mapped[str] = mapped_column(String(32))
    percent: Mapped[float] = mapped_column(Float)


class Hardware(Base):
    """Hardware library: vendor-rated board power, editable per user later."""

    __tablename__ = "hardware"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key: Mapped[str] = mapped_column(String(64), unique=True)
    label: Mapped[str] = mapped_column(String(128))
    vendor: Mapped[str] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(16), default="gpu")  # gpu | cpu
    power_w: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(32), default="vendor_rating")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(128))
    # planned | waiting | running | paused | done | failed | cancelled
    status: Mapped[str] = mapped_column(String(16), default="planned", index=True)
    region: Mapped[str] = mapped_column(String(64), default="national")
    hardware_key: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("hardware.key", ondelete="SET NULL"), nullable=True)
    gpu_count: Mapped[int] = mapped_column(Integer, default=1)
    power_kw: Mapped[float] = mapped_column(Float)
    compute_hours: Mapped[float] = mapped_column(Float)
    deadline: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    interruptible: Mapped[bool] = mapped_column(Boolean, default=False)
    min_chunk_min: Mapped[int] = mapped_column(Integer, default=60)
    resume_overhead_min: Mapped[int] = mapped_column(Integer, default=0)
    max_intensity: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    plan: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONType, nullable=True)

    # Totals; energy_basis says whether they are "estimated" or "measured".
    energy_kwh: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    emissions_g: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    cost_gbp: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    run_now_emissions_g: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    energy_basis: Mapped[str] = mapped_column(String(16), default="estimated")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    events: Mapped[list[JobEvent]] = relationship(
        back_populates="job", cascade="all, delete-orphan", order_by="JobEvent.at")


class JobEvent(Base):
    """One controller decision or observation: planned, started, paused, resumed, ..."""

    __tablename__ = "job_events"
    __table_args__ = (Index("ix_job_events_job_at", "job_id", "at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(String(36), ForeignKey("jobs.id", ondelete="CASCADE"))
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    kind: Mapped[str] = mapped_column(String(24))
    intensity: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    power_kw: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    energy_kwh: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    data: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONType, nullable=True)

    job: Mapped[Job] = relationship(back_populates="events")


class Waitlist(Base):
    """Beta sign-ups (web/app/api/waitlist). Written by the web app; one row per email."""

    __tablename__ = "waitlist"
    __table_args__ = (
        UniqueConstraint("email", name="uq_waitlist_email"),
        Index("ix_waitlist_ip_hash_updated", "ip_hash", "updated_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(254))
    gpus: Mapped[str] = mapped_column(String(200))
    tariff: Mapped[str] = mapped_column(String(16))  # agile | other_tou | fixed | not_sure
    monthly_bill: Mapped[str] = mapped_column(String(200))
    would_pay: Mapped[str] = mapped_column(String(8))  # yes | maybe | no
    consent_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ip_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)  # salted SHA-256, never the IP
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

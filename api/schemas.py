"""Request/response models. These shape the OpenAPI schema the web client is generated from."""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

Source = Literal["live", "cached"]


class Slot(BaseModel):
    from_: str = Field(alias="from")
    to: str
    forecast: Optional[float] = None
    actual: Optional[float] = None
    index: Optional[str] = None

    model_config = {"populate_by_name": True}


class CurrentIntensity(BaseModel):
    from_: str = Field(alias="from")
    to: str
    intensity: Optional[float]
    kind: Literal["actual", "forecast"]

    model_config = {"populate_by_name": True}


class CleanWindow(BaseModel):
    hours: float
    start: str
    end: str
    avg_intensity: float


class ErrorBand(BaseModel):
    """Estimated band: forecast x (1 + low) .. forecast x (1 + high)."""

    low: float
    high: float
    n: int
    weeks: int
    label: str


class RankedWindow(CleanWindow):
    rank: int


class BestTimesResponse(BaseModel):
    region: str
    source: Source
    detail: Optional[str] = None
    blocks: dict[str, list[RankedWindow]]


class HeatmapResponse(BaseModel):
    region: str
    weeks: int
    tz: str
    days: list[str]
    cells: list[list[Optional[float]]] = Field(description="cells[day][hour], day 0 = Monday, UK local time")
    counts: list[list[int]]
    basis: Optional[Literal["actual", "forecast"]]
    slots: int
    from_: Optional[str] = Field(default=None, alias="from")
    to: Optional[str] = None

    model_config = {"populate_by_name": True}


class HardwareItem(BaseModel):
    key: str
    label: str
    vendor: str
    kind: Literal["gpu", "cpu"]
    watts: float


class HardwareResponse(BaseModel):
    source: Literal["database", "bundled"]
    detail: str
    basis: str
    items: list[HardwareItem]


class PriceSlot(BaseModel):
    from_: str = Field(alias="from")
    to: str
    price: float

    model_config = {"populate_by_name": True}


class PricesResponse(BaseModel):
    region: Optional[str]
    source: Source
    detail: Optional[str] = None
    tariff: Optional[str] = None
    unit: str
    label: Optional[str] = None
    published_until: Optional[str] = None
    slots: list[PriceSlot]


class GridResponse(BaseModel):
    """Also the shape of the web app's GET /api/snapshot."""

    region: str
    signal: str
    source: Source
    detail: Optional[str] = None
    fetched_at: Optional[str] = None
    generated_at: str
    unit: str
    current: Optional[CurrentIntensity] = None
    cleanest: dict[str, Optional[CleanWindow]]
    generation_mix: Optional[dict[str, float]] = None
    band: Optional[ErrorBand] = None
    slots: list[Slot]


class PlanRequest(BaseModel):
    compute_hours: float = Field(gt=0, le=48, description="Total run time in hours")
    hardware: Optional[str] = Field(
        default=None, description="Key from the hardware library, e.g. 'a100'. Ignored if power_kw is set")
    gpu_count: int = Field(default=1, ge=1, le=1024)
    power_kw: Optional[float] = Field(default=None, gt=0, description="Total job power, overrides hardware")
    host_kw: float = Field(default=0.0, ge=0, description="Extra host power on top of the GPUs")
    deadline: Optional[datetime] = Field(default=None, description="Job must finish by this time (UTC if no offset)")
    region_id: Optional[int] = Field(default=None, ge=1, le=14, description="NESO DNO region 1-14")
    postcode: Optional[str] = Field(default=None, max_length=8, description="Outward postcode, e.g. SW1")
    urgency: Literal["low", "medium", "high"] = "medium"

    @model_validator(mode="after")
    def _one_region(self) -> PlanRequest:
        if self.region_id is not None and self.postcode:
            raise ValueError("Give region_id or postcode, not both")
        return self


class PlanWindow(BaseModel):
    start: str
    end: str
    avg_intensity: float
    energy_kwh: float
    emissions_g: float
    delay_hours: float


class Savings(BaseModel):
    emissions_g: float
    pct: float


class ForecastMeta(BaseModel):
    region: Optional[str]
    source: Optional[Source]
    detail: Optional[str]
    signal: str
    horizon_end: str


class PlanResponse(BaseModel):
    mode: Literal["single_window"]
    strategy: str
    best: PlanWindow
    run_now: PlanWindow
    savings_vs_run_now: Savings
    power_kw: float
    compute_hours: float
    deadline: Optional[str]
    energy_basis: str
    forecast: ForecastMeta


class Health(BaseModel):
    status: Literal["ok"]
    version: str
    database: Literal["ok", "unavailable", "not_configured"]

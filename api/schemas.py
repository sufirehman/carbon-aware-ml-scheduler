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
    name: Optional[str] = Field(default=None, max_length=80, description="Job name (for your reference)")
    gpu: str = Field(default="a100", description="Hardware library key (GET /hardware)")
    gpu_count: int = Field(default=1, ge=1, le=1024)
    watts_per_gpu: Optional[float] = Field(default=None, gt=0, le=5000,
                                           description="Override the library's rated watts per accelerator")
    host_watts: float = Field(default=150.0, ge=0, le=5000,
                              description="Host overhead per machine (CPU, RAM, cooling) in watts; 0 leaves it out")
    gpus_per_machine: int = Field(default=8, ge=1, le=16,
                                  description="GPUs per machine, to count machines for host_watts")
    compute_hours: float = Field(gt=0, le=48, description="Total compute time needed, in hours")
    deadline: Optional[datetime] = Field(default=None, description="Must finish by this time (UTC if no offset)")
    interruptible: bool = Field(default=False, description="Can pause and resume from checkpoints")
    resume_overhead_min: float = Field(default=8, ge=0, le=240, description="Checkpoint save + reload per resume")
    min_chunk_min: float = Field(default=60, ge=30, le=720, description="Shortest worthwhile run segment")
    region: Optional[int] = Field(default=None, ge=1, le=14, description="NESO DNO region 1-14 (omit for national)")
    postcode: Optional[str] = Field(default=None, max_length=8, description="Outward postcode, e.g. SW1A")
    objective: Literal["carbon", "balanced", "cost"] = "carbon"

    @model_validator(mode="after")
    def _one_region(self) -> PlanRequest:
        if self.region is not None and self.postcode:
            raise ValueError("Give region or postcode, not both")
        return self


class PlanSegment(BaseModel):
    start: str
    end: str
    minutes: float


class PlanSavings(BaseModel):
    emissions_kg: float
    emissions_pct: float
    cost_gbp: Optional[float] = None
    cost_pct: Optional[float] = None


class PlanOption(BaseModel):
    option: Literal["run_now", "best_window", "split"]
    label: str
    segments: list[PlanSegment]
    start: str
    finish: str
    delay_hours: float
    run_minutes: float = Field(description="Wall-clock run time: compute + resumes x overhead")
    pauses: int
    overhead_minutes: float
    energy_kwh: float
    avg_intensity: float
    emissions_kg: float
    cost_gbp: Optional[float] = Field(description="Null without prices for the region")
    price_coverage: Optional[float] = Field(
        description="Share of run time with a published Agile price; the rest is estimated at the mean")
    savings_vs_run_now: PlanSavings
    objective_score: float


class PlanOptions(BaseModel):
    run_now: PlanOption
    best_window: PlanOption
    split: Optional[PlanOption] = Field(description="Null unless the job can pause")


class PlanHardware(BaseModel):
    gpu: str
    label: str
    gpu_count: int
    watts_per_gpu: float
    watts_source: Literal["library", "override"]
    host_watts: float = Field(description="Host overhead per machine, W")
    gpus_per_machine: int
    machines: int
    gpu_kw: float
    host_kw: float


class PlanPrices(BaseModel):
    tariff: Optional[str] = None
    label: Optional[str] = None
    source: Optional[Source] = None
    published_until: Optional[str] = None
    unavailable_reason: Optional[str] = None


class ForecastMeta(BaseModel):
    region: Optional[str]
    source: Optional[Source]
    detail: Optional[str]
    signal: str
    horizon_end: str


class PlanSlot(BaseModel):
    from_: str = Field(alias="from")
    to: str
    intensity: Optional[float] = None
    kind: Literal["forecast", "actual"]
    price: Optional[float] = Field(None, description="p/kWh as published; null where not yet published")

    model_config = {"populate_by_name": True}


class PlanResponse(BaseModel):
    name: Optional[str] = None
    objective: Literal["carbon", "balanced", "cost"]
    effective_objective: Literal["carbon", "balanced", "cost"]
    recommended: Literal["run_now", "best_window", "split"]
    options: PlanOptions
    compute_hours: float
    power_kw: float
    interruptible: bool
    resume_overhead_min: float
    min_chunk_min: float
    deadline: Optional[str]
    plan_until: str
    now: str
    energy_basis: str
    notes: list[str]
    hardware: PlanHardware
    prices: PlanPrices
    forecast: ForecastMeta
    slots: list[PlanSlot] = Field(description="The forecast the plan was made on, to the end of the forecast")


class Health(BaseModel):
    status: Literal["ok"]
    version: str
    database: Literal["ok", "unavailable", "not_configured"]

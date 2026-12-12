# ── camltc/__init__.py ──
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import pandas as pd

from .carbon_api import CarbonAPI
from .grid import best_times, clean_hours_heatmap, cleanest_window, forecast_error_band, grid_summary
from .planner import JobSpec, PlanError, job_power_kw, make_plan, plan_job, power_breakdown, split_plan_segments
from .scheduler import recommend_window, slots_for_duration

# Default power for the grams estimate when no hardware is given (kW).
DEFAULT_POWER_KW = 0.3


@dataclass
class ScheduleResult:
    best_window: str
    worst_window: str  # highest-scoring window, for reference only; savings are vs run now
    carbon_saving_pct: float  # vs running now
    carbon_saving_grams: float  # vs running now
    strategy: Literal["rl", "heuristic"]
    urgency: Literal["low", "medium", "high"]
    duration_minutes: int
    current_carbon_intensity: Optional[float] = None
    best_avg_carbon: Optional[float] = None
    worst_avg_carbon: Optional[float] = None
    run_now_window: Optional[str] = None
    run_now_avg_carbon: Optional[float] = None
    data_source: Optional[str] = None  # "live" | "cached"
    region: Optional[str] = None
    signal: str = "average"  # NESO publishes average, not marginal, intensity


class CarbonScheduler:
    def __init__(self, duration_minutes=60, urgency="medium", region_id: Optional[int] = None,
                 postcode: Optional[str] = None, power_kw: float = DEFAULT_POWER_KW,
                 strategy: Literal["auto", "heuristic"] = "auto"):
        self.duration_minutes = duration_minutes
        self.urgency = urgency
        self.region_id = region_id
        self.postcode = postcode
        self.power_kw = power_kw
        self.strategy = strategy  # "auto": RL when the grid is volatile, else heuristic

    def recommend(self) -> ScheduleResult:
        """Fetch the 48h forecast and recommend a start window, with savings vs running now."""
        api = CarbonAPI(region_id=self.region_id, postcode=self.postcode)
        return self.recommend_from_forecast(api.get_forecast())

    def recommend_from_forecast(self, df: pd.DataFrame, now: Optional[pd.Timestamp] = None) -> ScheduleResult:
        plan = recommend_window(df, self.duration_minutes, self.urgency, now=now,
                                use_rl=self.strategy == "auto")
        best, run_now, worst = plan["best"], plan["run_now"], plan["worst"]
        sched_df = plan["schedule"]

        best_avg = float(best["avg_carbon"])
        now_avg = float(run_now["avg_carbon"])
        saving_pct, saving_grams = self._calculate_savings(best_avg, now_avg)
        current = float(sched_df["carbon"].iloc[0]) if len(sched_df) else None

        return ScheduleResult(
            best_window=f"{best['start']} — {best['end']}",
            worst_window=f"{worst['start']} — {worst['end']}",
            carbon_saving_pct=round(saving_pct, 1),
            carbon_saving_grams=round(saving_grams, 2),
            strategy=plan["strategy"],
            urgency=self.urgency,
            duration_minutes=self.duration_minutes,
            current_carbon_intensity=current,
            best_avg_carbon=round(best_avg, 1),
            worst_avg_carbon=round(float(worst["avg_carbon"]), 1),
            run_now_window=f"{run_now['start']} — {run_now['end']}",
            run_now_avg_carbon=round(now_avg, 1),
            data_source=df.attrs.get("source"),
            region=df.attrs.get("region"),
        )

    def _calculate_savings(self, best_avg: float, run_now_avg: float):
        """Savings of the chosen window against starting immediately."""
        saving_pct = 0.0 if run_now_avg == 0 else (run_now_avg - best_avg) / run_now_avg * 100
        duration_h = self.duration_minutes / 60
        saving_grams = (run_now_avg - best_avg) * self.power_kw * duration_h
        return saving_pct, saving_grams


__all__ = [
    "best_times",
    "clean_hours_heatmap",
    "forecast_error_band",
    "CarbonAPI", "CarbonScheduler", "JobSpec", "PlanError", "ScheduleResult", "cleanest_window",
    "grid_summary", "job_power_kw", "make_plan", "plan_job", "power_breakdown", "recommend_window",
    "slots_for_duration", "split_plan_segments",
]
__version__ = "0.1.8"

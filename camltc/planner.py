"""Job planning on top of the scheduler.

Phase 0 ships one plan mode: a single contiguous window that finishes before the
deadline. Split plans (DP over slots, for pausable jobs) come in a later phase.
Savings are always measured against starting the job now.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from .providers.cache import _utc
from .providers.neso import SIGNAL_LABEL, drop_past_slots
from .scheduler import SLOT_MINUTES, recommend_window, slots_for_duration


class PlanError(ValueError):
    """The job cannot be planned on this forecast (too long, or the deadline is too close)."""


@dataclass
class JobSpec:
    compute_hours: float
    power_kw: float
    deadline: Optional[pd.Timestamp] = None
    urgency: str = "medium"


def _iso(ts) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def _window(row: pd.Series, power_kw: float, hours: float) -> dict:
    avg = float(row["avg_carbon"])
    energy = power_kw * hours
    start = pd.Timestamp(row["start"])
    return {
        "start": _iso(start),
        # Wall-clock end of the run; the average is over the half-hour slots it touches.
        "end": _iso(start + pd.Timedelta(hours=hours)),
        "avg_intensity": round(avg, 1),
        "energy_kwh": round(energy, 3),
        "emissions_g": round(energy * avg, 1),
        "delay_hours": round(float(row["delay_hours"]), 2),
    }


def plan_single_window(df: pd.DataFrame, job: JobSpec, now: Optional[pd.Timestamp] = None) -> dict:
    """Best single window for `job` on forecast `df`, compared with running now.

    Only slots that end by the deadline are considered. Raises PlanError if the job
    cannot start now and finish in time, or does not fit inside the forecast.
    """
    if job.compute_hours <= 0:
        raise PlanError("compute_hours must be positive")
    if job.power_kw <= 0:
        raise PlanError("power_kw must be positive")

    now = _utc(now)
    attrs = dict(df.attrs)
    usable = drop_past_slots(df, now)
    horizon_end = usable["to"].max() if len(usable) else now

    deadline = None
    if job.deadline is not None:
        deadline = _utc(job.deadline)
        if deadline <= now:
            raise PlanError("The deadline has already passed")
        usable = usable[usable["to"] <= deadline].reset_index(drop=True)

    minutes = job.compute_hours * 60
    needed = slots_for_duration(minutes)
    if len(usable) < needed:
        if deadline is not None and deadline < horizon_end:
            raise PlanError(
                f"A {job.compute_hours:g}h job cannot finish before the deadline "
                f"({_iso(deadline)}) on whole {SLOT_MINUTES}-min slots"
            )
        raise PlanError(
            f"A {job.compute_hours:g}h job does not fit in the forecast horizon "
            f"(ends {_iso(horizon_end)}); split plans for longer jobs come later"
        )

    plan = recommend_window(usable, minutes, job.urgency, now=now, use_rl=False)
    best_row = plan["best"]
    # The scorer also weighs volatility; never recommend waiting for a dirtier average.
    if float(best_row["avg_carbon"]) > float(plan["run_now"]["avg_carbon"]):
        best_row = plan["run_now"]
    best = _window(best_row, job.power_kw, job.compute_hours)
    run_now = _window(plan["run_now"], job.power_kw, job.compute_hours)

    saving_g = run_now["emissions_g"] - best["emissions_g"]
    saving_pct = 0.0 if run_now["emissions_g"] == 0 else saving_g / run_now["emissions_g"] * 100

    return {
        "mode": "single_window",
        "strategy": plan["strategy"],
        "best": best,
        "run_now": run_now,
        "savings_vs_run_now": {"emissions_g": round(saving_g, 1), "pct": round(saving_pct, 1)},
        "power_kw": job.power_kw,
        "compute_hours": job.compute_hours,
        "deadline": _iso(deadline) if deadline is not None else None,
        "energy_basis": "estimated (nominal board power, not measured)",
        "forecast": {
            "region": attrs.get("region"),
            "source": attrs.get("source"),
            "detail": attrs.get("detail"),
            "signal": attrs.get("signal", SIGNAL_LABEL),
            "horizon_end": _iso(horizon_end),
        },
    }

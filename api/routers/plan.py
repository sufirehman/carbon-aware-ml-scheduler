from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException

from camltc.hardware import HARDWARE_PROFILES
from camltc.planner import JobSpec, PlanError, plan_single_window

from ..schemas import PlanRequest, PlanResponse
from .grid import get_forecast_loader

router = APIRouter(tags=["plan"])


def job_power_kw(req: PlanRequest) -> float:
    if req.power_kw is not None:
        return req.power_kw
    if req.hardware is None:
        raise HTTPException(status_code=422, detail="Give either power_kw or a hardware key")
    if req.hardware not in HARDWARE_PROFILES:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown hardware {req.hardware!r}; known: {', '.join(sorted(HARDWARE_PROFILES))}")
    return HARDWARE_PROFILES[req.hardware][1] * req.gpu_count + req.host_kw


@router.post("/plan", response_model=PlanResponse)
def plan(req: PlanRequest, load=Depends(get_forecast_loader)) -> dict:
    """Best single window that finishes by the deadline, with savings vs running now.

    Energy is an estimate from nominal board power; the response says so in `energy_basis`.
    """
    power = job_power_kw(req)
    deadline = pd.Timestamp(req.deadline) if req.deadline is not None else None
    if deadline is not None and deadline.tzinfo is None:
        deadline = deadline.tz_localize("UTC")
    df = load(region_id=req.region_id, postcode=req.postcode)
    try:
        return plan_single_window(
            df, JobSpec(compute_hours=req.compute_hours, power_kw=power, deadline=deadline,
                        urgency=req.urgency))
    except PlanError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

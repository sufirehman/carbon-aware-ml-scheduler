from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException

from camltc.planner import JobSpec, PlanError, make_plan, power_breakdown
from camltc.providers import AgileProvider, PricesUnavailable

from ..schemas import PlanRequest, PlanResponse
from .grid import get_forecast_loader
from .hardware import get_hardware_loader

router = APIRouter(tags=["plan"])


def load_prices(region_id: int):
    return AgileProvider(region_id).get_prices()


def get_plan_price_loader():
    return load_prices


@router.post("/plan", response_model=PlanResponse)
def plan(req: PlanRequest, load=Depends(get_forecast_loader), load_hardware=Depends(get_hardware_loader),
         load_prices=Depends(get_plan_price_loader)) -> dict:
    """Run now, best single window and (pausable jobs) a split plan, compared with running now.

    Every option reports segments, kWh, kgCO2e, cost and savings vs run now. Energy is estimated
    from GPU rated power plus host overhead per machine (`energy_basis`); costs use Octopus Agile
    where published.
    """
    library = {i["key"]: i for i in load_hardware()["items"]}
    if req.gpu not in library:
        raise HTTPException(status_code=422, detail=f"Unknown gpu {req.gpu!r}; see GET /hardware")
    item = library[req.gpu]
    watts = req.watts_per_gpu if req.watts_per_gpu is not None else float(item["watts"])
    power = power_breakdown(watts, req.gpu_count, req.host_watts, req.gpus_per_machine)
    power_kw = power["power_kw"]

    deadline = pd.Timestamp(req.deadline) if req.deadline is not None else None
    if deadline is not None and deadline.tzinfo is None:
        deadline = deadline.tz_localize("UTC")

    df = load(region_id=req.region, postcode=req.postcode)
    region_id = req.region or df.attrs.get("region_id")
    prices, price_meta = None, {}
    if region_id:
        try:
            prices = load_prices(int(region_id))
            a = prices.attrs
            price_meta = {"tariff": a.get("tariff"), "label": a.get("label"), "source": a.get("source"),
                          "published_until": a.get("published_until")}
        except PricesUnavailable as exc:
            price_meta = {"unavailable_reason": str(exc)}
    else:
        price_meta = {"unavailable_reason": "Prices are regional: pick a region or postcode to see cost."}

    job = JobSpec(compute_hours=req.compute_hours, power_kw=power_kw, deadline=deadline,
                  interruptible=req.interruptible, resume_overhead_min=req.resume_overhead_min,
                  min_chunk_min=req.min_chunk_min, objective=req.objective)
    try:
        out = make_plan(df, job, prices=prices)
    except PlanError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    out.update(
        name=req.name,
        hardware={"gpu": req.gpu, "label": item["label"], "gpu_count": req.gpu_count, "watts_per_gpu": watts,
                  "watts_source": "override" if req.watts_per_gpu is not None else "library",
                  "host_watts": power["host_watts"], "gpus_per_machine": power["gpus_per_machine"],
                  "machines": power["machines"], "gpu_kw": round(power["gpu_kw"], 4),
                  "host_kw": round(power["host_kw"], 4)},
        prices=price_meta,
    )
    return out

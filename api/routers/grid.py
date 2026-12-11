from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query

from camltc.grid import grid_summary

from .. import forecasts
from ..schemas import GridResponse

router = APIRouter(tags=["grid"])


def get_forecast_loader():
    return forecasts.load_forecast


def get_mix_loader():
    return forecasts.load_generation_mix


@router.get("/grid", response_model=GridResponse, response_model_by_alias=True)
def grid(
    region_id: Optional[int] = Query(default=None, ge=1, le=14, description="NESO DNO region 1-14"),
    postcode: Optional[str] = Query(default=None, max_length=8, description="Outward postcode, e.g. SW1"),
    load=Depends(get_forecast_loader),
    load_mix=Depends(get_mix_loader),
) -> dict:
    """48h average carbon intensity (NESO) for GB, a region or a postcode.

    `source` is "live" or "cached"; the cleanest 1/4/8/12h blocks are within the next 24h.
    The generation mix is national and only included for the national view.
    """
    df = load(region_id=region_id, postcode=postcode)
    mix = load_mix() if region_id is None and not postcode else None
    return grid_summary(df, generation_mix=mix)

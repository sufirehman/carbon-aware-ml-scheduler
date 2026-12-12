from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from camltc.grid import CLEAN_BLOCK_HOURS, best_times, clean_hours_heatmap, grid_summary
from camltc.providers import REGIONS, region_key

from .. import forecasts, history
from ..schemas import BestTimesResponse, GridResponse, HeatmapResponse

router = APIRouter(tags=["grid"])

REGION_DOC = "NESO DNO region 1-14 (omit for GB national)"
POSTCODE_DOC = "Outward postcode, e.g. SW1A or RG10"


def get_forecast_loader():
    return forecasts.load_forecast


def get_mix_loader():
    return forecasts.load_generation_mix


def get_history_loader():
    return history.load_history


def get_band_loader():
    return history.load_band


def _band_note(band: Optional[dict], region: Optional[int], postcode: Optional[str]) -> Optional[dict]:
    if band is None or (region is None and not postcode):
        return band
    return {**band, "label": band["label"] + " National error profile applied: NESO publishes no regional actuals."}


@router.get("/grid", response_model=GridResponse, response_model_by_alias=True)
def grid(
    region: Optional[int] = Query(default=None, ge=1, le=14, description=REGION_DOC),
    postcode: Optional[str] = Query(default=None, max_length=8, description=POSTCODE_DOC),
    load=Depends(get_forecast_loader),
    load_mix=Depends(get_mix_loader),
    load_band=Depends(get_band_loader),
) -> dict:
    """48h average carbon intensity (NESO) for GB, a region or a postcode.

    `source` is "live" or "cached"; the cleanest 1/4/8/12h blocks are within the next 24h.
    `band` is an estimated 80% band (see its label), or null without history.
    """
    if region is not None and postcode:
        raise HTTPException(status_code=422, detail="Give region or postcode, not both")
    df = load(region_id=region, postcode=postcode)
    return grid_summary(df, generation_mix=load_mix(region_id=region, postcode=postcode),
                        band=_band_note(load_band(), region, postcode))


@router.get("/grid/best-times", response_model=BestTimesResponse)
def grid_best_times(
    region: Optional[int] = Query(default=None, ge=1, le=14, description=REGION_DOC),
    postcode: Optional[str] = Query(default=None, max_length=8, description=POSTCODE_DOC),
    top: int = Query(default=3, ge=1, le=10),
    load=Depends(get_forecast_loader),
) -> dict:
    """Cleanest non-overlapping 1h/4h/8h/12h blocks in the next 48h, ranked (forecast)."""
    df = load(region_id=region, postcode=postcode)
    return {
        "region": df.attrs.get("region", "GB (national)"),
        "source": df.attrs.get("source", "live"),
        "detail": df.attrs.get("detail"),
        "blocks": best_times(df, CLEAN_BLOCK_HOURS, top=top),
    }


@router.get("/grid/heatmap", response_model=HeatmapResponse)
def grid_heatmap(
    region: Optional[int] = Query(default=None, ge=1, le=14, description=REGION_DOC),
    weeks: int = Query(default=8, ge=1, le=26),
    load_history=Depends(get_history_loader),
) -> dict:
    """Median intensity by day of week x hour of day (UK time) over the last `weeks` weeks.

    National uses NESO actuals; regions use NESO's forecasts (it publishes no regional actuals).
    """
    df = load_history(region_key(region), weeks)
    if df is None:
        raise HTTPException(status_code=503, detail="History unavailable: database not configured or unreachable")
    return {
        "region": REGIONS.get(region, "GB (national)") if region else "GB (national)",
        "weeks": weeks,
        **clean_hours_heatmap(df),
    }

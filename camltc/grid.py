"""Grid summary: the payload behind the API's /grid and the web app's snapshot.json.

One function builds it, so the API and the scheduled snapshot can never disagree.
"""
from __future__ import annotations

import math
from typing import Optional

import pandas as pd

from .providers.cache import _utc
from .providers.neso import SIGNAL_LABEL, drop_past_slots
from .scheduler import SLOT_MINUTES

# Block lengths for "cleanest window" (hours).
CLEAN_BLOCK_HOURS = (1, 4, 8, 12)


def _iso(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def _num(v) -> Optional[float]:
    return None if v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v) else float(v)


def intensity_series(df: pd.DataFrame) -> pd.Series:
    """Per-slot intensity: actual where NESO has published it, forecast otherwise."""
    actual = pd.to_numeric(df["actual"], errors="coerce")
    return actual.fillna(pd.to_numeric(df["forecast"], errors="coerce"))


def cleanest_window(df: pd.DataFrame, hours: float, now: Optional[pd.Timestamp] = None,
                    within_hours: Optional[float] = None) -> Optional[dict]:
    """Lowest-average contiguous block of `hours`, ignoring delay (pure carbon ranking)."""
    now = _utc(now)
    df = drop_past_slots(df, now)
    if within_hours is not None:
        df = df[df["to"] <= now + pd.Timedelta(hours=within_hours)].reset_index(drop=True)
    size = max(1, math.ceil(hours * 60 / SLOT_MINUTES))
    values = intensity_series(df).reset_index(drop=True)
    if len(values) < size:
        return None
    means = values.rolling(size).mean().iloc[size - 1:]
    if means.isna().all():
        return None
    end_idx = int(means.idxmin())
    start_idx = end_idx - size + 1
    start = max(df["from"].iloc[start_idx], now)
    return {
        "hours": hours,
        "start": _iso(start),
        "end": _iso(df["to"].iloc[end_idx]),
        "avg_intensity": round(float(means.loc[end_idx]), 1),
    }


def grid_summary(df: pd.DataFrame, now: Optional[pd.Timestamp] = None,
                 generation_mix: Optional[dict] = None) -> dict:
    """JSON-ready summary of a forecast frame (as returned by NESOProvider.get_forecast)."""
    now = _utc(now)
    df = drop_past_slots(df, now)
    attrs = df.attrs
    slots = [
        {
            "from": _iso(r["from"]),
            "to": _iso(r["to"]),
            "forecast": _num(r["forecast"]),
            "actual": _num(r["actual"]),
            "index": r["index"] if isinstance(r["index"], str) else None,
        }
        for _, r in df.iterrows()
    ]
    current = None
    if slots:
        first = slots[0]
        kind = "actual" if first["actual"] is not None else "forecast"
        current = {"from": first["from"], "to": first["to"], "intensity": first[kind], "kind": kind}

    return {
        "region": attrs.get("region", "GB (national)"),
        "signal": attrs.get("signal", SIGNAL_LABEL),
        "source": attrs.get("source", "live"),
        "detail": attrs.get("detail"),
        "fetched_at": attrs.get("fetched_at"),
        "generated_at": _iso(now),
        "unit": "gCO2/kWh",
        "current": current,
        "cleanest": {
            f"{h}h": cleanest_window(df, h, now=now, within_hours=24) for h in CLEAN_BLOCK_HOURS
        },
        "generation_mix": generation_mix,
        "slots": slots,
    }

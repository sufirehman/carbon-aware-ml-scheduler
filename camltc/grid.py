"""Grid summary: the payload behind the API's /grid.

The web app's /api/snapshot route (web/lib/server/snapshot.ts) returns the same shape.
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

# Local time for the clean-hours heatmap: GB users read hours in UK time.
HEATMAP_TZ = "Europe/London"
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

# Uncertainty band: 10th-90th percentile of NESO's relative forecast error.
BAND_LOW_Q, BAND_HIGH_Q = 0.10, 0.90
BAND_LABEL = (
    "estimated · 80% band from NESO forecast vs actual over the last {weeks} weeks (n={n} half-hours). "
    "This is short-lead error and likely understates uncertainty 24-48h ahead; "
    "measured by lead time in Phase 2."
)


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
                 generation_mix: Optional[dict] = None, band: Optional[dict] = None) -> dict:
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
        "band": band,
        "slots": slots,
    }


def best_times(df: pd.DataFrame, hours_list=CLEAN_BLOCK_HOURS, now: Optional[pd.Timestamp] = None,
               top: int = 3, within_hours: float = 48) -> dict:
    """Cleanest non-overlapping blocks of each length in the next `within_hours`, ranked.

    {"4h": [{"hours", "start", "end", "avg_intensity", "rank"}, ...], ...}. Greedy: the cleanest
    block first, then the cleanest that does not overlap any already chosen.
    """
    now = _utc(now)
    df = drop_past_slots(df, now)
    df = df[df["from"] < now + pd.Timedelta(hours=within_hours)].reset_index(drop=True)
    values = intensity_series(df).reset_index(drop=True)
    out = {}
    for hours in hours_list:
        size = max(1, math.ceil(hours * 60 / SLOT_MINUTES))
        ranked = []
        if len(values) >= size:
            means = values.rolling(size).mean()
            order = means.iloc[size - 1:].dropna().sort_values(kind="stable")
            taken: list[tuple[int, int]] = []
            for end_idx, avg in order.items():
                start_idx = int(end_idx) - size + 1
                if any(start_idx <= e and s0 <= int(end_idx) for s0, e in taken):
                    continue
                taken.append((start_idx, int(end_idx)))
                ranked.append({
                    "hours": hours,
                    "start": _iso(max(df["from"].iloc[start_idx], now)),
                    "end": _iso(df["to"].iloc[int(end_idx)]),
                    "avg_intensity": round(float(avg), 1),
                    "rank": len(ranked) + 1,
                })
                if len(ranked) == top:
                    break
        out[f"{hours}h"] = ranked
    return out


def clean_hours_heatmap(df: pd.DataFrame, tz: str = HEATMAP_TZ) -> dict:
    """Median intensity by day of week x hour of day (local time) over the frame's slots.

    Uses actual where NESO published it, forecast otherwise; `basis` says which dominated.
    cells[d][h] is the median for day d (0 = Mon) and hour h, or None when there is no data.
    """
    if df.empty:
        return {"tz": tz, "days": list(DAYS), "cells": [[None] * 24 for _ in DAYS], "counts": [[0] * 24 for _ in DAYS],
                "basis": None, "slots": 0, "from": None, "to": None}
    values = intensity_series(df)
    local = pd.to_datetime(df["from"], utc=True).dt.tz_convert(tz)
    frame = pd.DataFrame({"dow": local.dt.dayofweek, "hour": local.dt.hour, "v": values}).dropna()
    grouped = frame.groupby(["dow", "hour"])["v"]
    med, cnt = grouped.median(), grouped.count()
    cells = [[None] * 24 for _ in DAYS]
    counts = [[0] * 24 for _ in DAYS]
    for (d, h), v in med.items():
        cells[int(d)][int(h)] = round(float(v), 1)
        counts[int(d)][int(h)] = int(cnt[(d, h)])
    has_actual = pd.to_numeric(df["actual"], errors="coerce").notna()
    return {
        "tz": tz,
        "days": list(DAYS),
        "cells": cells,
        "counts": counts,
        "basis": "actual" if has_actual.mean() >= 0.5 else "forecast",
        "slots": int(len(frame)),
        "from": _iso(df["from"].min()),
        "to": _iso(df["to"].max()),
    }


def forecast_error_band(history: pd.DataFrame, weeks: int = 8) -> Optional[dict]:
    """Relative forecast error quantiles from slots that have both forecast and actual.

    Returns {"low", "high", "n", "weeks", "label"}: multiply a forecast by (1 + low) and (1 + high)
    for the band. None when fewer than a day of paired slots exist.
    """
    f = pd.to_numeric(history["forecast"], errors="coerce")
    a = pd.to_numeric(history["actual"], errors="coerce")
    ok = f.notna() & a.notna() & (f > 0)
    if ok.sum() < 48:
        return None
    rel = (a[ok] - f[ok]) / f[ok]
    n = int(ok.sum())
    return {
        "low": round(float(rel.quantile(BAND_LOW_Q)), 4),
        "high": round(float(rel.quantile(BAND_HIGH_Q)), 4),
        "n": n,
        "weeks": weeks,
        "label": BAND_LABEL.format(weeks=weeks, n=n),
    }

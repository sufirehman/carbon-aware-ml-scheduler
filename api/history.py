"""NESO history from forecast_log (provider "neso-history"), for the heatmap and the error band.

A seam like api/forecasts.py: tests swap in a fixed frame. Returns None when no database is
configured or it cannot be reached; the routes turn that into a 503 or a missing band.
"""
from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from camltc.grid import forecast_error_band

from . import db

log = logging.getLogger(__name__)


def load_history(region: str = "national", weeks: int = 8,
                 now: Optional[pd.Timestamp] = None) -> Optional[pd.DataFrame]:
    if db.database_url() is None:
        return None
    from sqlalchemy import select

    from .models import ForecastLog

    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    since = (now - pd.Timedelta(weeks=weeks)).to_pydatetime()
    q = (select(ForecastLog.slot_from, ForecastLog.slot_to, ForecastLog.forecast, ForecastLog.actual,
                ForecastLog.intensity_index)
         .where(ForecastLog.provider == "neso-history", ForecastLog.region == region,
                ForecastLog.slot_from >= since)
         .order_by(ForecastLog.slot_from))
    try:
        with db.get_engine().connect() as conn:
            rows = conn.execute(q).fetchall()
    except Exception as exc:  # never echo connection details
        log.warning("history unavailable: %s", type(exc).__name__)
        return None
    df = pd.DataFrame(rows, columns=["from", "to", "forecast", "actual", "index"])
    df["from"] = pd.to_datetime(df["from"], utc=True)
    df["to"] = pd.to_datetime(df["to"], utc=True)
    return df


def load_band(weeks: int = 8) -> Optional[dict]:
    """Error band from national history (the only place NESO publishes actuals)."""
    hist = load_history("national", weeks)
    return None if hist is None else forecast_error_band(hist, weeks=weeks)

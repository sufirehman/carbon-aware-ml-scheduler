"""Backward-compatible wrapper around the NESO provider.

All forecasts come from /intensity/{now}/fw48h (or the regional equivalent), have
past slots removed, and carry df.attrs["source"] = "live" | "cached".
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from .providers.neso import NESOProvider, _utc


class CarbonAPI:
    """Fetches GB average carbon intensity (NESO Carbon Intensity API)."""

    def __init__(self, region_id: Optional[int] = None, postcode: Optional[str] = None, **provider_kwargs):
        self.provider = NESOProvider(region_id=region_id, postcode=postcode, **provider_kwargs)

    def get_current_intensity(self) -> Optional[float]:
        """Intensity of the current half-hour slot: actual if published, else forecast."""
        df = self.get_forecast()
        if df.empty:
            return None
        row = df.iloc[0]
        value = row["actual"] if pd.notna(row["actual"]) else row["forecast"]
        return float(value) if pd.notna(value) else None

    def get_forecast(self, now: Optional[pd.Timestamp] = None) -> pd.DataFrame:
        """Next 48 hours, current slot first."""
        return self.provider.get_forecast(now=now)

    def get_48h_forecast(self, now: Optional[pd.Timestamp] = None) -> pd.DataFrame:
        return self.get_forecast(now=now)

    def get_24h_forecast(self, now: Optional[pd.Timestamp] = None) -> pd.DataFrame:
        """Next 24 hours, current slot first."""
        now = _utc(now)
        df = self.get_forecast(now=now)
        attrs = dict(df.attrs)
        out = df[df["from"] < now + pd.Timedelta(hours=24)].reset_index(drop=True)
        out.attrs.update(attrs)
        return out

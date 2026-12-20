"""Fallback carbon-intensity source: the NESO Data Portal (CKAN at api.neso.energy).

Used only when the Carbon Intensity API (api.carbonintensity.org.uk) fails. The same NESO
forecasts, published as two datastore tables updated hourly:

  national-carbon-intensity-forecast  datetime, forecast, actual, index
  regional-carbon-intensity-forecast  datetime + one forecast column per DNO region
                                      (no index, no actuals, no generation mix)

``datetime`` is the slot start in UTC (checked against logged API history: identical values).
The tables hold empty placeholder rows ahead of the published forecast, so a slot counts only
when it has a forecast, and a fetch counts only when the current half-hour has one.

NESO's limits: at most 1 request/s to CKAN and 2 requests/min to the datastore. Every call here
goes through one in-process limiter that enforces both (it refuses rather than queues past the
per-minute limit). One call covers the last 24h (for the history top-up) and the next 48h.
Mirrors web/lib/server/neso-portal.ts.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Optional

import pandas as pd
import requests

from .cache import _utc
from .neso import COLUMNS, REGIONS, ForecastUnavailable, _frame

DATASTORE_URL = "https://api.neso.energy/api/3/action/datastore_search"
NATIONAL_RESOURCE = "0e5fde43-2de7-4fb4-833d-c7bca3b658b0"
REGIONAL_RESOURCE = "c16b0e19-c02a-44a8-ba05-4db2c0545a2a"
PORTAL_LABEL = "NESO Data Portal"
PORTAL_SIGNAL = f"Average carbon intensity ({PORTAL_LABEL})"
PORTAL_PROVIDER = "neso-portal"  # forecast_log.provider for fetches from here

DEFAULT_TIMEOUT = (5, 10)
HISTORY_SLOTS = 48  # 24h back
FORECAST_SLOTS = 97  # the current slot + 48h ahead

# Portal column names for regions 1-14 (spelling as published: "and", not "&").
REGION_COLUMNS = {rid: name.replace(" & ", " and ") for rid, name in REGIONS.items()}


class PortalUnavailable(ForecastUnavailable):
    """The portal failed, was rate-limited by us, or has no forecast for the current half-hour."""


class PortalRateLimited(PortalUnavailable):
    """Refused by our own limiter (NESO's 2 datastore requests/min): not a portal failure."""


class RateLimiter:
    """At most `per_minute` calls in any 60 s, and at least `min_gap` seconds between calls."""

    def __init__(self, per_minute: int = 2, min_gap: float = 1.1, clock=time.monotonic, sleep=time.sleep):
        self.per_minute = per_minute
        self.min_gap = min_gap
        self._clock = clock
        self._sleep = sleep
        self._calls: deque = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = self._clock()
            while self._calls and now - self._calls[0] >= 60:
                self._calls.popleft()
            if len(self._calls) >= self.per_minute:
                wait = 60 - (now - self._calls[0])
                raise PortalRateLimited(
                    f"{PORTAL_LABEL}: our limit of {self.per_minute} datastore requests/min reached, "
                    f"retry in {wait:.0f} s")
            if self._calls and now - self._calls[-1] < self.min_gap:
                self._sleep(self.min_gap - (now - self._calls[-1]))
                now = self._clock()
            self._calls.append(now)

    def reset(self) -> None:
        with self._lock:
            self._calls.clear()


LIMITER = RateLimiter()


def window(now: Optional[pd.Timestamp] = None) -> list[str]:
    """Slot starts one fetch asks for: the last 24h, the current slot, the next 48h."""
    current = _utc(now).floor("30min")
    return [(current + pd.Timedelta(minutes=30 * (i - HISTORY_SLOTS))).strftime("%Y-%m-%dT%H:%M:%S")
            for i in range(HISTORY_SLOTS + FORECAST_SLOTS)]


def search(resource: str, now: Optional[pd.Timestamp] = None, timeout=DEFAULT_TIMEOUT) -> list[dict]:
    """One datastore_search call (POST: the slot list is too long for a URL). No retries."""
    slots = window(now)
    LIMITER.acquire()
    try:
        resp = requests.post(
            DATASTORE_URL,
            json={"resource_id": resource, "filters": {"datetime": slots}, "sort": "datetime",
                  "limit": len(slots) + 10},
            headers={"Accept": "application/json"},
            timeout=timeout,
        )
        resp.raise_for_status()
        body = resp.json()
    except (requests.RequestException, ValueError) as exc:
        raise PortalUnavailable(f"{PORTAL_LABEL} unavailable: {exc}") from exc
    result = body.get("result") if isinstance(body, dict) else None
    records = result.get("records") if isinstance(result, dict) else None
    if not (isinstance(body, dict) and body.get("success")) or not isinstance(records, list):
        raise PortalUnavailable(f"{PORTAL_LABEL} returned no records")
    return records


def _num(v):
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _split(rows: list[dict], now: Optional[pd.Timestamp], what: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(slots from the current half-hour on, slots before it). Requires the current one."""
    df = _frame([r for r in rows if r["forecast"] is not None]).sort_values("from").reset_index(drop=True)
    current = _utc(now).floor("30min")
    future = df[df["from"] >= current].reset_index(drop=True)
    if future.empty or future["from"].iloc[0] != current:
        raise PortalUnavailable(f"{PORTAL_LABEL} has no {what} forecast for the current half-hour")
    return future, df[df["from"] < current].reset_index(drop=True)


def _slot(record: dict, forecast, actual, index) -> dict:
    start = pd.Timestamp(str(record["datetime"])[:19], tz="UTC")
    return {"from": start, "to": start + pd.Timedelta(minutes=30), "forecast": forecast, "actual": actual,
            "index": index}


def parse_national(records: list[dict], now: Optional[pd.Timestamp] = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(forecast from the current slot, last-24h history with actuals) from national records."""
    rows = [_slot(r, _num(r.get("forecast")), _num(r.get("actual")),
                  r.get("index") if isinstance(r.get("index"), str) and r.get("index") else None)
            for r in records]
    return _split(rows, now, "national")


def parse_regional(records: list[dict], now: Optional[pd.Timestamp] = None) -> tuple[dict, dict]:
    """({region_id: forecast}, {region_id: history}) for the regions published for now."""
    forecasts, history = {}, {}
    for rid, column in REGION_COLUMNS.items():
        rows = [_slot(r, _num(r.get(column)), None, None) for r in records]
        try:
            future, past = _split(rows, now, "regional")
        except PortalUnavailable:
            continue  # this region is not published for now; the others still count
        for df in (future, past):
            df.attrs.update({"region_name": REGIONS[rid], "region_id": rid})
        forecasts[rid] = future
        if not past.empty:
            history[rid] = past
    if not forecasts:
        raise PortalUnavailable(f"{PORTAL_LABEL} has no regional forecast for the current half-hour")
    return forecasts, history


def fetch_national(now: Optional[pd.Timestamp] = None, timeout=DEFAULT_TIMEOUT) -> tuple[pd.DataFrame, pd.DataFrame]:
    return parse_national(search(NATIONAL_RESOURCE, now, timeout), now)


def fetch_regional(now: Optional[pd.Timestamp] = None, timeout=DEFAULT_TIMEOUT) -> tuple[dict, dict]:
    return parse_regional(search(REGIONAL_RESOURCE, now, timeout), now)


__all__ = [
    "COLUMNS", "DATASTORE_URL", "LIMITER", "NATIONAL_RESOURCE", "PORTAL_LABEL", "PORTAL_PROVIDER",
    "PORTAL_SIGNAL", "REGIONAL_RESOURCE", "REGION_COLUMNS", "PortalRateLimited", "PortalUnavailable", "RateLimiter",
    "fetch_national", "fetch_regional", "parse_national", "parse_regional", "search", "window",
]

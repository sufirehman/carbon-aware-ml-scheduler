"""NESO (GB) Carbon Intensity API provider: national and regional 48-hour forecasts.

The signal is *average* carbon intensity of generation, not marginal intensity.
"""
from __future__ import annotations

import time
from typing import Optional

import pandas as pd
import requests

from .cache import DEFAULT_TTL_SECONDS, FORECAST_CACHE, _utc, load_snapshot

BASE_URL = "https://api.carbonintensity.org.uk"
SIGNAL_LABEL = "Average carbon intensity (NESO)"

DEFAULT_TIMEOUT = (5, 10)  # (connect, read) seconds
DEFAULT_RETRIES = 2
DEFAULT_BACKOFF = 0.5  # seconds, doubled per retry

# The 14 DNO regions served by /regional (ids 15-18 are country aggregates).
REGIONS = {
    1: "North Scotland",
    2: "South Scotland",
    3: "North West England",
    4: "North East England",
    5: "Yorkshire",
    6: "North Wales & Merseyside",
    7: "South Wales",
    8: "West Midlands",
    9: "East Midlands",
    10: "East England",
    11: "South West England",
    12: "South England",
    13: "London",
    14: "South East England",
}

COLUMNS = ["from", "to", "forecast", "actual", "index"]

# NESO's per-request range limits for historical data (regional rejects 14 days exactly).
NATIONAL_HISTORY_MAX_DAYS = 28
REGIONAL_HISTORY_MAX_DAYS = 13


def region_key(region_id: Optional[int]) -> str:
    """Storage key used in forecast_log / generation_mix: "national" or "region:13"."""
    return "national" if region_id is None else f"region:{int(region_id)}"


class ForecastUnavailable(RuntimeError):
    """The API could not be reached and no fallback was allowed."""


class PostcodeNotFound(ValueError):
    """The API has no region for this postcode (it returns `null`)."""


def _iso(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%dT%H:%MZ")


def _frame(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["from"] = pd.to_datetime(df["from"], utc=True)
    df["to"] = pd.to_datetime(df["to"], utc=True)
    df["forecast"] = pd.to_numeric(df["forecast"], errors="coerce")
    df["actual"] = pd.to_numeric(df["actual"], errors="coerce")
    return df


def parse_national(payload: dict) -> pd.DataFrame:
    """Parse /intensity/... responses: {"data": [{from, to, intensity: {forecast, actual, index}}]}."""
    rows = []
    for item in payload["data"]:
        i = item["intensity"]
        rows.append({
            "from": item["from"], "to": item["to"],
            "forecast": i.get("forecast"), "actual": i.get("actual"), "index": i.get("index"),
        })
    return _frame(rows)


def parse_regional(payload: Optional[dict]) -> pd.DataFrame:
    """Parse /regional/intensity/... responses: {"data": {regionid, shortname, data: [...]}}.

    Regional forecasts have no "actual" values.
    """
    if not payload or not payload.get("data"):
        raise PostcodeNotFound("No region found for this request")
    block = payload["data"]
    if isinstance(block, list):  # some regional endpoints wrap the region in a list
        block = block[0]
    rows = []
    for item in block["data"]:
        i = item["intensity"]
        rows.append({
            "from": item["from"], "to": item["to"],
            "forecast": i.get("forecast"), "actual": None, "index": i.get("index"),
        })
    df = _frame(rows)
    df.attrs["region_name"] = block.get("shortname") or REGIONS.get(block.get("regionid"), "")
    if block.get("regionid") in REGIONS:
        df.attrs["region_id"] = int(block["regionid"])
    first_mix = block["data"][0].get("generationmix") if block["data"] else None
    if first_mix:
        df.attrs["generation_mix"] = _mix(first_mix)
    return df


def _mix(items: list) -> dict:
    return {str(g["fuel"]): float(g["perc"]) for g in items}


def parse_all_regions(payload: Optional[dict]) -> tuple[dict, dict]:
    """Parse /regional/intensity/{from}/fw48h or /{from}/{to} (all regions, slot-major).

    Returns ({region_id: frame}, {region_id: generation mix of the first slot}) for the 14 DNO
    regions; the country aggregates (ids 15-18) are dropped. Regional data has no actuals.
    """
    if not payload or not payload.get("data"):
        raise ForecastUnavailable("Carbon Intensity API returned no regional data")
    rows: dict[int, list] = {rid: [] for rid in REGIONS}
    mixes: dict[int, dict] = {}
    for slot in payload["data"]:
        for reg in slot.get("regions", []):
            rid = reg.get("regionid")
            if rid not in REGIONS:
                continue
            i = reg["intensity"]
            rows[rid].append({"from": slot["from"], "to": slot["to"], "forecast": i.get("forecast"),
                              "actual": None, "index": i.get("index")})
            if rid not in mixes and reg.get("generationmix"):
                mixes[rid] = _mix(reg["generationmix"])
    frames = {}
    for rid, r in rows.items():
        if r:
            df = _frame(r)
            df.attrs.update({"region_name": REGIONS[rid], "region_id": rid})
            frames[rid] = df
    if not frames:
        raise ForecastUnavailable("Carbon Intensity API returned no regional slots")
    return frames, mixes


def _chunks(start: pd.Timestamp, end: pd.Timestamp, max_days: int):
    step = pd.Timedelta(days=max_days)
    t = start
    while t < end:
        yield t, min(t + step, end)
        t += step


def fetch_national_history(start, end, timeout=DEFAULT_TIMEOUT, retries: int = DEFAULT_RETRIES) -> pd.DataFrame:
    """National half-hours in [start, end): NESO's forecast and actual. Raises if NESO is down."""
    start, end = _utc(start), _utc(end)
    frames = [
        parse_national(get_json(f"{BASE_URL}/intensity/{_iso(a)}/{_iso(b)}", timeout=timeout, retries=retries))
        for a, b in _chunks(start, end, NATIONAL_HISTORY_MAX_DAYS)
    ]
    return _dedupe_window(frames, start, end)


def fetch_regional_history(start, end, timeout=DEFAULT_TIMEOUT, retries: int = DEFAULT_RETRIES) -> dict:
    """{region_id: frame} of regional forecasts in [start, end) (NESO publishes no regional actuals)."""
    start, end = _utc(start), _utc(end)
    parts: dict[int, list] = {}
    for a, b in _chunks(start, end, REGIONAL_HISTORY_MAX_DAYS):
        payload = get_json(f"{BASE_URL}/regional/intensity/{_iso(a)}/{_iso(b)}", timeout=timeout, retries=retries)
        frames, _ = parse_all_regions(payload)
        for rid, df in frames.items():
            parts.setdefault(rid, []).append(df)
    out = {}
    for rid, frames in parts.items():
        df = _dedupe_window(frames, start, end)
        df.attrs.update({"region_name": REGIONS[rid], "region_id": rid})
        out[rid] = df
    return out


def _dedupe_window(frames: list, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Concatenate chunk frames, keep slots starting in [start, end), one row per slot."""
    df = pd.concat(frames, ignore_index=True) if frames else _frame([])
    df = df[(df["from"] >= start) & (df["from"] < end)]
    # Chunks share their boundary slot; keep the row that has an actual if one does.
    df = df.sort_values(["from", "actual"], na_position="first").drop_duplicates("from", keep="last")
    return df.sort_values("from").reset_index(drop=True)


def fetch_all_regions(now: Optional[pd.Timestamp] = None, timeout=DEFAULT_TIMEOUT,
                      retries: int = DEFAULT_RETRIES) -> tuple[dict, dict]:
    """Live 48h forecast for all 14 regions in one call: ({region_id: frame}, {region_id: mix})."""
    payload = get_json(f"{BASE_URL}/regional/intensity/{_iso(_utc(now))}/fw48h", timeout=timeout, retries=retries)
    return parse_all_regions(payload)


def drop_past_slots(df: pd.DataFrame, now: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Keep only slots that have not finished yet (to > now). The current slot is kept."""
    now = _utc(now)
    attrs = dict(df.attrs)
    out = df[pd.to_datetime(df["to"], utc=True) > now].reset_index(drop=True)
    out.attrs.update(attrs)
    return out


def get_json(url: str, timeout=DEFAULT_TIMEOUT, retries: int = DEFAULT_RETRIES,
             backoff: float = DEFAULT_BACKOFF):
    """GET with a timeout and simple exponential-backoff retries."""
    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, timeout=timeout, headers={"Accept": "application/json"})
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(backoff * (2 ** attempt))
    raise ForecastUnavailable(f"Carbon Intensity API unavailable: {last_exc}") from last_exc


class NESOProvider:
    """48-hour forecast for GB (national), one DNO region, or an outward postcode."""

    def __init__(self, region_id: Optional[int] = None, postcode: Optional[str] = None,
                 timeout=DEFAULT_TIMEOUT, retries: int = DEFAULT_RETRIES,
                 ttl: float = DEFAULT_TTL_SECONDS):
        if region_id is not None and region_id not in REGIONS:
            raise ValueError(f"region_id must be one of 1-14, got {region_id!r}")
        self.region_id = region_id
        self.postcode = postcode.strip().upper().split(" ")[0] if postcode else None
        self.timeout = timeout
        self.retries = retries
        self.ttl = ttl

    # ---- identity -------------------------------------------------------
    @property
    def region_label(self) -> str:
        if self.postcode:
            return f"Postcode {self.postcode}"
        if self.region_id:
            return REGIONS[self.region_id]
        return "GB (national)"

    @property
    def cache_key(self):
        return ("neso", self.region_id, self.postcode)

    def forecast_url(self, now: Optional[pd.Timestamp] = None) -> str:
        start = _iso(_utc(now))
        if self.postcode:
            return f"{BASE_URL}/regional/intensity/{start}/fw48h/postcode/{self.postcode}"
        if self.region_id:
            return f"{BASE_URL}/regional/intensity/{start}/fw48h/regionid/{self.region_id}"
        return f"{BASE_URL}/intensity/{start}/fw48h"

    # ---- fetching -------------------------------------------------------
    def fetch_live(self, now: Optional[pd.Timestamp] = None) -> pd.DataFrame:
        """One live API call (with timeout + retries). Raises on failure; no fallback."""
        now = _utc(now)
        payload = get_json(self.forecast_url(now), timeout=self.timeout, retries=self.retries)
        df = parse_regional(payload) if (self.region_id or self.postcode) else parse_national(payload)
        if df.empty:
            raise ForecastUnavailable("Carbon Intensity API returned no slots")
        self._label(df, source="live", fetched_at=now,
                    detail=f"live · fetched {now.strftime('%H:%M')} UTC")
        return df

    def fallback(self, now: Optional[pd.Timestamp] = None, reason: str = "") -> pd.DataFrame:
        """Last good response for this region if it still has future slots, else the bundled snapshot.

        Timestamps are never shifted. Raises ForecastUnavailable when neither has a future slot.
        """
        now = _utc(now)
        stale = FORECAST_CACHE.get(self.cache_key, ttl=None)
        if stale is not None:
            stored_at, df = stale
            df = drop_past_slots(df.copy(), now)
            if not df.empty:
                at = pd.Timestamp(stored_at, unit="s", tz="UTC")
                self._label(df, source="cached", fetched_at=at,
                            detail=f"cached · last good fetch {at.strftime('%H:%M')} UTC")
                df.attrs["fallback_reason"] = reason
                return df
        df = load_snapshot()
        captured = df.attrs.get("snapshot_captured_at", "unknown")
        df = drop_past_slots(df, now)
        if df.empty:
            raise ForecastUnavailable(f"Live data unavailable — last forecast from {captured}")
        self._label(df, source="cached", fetched_at=None,
                    detail=f"cached · bundled national snapshot captured {captured}")
        df.attrs["region"] = "GB (national snapshot)"
        df.attrs["fallback_reason"] = reason
        return df

    def get_forecast(self, now: Optional[pd.Timestamp] = None, allow_fallback: bool = True) -> pd.DataFrame:
        """Future slots only (to > now). Cached in memory for `ttl` seconds.

        df.attrs carries: source ("live" | "cached"), detail, region, signal.
        PostcodeNotFound is never swallowed: it is a user error, not an outage.
        """
        now = _utc(now)
        hit = FORECAST_CACHE.get(self.cache_key, ttl=self.ttl)
        if hit is not None:
            _, df = hit
            return drop_past_slots(df.copy(), now)
        try:
            df = self.fetch_live(now)
        except PostcodeNotFound:
            raise
        except Exception as exc:
            if not allow_fallback:
                raise
            return self.fallback(now, reason=str(exc))
        FORECAST_CACHE.set(self.cache_key, df)
        return drop_past_slots(df.copy(), now)

    def get_generation_mix(self) -> Optional[dict]:
        """Current generation mix as {fuel: percent}, or None if unavailable.

        National: NESO /generation. Region or postcode: the first slot of that region's forecast.
        """
        if self.region_id or self.postcode:
            try:
                df = self.get_forecast(allow_fallback=False)
            except Exception:
                return None
            return df.attrs.get("generation_mix")
        try:
            payload = get_json(f"{BASE_URL}/generation", timeout=self.timeout, retries=self.retries)
            return {g["fuel"]: float(g["perc"]) for g in payload["data"]["generationmix"]}
        except Exception:
            return None

    def _label(self, df: pd.DataFrame, source: str, fetched_at, detail: str) -> None:
        df.attrs.update({
            "source": source,
            "fetched_at": fetched_at.isoformat() if fetched_at is not None else None,
            "detail": detail,
            "region": df.attrs.get("region_name") or self.region_label,
            "signal": SIGNAL_LABEL,
        })

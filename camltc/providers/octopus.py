"""Octopus Energy Agile: half-hourly GB electricity unit rates, from Octopus's public API (no key).

Agile is a household import tariff. CAML-TC uses it as a price signal for "when is power cheap",
not as anyone's actual bill: it excludes the standing charge, and business tariffs differ.

Prices for the next day are published around 16:00 UK time and run to 23:00 the next day, so
the horizon is between about 7 and 31 hours. Slots without a published price are absent here
and must be shown as "not yet published", never filled in silently.
"""
from __future__ import annotations

import time
from typing import Optional

import pandas as pd
import requests

from .cache import TTLCache, _utc
from .neso import REGIONS

BASE_URL = "https://api.octopus.energy/v1"
PRICE_TTL_SECONDS = 1800
PRODUCT_TTL_SECONDS = 6 * 3600
DEFAULT_TIMEOUT = (5, 10)
DEFAULT_RETRIES = 2
DEFAULT_BACKOFF = 0.5
UNIT = "p/kWh"
PRICE_LABEL = (
    "Octopus Agile unit rate ({region}, tariff {tariff}), p/kWh as published, excludes the standing charge. "
    "A household tariff used as a price signal."
)

# NESO DNO region id -> Octopus/GSP region letter. Each NESO region is one distribution area.
REGION_LETTERS = {
    1: "P",   # North Scotland
    2: "N",   # South Scotland
    3: "G",   # North West England
    4: "F",   # North East England
    5: "M",   # Yorkshire
    6: "D",   # North Wales & Merseyside
    7: "K",   # South Wales
    8: "E",   # West Midlands
    9: "B",   # East Midlands
    10: "A",  # East England
    11: "L",  # South West England
    12: "H",  # South England
    13: "C",  # London
    14: "J",  # South East England
}

PRICE_CACHE = TTLCache()


class PricesUnavailable(RuntimeError):
    """Octopus could not be reached, or has no Agile product or prices."""


def get_json(url: str, params: Optional[dict] = None, timeout=DEFAULT_TIMEOUT, retries: int = DEFAULT_RETRIES):
    last: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout, headers={"Accept": "application/json"})
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last = exc
            if attempt < retries:
                time.sleep(DEFAULT_BACKOFF * (2 ** attempt))
    raise PricesUnavailable(f"Octopus API unavailable: {last}") from last


def pick_agile_product(products: list[dict]) -> str:
    """The current Agile import product: code AGILE-*, import, still on sale, newest."""
    live = [
        p for p in products
        if p.get("code", "").startswith("AGILE-") and p.get("direction") == "IMPORT" and not p.get("available_to")
    ]
    if not live:
        raise PricesUnavailable("No current Agile Octopus import product")
    return max(live, key=lambda p: p.get("available_from") or "")["code"]


def current_product() -> str:
    hit = PRICE_CACHE.get("product", ttl=PRODUCT_TTL_SECONDS)
    if hit is not None:
        return hit[1]
    payload = get_json(f"{BASE_URL}/products/", params={"brand": "OCTOPUS_ENERGY", "is_business": "false"})
    code = pick_agile_product(payload.get("results", []))
    PRICE_CACHE.set("product", code)
    return code


def tariff_code(product: str, region_id: int) -> str:
    return f"E-1R-{product}-{REGION_LETTERS[region_id]}"


def parse_rates(payload: dict) -> pd.DataFrame:
    """standard-unit-rates results (newest first) -> slots sorted by time: from, to, price."""
    rows = [
        {"from": r["valid_from"], "to": r["valid_to"], "price": r.get("value_inc_vat")}
        for r in payload.get("results", [])
        if r.get("valid_from") and r.get("valid_to") and r.get("value_inc_vat") is not None
    ]
    df = pd.DataFrame(rows, columns=["from", "to", "price"])
    df["from"] = pd.to_datetime(df["from"], utc=True)
    df["to"] = pd.to_datetime(df["to"], utc=True)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    return df.sort_values("from").drop_duplicates("from").reset_index(drop=True)


class AgileProvider:
    """Agile unit rates for one NESO region, from the current half hour to the end of publication."""

    def __init__(self, region_id: int, ttl: float = PRICE_TTL_SECONDS):
        if region_id not in REGION_LETTERS:
            raise ValueError(f"Prices need a region 1-14, got {region_id!r}")
        self.region_id = region_id
        self.ttl = ttl

    def get_prices(self, now: Optional[pd.Timestamp] = None) -> pd.DataFrame:
        """Future half-hours with a published price. attrs: source, fetched_at, tariff, label, ..."""
        now = _utc(now)
        key = ("agile", self.region_id)
        hit = PRICE_CACHE.get(key, ttl=self.ttl)
        if hit is not None:
            return self._future(hit[1], now)
        try:
            product = current_product()
            tariff = tariff_code(product, self.region_id)
            payload = get_json(
                f"{BASE_URL}/products/{product}/electricity-tariffs/{tariff}/standard-unit-rates/",
                params={"period_from": now.floor("30min").strftime("%Y-%m-%dT%H:%MZ"), "page_size": 1500},
            )
            df = parse_rates(payload)
            if df.empty:
                raise PricesUnavailable("Octopus returned no Agile prices")
        except PricesUnavailable:
            stale = PRICE_CACHE.get(key, ttl=None)
            if stale is None:
                raise
            df = stale[1].copy()
            at = pd.Timestamp(stale[0], unit="s", tz="UTC")
            df.attrs.update(source="cached", detail=f"cached · last good fetch {at.strftime('%H:%M')} UTC")
            return self._future(df, now)
        df.attrs.update(
            source="live",
            detail=f"live · fetched {now.strftime('%H:%M')} UTC",
            fetched_at=now.isoformat(),
            product=product,
            tariff=tariff,
            region=REGIONS[self.region_id],
            unit=UNIT,
            label=PRICE_LABEL.format(region=REGIONS[self.region_id], tariff=tariff),
        )
        PRICE_CACHE.set(key, df)
        return self._future(df, now)

    @staticmethod
    def _future(df: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
        attrs = dict(df.attrs)
        out = df[df["to"] > now].reset_index(drop=True)
        out.attrs.update(attrs)
        out.attrs["published_until"] = out["to"].max().isoformat() if not out.empty else None
        return out


def align_prices(slots: pd.DataFrame, prices: Optional[pd.DataFrame]) -> pd.Series:
    """Price for each forecast slot (matched on slot start), NaN where none is published."""
    if prices is None or prices.empty:
        return pd.Series([float("nan")] * len(slots), index=slots.index, dtype=float)
    lookup = prices.set_index("from")["price"]
    return pd.to_datetime(slots["from"], utc=True).map(lookup).astype(float).set_axis(slots.index)

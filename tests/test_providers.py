import subprocess
import sys

import pandas as pd
import pytest
import requests
from conftest import NOW

from camltc.carbon_api import CarbonAPI
from camltc.providers import ForecastUnavailable, NESOProvider, PostcodeNotFound, load_snapshot, neso


def _national_payload(start, n=96, value=150):
    slots = []
    for i in range(n):
        f = start + pd.Timedelta(minutes=30 * i)
        slots.append({
            "from": f.strftime("%Y-%m-%dT%H:%MZ"),
            "to": (f + pd.Timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%MZ"),
            "intensity": {"forecast": value + i, "actual": None, "index": "moderate"},
        })
    return {"data": slots}


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_urls_use_fw48h_from_now():
    assert NESOProvider().forecast_url(NOW) == \
        "https://api.carbonintensity.org.uk/intensity/2026-12-11T11:10Z/fw48h"
    assert NESOProvider(region_id=13).forecast_url(NOW).endswith(
        "/regional/intensity/2026-12-11T11:10Z/fw48h/regionid/13")
    assert NESOProvider(postcode="rg10 0aa").forecast_url(NOW).endswith(
        "/regional/intensity/2026-12-11T11:10Z/fw48h/postcode/RG10")


def test_invalid_region_rejected():
    with pytest.raises(ValueError):
        NESOProvider(region_id=99)


def test_live_fetch_drops_past_slots_and_sets_timeout(monkeypatch):
    calls = []

    def fake_get(url, timeout=None, headers=None):
        calls.append(timeout)
        # API returns the slot containing `from` plus one that already ended
        return _Resp(_national_payload(NOW.floor("30min") - pd.Timedelta(minutes=30)))

    monkeypatch.setattr(neso.requests, "get", fake_get)
    df = NESOProvider().get_forecast(now=NOW)

    assert calls and calls[0] is not None  # a timeout is always passed
    assert (df["to"] > NOW).all()
    assert df["from"].iloc[0] == NOW.floor("30min")
    assert df.attrs["source"] == "live"
    assert "Average" in df.attrs["signal"]


def test_regional_payload_parsed(monkeypatch):
    start = NOW.floor("30min")
    payload = {"data": {"regionid": 13, "shortname": "London",
                        "data": [{"from": s["from"], "to": s["to"],
                                  "intensity": {"forecast": s["intensity"]["forecast"], "index": "high"}}
                                 for s in _national_payload(start, n=4)["data"]]}}
    monkeypatch.setattr(neso.requests, "get", lambda *a, **k: _Resp(payload))
    df = NESOProvider(region_id=13).get_forecast(now=NOW)
    assert len(df) == 4
    assert df.attrs["region"] == "London"
    assert df["actual"].isna().all()


def test_unknown_postcode_raises_not_fallback(monkeypatch):
    monkeypatch.setattr(neso.requests, "get", lambda *a, **k: _Resp(None))
    with pytest.raises(PostcodeNotFound):
        NESOProvider(postcode="ZZ9").get_forecast(now=NOW)


def test_api_down_falls_back_to_labelled_snapshot(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(neso.requests, "get", boom)
    monkeypatch.setattr(neso.time, "sleep", lambda s: None)
    df = NESOProvider().get_forecast(now=NOW)

    assert df.attrs["source"] == "cached"
    assert "cached" in df.attrs["detail"]
    assert len(df) > 0
    assert (df["to"] > NOW).all()
    assert df["actual"].dtype.kind == "f"  # numeric, so nsmallest()/fillna() keep working


def test_api_down_uses_last_good_fetch_first(monkeypatch):
    monkeypatch.setattr(neso.requests, "get",
                        lambda *a, **k: _Resp(_national_payload(NOW.floor("30min"), value=111)))
    provider = NESOProvider(ttl=0)
    provider.get_forecast(now=NOW)

    def boom(*a, **k):
        raise requests.Timeout("slow")

    monkeypatch.setattr(neso.requests, "get", boom)
    monkeypatch.setattr(neso.time, "sleep", lambda s: None)
    later = NOW + pd.Timedelta(hours=2)
    df = provider.get_forecast(now=later)

    assert df.attrs["source"] == "cached"
    assert "last good fetch" in df.attrs["detail"]
    assert (df["to"] > later).all()


def test_snapshot_keeps_real_timestamps():
    df = load_snapshot()
    assert df["from"].iloc[0] == pd.Timestamp("2026-12-11T11:00Z")  # as captured, never shifted


def test_expired_snapshot_means_unavailable_not_shifted(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(neso.requests, "get", boom)
    monkeypatch.setattr(neso.time, "sleep", lambda s: None)
    with pytest.raises(ForecastUnavailable, match="Live data unavailable — last forecast from"):
        NESOProvider().get_forecast(now=pd.Timestamp("2031-06-01T09:40Z"))


def test_carbon_api_24h_is_subset_of_48h(monkeypatch):
    monkeypatch.setattr(neso.requests, "get",
                        lambda *a, **k: _Resp(_national_payload(NOW.floor("30min"))))
    api = CarbonAPI()
    day = api.get_24h_forecast(now=NOW)
    # current (partial) slot + 48 more, so the full 24h from NOW is covered
    assert len(day) == 49
    assert day["from"].iloc[-1] < NOW + pd.Timedelta(hours=24) <= day["to"].iloc[-1]
    assert len(api.get_forecast(now=NOW)) == 96


def test_package_does_not_import_streamlit():
    code = ("import sys; sys.path.insert(0, '.'); import camltc, camltc.providers, camltc.hardware; "
            "assert 'streamlit' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True,
                   cwd=str(__import__('pathlib').Path(__file__).resolve().parent.parent))

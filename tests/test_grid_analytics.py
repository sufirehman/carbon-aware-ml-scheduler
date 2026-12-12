"""Regional parsing, history chunking, best times, clean-hours heatmap and the error band."""
import pandas as pd
import pytest
from conftest import NOW, make_forecast

from camltc.grid import best_times, clean_hours_heatmap, forecast_error_band
from camltc.providers import neso


def regional_payload(slots=2, regions=(1, 13, 15)):
    """Shape of /regional/intensity/{from}/fw48h as captured from NESO (slot-major, 18 regions)."""
    start = NOW.floor("30min")
    data = []
    for i in range(slots):
        f = start + pd.Timedelta(minutes=30 * i)
        data.append({
            "from": f.strftime("%Y-%m-%dT%H:%MZ"),
            "to": (f + pd.Timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%MZ"),
            "regions": [
                {"regionid": rid, "dnoregion": "x", "shortname": f"r{rid}",
                 "intensity": {"forecast": rid * 10 + i, "index": "low"},
                 "generationmix": [{"fuel": "wind", "perc": 50 + i}, {"fuel": "gas", "perc": 10}]}
                for rid in regions
            ],
        })
    return {"data": data}


def test_parse_all_regions_keeps_the_14_dno_regions_and_first_slot_mix():
    frames, mixes = neso.parse_all_regions(regional_payload())
    assert sorted(frames) == [1, 13]  # 15 (a country aggregate) dropped
    assert frames[13]["forecast"].tolist() == [130, 131]
    assert frames[13]["actual"].isna().all()
    assert frames[13].attrs["region_name"] == "London"
    assert mixes[13] == {"wind": 50.0, "gas": 10.0}


def test_parse_all_regions_empty_is_unavailable():
    with pytest.raises(neso.ForecastUnavailable):
        neso.parse_all_regions({"data": None})


def test_region_key():
    assert neso.region_key(None) == "national"
    assert neso.region_key(13) == "region:13"


def test_history_chunks_respect_neso_limits_and_dedupe(monkeypatch):
    calls = []

    def fake_get_json(url, **kw):
        calls.append(url)
        a, b = url.rsplit("/", 2)[-2:]
        froms = pd.date_range(pd.Timestamp(a), pd.Timestamp(b), freq="30min", inclusive="left")
        froms = froms.union([froms[0] - pd.Timedelta(minutes=30)])  # NESO also returns the slot ending at `from`
        return {"data": [{"from": f.strftime("%Y-%m-%dT%H:%MZ"),
                          "to": (f + pd.Timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%MZ"),
                          "intensity": {"forecast": 100, "actual": 90, "index": "low"}} for f in froms]}

    monkeypatch.setattr(neso, "get_json", fake_get_json)
    start, end = pd.Timestamp("2026-10-01T00:00Z"), pd.Timestamp("2026-11-26T00:00Z")  # 56 days
    df = neso.fetch_national_history(start, end)
    assert len(calls) == 2  # 28-day chunks
    assert len(df) == 56 * 48 and df["from"].is_unique
    assert df["from"].min() == start and df["to"].max() == end


def test_best_times_are_ranked_and_do_not_overlap():
    # 12 slots: two dips. The 1h blocks must not overlap, and are ranked cleanest first.
    df = make_forecast([300, 100, 100, 300, 300, 50, 60, 300, 300, 300, 200, 200])
    out = best_times(df, hours_list=(1,), now=NOW, top=3)["1h"]
    assert [b["avg_intensity"] for b in out] == [55.0, 100.0, 200.0]
    assert [b["rank"] for b in out] == [1, 2, 3]
    spans = [(pd.Timestamp(b["start"]), pd.Timestamp(b["end"])) for b in out]
    for i, (s1, e1) in enumerate(spans):
        for s2, e2 in spans[i + 1:]:
            assert e1 <= s2 or e2 <= s1


def test_best_times_respects_the_48h_horizon_and_short_forecasts():
    df = make_forecast([100] * 4)
    out = best_times(df, now=NOW)
    assert len(out["1h"]) == 2 and out["4h"] == [] and out["12h"] == []


def test_heatmap_groups_by_local_hour_and_weekday():
    # Monday 2026-12-07 00:00 UK (GMT in December, so UTC == local).
    start = pd.Timestamp("2026-12-07T00:00Z")
    week = make_forecast([float(i % 48) for i in range(48 * 7)], start=start,
                         actual=[None] * (48 * 7))
    hm = clean_hours_heatmap(week)
    assert hm["tz"] == "Europe/London" and hm["days"][0] == "Mon"
    assert hm["cells"][0][0] == 0.5        # median of the 00:00 and 00:30 slots (0, 1)
    assert hm["cells"][6][23] == 46.5      # Sunday 23:00
    assert hm["counts"][0][0] == 2
    assert hm["basis"] == "forecast"


def test_heatmap_uses_local_time_in_summer():
    start = pd.Timestamp("2026-07-06T00:00Z")  # Monday; 01:00 BST
    hm = clean_hours_heatmap(make_forecast([10, 10], start=start))
    assert hm["cells"][0][1] == 10 and hm["cells"][0][0] is None


def test_error_band_from_forecast_vs_actual():
    f = [100.0] * 100
    a = [100.0 + (i - 50) for i in range(100)]  # errors -50% .. +49%
    band = forecast_error_band(make_forecast(f, actual=a), weeks=8)
    assert band["n"] == 100
    assert band["low"] == pytest.approx(-0.401, abs=0.01)
    assert band["high"] == pytest.approx(0.391, abs=0.01)
    assert "short-lead" in band["label"] and "24-48h" in band["label"] and "Phase 2" in band["label"]


def test_error_band_needs_a_day_of_pairs():
    assert forecast_error_band(make_forecast([100.0] * 10, actual=[90.0] * 10)) is None

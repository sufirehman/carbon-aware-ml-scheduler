import pandas as pd
import pytest
from conftest import make_forecast
from fastapi.testclient import TestClient

from api import main
from api.routers import grid as grid_router

# Slots from the current half hour, so the API's real clock sees them as future.
START = pd.Timestamp.now(tz="UTC").floor("30min")
VALUES = [300, 300, 300, 300, 100, 100, 100, 100, 250, 250, 250, 250]


def fake_loader(region_id=None, postcode=None):
    df = make_forecast(VALUES, start=START)
    df.attrs.update(source="cached", region="London" if region_id == 13 else "GB (national)",
                    detail="test data", signal="Average carbon intensity (NESO)")
    return df


BAND = {"low": -0.1, "high": 0.12, "n": 2688, "weeks": 8, "label": "estimated · short-lead error"}


def fake_mix(region_id=None, postcode=None):
    return {"wind": 70.0} if region_id == 13 else {"wind": 40.0}


def fake_history(region, weeks):
    if region == "region:99":
        return None
    start = pd.Timestamp("2026-12-07T00:00Z")  # a Monday, GMT
    return make_forecast([100.0, 120.0], start=start, actual=[90.0, None] if region == "national" else None)


@pytest.fixture
def client(monkeypatch):
    main.app.dependency_overrides[grid_router.get_forecast_loader] = lambda: fake_loader
    main.app.dependency_overrides[grid_router.get_mix_loader] = lambda: fake_mix
    main.app.dependency_overrides[grid_router.get_band_loader] = lambda: (lambda: BAND)
    main.app.dependency_overrides[grid_router.get_history_loader] = lambda: fake_history
    monkeypatch.setattr(main, "check_database", lambda: "not_configured")
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["database"] == "not_configured"


def test_grid(client):
    r = client.get("/grid")
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "cached"
    assert body["signal"] == "Average carbon intensity (NESO)"
    assert body["slots"][0]["from"] == START.strftime("%Y-%m-%dT%H:%M:%SZ")
    assert body["generation_mix"] == {"wind": 40.0}
    assert body["cleanest"]["1h"]["avg_intensity"] == 100


def test_grid_band_is_labelled(client):
    band = client.get("/grid").json()["band"]
    assert band["low"] == -0.1 and band["high"] == 0.12 and "short-lead" in band["label"]


def test_grid_region_has_its_own_mix_and_a_noted_band(client):
    body = client.get("/grid", params={"region": 13}).json()
    assert body["region"] == "London"
    assert body["generation_mix"] == {"wind": 70.0}
    assert "no regional actuals" in body["band"]["label"]


def test_grid_rejects_bad_region(client):
    assert client.get("/grid", params={"region": 99}).status_code == 422
    assert client.get("/grid", params={"region": 1, "postcode": "SW1A"}).status_code == 422


def test_best_times(client):
    body = client.get("/grid/best-times", params={"region": 13}).json()
    assert body["region"] == "London"
    one_h = body["blocks"]["1h"]
    assert [b["rank"] for b in one_h] == [1, 2, 3]
    assert one_h[0]["avg_intensity"] == 100
    assert body["blocks"]["12h"] == []  # only 6h of test forecast


def test_heatmap(client):
    body = client.get("/grid/heatmap").json()
    assert body["region"] == "GB (national)" and body["tz"] == "Europe/London"
    assert body["cells"][0][0] == 105.0  # median of actual 90 and forecast 120 (no actual)
    assert body["from"] == "2026-12-07T00:00:00Z"
    assert client.get("/grid/heatmap", params={"region": 13}).json()["region"] == "London"


def test_heatmap_without_database_is_503(client):
    main.app.dependency_overrides[grid_router.get_history_loader] = lambda: (lambda region, weeks: None)
    assert client.get("/grid/heatmap").status_code == 503


def test_plan_with_hardware(client):
    r = client.post("/plan", json={"compute_hours": 2, "hardware": "a100", "gpu_count": 4,
                                   "host_kw": 0.2, "urgency": "low"})
    assert r.status_code == 200, r.text
    plan = r.json()
    assert plan["power_kw"] == pytest.approx(1.8)
    assert plan["best"]["avg_intensity"] == 100
    assert plan["run_now"]["avg_intensity"] == 300
    assert plan["savings_vs_run_now"]["pct"] == pytest.approx(66.7, abs=0.1)
    assert plan["forecast"]["source"] == "cached"


def test_plan_deadline_too_close(client):
    deadline = (START + pd.Timedelta(hours=1)).isoformat()
    r = client.post("/plan", json={"compute_hours": 3, "power_kw": 1, "deadline": deadline})
    assert r.status_code == 422
    assert "deadline" in r.json()["detail"]


def test_plan_needs_power_or_hardware(client):
    assert client.post("/plan", json={"compute_hours": 1}).status_code == 422
    assert client.post("/plan", json={"compute_hours": 1, "hardware": "nope"}).status_code == 422


def test_plan_rejects_region_and_postcode(client):
    r = client.post("/plan", json={"compute_hours": 1, "power_kw": 1, "region_id": 1, "postcode": "SW1"})
    assert r.status_code == 422


def test_openapi_json_is_current():
    """Regenerate with: python -m api.export_openapi && (cd web && npm run gen:api)."""
    from api.export_openapi import PATH, render

    assert PATH.read_text(encoding="utf-8") == render()

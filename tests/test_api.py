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


def fake_prices(region_id):
    from camltc.providers.octopus import parse_rates
    out = []
    for i in range(8):  # published for the first 4h only
        f = START + pd.Timedelta(minutes=30 * i)
        out.append({"valid_from": f.isoformat(), "valid_to": (f + pd.Timedelta(minutes=30)).isoformat(),
                    "value_inc_vat": 30.0 if i < 4 else 12.0})
    df = parse_rates({"results": out})
    df.attrs.update(source="live", tariff="E-1R-AGILE-24-10-01-C", label="Octopus Agile unit rate",
                    published_until=(START + pd.Timedelta(hours=4)).isoformat())
    return df


@pytest.fixture
def plan_client(client):
    from api.routers import plan as plan_router
    main.app.dependency_overrides[plan_router.get_plan_price_loader] = lambda: fake_prices
    main.app.dependency_overrides[plan_router.get_hardware_loader] = lambda: (lambda: {
        "source": "bundled", "detail": "test", "basis": "rated",
        "items": [{"key": "a100", "label": "NVIDIA A100 SXM", "vendor": "NVIDIA", "kind": "gpu", "watts": 400.0}]})
    return client


def test_plan_returns_all_three_options_against_run_now(plan_client):
    r = plan_client.post("/plan", json={"name": "llama-ft", "gpu": "a100", "gpu_count": 4, "host_watts": 200,
                                        "compute_hours": 2, "interruptible": True, "region": 13})
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["name"] == "llama-ft" and p["power_kw"] == pytest.approx(1.8)
    assert p["hardware"] == {"gpu": "a100", "label": "NVIDIA A100 SXM", "gpu_count": 4, "watts_per_gpu": 400.0,
                             "watts_source": "library", "host_watts": 200.0, "gpus_per_machine": 8,
                             "machines": 1, "gpu_kw": 1.6, "host_kw": 0.2}
    o = p["options"]
    assert 250 < o["run_now"]["avg_intensity"] <= 300  # real clock: may spill into the 100 g slots
    assert o["best_window"]["avg_intensity"] == 100
    assert o["split"] is not None
    assert o["best_window"]["savings_vs_run_now"]["emissions_pct"] > 60
    # 3.6 kWh at 30p, or partly at 12p once run now (real clock) passes the 2h mark.
    assert 3.6 * 0.12 < o["run_now"]["cost_gbp"] <= 3.6 * 0.30 + 1e-6
    assert o["run_now"]["price_coverage"] == 1.0
    assert p["prices"]["tariff"] == "E-1R-AGILE-24-10-01-C"
    assert p["energy_basis"].startswith("estimated")
    assert p["forecast"]["source"] == "cached"
    assert p["slots"] and set(p["slots"][0]) == {"from", "to", "intensity", "kind", "price"}


def test_plan_watts_override(plan_client):
    p = plan_client.post("/plan", json={"gpu": "a100", "gpu_count": 2, "watts_per_gpu": 300, "compute_hours": 1}).json()
    assert p["power_kw"] == pytest.approx(0.6 + 0.15)  # + default host overhead, one machine
    assert p["hardware"]["watts_source"] == "override"


def test_plan_host_overhead_per_machine_in_kwh_carbon_and_cost(plan_client):
    job = {"gpu": "a100", "gpu_count": 16, "compute_hours": 1, "region": 13}
    gpu_only = plan_client.post("/plan", json={**job, "host_watts": 0}).json()
    p = plan_client.post("/plan", json={**job, "host_watts": 150, "gpus_per_machine": 8}).json()
    assert p["hardware"]["machines"] == 2 and p["hardware"]["host_kw"] == pytest.approx(0.3)
    assert p["power_kw"] == pytest.approx(6.4 + 0.3)
    a, b = gpu_only["options"]["run_now"], p["options"]["run_now"]
    for k in ("energy_kwh", "emissions_kg", "cost_gbp"):
        assert b[k] == pytest.approx(a[k] * 6.7 / 6.4, rel=1e-2)
    assert p["energy_basis"] == "estimated: GPU rated power + host overhead, not measured"


def test_plan_rejects_bad_host_settings(plan_client):
    for bad in ({"host_watts": -5}, {"gpus_per_machine": 0}):
        assert plan_client.post("/plan", json={"compute_hours": 1, **bad}).status_code == 422


def test_plan_national_has_no_prices(plan_client):
    p = plan_client.post("/plan", json={"compute_hours": 1, "objective": "cost"}).json()
    assert p["options"]["run_now"]["cost_gbp"] is None
    assert "regional" in p["prices"]["unavailable_reason"]
    assert p["effective_objective"] == "carbon"


def test_plan_deadline_too_close(plan_client):
    deadline = (START + pd.Timedelta(hours=1)).isoformat()
    r = plan_client.post("/plan", json={"compute_hours": 3, "deadline": deadline})
    assert r.status_code == 422
    assert "deadline" in r.json()["detail"]


def test_plan_unknown_gpu(plan_client):
    r = plan_client.post("/plan", json={"compute_hours": 1, "gpu": "nope"})
    assert r.status_code == 422 and "GET /hardware" in r.json()["detail"]


def test_plan_rejects_region_and_postcode(plan_client):
    r = plan_client.post("/plan", json={"compute_hours": 1, "region": 1, "postcode": "SW1A"})
    assert r.status_code == 422


def test_openapi_json_is_current():
    """Regenerate with: python -m api.export_openapi && (cd web && npm run gen:api)."""
    from api.export_openapi import PATH, render

    assert PATH.read_text(encoding="utf-8") == render()

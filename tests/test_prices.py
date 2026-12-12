"""Octopus Agile price layer: product discovery, parsing, caching, alignment, /prices."""
import pandas as pd
import pytest
from conftest import NOW, make_forecast
from fastapi.testclient import TestClient

from api import main
from api.routers import prices as prices_router
from camltc.providers import octopus


@pytest.fixture(autouse=True)
def _clear_prices():
    octopus.PRICE_CACHE.clear()
    yield
    octopus.PRICE_CACHE.clear()


def rates_payload(start, values):
    """standard-unit-rates shape as captured from Octopus: newest first."""
    out = []
    for i, v in enumerate(values):
        f = pd.Timestamp(start) + pd.Timedelta(minutes=30 * i)
        out.append({"value_exc_vat": v, "value_inc_vat": v, "valid_from": f.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "valid_to": (f + pd.Timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ"), "payment_method": None})
    return {"count": len(out), "next": None, "results": list(reversed(out))}


PRODUCTS = {"results": [
    {"code": "AGILE-18-02-21", "direction": "IMPORT", "available_from": "2018-02-21", "available_to": "2022-01-01"},
    {"code": "AGILE-OUTGOING-19-05-13", "direction": "EXPORT", "available_from": "2018-01-01", "available_to": None},
    {"code": "AGILE-24-10-01", "direction": "IMPORT", "available_from": "2024-10-01", "available_to": None},
    {"code": "VAR-22-11-01", "direction": "IMPORT", "available_from": "2022-11-01", "available_to": None},
]}


def test_picks_the_current_agile_import_product():
    assert octopus.pick_agile_product(PRODUCTS["results"]) == "AGILE-24-10-01"
    with pytest.raises(octopus.PricesUnavailable):
        octopus.pick_agile_product([{"code": "VAR-1", "direction": "IMPORT"}])


def test_region_letters_cover_all_14_regions():
    assert sorted(octopus.REGION_LETTERS) == list(range(1, 15))
    assert len(set(octopus.REGION_LETTERS.values())) == 14
    assert octopus.tariff_code("AGILE-24-10-01", 13) == "E-1R-AGILE-24-10-01-C"


def test_parse_rates_sorts_oldest_first():
    df = octopus.parse_rates(rates_payload("2026-12-11T11:00Z", [20.0, 15.5, 30.0]))
    assert df["price"].tolist() == [20.0, 15.5, 30.0]
    assert df["from"].is_monotonic_increasing


def test_provider_caches_and_falls_back_to_last_good_fetch(monkeypatch):
    calls = []

    def fake_get_json(url, params=None, **kw):
        calls.append(url)
        if url.endswith("/products/"):
            return PRODUCTS
        return rates_payload("2026-12-11T11:00Z", [20.0, 15.5, 30.0, 12.0])

    monkeypatch.setattr(octopus, "get_json", fake_get_json)
    df = octopus.AgileProvider(13).get_prices(now=NOW)
    assert df.attrs["source"] == "live" and df.attrs["tariff"] == "E-1R-AGILE-24-10-01-C"
    assert "excludes the standing charge" in df.attrs["label"]
    assert df.attrs["published_until"] == "2026-12-11T13:00:00+00:00"
    assert len(calls) == 2
    octopus.AgileProvider(13).get_prices(now=NOW)
    assert len(calls) == 2  # served from cache

    # Octopus goes down after the cache expires: the last good fetch, labelled cached.
    def down(url, params=None, **kw):
        raise octopus.PricesUnavailable("down")

    monkeypatch.setattr(octopus, "get_json", down)
    df = octopus.AgileProvider(13, ttl=0).get_prices(now=NOW + pd.Timedelta(minutes=30))
    assert df.attrs["source"] == "cached"
    assert df["price"].tolist() == [15.5, 30.0, 12.0]  # finished 11:00 slot dropped; current kept; no shifting


def test_provider_without_any_data_raises(monkeypatch):
    monkeypatch.setattr(octopus, "get_json", lambda *a, **k: (_ for _ in ()).throw(octopus.PricesUnavailable("x")))
    with pytest.raises(octopus.PricesUnavailable):
        octopus.AgileProvider(1).get_prices(now=NOW)


def test_national_has_no_single_price():
    with pytest.raises(ValueError):
        octopus.AgileProvider(None)


def test_align_prices_leaves_unpublished_slots_empty():
    slots = make_forecast([100, 100, 100, 100])  # 11:00 .. 13:00
    prices = octopus.parse_rates(rates_payload("2026-12-11T11:00Z", [20.0, 15.0]))
    aligned = octopus.align_prices(slots, prices)
    assert aligned.iloc[:2].tolist() == [20.0, 15.0]
    assert aligned.iloc[2:].isna().all()
    assert octopus.align_prices(slots, None).isna().all()


@pytest.fixture
def client():
    def fake(region_id):
        df = octopus.parse_rates(rates_payload(pd.Timestamp.now(tz="UTC").floor("30min"), [20.0, 15.0]))
        df.attrs.update(source="live", region="London", tariff="E-1R-AGILE-24-10-01-C", unit="p/kWh",
                        label="Octopus Agile unit rate", detail="live")
        return df

    main.app.dependency_overrides[prices_router.get_price_loader] = lambda: fake
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def test_prices_endpoint(client):
    body = client.get("/prices", params={"region": 13}).json()
    assert body["region"] == "London" and body["unit"] == "p/kWh"
    assert [s["price"] for s in body["slots"]] == [20.0, 15.0]
    assert body["published_until"] == body["slots"][-1]["to"]


def test_prices_needs_a_region(client):
    assert client.get("/prices").status_code == 422
    assert client.get("/prices", params={"region": 0}).status_code == 422


def test_prices_down_is_503():
    def down(region_id):
        raise octopus.PricesUnavailable("Octopus API unavailable")

    main.app.dependency_overrides[prices_router.get_price_loader] = lambda: down
    try:
        assert TestClient(main.app).get("/prices", params={"region": 13}).status_code == 503
    finally:
        main.app.dependency_overrides.clear()

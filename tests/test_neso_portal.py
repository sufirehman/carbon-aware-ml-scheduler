"""NESO Data Portal fallback: parsing, NESO's rate limits, provider backoff, and the logger."""
import pandas as pd
import pytest
import requests
from conftest import NOW, make_forecast
from sqlalchemy import text

from camltc.providers import PORTAL_BACKOFF, PRIMARY_BACKOFF, NESOProvider, neso, neso_portal
from camltc.providers.neso_portal import PortalRateLimited, PortalUnavailable, RateLimiter
from jobs import forecast_logger

CURRENT = NOW.floor("30min")  # 11:00


def _dt(k: int) -> str:
    return (CURRENT + pd.Timedelta(minutes=30 * k)).strftime("%Y-%m-%dT%H:%M:%S")


def national_records(published=range(-2, 3)):
    """Placeholders everywhere except slots k in `published` (k=0 is the current half-hour)."""
    return [{"_id": i, "datetime": _dt(k), "forecast": 160 + k if k in published else None,
             "actual": 170 + k if k in published and k < 0 else None,
             "index": "moderate" if k in published else None}
            for i, k in enumerate(range(-48, 97))]


def regional_records(published=range(-2, 3)):
    return [{"_id": i, "datetime": _dt(k), "London": 210 + k if k in published else None,
             "North Wales and Merseyside": 50 if k in published else None, "South Wales": None}
            for i, k in enumerate(range(-48, 97))]


class FakePortal:
    """Stands in for requests.post to the datastore; records each call's JSON body."""

    def __init__(self, national=None, regional=None, status=200):
        self.national = national_records() if national is None else national
        self.regional = regional_records() if regional is None else regional
        self.status = status
        self.bodies = []

    def __call__(self, url, json=None, headers=None, timeout=None):
        assert url == neso_portal.DATASTORE_URL and timeout is not None
        self.bodies.append(json)
        portal = self

        class Resp:
            def raise_for_status(self):
                if portal.status >= 400:
                    raise requests.HTTPError(f"{portal.status} Server Error")

            def json(self):
                records = portal.national if json["resource_id"] == neso_portal.NATIONAL_RESOURCE else portal.regional
                return {"success": True, "result": {"records": records}}

        return Resp()


@pytest.fixture
def portal(monkeypatch):
    fake = FakePortal()
    monkeypatch.setattr(neso_portal.requests, "post", fake)
    monkeypatch.setattr(neso_portal.LIMITER, "_sleep", lambda s: None)  # spacing is tested on its own
    return fake


# ---- parsing --------------------------------------------------------------------------

def test_national_drops_placeholders_and_splits_history():
    future, past = neso_portal.parse_national(national_records(), NOW)
    assert list(future["from"]) == [CURRENT + pd.Timedelta(minutes=30 * k) for k in range(3)]
    assert list(future["forecast"]) == [160, 161, 162]
    assert future["actual"].isna().all() and list(future["index"]) == ["moderate"] * 3
    assert list(past["forecast"]) == [158, 159] and list(past["actual"]) == [168, 169]
    assert (future["to"] - future["from"] == pd.Timedelta(minutes=30)).all()


def test_placeholders_only_is_unavailable():
    """As on 20 Dec 2026: rows exist for the next 48h, every value empty."""
    with pytest.raises(PortalUnavailable, match="no national forecast for the current half-hour"):
        neso_portal.parse_national(national_records(published=()), NOW)
    # Data that stops before now (a stalled feed) is not a forecast either.
    with pytest.raises(PortalUnavailable):
        neso_portal.parse_national(national_records(published=range(-5, -1)), NOW)


def test_regional_maps_columns_and_skips_unpublished_regions():
    forecasts, history = neso_portal.parse_regional(regional_records(), NOW)
    assert sorted(forecasts) == [6, 13]  # "North Wales and Merseyside" is region 6; South Wales empty
    assert list(forecasts[13]["forecast"]) == [210, 211, 212]
    assert forecasts[13]["actual"].isna().all() and forecasts[13]["index"].isna().all()
    assert forecasts[13].attrs["region_name"] == "London"
    assert list(history[13]["forecast"]) == [208, 209]
    with pytest.raises(PortalUnavailable):
        neso_portal.parse_regional(regional_records(published=()), NOW)


def test_one_call_asks_for_the_last_24h_and_next_48h(portal):
    neso_portal.fetch_national(NOW)
    body = portal.bodies[0]
    assert body["resource_id"] == neso_portal.NATIONAL_RESOURCE
    assert len(body["filters"]["datetime"]) == 145
    assert body["filters"]["datetime"][0] == "2026-12-10T11:00:00"
    assert body["filters"]["datetime"][48] == "2026-12-11T11:00:00"
    assert body["filters"]["datetime"][-1] == "2026-12-13T11:00:00"


def test_http_error_is_portal_unavailable(portal):
    portal.status = 503
    with pytest.raises(PortalUnavailable, match="NESO Data Portal unavailable"):
        neso_portal.fetch_national(NOW)


# ---- NESO's limits --------------------------------------------------------------------

def test_rate_limiter_two_per_minute_and_one_per_second():
    t = [0.0]
    slept = []
    limiter = RateLimiter(clock=lambda: t[0], sleep=lambda s: (slept.append(s), t.__setitem__(0, t[0] + s)))
    limiter.acquire()
    limiter.acquire()  # immediately after: spaced to 1.1 s
    assert slept == [pytest.approx(1.1)]
    with pytest.raises(PortalRateLimited, match="2 datastore requests/min"):
        limiter.acquire()  # third within a minute: refused, not queued
    t[0] = 61.0
    limiter.acquire()  # the window has moved on


# ---- NESOProvider: fallback order and backoff -----------------------------------------

def _api_down(monkeypatch):
    calls = []

    def down(url, timeout=None, headers=None):
        calls.append(url)
        raise requests.HTTPError("500 Server Error")

    monkeypatch.setattr(neso.requests, "get", down)
    monkeypatch.setattr(neso.time, "sleep", lambda s: None)
    return calls


def test_provider_uses_the_portal_when_the_api_is_down(monkeypatch, portal):
    _api_down(monkeypatch)
    df = NESOProvider().get_forecast(now=NOW)
    assert df.attrs["source"] == "live"
    assert df.attrs["provider"] == "neso-portal"
    assert df.attrs["signal"] == "Average carbon intensity (NESO Data Portal)"
    assert df.attrs["detail"] == "live · NESO Data Portal (Carbon Intensity API unavailable) · fetched 11:10 UTC"
    assert "Carbon Intensity API unavailable" in df.attrs["fallback_reason"]
    assert list(df["forecast"]) == [160, 161, 162]


def test_one_portal_call_serves_every_region(monkeypatch, portal):
    _api_down(monkeypatch)
    london = NESOProvider(region_id=13).get_forecast(now=NOW)
    wales = NESOProvider(region_id=6).get_forecast(now=NOW)
    assert london.attrs["region"] == "London" and wales.attrs["region"] == "North Wales & Merseyside"
    assert [b["resource_id"] for b in portal.bodies] == [neso_portal.REGIONAL_RESOURCE]
    # South Wales is not published: the labelled cached fallback (national snapshot), never a guess.
    south_wales = NESOProvider(region_id=7).get_forecast(now=pd.Timestamp("2026-12-11T11:10Z"))
    assert south_wales.attrs.get("provider") != "neso-portal"


def test_api_backs_off_after_a_failure(monkeypatch, portal):
    calls = _api_down(monkeypatch)
    NESOProvider().get_forecast(now=NOW)
    first = len(calls)
    assert first == 1 + neso.DEFAULT_RETRIES
    assert PRIMARY_BACKOFF.active()
    neso.FORECAST_CACHE.clear()
    NESOProvider(region_id=13).get_forecast(now=NOW)  # different key, still no API call
    assert len(calls) == first
    PRIMARY_BACKOFF.retry_at = 0  # backoff over: the API is tried again
    neso.FORECAST_CACHE.clear()
    NESOProvider().get_forecast(now=NOW)
    assert len(calls) > first
    assert PRIMARY_BACKOFF.failures == 2


def test_backoff_doubles_and_caps():
    t = [1000.0]
    b = neso.Backoff("x", base=60, cap=300, clock=lambda: t[0])
    waits = []
    for _ in range(5):
        b.failed()
        waits.append(b.retry_at - t[0])
    assert waits == [60, 120, 240, 300, 300]
    b.succeeded()
    assert not b.active() and b.failures == 0


def test_portal_failure_backs_off_too_then_cached_fallback(monkeypatch, portal):
    _api_down(monkeypatch)
    portal.status = 503
    df = NESOProvider().get_forecast(now=pd.Timestamp("2026-12-11T11:10Z"))
    assert df.attrs["source"] == "cached"
    assert PORTAL_BACKOFF.active()
    neso.FORECAST_CACHE.clear()
    NESOProvider().get_forecast(now=pd.Timestamp("2026-12-11T11:10Z"))
    assert len(portal.bodies) == 1  # not asked again while backing off


# ---- the backup logger ----------------------------------------------------------------

class FakeProvider:
    def __init__(self, df=None, down=False):
        self.df, self.down, self.retries, self.calls = df, down, 2, 0

    def fetch_live(self, now=None):
        self.calls += 1
        if self.down:
            raise neso.ForecastUnavailable("Carbon Intensity API unavailable: 500 Server Error")
        return self.df

    def get_generation_mix(self):
        return {"wind": 50.0}


def _rows(engine, sql):
    with engine.connect() as conn:
        return conn.execute(text(sql)).fetchall()


@pytest.fixture
def engine(tmp_path, monkeypatch):
    from test_jobs_and_db import upgrade

    url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    return upgrade(url)


def test_logger_falls_back_to_the_portal(engine, portal):
    out = forecast_logger.run(now=NOW, provider=FakeProvider(down=True), engine=engine)
    assert out["source"] == "neso-portal"
    assert "Carbon Intensity API unavailable" in out["primary_error"]
    assert (out["slots"], out["inserted"], out["mix_inserted"]) == (3, 3, 0)
    assert (out["regions"], out["regional_inserted"]) == (2, 6)
    assert out["history_written"] == 2 + 4  # national + 2 regions, 2 past slots each
    assert [b["resource_id"] for b in portal.bodies] == [neso_portal.NATIONAL_RESOURCE, neso_portal.REGIONAL_RESOURCE]
    nat = _rows(engine, "select lead_minutes, forecast, intensity_index from forecast_log "
                        "where provider = 'neso-portal' and region = 'national' order by slot_from")
    assert nat == [(0, 160, "moderate"), (20, 161, "moderate"), (50, 162, "moderate")]
    hist = _rows(engine, "select forecast, actual from forecast_log where provider = 'neso-history' "
                         "and region = 'national' order by slot_from")
    assert hist == [(158, 168), (159, 169)]
    assert _rows(engine, "select count(*) from generation_mix")[0][0] == 0
    # A portal fetch counts as a recent fetch: the other scheduler skips.
    assert forecast_logger.recent_fetch(engine, NOW + pd.Timedelta(minutes=5)) is not None
    assert forecast_logger.last_source(engine) == "neso-portal"


def test_logger_backs_off_the_api_after_a_portal_run(engine, portal):
    forecast_logger.run(now=NOW, provider=FakeProvider(down=True), engine=engine)
    again = FakeProvider(down=True)
    neso_portal.LIMITER.reset()  # a real run is 30 min later
    forecast_logger.run(now=NOW + pd.Timedelta(minutes=30), provider=again, engine=engine)
    assert again.retries == 0 and again.calls == 1
    # The API answers again: back to "neso" (and normal retries next time).
    up = FakeProvider(make_forecast([100, 90], start=(NOW + pd.Timedelta(minutes=60)).floor("30min")))
    out = forecast_logger.run(now=NOW + pd.Timedelta(minutes=60), provider=up, engine=engine)
    assert out["source"] == "neso" and forecast_logger.last_source(engine) == "neso"


def test_logger_writes_nothing_when_both_sources_are_down(engine, portal):
    portal.national = national_records(published=())
    with pytest.raises(neso.ForecastUnavailable, match="Carbon Intensity API unavailable.*no national forecast"):
        forecast_logger.run(now=NOW, provider=FakeProvider(down=True), engine=engine)
    assert _rows(engine, "select count(*) from forecast_log")[0][0] == 0


# ---- exit codes of the backup logger (GitHub Actions) ---------------------------------

def test_main_exits_0_with_a_warning_when_upstream_is_down(monkeypatch, capsys):
    def upstream_down(force=False):
        raise neso.ForecastUnavailable("Carbon Intensity API unavailable; NESO Data Portal has no national forecast")

    monkeypatch.setattr(forecast_logger, "run", upstream_down)
    assert forecast_logger.main([]) == 0
    assert "::warning title=NESO upstream unavailable::" in capsys.readouterr().out


@pytest.mark.parametrize("fault", [RuntimeError("database unreachable"), SystemExit("DATABASE_URL is not set")])
def test_main_fails_on_our_faults(monkeypatch, fault):
    def broken(force=False):
        raise fault

    monkeypatch.setattr(forecast_logger, "run", broken)
    with pytest.raises(type(fault)):
        forecast_logger.main([])


def test_a_bug_in_the_portal_code_is_not_reported_as_upstream(engine, monkeypatch):
    def bug(now):
        raise KeyError("datetime")

    monkeypatch.setattr(forecast_logger, "fetch_portal_national", bug)
    with pytest.raises(KeyError):
        forecast_logger.run(now=NOW, provider=FakeProvider(down=True), engine=engine)


def test_logger_backs_off_in_a_total_outage(engine, portal):
    """Both sources down writes nothing, so "last source was the portal" never happens: the age
    of the newest fetch must trigger the backoff, or every run would retry a hanging API."""
    assert forecast_logger.should_back_off(engine, NOW)  # nothing logged yet
    forecast_logger.run(now=NOW, provider=FakeProvider(make_forecast([100, 90])), engine=engine)
    assert [forecast_logger.should_back_off(engine, NOW + pd.Timedelta(minutes=m)) for m in (30, 44, 45, 600)] == \
        [False, False, True, True]
    normal, hung = FakeProvider(make_forecast([100, 90])), FakeProvider(make_forecast([100, 90]))
    forecast_logger.run(now=NOW + pd.Timedelta(minutes=30), provider=normal, engine=engine, force=True)
    forecast_logger.run(now=NOW + pd.Timedelta(minutes=600), provider=hung, engine=engine, force=True)
    assert (normal.retries, hung.retries) == (2, 0)

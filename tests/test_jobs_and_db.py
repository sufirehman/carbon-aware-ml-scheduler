"""Forecast logger and migrations, against SQLite (no network, no Neon)."""
from pathlib import Path

import pandas as pd
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from conftest import NOW, make_forecast
from sqlalchemy import create_engine, inspect, text

from api.db import Base
from jobs import backfill, forecast_logger

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def sqlite_url(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    return url


class FakeNeso:
    """Stands in for NESO's regional and historical endpoints (module-level fetchers)."""

    def __init__(self):
        self.regions_down = False
        self.history_down = False
        self.national_actual = 180.0

    def all_regions(self, now):
        if self.regions_down:
            raise RuntimeError("regional down")
        frames = {rid: make_forecast([100 + rid, 90 + rid]) for rid in (1, 13)}
        return frames, {1: {"wind": 90.0, "gas": 2.0}, 13: {"wind": 30.0, "gas": 50.0}}

    def national_history(self, start, end):
        if self.history_down:
            raise RuntimeError("history down")
        froms = pd.date_range(pd.Timestamp(start).ceil("30min"), periods=4, freq="30min")
        return make_forecast([200, 190, 185, 170], start=froms[0], actual=[self.national_actual, None, 181.0, 172.0])

    def regional_history(self, start, end):
        if self.history_down:
            raise RuntimeError("history down")
        froms = pd.date_range(pd.Timestamp(start).ceil("30min"), periods=2, freq="30min")
        return {13: make_forecast([250, 240], start=froms[0])}


@pytest.fixture(autouse=True)
def fake_neso(monkeypatch):
    fake = FakeNeso()
    monkeypatch.setattr(forecast_logger, "fetch_all_regions", fake.all_regions)
    monkeypatch.setattr(forecast_logger, "fetch_national_history", fake.national_history)
    monkeypatch.setattr(forecast_logger, "fetch_regional_history", fake.regional_history)
    monkeypatch.setattr(backfill, "fetch_national_history", fake.national_history)
    monkeypatch.setattr(backfill, "fetch_regional_history", fake.regional_history)
    return fake


def count(engine, sql):
    with engine.connect() as conn:
        return conn.execute(text(sql)).scalar()


def upgrade(url):
    cfg = Config(str(REPO / "api" / "alembic.ini"))
    command.upgrade(cfg, "head")
    return create_engine(url)


def test_migration_creates_tables_and_matches_models(sqlite_url):
    engine = upgrade(sqlite_url)
    tables = set(inspect(engine).get_table_names())
    assert {"forecast_log", "generation_mix", "jobs", "job_events", "hardware", "waitlist", "alembic_version"} <= tables
    with engine.connect() as conn:
        watts = dict(conn.execute(text("select key, power_w from hardware")).fetchall())
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert watts["h100"] == 700 and watts["a100"] == 400
    assert diff == [], f"models and migration differ: {diff}"


class FakeProvider:
    def __init__(self, df):
        self.df = df

    def fetch_live(self, now=None):
        self.df.attrs.update(source="live")
        return self.df

    def get_generation_mix(self):
        return {"wind": 50.0, "gas": 20.0}


def test_logger_logs_once(sqlite_url):
    engine = upgrade(sqlite_url)
    provider = FakeProvider(make_forecast([200, 150, 100, 120]))

    first = forecast_logger.run(now=NOW, provider=provider, engine=engine)
    assert (first["inserted"], first["mix_inserted"]) == (4, 2)
    # Same fetch time again, forced past the recent-fetch check: still no duplicates.
    again = forecast_logger.run(now=NOW, provider=provider, engine=engine, force=True)
    assert (again["inserted"], again["mix_inserted"]) == (0, 0)

    with engine.connect() as conn:
        rows = conn.execute(text("select lead_minutes, forecast from forecast_log where provider = 'neso' "
                                 "and region = 'national' order by slot_from")).fetchall()
    # NOW is 11:10; first slot started 11:00 (lead floored at 0), next at 11:30 (20 min).
    assert [r[0] for r in rows] == [0, 20, 50, 80]
    assert [r[1] for r in rows] == [200, 150, 100, 120]
    with engine.connect() as conn:
        mix = dict(conn.execute(text("select fuel, percent from generation_mix where region = 'national'")).fetchall())
    assert mix == {"wind": 50.0, "gas": 20.0}


def test_backup_skips_when_a_recent_fetch_exists(sqlite_url):
    engine = upgrade(sqlite_url)
    provider = FakeProvider(make_forecast([200, 150]))
    assert forecast_logger.run(now=NOW, provider=provider, engine=engine)["status"] == "logged"

    # 17 min later (e.g. the GitHub backup after cron-job.org already ran): skipped.
    later = NOW + pd.Timedelta(minutes=17)
    assert forecast_logger.run(now=later, provider=provider, engine=engine)["status"] == "skipped"
    # 25 min later the last fetch is older than RECENT_MINUTES: logged.
    much_later = NOW + pd.Timedelta(minutes=25)
    assert forecast_logger.run(now=much_later, provider=provider, engine=engine)["status"] == "logged"
    # --force always logs.
    assert forecast_logger.run(now=later, provider=provider, engine=engine, force=True)["status"] == "logged"


def test_logger_still_logs_forecast_when_mix_is_down(sqlite_url):
    class NoMix(FakeProvider):
        def get_generation_mix(self):
            return None

    engine = upgrade(sqlite_url)
    out = forecast_logger.run(now=NOW, provider=NoMix(make_forecast([100, 90])), engine=engine)
    assert (out["inserted"], out["mix_inserted"]) == (2, 0)


def test_logger_writes_nothing_when_neso_is_down(sqlite_url):
    class Down(FakeProvider):
        def fetch_live(self, now=None):
            raise RuntimeError("NESO down")

    engine = upgrade(sqlite_url)
    with pytest.raises(RuntimeError):
        forecast_logger.run(now=NOW, provider=Down(pd.DataFrame()), engine=engine)
    assert count(engine, "select count(*) from forecast_log") == 0


def test_logger_requires_database_url(monkeypatch):
    monkeypatch.setattr("api.db.database_url", lambda: None)
    with pytest.raises(SystemExit):
        forecast_logger.run(now=NOW, provider=FakeProvider(make_forecast([100, 100])))


def test_logger_logs_regions_and_their_mix(sqlite_url):
    engine = upgrade(sqlite_url)
    out = forecast_logger.run(now=NOW, provider=FakeProvider(make_forecast([100, 90])), engine=engine)
    assert (out["regions"], out["regional_inserted"], out["regional_mix_inserted"]) == (2, 4, 4)
    with engine.connect() as conn:
        regions = conn.execute(text("select distinct region from forecast_log where provider = 'neso' order by 1"))
        assert [r[0] for r in regions] == ["national", "region:1", "region:13"]
        mix = dict(conn.execute(text("select fuel, percent from generation_mix where region = 'region:13'")).fetchall())
    assert mix == {"wind": 30.0, "gas": 50.0}


def test_regional_or_history_failure_does_not_block_national(sqlite_url, fake_neso):
    fake_neso.regions_down = True
    fake_neso.history_down = True
    engine = upgrade(sqlite_url)
    out = forecast_logger.run(now=NOW, provider=FakeProvider(make_forecast([100, 90])), engine=engine)
    assert out["inserted"] == 2
    assert "regional down" in out["regional_error"] and "history down" in out["history_error"]


def test_history_is_upserted_and_never_counts_as_a_recent_fetch(sqlite_url, fake_neso):
    engine = upgrade(sqlite_url)
    forecast_logger.top_up_history(engine, NOW)
    first = count(engine, "select count(*) from forecast_log where provider = 'neso-history'")
    assert first == 6  # 4 national + 2 regional
    assert count(engine, "select count(*) from forecast_log where provider = 'neso-history' "
                         "and lead_minutes is not null") == 0

    # A later refresh updates in place; a missing actual does not erase a known one.
    fake_neso.national_actual = None
    forecast_logger.top_up_history(engine, NOW + pd.Timedelta(minutes=5))
    assert count(engine, "select count(*) from forecast_log where provider = 'neso-history'") == first
    assert count(engine, "select count(*) from forecast_log where provider = 'neso-history' "
                         "and region = 'national' and actual = 180") == 1

    # History rows are written with fetched_at = now but must not make the next run skip.
    assert forecast_logger.recent_fetch(engine, NOW + pd.Timedelta(minutes=6)) is None


def test_prune_drops_old_regional_fetches_only(sqlite_url):
    engine = upgrade(sqlite_url)
    old = NOW - pd.Timedelta(days=4)
    forecast_logger.run(now=old, provider=FakeProvider(make_forecast([100, 90], start=old.floor("30min"))),
                        engine=engine)
    forecast_logger.run(now=NOW, provider=FakeProvider(make_forecast([100, 90])), engine=engine)
    q = "select count(distinct fetched_at) from forecast_log where provider = 'neso' and region = '{}'"
    assert count(engine, q.format("national")) == 2          # national kept for the error model
    assert count(engine, q.format("region:13")) == 1         # regional older than 3 days pruned
    assert count(engine, "select count(distinct fetched_at) from generation_mix where region = 'region:13'") == 1
    assert count(engine, "select count(*) from forecast_log where provider = 'neso-history'") > 0


def test_backfill_is_idempotent(sqlite_url):
    engine = upgrade(sqlite_url)
    out = backfill.run(weeks=8, now=NOW, engine=engine)
    assert (out["national_written"], out["regions"], out["regional_written"]) == (4, 1, 2)
    backfill.run(weeks=8, now=NOW + pd.Timedelta(minutes=1), engine=engine)
    assert count(engine, "select count(*) from forecast_log where provider = 'neso-history'") == 6

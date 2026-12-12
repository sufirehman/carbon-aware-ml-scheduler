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
from jobs import forecast_logger

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def sqlite_url(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    return url


def upgrade(url):
    cfg = Config(str(REPO / "api" / "alembic.ini"))
    command.upgrade(cfg, "head")
    return create_engine(url)


def test_migration_creates_tables_and_matches_models(sqlite_url):
    engine = upgrade(sqlite_url)
    tables = set(inspect(engine).get_table_names())
    assert {"forecast_log", "generation_mix", "jobs", "job_events", "hardware", "alembic_version"} <= tables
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
        rows = conn.execute(text("select lead_minutes, forecast from forecast_log order by slot_from")).fetchall()
    # NOW is 11:10; first slot started 11:00 (lead floored at 0), next at 11:30 (20 min).
    assert [r[0] for r in rows] == [0, 20, 50, 80]
    assert [r[1] for r in rows] == [200, 150, 100, 120]
    with engine.connect() as conn:
        mix = dict(conn.execute(text("select fuel, percent from generation_mix")).fetchall())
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
    with engine.connect() as conn:
        assert conn.execute(text("select count(*) from forecast_log")).scalar() == 0


def test_logger_requires_database_url(monkeypatch):
    monkeypatch.setattr("api.db.database_url", lambda: None)
    with pytest.raises(SystemExit):
        forecast_logger.run(now=NOW, provider=FakeProvider(make_forecast([100, 100])))

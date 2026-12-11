"""Forecast logger, snapshot and migrations, against SQLite (no network, no Neon)."""
import json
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
    assert {"forecast_log", "jobs", "job_events", "hardware", "alembic_version"} <= tables
    with engine.connect() as conn:
        watts = dict(conn.execute(text("select key, power_w from hardware")).fetchall())
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert watts["h100"] == 700 and watts["a100"] == 400
    assert diff == [], f"models and migration differ: {diff}"


class FakeProvider:
    def __init__(self, df):
        self.df = df

    def fetch_live(self, now=None):
        self.df.attrs.update(source="live", region="GB (national)", detail="live · test",
                             signal="Average carbon intensity (NESO)")
        return self.df

    def get_generation_mix(self):
        return {"wind": 50.0, "gas": 20.0}


def test_logger_logs_once_and_writes_snapshot(sqlite_url, tmp_path):
    engine = upgrade(sqlite_url)
    snap = tmp_path / "public" / "snapshot.json"
    provider = FakeProvider(make_forecast([200, 150, 100, 120]))

    out = forecast_logger.run(snap, use_db=True, now=NOW, provider=provider, engine=engine)
    assert out["inserted"] == 4
    # Same fetch time again: no duplicates.
    again = forecast_logger.run(snap, use_db=True, now=NOW, provider=provider, engine=engine)
    assert again["inserted"] == 0

    with engine.connect() as conn:
        rows = conn.execute(text("select lead_minutes, forecast from forecast_log order by slot_from")).fetchall()
    # NOW is 11:10; first slot started 11:00 (lead floored at 0), next at 11:30 (20 min).
    assert [r[0] for r in rows] == [0, 20, 50, 80]
    assert [r[1] for r in rows] == [200, 150, 100, 120]

    data = json.loads(snap.read_text(encoding="utf-8"))
    assert data["source"] == "live"
    assert data["current"]["intensity"] == 200
    assert data["generation_mix"]["wind"] == 50.0
    assert len(data["slots"]) == 4


def test_logger_never_publishes_fallback(tmp_path):
    class Down(FakeProvider):
        def fetch_live(self, now=None):
            raise RuntimeError("NESO down")

    snap = tmp_path / "snapshot.json"
    snap.write_text('{"old": true}', encoding="utf-8")
    with pytest.raises(RuntimeError):
        forecast_logger.run(snap, use_db=False, now=NOW, provider=Down(pd.DataFrame()))
    assert json.loads(snap.read_text(encoding="utf-8")) == {"old": True}


def test_logger_require_db_without_url(monkeypatch, tmp_path):
    monkeypatch.setattr("api.db.database_url", lambda: None)
    with pytest.raises(SystemExit):
        forecast_logger.run(tmp_path / "s.json", use_db=True, now=NOW,
                            provider=FakeProvider(make_forecast([100, 100])))

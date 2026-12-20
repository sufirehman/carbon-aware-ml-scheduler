"""Hardware library: the migration seed matches camltc's list; /hardware serves it."""
import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import hardware as hw
from api import main
from camltc.hardware import HARDWARE_LIBRARY, library_watts

VERSIONS = Path(__file__).resolve().parent.parent / "api" / "migrations" / "versions"
MIGRATION = VERSIONS / "0004_hardware_library.py"


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_migration_seeds_match_the_camltc_library():
    seeded = [tuple(r) for r in _load(MIGRATION).LIBRARY]
    seeded += [tuple(r) for r in _load(VERSIONS / "0005_consumer_gpus.py").ADDED]
    assert len(seeded) == len(set(r[0] for r in seeded))
    assert sorted(seeded) == sorted(tuple(r) for r in HARDWARE_LIBRARY)


def test_consumer_cards_carry_nvidia_rated_power():
    assert library_watts("rtx5090") == 575.0
    assert library_watts("rtx4060ti-16gb") == 165.0


def test_library_keys_are_unique_and_watts_positive():
    keys = [r[0] for r in HARDWARE_LIBRARY]
    assert len(keys) == len(set(keys))
    assert all(r[4] > 0 for r in HARDWARE_LIBRARY)
    assert library_watts("a100") == 400.0
    with pytest.raises(KeyError):
        library_watts("nope")


def test_hardware_from_the_migrated_table(tmp_path, monkeypatch):
    from alembic import command
    from alembic.config import Config

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'hw.db').as_posix()}")
    from api import db
    db.get_engine.cache_clear()
    command.upgrade(Config(str(MIGRATION.parents[2] / "alembic.ini")), "head")
    out = hw.load_hardware()
    assert out["source"] == "database"
    by_key = {i["key"]: i for i in out["items"]}
    assert set(by_key) == {r[0] for r in HARDWARE_LIBRARY}
    assert by_key["h100"]["watts"] == 700.0 and by_key["h100"]["label"] == "NVIDIA H100 SXM"
    assert out["items"][0]["kind"] == "gpu"  # GPUs listed before the CPU
    db.get_engine.cache_clear()


def test_hardware_falls_back_to_the_bundled_list(monkeypatch):
    monkeypatch.setattr("api.db.database_url", lambda: None)
    out = hw.load_hardware()
    assert out["source"] == "bundled" and "not configured" in out["detail"]
    assert len(out["items"]) == len(HARDWARE_LIBRARY)


def test_hardware_endpoint(monkeypatch):
    monkeypatch.setattr("api.db.database_url", lambda: None)
    body = TestClient(main.app).get("/hardware").json()
    assert body["basis"].startswith("vendor-rated board power")
    a100 = {"key": "a100", "label": "NVIDIA A100 SXM", "vendor": "NVIDIA", "kind": "gpu", "watts": 400.0}
    assert a100 in body["items"]

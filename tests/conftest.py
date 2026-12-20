import os
import sys

import pandas as pd
import pytest

# Test this repo's camltc, not a pip-installed copy.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from camltc.providers import FORECAST_CACHE, PORTAL_BACKOFF, PRIMARY_BACKOFF, neso_portal  # noqa: E402

NOW = pd.Timestamp("2026-12-11T11:10:00Z")


def make_forecast(values, start=None, actual=None):
    """Half-hour slots starting at `start` (default: the slot containing NOW)."""
    start = pd.Timestamp(start) if start is not None else NOW.floor("30min")
    froms = [start + pd.Timedelta(minutes=30 * i) for i in range(len(values))]
    return pd.DataFrame({
        "from": froms,
        "to": [f + pd.Timedelta(minutes=30) for f in froms],
        "forecast": [float(v) for v in values],
        "actual": actual if actual is not None else [None] * len(values),
        "index": ["moderate"] * len(values),
    })


def _reset_sources():
    FORECAST_CACHE.clear()
    PRIMARY_BACKOFF.reset()
    PORTAL_BACKOFF.reset()
    neso_portal.LIMITER.reset()


@pytest.fixture(autouse=True)
def _clear_cache():
    _reset_sources()
    yield
    _reset_sources()


@pytest.fixture(autouse=True)
def _no_portal_network(monkeypatch):
    """Tests never reach the real NESO Data Portal: it is "down" unless a test fakes it."""
    import requests

    def down(*args, **kwargs):
        raise requests.ConnectionError("NESO Data Portal not reachable from tests")

    monkeypatch.setattr(neso_portal.requests, "post", down)

"""In-memory TTL cache and the bundled fallback snapshot.

No Streamlit here: the pip package must stay framework-free. The demo adds
st.cache_data on top of this.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Optional, Tuple

import pandas as pd

DEFAULT_TTL_SECONDS = 1800  # one 30-min NESO slot

SNAPSHOT_PATH = Path(__file__).resolve().parent.parent / "data" / "neso_national_fw48h_snapshot.json"


class TTLCache:
    """Thread-safe key -> (stored_at, value) cache."""

    def __init__(self) -> None:
        self._data: dict = {}
        self._lock = threading.Lock()

    def get(self, key: Any, ttl: Optional[float]) -> Optional[Tuple[float, Any]]:
        """Return (stored_at, value) if present and younger than ttl. ttl=None ignores age."""
        with self._lock:
            hit = self._data.get(key)
        if hit is None:
            return None
        stored_at, _ = hit
        if ttl is not None and time.time() - stored_at >= ttl:
            return None
        return hit

    def set(self, key: Any, value: Any) -> None:
        with self._lock:
            self._data[key] = (time.time(), value)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


FORECAST_CACHE = TTLCache()


def load_snapshot(path: Path = SNAPSHOT_PATH) -> pd.DataFrame:
    """Load the bundled national forecast with its real timestamps (never time-shifted).

    Callers must drop past slots and label the result "cached". Once the snapshot is
    older than its 48h horizon it has no future slots left, and there is no fallback.
    """
    from .neso import parse_national  # local import avoids a cycle

    with open(path, encoding="utf-8") as f:
        payload = json.load(f)

    df = parse_national(payload)
    df.attrs["snapshot_captured_at"] = payload.get("captured_at", "unknown")
    return df


def _utc(ts: Optional[pd.Timestamp]) -> pd.Timestamp:
    if ts is None:
        return pd.Timestamp.now(tz="UTC")
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

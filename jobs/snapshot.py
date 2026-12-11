"""Write the grid snapshot the web app reads (web/public/snapshot.json).

The landing and Grid pages read this file instead of calling the API, so a first
visit is instant even while the free-tier API is asleep.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Optional

import pandas as pd

from camltc.grid import grid_summary

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = REPO_ROOT / "web" / "public" / "snapshot.json"


def build_snapshot(df: pd.DataFrame, now: Optional[pd.Timestamp] = None,
                   generation_mix: Optional[dict] = None) -> dict:
    return grid_summary(df, now=now, generation_mix=generation_mix)


def write_snapshot(snapshot: dict, path: Path = DEFAULT_PATH) -> Path:
    """Atomic write, so the site never serves a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".snapshot-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=1, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path

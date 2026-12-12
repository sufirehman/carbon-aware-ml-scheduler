"""The hardware library: the database table, or the bundled camltc list if no database.

A seam like api/forecasts.py so tests can swap it.
"""
from __future__ import annotations

import logging

from camltc.hardware import HARDWARE_LIBRARY, LIBRARY_BASIS

from . import db

log = logging.getLogger(__name__)


def _bundled(reason: str) -> dict:
    return {
        "source": "bundled",
        "detail": f"bundled camltc library ({reason})",
        "basis": LIBRARY_BASIS,
        "items": [{"key": k, "label": label, "vendor": v, "kind": kind, "watts": w}
                  for k, label, v, kind, w in HARDWARE_LIBRARY],
    }


def load_hardware() -> dict:
    if db.database_url() is None:
        return _bundled("database not configured")
    from sqlalchemy import select

    from .models import Hardware

    try:
        with db.get_engine().connect() as conn:
            order = (Hardware.kind.desc(), Hardware.power_w, Hardware.label)  # GPUs first, by watts
            cols = (Hardware.key, Hardware.label, Hardware.vendor, Hardware.kind, Hardware.power_w)
            rows = conn.execute(select(*cols).order_by(*order)).fetchall()
            items = [{"key": k, "label": label, "vendor": v, "kind": kind, "watts": w} for k, label, v, kind, w in rows]
    except Exception as exc:
        log.warning("hardware table unavailable: %s", type(exc).__name__)
        return _bundled("database unreachable")
    if not items:
        return _bundled("hardware table is empty")
    return {"source": "database", "detail": "hardware table", "basis": LIBRARY_BASIS, "items": items}

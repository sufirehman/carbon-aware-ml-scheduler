"""Write api/openapi.json, the source for web/lib/api-types.ts (npm run gen:api).

    python -m api.export_openapi
"""
from __future__ import annotations

import json
from pathlib import Path

from .main import app

PATH = Path(__file__).resolve().parent / "openapi.json"


def render() -> str:
    return json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    PATH.write_text(render(), encoding="utf-8")
    print(f"wrote {PATH}")

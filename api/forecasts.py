"""How the API gets forecasts. A seam so tests can swap in a fixed frame."""
from __future__ import annotations

from typing import Optional

import pandas as pd
from fastapi import HTTPException

from camltc.providers import ForecastUnavailable, NESOProvider, PostcodeNotFound


def load_forecast(region_id: Optional[int] = None, postcode: Optional[str] = None) -> pd.DataFrame:
    """Future slots, live if NESO answers, else the labelled cached fallback."""
    try:
        return NESOProvider(region_id=region_id, postcode=postcode).get_forecast()
    except PostcodeNotFound as exc:
        raise HTTPException(status_code=404, detail=f"No NESO region for postcode {postcode!r}") from exc
    except ForecastUnavailable as exc:  # NESO down and no cached forecast still covers now
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def load_generation_mix(region_id: Optional[int] = None, postcode: Optional[str] = None) -> Optional[dict]:
    """National: NESO /generation. Region or postcode: the current slot of its forecast."""
    return NESOProvider(region_id=region_id, postcode=postcode).get_generation_mix()

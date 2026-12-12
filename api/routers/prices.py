from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from camltc.providers import AgileProvider, PricesUnavailable

from ..schemas import PricesResponse

router = APIRouter(tags=["prices"])


def load_prices(region_id: int):
    return AgileProvider(region_id).get_prices()


def get_price_loader():
    return load_prices


def _iso(ts) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


@router.get("/prices", response_model=PricesResponse, response_model_by_alias=True)
def prices(
    region: int = Query(ge=1, le=14, description="NESO DNO region 1-14 (prices are regional; GB has no single price)"),
    load=Depends(get_price_loader),
) -> dict:
    """Octopus Agile half-hourly unit rates for the region, from now to the end of publication.

    Agile publishes the next day around 16:00 UK time; later slots are absent ("not yet published").
    """
    try:
        df = load(region)
    except PricesUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    a = df.attrs
    return {
        "region": a.get("region"),
        "source": a.get("source", "live"),
        "detail": a.get("detail"),
        "tariff": a.get("tariff"),
        "unit": a.get("unit", "p/kWh"),
        "label": a.get("label"),
        "published_until": _iso(df["to"].max()) if not df.empty else None,
        "slots": [{"from": _iso(r["from"]), "to": _iso(r["to"]), "price": float(r["price"])} for _, r in df.iterrows()],
    }

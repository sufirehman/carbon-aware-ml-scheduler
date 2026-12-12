"""The API answers the live web app's browser requests (CORS)."""
from fastapi.testclient import TestClient

from api.main import app

SITE = "https://carbon-aware-ml-scheduler.vercel.app"


def preflight(origin):
    return TestClient(app).options("/plan", headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                                     "Access-Control-Request-Headers": "content-type"})


def test_live_site_and_localhost_are_allowed():
    for origin in (SITE, "http://localhost:3000"):
        r = preflight(origin)
        assert r.status_code == 200
        assert r.headers["access-control-allow-origin"] == origin


def test_other_origins_are_not():
    assert "access-control-allow-origin" not in preflight("https://example.com").headers

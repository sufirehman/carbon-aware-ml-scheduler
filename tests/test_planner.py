import pandas as pd
import pytest
from conftest import NOW, make_forecast

from camltc.grid import cleanest_window, grid_summary
from camltc.planner import JobSpec, PlanError, plan_single_window

# Slot containing NOW is 11:00-11:30. Dirty now, clean from slot 4 (13:00).
VALUES = [300, 300, 300, 300, 100, 100, 100, 100, 250, 250, 250, 250]


def test_plan_picks_clean_window_and_measures_vs_run_now():
    df = make_forecast(VALUES)
    plan = plan_single_window(df, JobSpec(compute_hours=2, power_kw=1.0, urgency="low"), now=NOW)
    assert plan["best"]["start"] == "2026-12-11T13:00:00Z"
    assert plan["best"]["end"] == "2026-12-11T15:00:00Z"
    assert plan["best"]["avg_intensity"] == 100
    assert plan["run_now"]["start"] == "2026-12-11T11:10:00Z"  # starts now, not at the slot start
    assert plan["run_now"]["end"] == "2026-12-11T13:10:00Z"
    assert plan["run_now"]["avg_intensity"] == 300
    # 2h at 1 kW: 2 kWh. Run now 600 g, best 200 g.
    assert plan["run_now"]["emissions_g"] == 600
    assert plan["best"]["emissions_g"] == 200
    assert plan["savings_vs_run_now"] == {"emissions_g": 400, "pct": pytest.approx(66.7, abs=0.1)}
    assert plan["energy_basis"].startswith("estimated")


def test_deadline_excludes_slots_after_it():
    df = make_forecast(VALUES)
    deadline = pd.Timestamp("2026-12-11T13:30:00Z")  # clean slots mostly after this
    plan = plan_single_window(df, JobSpec(compute_hours=1, power_kw=1.0, deadline=deadline,
                                          urgency="low"), now=NOW)
    assert pd.Timestamp(plan["best"]["end"]) <= deadline


def test_deadline_too_close_is_an_error():
    df = make_forecast(VALUES)
    with pytest.raises(PlanError, match="deadline"):
        plan_single_window(df, JobSpec(compute_hours=3, power_kw=1.0,
                                       deadline=pd.Timestamp("2026-12-11T12:00:00Z")), now=NOW)


def test_job_longer_than_forecast_is_an_error():
    with pytest.raises(PlanError, match="horizon"):
        plan_single_window(make_forecast(VALUES), JobSpec(compute_hours=10, power_kw=1.0), now=NOW)


def test_never_recommends_a_dirtier_average_than_run_now():
    # Run now is clean but volatile; the scorer's std term must not push us to a dirtier window.
    df = make_forecast([50, 200, 120, 120, 120, 120])
    plan = plan_single_window(df, JobSpec(compute_hours=1, power_kw=1.0, urgency="low"), now=NOW)
    assert plan["best"]["avg_intensity"] <= plan["run_now"]["avg_intensity"]
    assert plan["savings_vs_run_now"]["pct"] >= 0


def test_cleanest_window_and_summary():
    df = make_forecast(VALUES)
    df.attrs.update(source="live", region="GB (national)")
    w = cleanest_window(df, 2, now=NOW)
    assert (w["start"], w["avg_intensity"]) == ("2026-12-11T13:00:00Z", 100)

    s = grid_summary(df, now=NOW)
    assert s["source"] == "live"
    assert s["current"] == {"from": "2026-12-11T11:00:00Z", "to": "2026-12-11T11:30:00Z",
                            "intensity": 300.0, "kind": "forecast"}
    assert len(s["slots"]) == len(VALUES)
    assert s["cleanest"]["12h"] is None  # only 6h of forecast here


def test_summary_drops_past_slots():
    df = make_forecast([100, 200, 300], start="2026-12-11T10:00:00Z")  # 10:00-11:30
    s = grid_summary(df, now=NOW)
    assert [x["from"] for x in s["slots"]] == ["2026-12-11T11:00:00Z"]

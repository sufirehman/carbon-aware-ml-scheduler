import random

import numpy as np
import pandas as pd
import pytest

from camltc import CarbonScheduler as PublicScheduler
from camltc.scheduler import CarbonScheduler, recommend_window, slots_for_duration

from conftest import NOW, make_forecast

SLOT = pd.Timedelta(minutes=30)


# ── No past windows are recommended ────────────────────────────────────────

def test_past_slots_are_never_recommended():
    # 6 hours of very clean *past* slots, then a dirtier future.
    past = make_forecast([20] * 12, start=NOW.floor("30min") - pd.Timedelta(hours=6))
    future = make_forecast([200, 180, 150, 120, 130, 160, 190, 210])
    df = pd.concat([past, future], ignore_index=True)

    best, worst, results = CarbonScheduler(df, now=NOW).find_optimal_window(60, "low")

    assert (results["end"] > NOW).all()
    assert (results["start"] >= NOW).all()
    assert best["start"] >= NOW
    assert best["avg_carbon"] > 20  # the clean past slots were not used


def test_delay_is_clipped_at_zero():
    df = make_forecast([100, 100, 100, 100])  # first slot began before NOW
    sched = CarbonScheduler(df, now=NOW)
    assert sched.df["hours_ahead"].min() == 0
    assert (sched.df["hours_ahead"] >= 0).all()
    _, _, results = sched.find_optimal_window(60, "high")
    assert (results["delay_hours"] >= 0).all()


def test_current_slot_is_run_now_and_starts_now():
    df = make_forecast([100, 100, 100, 100])
    run_now = CarbonScheduler(df, now=NOW).run_now_window(60)
    assert run_now["start"] == NOW
    assert run_now["delay_hours"] == 0


# ── Savings are calculated against running now ─────────────────────────────

def test_savings_are_vs_run_now_not_worst():
    # run now = 300, best window = 100, worst window = 400 later on
    values = [300, 300, 250, 100, 100, 250, 400, 400, 400, 400]
    df = make_forecast(values)

    plan = recommend_window(df, duration_minutes=60, urgency="low", now=NOW, use_rl=False)

    assert plan["run_now"]["avg_carbon"] == pytest.approx(300)
    assert plan["best"]["avg_carbon"] == pytest.approx(100)
    assert plan["saving_pct"] == pytest.approx((300 - 100) / 300 * 100)
    assert plan["saving_pct"] != pytest.approx((400 - 100) / 400 * 100)


def test_public_result_reports_savings_vs_run_now():
    values = [300, 300, 250, 100, 100, 250, 400, 400, 400, 400]
    df = make_forecast(values)
    result = PublicScheduler(duration_minutes=60, urgency="low", power_kw=1.0, strategy="heuristic") \
        .recommend_from_forecast(df, now=NOW)

    assert result.run_now_avg_carbon == pytest.approx(300)
    assert result.carbon_saving_pct == pytest.approx(66.7, abs=0.05)
    # (300 - 100) g/kWh * 1 kW * 1 h
    assert result.carbon_saving_grams == pytest.approx(200)
    assert result.signal == "average"


def test_running_now_is_zero_saving_when_now_is_best():
    df = make_forecast([50, 50, 200, 200, 200, 200])
    plan = recommend_window(df, 60, "high", now=NOW, use_rl=False)
    assert plan["best"]["start"] == plan["run_now"]["start"]
    assert plan["saving_pct"] == pytest.approx(0)


# ── Duration is rounded up to whole slots ──────────────────────────────────

@pytest.mark.parametrize("minutes, slots", [
    (1, 1), (30, 1), (31, 2), (45, 2), (60, 2), (61, 3), (75, 3), (90, 3), (240, 8),
])
def test_slots_for_duration_rounds_up(minutes, slots):
    assert slots_for_duration(minutes) == slots


@pytest.mark.parametrize("minutes, slots", [(30, 1), (45, 2), (75, 3)])
def test_window_covers_whole_job(minutes, slots):
    df = make_forecast([150] * 10, start=NOW.ceil("30min"))  # all slots in the future
    _, _, results = CarbonScheduler(df, now=NOW).find_optimal_window(minutes, "low")
    assert ((results["end"] - results["start"]) == slots * SLOT).all()
    assert (results["end"] - results["start"]).iloc[0] >= pd.Timedelta(minutes=minutes)


def test_single_slot_window_has_finite_score():
    df = make_forecast([150, 120, 90, 200], start=NOW.ceil("30min"))
    best, _, results = CarbonScheduler(df, now=NOW).find_optimal_window(30, "low")
    assert results["score"].notna().all()
    assert best["avg_carbon"] == pytest.approx(90)


# ── The last window is included ────────────────────────────────────────────

def test_last_window_is_considered_and_can_win():
    values = [300] * 8 + [50, 50]  # cleanest hour is the final two slots
    df = make_forecast(values, start=NOW.ceil("30min"))

    best, _, results = CarbonScheduler(df, now=NOW).find_optimal_window(60, "low")

    assert len(results) == len(values) - 2 + 1
    assert results["end"].iloc[-1] == df["to"].iloc[-1]
    assert best["end"] == df["to"].iloc[-1]
    assert best["avg_carbon"] == pytest.approx(50)


def test_job_as_long_as_forecast_has_one_window():
    df = make_forecast([100, 120, 140, 160], start=NOW.ceil("30min"))
    _, _, results = CarbonScheduler(df, now=NOW).find_optimal_window(120, "low")
    assert len(results) == 1


def test_job_longer_than_forecast_raises():
    df = make_forecast([100, 120], start=NOW.ceil("30min"))
    with pytest.raises(ValueError):
        CarbonScheduler(df, now=NOW).find_optimal_window(120, "low")


# ── RL path uses the job's real slot count ─────────────────────────────────

@pytest.mark.parametrize("minutes", [30, 90, 150])
def test_rl_window_matches_job_length(minutes):
    random.seed(0)
    np.random.seed(0)
    values = [300 if i % 6 < 3 else 60 for i in range(24)]  # volatile: std > threshold
    df = make_forecast(values, start=NOW.ceil("30min"))

    plan = recommend_window(df, minutes, "low", now=NOW, use_rl=True, rl_episodes=300)

    assert plan["strategy"] == "rl"
    best = plan["best"]
    assert best["end"] - best["start"] == slots_for_duration(minutes) * SLOT
    assert best["end"] <= df["to"].iloc[-1]

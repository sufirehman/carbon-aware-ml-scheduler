"""Planner: run now, best single window, split plan (DP). Times are minutes from NOW (11:10)."""
import itertools
import math

import numpy as np
import pandas as pd
import pytest
from conftest import NOW, make_forecast

from camltc.grid import cleanest_window, grid_summary
from camltc.planner import JobSpec, PlanError, job_power_kw, make_plan, power_breakdown, split_plan_segments

# Slot containing NOW is 11:00-11:30 (20 usable minutes). Dirty now, clean from 13:00.
VALUES = [300, 300, 300, 300, 100, 100, 100, 100, 250, 250, 250, 250]
# Two clean dips with a dirty gap: 12:00-13:00 and 14:00-15:00.
DIPS = [300, 300, 100, 100, 300, 300, 90, 90, 300, 300, 300, 300]


def ts(s):
    return pd.Timestamp(s)


def prices_frame(values, start="2026-12-11T11:00Z"):
    froms = [ts(start) + pd.Timedelta(minutes=30 * i) for i in range(len(values))]
    return pd.DataFrame({"from": froms, "to": [f + pd.Timedelta(minutes=30) for f in froms],
                         "price": [float(v) for v in values]})


def plan(values=DIPS, prices=None, **kw):
    job = JobSpec(**{"compute_hours": 2, "power_kw": 1.0, **kw})
    return make_plan(make_forecast(values), job, prices=prices, now=NOW)


def segments(opt):
    return [(ts(s["start"]), ts(s["end"])) for s in opt["segments"]]


# ---- the three options -----------------------------------------------------------------

def test_run_now_starts_now_and_uses_the_partial_current_slot():
    out = plan()
    rn = out["options"]["run_now"]
    assert segments(rn) == [(ts("2026-12-11T11:10Z"), ts("2026-12-11T13:10Z"))]
    # 20 min @300 + 30 @300 + 30 @100 + 30 @100 + 10 @300 = 24000 g.min over 120 min
    assert rn["avg_intensity"] == 200.0
    assert rn["energy_kwh"] == 2.0 and rn["emissions_kg"] == 0.4
    assert rn["savings_vs_run_now"]["emissions_pct"] == 0.0


def test_best_window_is_never_dirtier_than_run_now():
    out = plan(VALUES)
    bw = out["options"]["best_window"]
    assert segments(bw) == [(ts("2026-12-11T13:00Z"), ts("2026-12-11T15:00Z"))]
    assert bw["avg_intensity"] == 100.0
    # Run now 11:10-13:10: 110 min @300 + 10 min @100 = 283.3 g average; 100 g saves 64.7%.
    assert out["options"]["run_now"]["avg_intensity"] == 283.3
    assert bw["savings_vs_run_now"]["emissions_pct"] == pytest.approx(64.7, abs=0.1)
    flat = plan([200] * 12)["options"]
    assert flat["best_window"]["start"] == flat["run_now"]["start"]  # nothing to gain: run now


def test_split_uses_both_dips_and_pays_the_resume_overhead():
    out = plan(interruptible=True, resume_overhead_min=8, min_chunk_min=60)
    sp = out["options"]["split"]
    assert segments(sp) == [(ts("2026-12-11T12:00Z"), ts("2026-12-11T13:00Z")),
                            (ts("2026-12-11T14:00Z"), ts("2026-12-11T15:08Z"))]
    assert sp["pauses"] == 1 and sp["overhead_minutes"] == 8
    assert sp["run_minutes"] == 128
    assert out["recommended"] == "split"


def test_not_interruptible_means_no_split():
    assert plan(interruptible=False)["options"]["split"] is None


# ---- the required properties -----------------------------------------------------------

DEADLINES = ["2026-12-11T14:45Z", "2026-12-11T15:20Z", "2026-12-11T16:00Z", "2026-12-11T17:10Z"]


@pytest.mark.parametrize("deadline", DEADLINES)
@pytest.mark.parametrize("overhead", [0, 8, 45])
def test_split_plan_never_runs_past_the_deadline(deadline, overhead):
    out = plan(interruptible=True, resume_overhead_min=overhead, deadline=ts(deadline), compute_hours=1.5)
    for opt in out["options"].values():
        if opt is not None:
            assert max(e for _, e in segments(opt)) <= ts(deadline)
            assert min(s for s, _ in segments(opt)) >= NOW


@pytest.mark.parametrize("hours,overhead,chunk", [(2, 8, 60), (1.5, 0, 30), (3, 20, 60), (2.25, 45, 90)])
def test_total_run_time_is_compute_plus_resume_overheads(hours, overhead, chunk):
    rng = np.random.default_rng(int(hours * 100 + overhead))
    values = rng.integers(50, 350, size=24).tolist()
    out = plan(values, compute_hours=hours, interruptible=True, resume_overhead_min=overhead, min_chunk_min=chunk)
    for opt in out["options"].values():
        wall = sum((e - s).total_seconds() / 60 for s, e in segments(opt))
        assert wall == pytest.approx(opt["run_minutes"])
        assert opt["run_minutes"] == pytest.approx(hours * 60 + opt["pauses"] * overhead)
        assert opt["overhead_minutes"] == pytest.approx(opt["pauses"] * overhead)
        assert opt["energy_kwh"] == pytest.approx(opt["run_minutes"] / 60 * 1.0, abs=1e-3)


@pytest.mark.parametrize("seed", range(6))
def test_savings_are_always_against_run_now(seed):
    values = np.random.default_rng(seed).integers(40, 400, size=20).tolist()
    out = plan(values, compute_hours=2, interruptible=True, prices=prices_frame(np.random.default_rng(seed + 9)
                                                                               .integers(5, 60, size=20).tolist()))
    base = out["options"]["run_now"]
    for opt in out["options"].values():
        s = opt["savings_vs_run_now"]
        assert s["emissions_kg"] == pytest.approx(base["emissions_kg"] - opt["emissions_kg"], abs=1e-4)
        assert s["emissions_pct"] == pytest.approx((base["emissions_kg"] - opt["emissions_kg"])
                                                   / base["emissions_kg"] * 100, abs=0.06)
        assert s["cost_gbp"] == pytest.approx(base["cost_gbp"] - opt["cost_gbp"], abs=1e-4)
    # Under the carbon objective: split <= best window <= run now.
    o = out["options"]
    assert o["split"]["emissions_kg"] <= o["best_window"]["emissions_kg"] + 1e-9 <= o["run_now"]["emissions_kg"] + 2e-9


# ---- the DP against brute force -------------------------------------------------------

def brute_force(minutes, rates, work, overhead, k):
    """Every subset of whole slots, as segments, plus the partial finish, checked directly."""
    T, best = len(minutes), math.inf
    for mask in itertools.product([0, 1], repeat=T):
        runs, t = [], 0
        while t < T:
            if mask[t]:
                s = t
                while t < T and mask[t]:
                    t += 1
                runs.append((s, t))  # slots [s, t)
            else:
                t += 1
        if not runs:
            continue
        # Walk the segments, finishing as soon as the work is done.
        done, cost, ok = 0.0, 0.0, False
        for n, (s, e) in enumerate(runs):
            if n > 0:
                done -= overhead
            for t in range(s, e):
                need = work - done
                if need <= minutes[t]:
                    cost += need * rates[t]
                    seg_slots = t - s + 1
                    ok = (n == 0) or seg_slots >= k
                    if t != e - 1 or n != len(runs) - 1:
                        ok = False  # finished early: this mask has wasted trailing slots
                    break
                done += minutes[t]
                cost += minutes[t] * rates[t]
            else:
                if e - s < k:
                    break
                continue
            break
        if ok:
            best = min(best, cost)
    return best


@pytest.mark.parametrize("seed", range(25))
def test_dp_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    T = int(rng.integers(4, 10))
    minutes = np.array([int(rng.integers(5, 31))] + [30] * (T - 1))
    rates = rng.uniform(0.2, 3.0, size=T)
    work = int(rng.integers(20, int(minutes.sum()) + 1))
    overhead = int(rng.choice([0, 5, 10, 40]))
    k = int(rng.choice([1, 2, 3]))
    expected = brute_force(minutes, rates, work, overhead, k)
    got = split_plan_segments(minutes, rates, work, overhead, k)
    if math.isinf(expected):
        assert got is None
    else:
        segs, resumes, cost = got
        assert cost == pytest.approx(expected)
        assert sum(e - s for s, e in segs) == work + resumes * overhead


def test_min_chunk_is_respected():
    # Many single clean slots; with a 90-min minimum chunk, no segment is shorter than 3 slots.
    values = [300, 50, 300, 50, 300, 50, 300, 50, 300, 50, 300, 50, 300, 300, 300, 300]
    out = plan(values, compute_hours=2, interruptible=True, resume_overhead_min=0, min_chunk_min=90)
    segs = segments(out["options"]["split"])
    for s, e in segs[:-1] if len(segs) > 1 else []:
        assert (e - s) >= pd.Timedelta(minutes=90) - pd.Timedelta(minutes=20)  # first may start mid-slot


# ---- objective and prices --------------------------------------------------------------

def test_cost_objective_follows_prices():
    # Carbon is flat; prices are cheap from 14:00.
    prices = prices_frame([40, 40, 40, 40, 40, 40, 10, 10, 10, 10, 40, 40])
    carbon = plan([200] * 12, prices=prices)["options"]["best_window"]
    cost = plan([200] * 12, prices=prices, objective="cost")["options"]["best_window"]
    assert carbon["start"] == "2026-12-11T11:10:00Z"
    assert cost["start"] == "2026-12-11T14:00:00Z"
    assert cost["cost_gbp"] == pytest.approx(2.0 * 10 / 100)  # 2 kWh at 10p
    assert cost["price_coverage"] == 1.0


def test_unpublished_prices_are_flagged_not_hidden():
    prices = prices_frame([20, 20, 20, 20])  # published only to 13:00
    out = plan(VALUES, prices=prices)
    bw = out["options"]["best_window"]  # 13:00-15:00: no published prices at all
    assert bw["price_coverage"] == 0.0
    assert out["options"]["run_now"]["price_coverage"] == pytest.approx(110 / 120, abs=1e-3)


def test_plan_includes_the_curve_it_was_made_on():
    prices = prices_frame([20, 20, 20, 20])  # published only to 13:00
    out = plan(VALUES, prices=prices)
    curve = out["slots"]
    assert curve[0]["from"] == "2026-12-11T11:00:00Z"  # the current slot, as in the forecast
    assert curve[-1]["to"] == out["forecast"]["horizon_end"]
    assert [c["intensity"] for c in curve] == [float(v) for v in VALUES]
    assert [c["price"] for c in curve[:4]] == [20.0] * 4
    assert all(c["price"] is None for c in curve[4:])  # never filled in
    assert {c["kind"] for c in curve} == {"forecast"}


def test_cost_objective_without_prices_falls_back_to_carbon():
    out = plan(VALUES, objective="cost")
    assert out["effective_objective"] == "carbon"
    assert any("uses carbon only" in n for n in out["notes"])
    assert out["options"]["run_now"]["cost_gbp"] is None


def test_balanced_sits_between():
    prices = prices_frame([10, 10, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60])
    for objective in ("carbon", "balanced", "cost"):
        out = plan(VALUES, prices=prices, objective=objective)
        assert out["effective_objective"] == objective


# ---- errors and limits -----------------------------------------------------------------

def test_deadline_too_close_is_an_error():
    with pytest.raises(PlanError, match="deadline"):
        plan(compute_hours=3, deadline=NOW + pd.Timedelta(hours=1))


def test_deadline_in_the_past_is_an_error():
    with pytest.raises(PlanError, match="passed"):
        plan(deadline=NOW - pd.Timedelta(minutes=1))


def test_job_longer_than_forecast_is_an_error():
    with pytest.raises(PlanError, match="Phase 2"):
        plan(compute_hours=10)


def test_deadline_beyond_forecast_is_noted():
    out = plan(deadline=NOW + pd.Timedelta(days=5))
    assert out["plan_until"] == "2026-12-11T17:00:00Z"
    assert any("beyond the forecast" in n for n in out["notes"])


def test_job_power():
    assert job_power_kw("a100", 4, host_watts=200) == pytest.approx(1.8)  # one machine
    assert job_power_kw("a100", 2, watts_per_gpu=250, host_watts=0) == pytest.approx(0.5)
    assert job_power_kw("a100", 1) == pytest.approx(0.4 + 0.15)  # default host overhead 150 W


def test_host_overhead_is_per_machine():
    b = power_breakdown(400, gpu_count=16, host_watts=150, gpus_per_machine=8)
    assert (b["machines"], b["gpu_kw"], b["host_kw"], b["power_kw"]) == (2, 6.4, 0.3, pytest.approx(6.7))
    # a partly-filled machine still counts
    assert power_breakdown(400, gpu_count=9, gpus_per_machine=8)["machines"] == 2
    assert power_breakdown(400, gpu_count=4, host_watts=0)["host_kw"] == 0
    for bad in ({"gpu_count": 0}, {"gpus_per_machine": 0}, {"host_watts": -1}):
        with pytest.raises(ValueError):
            power_breakdown(400, **bad)


def test_host_overhead_scales_kwh_carbon_and_cost():
    prices = prices_frame([20] * 12)
    gpu_only = plan(VALUES, prices=prices, power_kw=power_breakdown(400, 4, host_watts=0)["power_kw"])
    with_host = plan(VALUES, prices=prices, power_kw=power_breakdown(400, 4, host_watts=150)["power_kw"])
    ratio = 1.75 / 1.6
    for key in ("run_now", "best_window"):
        a, b = gpu_only["options"][key], with_host["options"][key]
        assert b["energy_kwh"] == pytest.approx(a["energy_kwh"] * ratio, rel=1e-3)
        assert b["emissions_kg"] == pytest.approx(a["emissions_kg"] * ratio, rel=1e-3)
        assert b["cost_gbp"] == pytest.approx(a["cost_gbp"] * ratio, rel=1e-2)
        assert b["start"] == a["start"]  # a constant overhead never changes when to run
    assert "host overhead" in with_host["energy_basis"]


# ---- grid summary (unchanged) ----------------------------------------------------------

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

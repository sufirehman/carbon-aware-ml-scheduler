"""Job planner: run now, best single window, and split plans (dynamic programming).

Model (spec, "Deep dive: Planner"):
  - Time runs on NESO's half-hour slots. A slot is usable for the overlap of [from, to) with
    [now, limit), where limit = min(deadline, end of forecast). So the current slot and a
    deadline inside a slot count partially. Nothing ever runs after the deadline.
  - Run now: one segment from now for compute_hours.
  - Best single window: one segment of compute_hours starting now or at a slot boundary.
  - Split plan (interruptible jobs only): any set of segments. Every segment after the first
    is a resume and costs resume_overhead_min of run time (energy, no progress), so
    total run time = compute_hours + resumes x overhead. A segment spans at least
    ceil(min_chunk_min / 30) slots, except the first segment when it finishes the job. The
    last segment may end part-way through a slot.
  - Objective: carbon, cost or balanced. Each slot's intensity and price are divided by
    their run-now averages so the weights compare like with like. Slots without a published
    price use the mean published price for the objective, and costs say how much was
    estimated. With no prices at all, cost-weighted objectives fall back to carbon.
  - Savings are always measured against run now.
Energy is estimated from GPU rated power plus host overhead per machine, not measured.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd

from .grid import intensity_series
from .providers.cache import _utc
from .providers.neso import SIGNAL_LABEL, drop_past_slots
from .providers.octopus import align_prices

Objective = Literal["carbon", "balanced", "cost"]
OBJECTIVE_WEIGHTS = {"carbon": (1.0, 0.0), "balanced": (0.5, 0.5), "cost": (0.0, 1.0)}
SLOT_MINUTES = 30
ENERGY_BASIS = "estimated: GPU rated power + host overhead, not measured"
# Host overhead (CPU, RAM, fans/cooling, PSU losses) per machine, on top of the GPUs' rated
# power. A starting value the user can change, not a measurement.
DEFAULT_HOST_WATTS = 150.0
DEFAULT_GPUS_PER_MACHINE = 8
OPTION_LABELS = {"run_now": "Run now", "best_window": "Best single window", "split": "Split plan"}


class PlanError(ValueError):
    """The job cannot be planned on this forecast (too long, or the deadline is too close)."""


@dataclass
class JobSpec:
    compute_hours: float
    power_kw: float
    deadline: Optional[pd.Timestamp] = None
    interruptible: bool = False
    resume_overhead_min: float = 8.0
    min_chunk_min: float = 60.0
    objective: Objective = "carbon"


def _iso(ts) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------------------
# Slots
# ---------------------------------------------------------------------------------------

@dataclass
class _Slots:
    start: list            # usable start of each slot (Timestamp)
    minutes: np.ndarray    # usable minutes per slot (int)
    intensity: np.ndarray  # gCO2/kWh
    price: np.ndarray      # p/kWh, NaN where unpublished
    price_fill: np.ndarray  # price with NaN -> mean published (objective only)
    has_prices: bool

    def offsets(self) -> np.ndarray:
        """Minutes from now at the start of each slot (slots are contiguous)."""
        return np.concatenate([[0], np.cumsum(self.minutes)[:-1]])


def _slots(df: pd.DataFrame, prices: pd.Series, now: pd.Timestamp, limit: pd.Timestamp) -> _Slots:
    starts, minutes, keep = [], [], []
    for i, r in df.iterrows():
        s, e = max(r["from"], now), min(r["to"], limit)
        m = int(round((e - s).total_seconds() / 60))
        if m > 0:
            starts.append(s)
            minutes.append(m)
            keep.append(i)
    intensity = intensity_series(df).loc[keep].to_numpy(dtype=float)
    price = pd.Series(prices).loc[keep].to_numpy(dtype=float)
    has_prices = bool(np.isfinite(price).any())
    fill = np.where(np.isfinite(price), price, np.nanmean(price) if has_prices else 0.0)
    return _Slots(starts, np.array(minutes, dtype=int), intensity, price, fill, has_prices)


# ---------------------------------------------------------------------------------------
# Evaluating a plan (a list of (start_minute, end_minute) from now)
# ---------------------------------------------------------------------------------------

def _per_slot_minutes(slots: _Slots, segments: list[tuple[int, int]]) -> np.ndarray:
    off = slots.offsets()
    ends = off + slots.minutes
    used = np.zeros(len(slots.minutes))
    for a, b in segments:
        used += np.clip(np.minimum(ends, b) - np.maximum(off, a), 0, None)
    return used


def _evaluate(name: str, slots: _Slots, segments: list[tuple[int, int]], job: JobSpec,
              now: pd.Timestamp, pauses: int) -> dict:
    used = _per_slot_minutes(slots, segments)
    run_minutes = float(used.sum())
    kwh_per_min = job.power_kw / 60.0
    energy = run_minutes * kwh_per_min
    emissions_g = float((used * slots.intensity).sum() * kwh_per_min)
    priced = np.isfinite(slots.price)
    priced_minutes = float(used[priced].sum())
    cost = None
    if slots.has_prices:
        cost = float((used * slots.price_fill).sum() * kwh_per_min) / 100.0  # pence -> GBP
    to_ts = lambda m: now + pd.Timedelta(minutes=float(m))  # noqa: E731
    return {
        "option": name,
        "label": OPTION_LABELS[name],
        "segments": [{"start": _iso(to_ts(a)), "end": _iso(to_ts(b)), "minutes": round(b - a, 1)} for a, b in segments],
        "start": _iso(to_ts(segments[0][0])),
        "finish": _iso(to_ts(segments[-1][1])),
        "delay_hours": round(segments[0][0] / 60.0, 2),
        "run_minutes": round(run_minutes, 1),
        "pauses": pauses,
        "overhead_minutes": round(pauses * job.resume_overhead_min, 1),
        "energy_kwh": round(energy, 3),
        "avg_intensity": round(emissions_g / energy, 1) if energy else 0.0,
        "emissions_kg": round(emissions_g / 1000.0, 4),
        "cost_gbp": None if cost is None else round(cost, 4),
        "price_coverage": (None if not slots.has_prices
                           else round(priced_minutes / run_minutes, 3) if run_minutes else 1.0),
    }


def _score_rates(slots: _Slots, job: JobSpec, run_now_used: np.ndarray) -> tuple[np.ndarray, str]:
    """Per-minute objective rate for each slot, normalised by run-now averages."""
    wc, wp = OBJECTIVE_WEIGHTS[job.objective]
    effective = job.objective
    if wp and not slots.has_prices:
        wc, wp, effective = 1.0, 0.0, "carbon"
    total = run_now_used.sum()
    c_ref = float((run_now_used * slots.intensity).sum() / total) if total else 1.0
    p_ref = float((run_now_used * slots.price_fill).sum() / total) if total and slots.has_prices else 1.0
    c_ref = c_ref if c_ref > 0 else 1.0
    p_ref = p_ref if p_ref > 0 else 1.0
    return wc * slots.intensity / c_ref + wp * slots.price_fill / p_ref, effective


def _score(rates: np.ndarray, slots: _Slots, segments: list[tuple[int, int]]) -> float:
    return float((_per_slot_minutes(slots, segments) * rates).sum())


# ---------------------------------------------------------------------------------------
# Split plan: DP over slots
# ---------------------------------------------------------------------------------------

def split_plan_segments(minutes: np.ndarray, rates: np.ndarray, work: int, overhead: int,
                        min_chunk_slots: int) -> Optional[tuple[list[tuple[int, int]], int, float]]:
    """Cheapest way to do `work` minutes over slots of `minutes` length at per-minute `rates`.

    Each resume costs `overhead` minutes of run time; a segment spans >= min_chunk_slots slots
    unless it is the first segment and finishes the job. Returns (segments as (start, end)
    minutes from the first slot's start, resumes, objective) or None if infeasible.

    States per slot boundary: NS (not started), F_k (in the first segment, k slots so far,
    capped at K), R_k (in a resumed segment), P (paused). The work-done axis is vectorised;
    a resume subtracts the overhead from work done (same time cost as running without
    progress), so work done ranges over [-overhead, work).
    """
    T, K, ovh, W = len(minutes), max(1, int(min_chunk_slots)), int(overhead), int(work)
    if W <= 0 or T == 0:
        return None
    NS, P = 0, 1
    F = lambda k: 1 + k  # noqa: E731  (k = 1..K)
    R = lambda k: 1 + K + k  # noqa: E731
    S = 2 + 2 * K
    size = W + ovh  # index i <-> work done w = i - ovh, for w in [-ovh, W)
    INF = np.inf
    cur = np.full((S, size), INF)
    cur[NS, ovh] = 0.0
    parent = np.full((T, S, size), -1, dtype=np.int16)
    best = (INF, None)  # (cost, (t, prev_state, prev_index, resumed))
    idx = np.arange(size)

    def shift(arr, by):
        out = np.full(size, INF)
        if by >= 0:
            if by < size:
                out[by:] = arr[:size - by]
        else:
            out[:size + by] = arr[-by:]
        return out

    def relax(nxt, par, state, cand, prev):
        better = cand < nxt[state]
        nxt[state][better] = cand[better]
        par[state][better] = prev

    def finish(best, t, a, r, cand_from, prev, w_in_offset, allowed):
        """Finish the job in slot t (partial slot): returns the better of `best` and this."""
        if not allowed:
            return best
        w_in = idx - ovh + w_in_offset
        ok = np.isfinite(cand_from) & (w_in + a >= W) & (W - w_in >= 0)
        if not ok.any():
            return best
        costs = np.where(ok, cand_from + (W - w_in) * r, INF)
        i = int(np.argmin(costs))
        return (float(costs[i]), (t, prev, i, w_in_offset != 0)) if costs[i] < best[0] else best

    for t in range(T):
        a, r = int(minutes[t]), float(rates[t])
        nxt = np.full((S, size), INF)
        par = parent[t]
        run_cost = a * r
        # Not started: stay, or start the first segment (no overhead).
        relax(nxt, par, NS, cur[NS], NS)
        best = finish(best, t, a, r, cur[NS], NS, 0, True)
        relax(nxt, par, F(1), shift(cur[NS], a) + run_cost, NS)
        # First segment: continue (finishing is always allowed) or stop once >= K slots.
        for k in range(1, K + 1):
            best = finish(best, t, a, r, cur[F(k)], F(k), 0, True)
            relax(nxt, par, F(min(k + 1, K)), shift(cur[F(k)], a) + run_cost, F(k))
        relax(nxt, par, P, cur[F(K)], F(K))
        # Resumed segment: continue (finish only if the segment reaches K slots) or stop at K.
        for k in range(1, K + 1):
            nk = min(k + 1, K)
            best = finish(best, t, a, r, cur[R(k)], R(k), 0, nk >= K)
            relax(nxt, par, R(nk), shift(cur[R(k)], a) + run_cost, R(k))
        relax(nxt, par, P, cur[R(K)], R(K))
        # Paused: stay, or resume (overhead first).
        relax(nxt, par, P, cur[P], P)
        best = finish(best, t, a, r, cur[P], P, -ovh, K <= 1)
        relax(nxt, par, R(1), shift(cur[P], a - ovh) + run_cost, P)
        cur = nxt  # states at or beyond W were handled by finish()

    if best[1] is None:
        return None
    cost, (t_f, prev, i_prev, resumed_at_end) = best

    # Walk back: running[t] says whether slot t ran (fully, except the final slot).
    running = [False] * T
    resumes = 1 if resumed_at_end else 0
    w_in = i_prev - ovh + (-ovh if resumed_at_end else 0)
    final_minutes = W - w_in
    running[t_f] = True
    state, i = prev, i_prev
    for t in range(t_f - 1, -1, -1):
        p = int(parent[t][state][i])
        a = int(minutes[t])
        is_run_state = state != NS and state != P
        if is_run_state:
            running[t] = True
            if p == P:  # this slot resumed
                resumes += 1
                i = i - a + ovh
            else:
                i = i - a
        state = p

    # Segments in minutes from the first slot's start.
    off = np.concatenate([[0], np.cumsum(minutes)[:-1]])
    segments: list[list[int]] = []
    for t in range(t_f + 1):
        if not running[t]:
            continue
        s = int(off[t])
        e = int(off[t] + (final_minutes if t == t_f else minutes[t]))
        if segments and segments[-1][1] == s:
            segments[-1][1] = e
        else:
            segments.append([s, e])
    return [(s, e) for s, e in segments], resumes, cost


# ---------------------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------------------

def make_plan(df: pd.DataFrame, job: JobSpec, prices: Optional[pd.DataFrame] = None,
              now: Optional[pd.Timestamp] = None) -> dict:
    """Run now, best single window and (for interruptible jobs) a split plan, with savings vs run now.

    `prices` is a frame of half-hour prices (from, to, price in p/kWh), e.g. from AgileProvider;
    slots without a published price are matched as missing, never filled in for reporting.
    Raises PlanError when the job cannot be done in time on this forecast.
    """
    if job.compute_hours <= 0:
        raise PlanError("compute_hours must be positive")
    if job.power_kw <= 0:
        raise PlanError("power must be positive")
    now = _utc(now).floor("min")
    attrs = dict(df.attrs)
    usable = drop_past_slots(df, now)
    if usable.empty:
        raise PlanError("The forecast has no future slots")
    horizon_end = usable["to"].max()
    notes = []

    deadline = None
    limit = horizon_end
    if job.deadline is not None:
        deadline = _utc(job.deadline)
        if deadline <= now:
            raise PlanError("The deadline has already passed")
        if deadline < horizon_end:
            limit = deadline
        else:
            notes.append(f"The deadline is beyond the forecast (ends {_iso(horizon_end)}); "
                         "plans finish within the forecast. Beyond-forecast planning comes in Phase 2.")

    work = int(math.ceil(job.compute_hours * 60))
    slots = _slots(usable, align_prices(usable, prices), now, limit)
    available = int(slots.minutes.sum())
    if work > available:
        if deadline is not None and limit == deadline:
            raise PlanError(f"A {job.compute_hours:g}h job cannot finish before the deadline ({_iso(deadline)}), "
                            f"even starting now")
        raise PlanError(f"A {job.compute_hours:g}h job does not fit in the forecast (ends {_iso(horizon_end)}); "
                        "planning beyond the forecast comes in Phase 2")

    run_now_seg = [(0, work)]
    rates, effective = _score_rates(slots, job, _per_slot_minutes(slots, run_now_seg))
    if effective != job.objective:
        notes.append(f"No electricity prices for this region, so the {job.objective} objective uses carbon only.")

    # Best single window: start now or at a slot boundary, end by the limit.
    best_seg, best_score = run_now_seg, _score(rates, slots, run_now_seg)
    for start in slots.offsets()[1:]:
        start = int(start)
        if start + work > available:
            break
        seg = [(start, start + work)]
        sc = _score(rates, slots, seg)
        if sc < best_score - 1e-9:
            best_seg, best_score = seg, sc

    options = {
        "run_now": _evaluate("run_now", slots, run_now_seg, job, now, 0),
        "best_window": _evaluate("best_window", slots, best_seg, job, now, 0),
        "split": None,
    }
    if job.interruptible:
        overhead = int(round(job.resume_overhead_min))
        k = max(1, math.ceil(job.min_chunk_min / SLOT_MINUTES))
        found = split_plan_segments(slots.minutes, rates, work, overhead, k)
        if found is not None:
            segs, resumes, sc = found
            # The split search includes the single window; keep the window if it ties.
            if sc >= best_score - 1e-9:
                segs, resumes = best_seg, 0
            options["split"] = _evaluate("split", slots, segs, job, now, resumes)

    base = options["run_now"]
    for opt in options.values():
        if opt is None:
            continue
        opt["savings_vs_run_now"] = _savings(base, opt)
        opt["objective_score"] = round(_score(rates, slots, _segments_back(opt, now)), 3)

    ranked = [o for o in options.values() if o is not None]
    recommended = min(ranked, key=lambda o: (o["objective_score"], o["pauses"], o["delay_hours"]))["option"]

    return {
        "objective": job.objective,
        "effective_objective": effective,
        "recommended": recommended,
        "options": options,
        "compute_hours": job.compute_hours,
        "power_kw": job.power_kw,
        "interruptible": job.interruptible,
        "resume_overhead_min": job.resume_overhead_min,
        "min_chunk_min": job.min_chunk_min,
        "deadline": _iso(deadline) if deadline is not None else None,
        "plan_until": _iso(limit),
        "now": _iso(now),
        "energy_basis": ENERGY_BASIS,
        "notes": notes,
        "slots": _curve(usable, prices),
        "forecast": {
            "region": attrs.get("region"),
            "source": attrs.get("source"),
            "detail": attrs.get("detail"),
            "signal": attrs.get("signal", SIGNAL_LABEL),
            "horizon_end": _iso(horizon_end),
        },
    }


def _curve(usable: pd.DataFrame, prices: Optional[pd.DataFrame]) -> list[dict]:
    """The forecast the plan was made on, slot by slot (to the end of the forecast), with the
    published price where there is one (None otherwise, never filled in)."""
    intensity = intensity_series(usable)
    price = align_prices(usable, prices)
    has_actual = usable["actual"].notna() if "actual" in usable else pd.Series(False, index=usable.index)
    kind = np.where(has_actual, "actual", "forecast")
    out = []
    for (i, r), k in zip(usable.iterrows(), kind):
        v, p = intensity.loc[i], price.loc[i]
        out.append({"from": _iso(r["from"]), "to": _iso(r["to"]),
                    "intensity": None if pd.isna(v) else round(float(v), 1), "kind": str(k),
                    "price": None if pd.isna(p) else round(float(p), 2)})
    return out


def _segments_back(opt: dict, now: pd.Timestamp) -> list[tuple[float, float]]:
    return [((pd.Timestamp(s["start"]) - now).total_seconds() / 60, (pd.Timestamp(s["end"]) - now).total_seconds() / 60)
            for s in opt["segments"]]


def _savings(base: dict, opt: dict) -> dict:
    def pct(saved, ref):
        return round(saved / ref * 100, 1) if ref else 0.0

    saved_kg = base["emissions_kg"] - opt["emissions_kg"]
    out = {"emissions_kg": round(saved_kg, 4), "emissions_pct": pct(saved_kg, base["emissions_kg"]),
           "cost_gbp": None, "cost_pct": None}
    if base["cost_gbp"] is not None and opt["cost_gbp"] is not None:
        saved = base["cost_gbp"] - opt["cost_gbp"]
        out["cost_gbp"], out["cost_pct"] = round(saved, 4), pct(saved, base["cost_gbp"])
    return out


def power_breakdown(watts_per_gpu: float, gpu_count: int = 1, host_watts: float = DEFAULT_HOST_WATTS,
                    gpus_per_machine: int = DEFAULT_GPUS_PER_MACHINE) -> dict:
    """GPU power plus host overhead per machine, in kW.

    machines = ceil(gpu_count / gpus_per_machine); host_watts is per machine.
    """
    if gpu_count < 1 or gpus_per_machine < 1:
        raise ValueError("gpu_count and gpus_per_machine must be at least 1")
    if watts_per_gpu <= 0 or host_watts < 0:
        raise ValueError("watts_per_gpu must be positive and host_watts not negative")
    machines = math.ceil(gpu_count / gpus_per_machine)
    gpu_kw = watts_per_gpu * gpu_count / 1000.0
    host_kw = host_watts * machines / 1000.0
    return {"gpu_kw": gpu_kw, "host_kw": host_kw, "power_kw": gpu_kw + host_kw, "machines": machines,
            "host_watts": float(host_watts), "gpus_per_machine": gpus_per_machine}


def job_power_kw(gpu: str = "a100", gpu_count: int = 1, watts_per_gpu: Optional[float] = None,
                 host_watts: float = DEFAULT_HOST_WATTS, gpus_per_machine: int = DEFAULT_GPUS_PER_MACHINE) -> float:
    """Total job power: rated (or overridden) watts per accelerator x count, plus host overhead per machine."""
    from .hardware import library_watts

    watts = watts_per_gpu if watts_per_gpu is not None else library_watts(gpu)
    return power_breakdown(watts, gpu_count, host_watts, gpus_per_machine)["power_kw"]


def plan_job(compute_hours: float, gpu: str = "a100", gpu_count: int = 1, watts_per_gpu: Optional[float] = None,
             host_watts: float = DEFAULT_HOST_WATTS, gpus_per_machine: int = DEFAULT_GPUS_PER_MACHINE,
             deadline=None, interruptible: bool = False,
             resume_overhead_min: float = 8.0, min_chunk_min: float = 60.0, region_id: Optional[int] = None,
             postcode: Optional[str] = None, objective: Objective = "carbon") -> dict:
    """Fetch the NESO forecast (and Agile prices for a region) and plan the job.

    Power is the GPUs' rated (or overridden) watts plus `host_watts` per machine (CPU, RAM,
    cooling), with ceil(gpu_count / gpus_per_machine) machines. Set host_watts=0 to leave it out.

    >>> import camltc
    >>> plan = camltc.plan_job(compute_hours=14, gpu="a100", gpu_count=4, interruptible=True,
    ...                        deadline="2026-12-21T09:00Z", region_id=12)
    >>> plan["options"][plan["recommended"]]["segments"]
    """
    from .providers import AgileProvider, NESOProvider, PricesUnavailable

    df = NESOProvider(region_id=region_id, postcode=postcode).get_forecast()
    prices = None
    rid = region_id or df.attrs.get("region_id")
    if rid:
        try:
            prices = AgileProvider(int(rid)).get_prices()
        except PricesUnavailable:
            prices = None
    job = JobSpec(
        compute_hours=compute_hours,
        power_kw=job_power_kw(gpu, gpu_count, watts_per_gpu, host_watts, gpus_per_machine),
        deadline=pd.Timestamp(deadline) if deadline is not None else None,
        interruptible=interruptible,
        resume_overhead_min=resume_overhead_min,
        min_chunk_min=min_chunk_min,
        objective=objective,
    )
    return make_plan(df, job, prices=prices)

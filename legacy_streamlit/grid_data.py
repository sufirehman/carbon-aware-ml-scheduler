"""Streamlit-side data loading: st.cache_data on top of the camltc NESO provider.

Only successful live fetches are cached by Streamlit; when the API is down the
provider's fallback (last good fetch, or the bundled snapshot) is used and labelled
"cached".
"""
import inspect

import pandas as pd
import streamlit as st

from camltc.providers import REGIONS, SIGNAL_LABEL, ForecastUnavailable, NESOProvider, PostcodeNotFound, drop_past_slots
from camltc.rl_agent import RLScheduler
from camltc.scheduler import CarbonScheduler, recommend_window

CACHE_TTL = 1800
RL_DEFAULT_EPISODES = inspect.signature(RLScheduler).parameters["episodes"].default

__all__ = [
    "CACHE_TTL", "REGIONS", "RL_DEFAULT_EPISODES", "SIGNAL_LABEL", "PostcodeNotFound",
    "load_forecast", "load_generation_mix", "live_comparison", "region_selector", "source_note",
]


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def _fetch_live(region_id, postcode):
    df = NESOProvider(region_id=region_id, postcode=postcode).fetch_live()
    return df, dict(df.attrs)


def load_forecast(region_id=None, postcode=None):
    """(df, meta) with past slots removed. meta: source, detail, region, signal."""
    try:
        df, meta = _fetch_live(region_id, postcode)
        df = df.copy()
    except PostcodeNotFound:
        raise
    except Exception as exc:
        try:
            df = NESOProvider(region_id=region_id, postcode=postcode).fallback(reason=str(exc))
        except ForecastUnavailable as unavailable:
            st.error(str(unavailable))
            st.stop()
        meta = dict(df.attrs)
    df = drop_past_slots(df)
    df.attrs.update(meta)
    df["carbon"] = pd.to_numeric(df["actual"], errors="coerce").fillna(
        pd.to_numeric(df["forecast"], errors="coerce")).astype(float)
    return df, meta


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_generation_mix():
    return NESOProvider().get_generation_mix()


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def live_comparison(duration_minutes=60, urgency="medium"):
    """Run now vs heuristic vs RL on the current national forecast, for the landing page."""
    df, meta = load_forecast()
    plan = recommend_window(df, duration_minutes, urgency, use_rl=False)
    sched = CarbonScheduler(df)
    try:
        rl_avg = float(sched.rl_window(duration_minutes)["avg_carbon"])
    except Exception:
        rl_avg = None
    run_now = float(plan["run_now"]["avg_carbon"])
    return {
        "run_now_avg": run_now,
        "heuristic_avg": float(plan["best"]["avg_carbon"]),
        "heuristic_saving": plan["saving_pct"],
        "rl_avg": rl_avg,
        "rl_saving": None if rl_avg is None or run_now == 0 else (run_now - rl_avg) / run_now * 100,
        "best_start": plan["best"]["start"],
        "volatility": plan["volatility"],
        "meta": meta,
    }


def region_selector(key):
    """Sidebar region picker. Returns (region_id, postcode)."""
    options = [None] + list(REGIONS) + ["postcode"]

    def fmt(v):
        if v is None:
            return "GB (national)"
        if v == "postcode":
            return "By postcode…"
        return f"{v:>2} · {REGIONS[v]}"

    choice = st.selectbox("UK Region", options, format_func=fmt, key=f"{key}_region",
                          help="NESO regional forecasts for the 14 DNO regions, or look up an outward postcode")
    if choice == "postcode":
        pc = st.text_input("Outward postcode", placeholder="e.g. RG10", key=f"{key}_postcode").strip()
        return None, (pc or None)
    return choice, None


def source_note(meta):
    """Short label: signal, region and live/cached state."""
    return f"{meta.get('signal', SIGNAL_LABEL)} · {meta.get('region', '')} · {meta.get('detail', '')}"

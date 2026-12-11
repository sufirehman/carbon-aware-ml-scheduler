from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

SLOT_MINUTES = 30
# Grid volatility (std of gCO2/kWh over the horizon) above which the RL agent is tried.
VOLATILITY_THRESHOLD = 30.0
URGENCY_FACTORS = {"low": 0.1, "medium": 0.5, "high": 1.5}


def slots_for_duration(duration_minutes: float) -> int:
    """Number of 30-min slots a job occupies, rounded up (75 min -> 3 slots)."""
    return max(1, math.ceil(duration_minutes / SLOT_MINUTES))


def _utc_now(now=None) -> pd.Timestamp:
    if now is None:
        return pd.Timestamp.now(tz="UTC")
    now = pd.Timestamp(now)
    return now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")


class CarbonScheduler:
    def __init__(self, forecast_df: pd.DataFrame, now: Optional[pd.Timestamp] = None):
        self.now = _utc_now(now)

        df = forecast_df.copy()
        df["from"] = pd.to_datetime(df["from"], utc=True)
        df["to"] = pd.to_datetime(df["to"], utc=True)

        # Never schedule into a slot that has already finished.
        df = df[df["to"] > self.now].sort_values("from").reset_index(drop=True)

        actual = df["actual"] if "actual" in df else pd.Series(np.nan, index=df.index)
        df["carbon"] = pd.to_numeric(actual, errors="coerce").fillna(
            pd.to_numeric(df["forecast"], errors="coerce"))

        # Delay is never negative: the current slot means "start now".
        df["hours_ahead"] = ((df["from"] - self.now).dt.total_seconds() / 3600).clip(lower=0)
        self.df = df

    def _window_row(self, i: int, window_size: int, urgency: str) -> dict:
        window = self.df.iloc[i:i + window_size]
        avg_carbon = float(window["carbon"].mean())
        std_carbon = float(window["carbon"].std()) if window_size > 1 else 0.0
        if math.isnan(std_carbon):
            std_carbon = 0.0
        delay_hours = float(window["hours_ahead"].iloc[0])
        score = avg_carbon + 0.2 * std_carbon + self._urgency_penalty(delay_hours, urgency)
        return {
            # A window in the current slot starts now, not at the slot's (past) start.
            "start": max(window["from"].iloc[0], self.now),
            "end": window["to"].iloc[-1],
            "score": score,
            "avg_carbon": avg_carbon,
            "delay_hours": delay_hours,
        }

    def find_optimal_window(self, duration_minutes=60, urgency="medium"):
        """Score every contiguous window that fits, the last one included.

        Returns (best, worst, results_df). results_df.iloc[0] is the "run now" window,
        which is the baseline for any savings figure.
        """
        window_size = slots_for_duration(duration_minutes)
        n_windows = len(self.df) - window_size + 1
        if n_windows <= 0:
            raise ValueError("No valid scheduling windows found.")

        results_df = pd.DataFrame(
            [self._window_row(i, window_size, urgency) for i in range(n_windows)]
        )
        best = results_df.loc[results_df["score"].idxmin()]
        worst = results_df.loc[results_df["score"].idxmax()]
        return best, worst, results_df

    def run_now_window(self, duration_minutes=60, urgency="medium") -> pd.Series:
        """The window that starts immediately: the savings baseline."""
        window_size = slots_for_duration(duration_minutes)
        if len(self.df) < window_size:
            raise ValueError("No valid scheduling windows found.")
        return pd.Series(self._window_row(0, window_size, urgency))

    def rl_window(self, duration_minutes=60, episodes: Optional[int] = None) -> pd.Series:
        """Window starting at the RL agent's chosen slot, sized to the job's real slot count."""
        from .rl_agent import RLScheduler

        window_size = slots_for_duration(duration_minutes)
        if len(self.df) < window_size:
            raise ValueError("No valid scheduling windows found.")
        carbon = self.df["carbon"].to_numpy(dtype=float)
        kwargs = {} if episodes is None else {"episodes": episodes}
        idx = RLScheduler(carbon, **kwargs).train()
        idx = int(min(max(idx, 0), len(self.df) - window_size))  # the whole job must fit
        return pd.Series(self._window_row(idx, window_size, "low"))

    def _urgency_penalty(self, delay_hours, urgency):
        factor = URGENCY_FACTORS.get(urgency, URGENCY_FACTORS["high"])
        return factor * max(float(delay_hours), 0.0)


def recommend_window(forecast_df: pd.DataFrame, duration_minutes=60, urgency="medium",
                     now: Optional[pd.Timestamp] = None, use_rl: bool = True,
                     rl_episodes: Optional[int] = None) -> dict:
    """Pick a window and measure it against running now.

    Returns a dict with: best, run_now, worst (pd.Series), all_windows (DataFrame),
    strategy ("rl" | "heuristic"), volatility, saving_pct (vs run now), schedule (the
    filtered forecast the decision was made on).
    """
    sched = CarbonScheduler(forecast_df, now=now)
    best, worst, all_windows = sched.find_optimal_window(duration_minutes, urgency)
    run_now = all_windows.iloc[0]

    carbon = sched.df["carbon"].dropna().to_numpy()
    volatility = float(np.std(carbon)) if len(carbon) else 0.0
    strategy = "heuristic"
    if use_rl and len(carbon) >= 4 and volatility > VOLATILITY_THRESHOLD:
        try:
            best = sched.rl_window(duration_minutes, episodes=rl_episodes)
            strategy = "rl"
        except Exception:
            pass  # fall back to the heuristic window

    baseline = float(run_now["avg_carbon"])
    saving_pct = 0.0 if baseline == 0 else (baseline - float(best["avg_carbon"])) / baseline * 100
    return {
        "best": best,
        "run_now": run_now,
        "worst": worst,
        "all_windows": all_windows,
        "strategy": strategy,
        "volatility": volatility,
        "saving_pct": saving_pct,
        "schedule": sched.df,
    }

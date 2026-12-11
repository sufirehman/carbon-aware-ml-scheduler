"""Hardware power profiles for estimating job energy.

Values are nominal board power (TDP) of the accelerator only, not measured draw.
Measured power (NVML / CodeCarbon) replaces this in Phase 3.
"""
from __future__ import annotations

from typing import Dict, Tuple

# key -> (label, power in kW)
HARDWARE_PROFILES: Dict[str, Tuple[str, float]] = {
    "cpu": ("CPU workstation · 65 W", 0.065),
    "t4": ("1× NVIDIA T4 · 70 W", 0.070),
    "l4": ("1× NVIDIA L4 · 72 W", 0.072),
    "rtx4090": ("1× RTX 4090 · 450 W", 0.450),
    "a100": ("1× NVIDIA A100 SXM · 400 W", 0.400),
    "h100": ("1× NVIDIA H100 SXM · 700 W", 0.700),
    "8xa100": ("8× NVIDIA A100 SXM · 3.2 kW", 3.200),
}

DEFAULT_PROFILE = "a100"


def power_kw(profile: str) -> float:
    return HARDWARE_PROFILES[profile][1]


def energy_kwh(profile: str, duration_minutes: float) -> float:
    """Energy for a job running at nominal power for its whole duration."""
    return power_kw(profile) * duration_minutes / 60.0


def emissions_g(energy: float, intensity_g_per_kwh: float) -> float:
    return energy * intensity_g_per_kwh

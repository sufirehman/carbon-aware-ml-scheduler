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


# The hardware library behind GET /hardware and the Plan form: one accelerator each, with the
# vendor-rated board power (TDP / max board power from the spec sheet), not measured draw.
# The database table is seeded from this list by migrations (api/migrations/versions/0004_*, 0005_*);
# tests/test_hardware.py fails if the two drift. Change it with a new migration.
# (key, label, vendor, kind, rated watts)
HARDWARE_LIBRARY: Tuple[Tuple[str, str, str, str, float], ...] = (
    ("t4", "NVIDIA T4", "NVIDIA", "gpu", 70.0),
    ("l4", "NVIDIA L4", "NVIDIA", "gpu", 72.0),
    ("a10", "NVIDIA A10", "NVIDIA", "gpu", 150.0),
    ("v100-pcie", "NVIDIA V100 PCIe", "NVIDIA", "gpu", 250.0),
    ("v100-sxm2", "NVIDIA V100 SXM2", "NVIDIA", "gpu", 300.0),
    ("l40", "NVIDIA L40", "NVIDIA", "gpu", 300.0),
    ("l40s", "NVIDIA L40S", "NVIDIA", "gpu", 350.0),
    ("a100-pcie-80gb", "NVIDIA A100 PCIe 80GB", "NVIDIA", "gpu", 300.0),
    ("a100", "NVIDIA A100 SXM", "NVIDIA", "gpu", 400.0),
    ("h100-pcie", "NVIDIA H100 PCIe", "NVIDIA", "gpu", 350.0),
    ("h100", "NVIDIA H100 SXM", "NVIDIA", "gpu", 700.0),
    ("h200", "NVIDIA H200 SXM", "NVIDIA", "gpu", 700.0),
    ("rtx3090", "NVIDIA RTX 3090", "NVIDIA", "gpu", 350.0),
    ("rtx4090", "NVIDIA RTX 4090", "NVIDIA", "gpu", 450.0),
    # Consumer GeForce cards (migration 0005): NVIDIA spec pages, Total Graphics Power.
    ("rtx3060-12gb", "NVIDIA RTX 3060 12GB", "NVIDIA", "gpu", 170.0),
    ("rtx4060ti-16gb", "NVIDIA RTX 4060 Ti 16GB", "NVIDIA", "gpu", 165.0),
    ("rtx4080-super", "NVIDIA RTX 4080 SUPER", "NVIDIA", "gpu", 320.0),
    ("rtx5080", "NVIDIA RTX 5080", "NVIDIA", "gpu", 360.0),
    ("rtx5090", "NVIDIA RTX 5090", "NVIDIA", "gpu", 575.0),
    ("rtx-a6000", "NVIDIA RTX A6000", "NVIDIA", "gpu", 300.0),
    ("rtx6000-ada", "NVIDIA RTX 6000 Ada", "NVIDIA", "gpu", 300.0),
    ("mi250x", "AMD Instinct MI250X", "AMD", "gpu", 560.0),
    ("mi300x", "AMD Instinct MI300X", "AMD", "gpu", 750.0),
    ("cpu", "CPU workstation", "generic", "cpu", 65.0),
)

LIBRARY_BASIS = "vendor-rated board power (spec sheet), not measured draw"


def library_watts(key: str) -> float:
    """Rated watts for a library key. KeyError if unknown."""
    for k, _label, _vendor, _kind, watts in HARDWARE_LIBRARY:
        if k == key:
            return watts
    raise KeyError(key)


def power_kw(profile: str) -> float:
    return HARDWARE_PROFILES[profile][1]


def energy_kwh(profile: str, duration_minutes: float) -> float:
    """Energy for a job running at nominal power for its whole duration."""
    return power_kw(profile) * duration_minutes / 60.0


def emissions_g(energy: float, intensity_g_per_kwh: float) -> float:
    return energy * intensity_g_per_kwh

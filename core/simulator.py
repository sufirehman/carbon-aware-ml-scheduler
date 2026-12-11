from camltc.hardware import HARDWARE_PROFILES


class MLTrainingSimulator:
    """Energy/emissions arithmetic for a job of known duration on a hardware profile.

    Power is nominal board power (see camltc.hardware), not measured draw.
    """

    def __init__(self, profile="cpu"):
        self.profile = profile
        self.power_kw = HARDWARE_PROFILES[profile][1]

    def simulate_training(self, duration_minutes=10):
        """Runtime in seconds for a job of the given duration (no fake sleep)."""
        return duration_minutes * 60

    def estimate_energy_kwh(self, runtime_seconds):
        return self.power_kw * runtime_seconds / 3600

    def calculate_emissions(self, energy_kwh, carbon_intensity):
        return energy_kwh * carbon_intensity

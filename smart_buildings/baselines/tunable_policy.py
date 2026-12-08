"""Metadata-driven PID policy with global parameters for simulation search."""

import numpy as np

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy


class TunablePolicy(PIDWaterResetPolicy):
    """Retain the reference controller at defaults; tune across buildings."""

    name = "transfer"
    PARAMETER_RANGES = {
        "kp": (0.25, 0.8),
        "zone_damper_full_k": (1.0, 3.0),
        "reheat_full_k": (1.0, 3.0),
        "water_reset_full_k": (2.0, 6.0),
        "water_effort_quantile": (0.0, 0.5),
        "tail_weight": (0.0, 0.75),
    }

    def __init__(self, building_meta_data, action_spec, parameters=None):
        settings = dict(parameters or {})
        unknown = settings.keys() - self.PARAMETER_RANGES.keys()
        if unknown:
            raise ValueError(f"Unknown policy parameters: {sorted(unknown)}")
        for key, value in settings.items():
            low, high = self.PARAMETER_RANGES[key]
            if not np.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{key} must be in [{low}, {high}], got {value}")

        super().__init__(
            building_meta_data,
            action_spec,
            kp=settings.get("kp", 0.5),
            zone_damper_full_k=settings.get("zone_damper_full_k", 2.0),
        )
        self.REHEAT_FULL_K = settings.get("reheat_full_k", 2.0)
        self.RESET_FULL_K = settings.get("water_reset_full_k", 4.0)
        self.RESET_EFFORT_QUANTILE = settings.get("water_effort_quantile", 0.25)
        self.tail_weight = settings.get("tail_weight", 0.0)

    def reset(self):
        super().reset()
        self._water_integral = 0.0

    def _ahu_error(self, obs, ctrl, low, high):
        mean_error = super()._ahu_error(obs, ctrl, low, high)
        if self.tail_weight == 0.0:
            return mean_error
        errors = np.asarray([
            self._deadband_error(self._denormalize_zone_temp(obs[idx]), low, high)
            for idx in ctrl["zone_obs_indices"]
        ])
        heating = np.sort(np.maximum(errors, 0.0))[-2:].mean()
        cooling = np.sort(np.maximum(-errors, 0.0))[-2:].mean()
        tail_error = heating if heating >= cooling else -cooling
        return float((1.0 - self.tail_weight) * mean_error + self.tail_weight * tail_error)

"""Deployable thermal-model MPC supervisor around the frozen PID reference."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from smart_buildings.baselines.frozen_pid_kp035 import TransferPolicy as FrozenPID
from smart_buildings.thermal.features import BuildingAdapter
from smart_buildings.thermal.model import AdaptiveThermalModel, ThermalModel, with_time_context
from smart_buildings.thermal.planner import CandidatePlanner, copy_action


class MPCPolicy:
    name = "thermal_mpc"

    def __init__(self, building_meta_data, action_spec, model_path=None, model=None,
                 adaptive=False, adaptation_forgetting=0.995, adaptation_prior_variance=4.0,
                 adaptation_correction_limit=0.75, adaptation_min_samples=8,
                 adaptation_confidence_gate=False, adaptation_error_decay=0.98,
                 adaptation_error_ratio=1.0, adaptation_gate_min_samples=32, **planner_config):
        self.metadata = building_meta_data
        self.adapter = BuildingAdapter(building_meta_data, action_spec)
        self.baseline = FrozenPID(building_meta_data, action_spec)
        if model is None:
            if model_path is None:
                raise ValueError("MPCPolicy needs a fitted model or model_path")
            model = ThermalModel.load(Path(model_path))
        self.model = (AdaptiveThermalModel(model, forgetting=adaptation_forgetting,
                                          prior_variance=adaptation_prior_variance,
                                          correction_limit=adaptation_correction_limit,
                                          min_samples=adaptation_min_samples,
                                          confidence_gate=adaptation_confidence_gate,
                                          error_decay=adaptation_error_decay,
                                          error_ratio=adaptation_error_ratio,
                                          gate_min_samples=adaptation_gate_min_samples)
                      if adaptive else model)
        self.planner = CandidatePlanner(**planner_config)
        self.reset()

    def reset(self):
        self.baseline.reset()
        self.previous_obs = None
        self.previous_action = None
        self.older_obs = None
        self.older_action = None
        if isinstance(self.model, AdaptiveThermalModel):
            self.model.reset()
        self.diagnostics = {"steps": 0, "fallbacks": 0, "selected_modes": {}, "last_error": None}

    def get_action(self, obs):
        # This is deliberately the only call that advances the real PID state.
        baseline = self.adapter.validate_action(self.baseline.get_action(obs))
        info = {"mode": "baseline"}
        if isinstance(self.model, AdaptiveThermalModel) and self.older_obs is not None:
            # At t, T_obs[t] reveals the effect of action[t-2]. action[t-1]
            # is still pending and must never be used as this update's label.
            try:
                aligned = with_time_context(self.adapter, self.previous_obs, self.older_obs)
                self.model.observe(self.adapter, aligned, self.older_obs, self.older_action, obs)
            except (ValueError, ArithmeticError, FloatingPointError) as error:
                self.diagnostics["fallbacks"] += 1
                self.diagnostics["last_error"] = f"adaptation {type(error).__name__}: {error}"
        if self.previous_obs is None or self.planner.correction_scale == 0:
            action = copy_action(baseline)
        else:
            try:
                action, info = self.planner.choose(self.model, self.adapter, obs,
                                                 self.previous_obs, self.previous_action,
                                                 baseline, self.metadata)
                action = self.adapter.validate_action(action)
            except (ValueError, ArithmeticError, FloatingPointError) as error:
                self.diagnostics["fallbacks"] += 1
                self.diagnostics["last_error"] = f"{type(error).__name__}: {error}"
                action = copy_action(baseline)
                info = {"mode": "baseline"}
        mode = info["mode"]
        counts = self.diagnostics["selected_modes"]
        counts[mode] = counts.get(mode, 0) + 1
        self.diagnostics["steps"] += 1
        if isinstance(self.model, AdaptiveThermalModel):
            self.diagnostics["adaptation_updates"] = self.model.updates
            self.diagnostics["last_prior_mae_kelvin"] = self.model.last_mae_before
            self.diagnostics["last_adapted_mae_kelvin"] = self.model.last_mae_after
            if self.model.confidence_gate:
                self.diagnostics["trusted_adaptive_zones"] = int(self.model.trusted_zones().sum())
        self.older_obs, self.older_action = self.previous_obs, self.previous_action
        self.previous_obs = np.array(obs, copy=True)
        self.previous_action = copy_action(action)
        return action

"""Low-I/O evaluation diagnostics; never changes actions or recomputes reward."""

from collections import deque

import numpy as np

from smart_buildings.collect_rollouts import COMPONENT_NAMES, RewardCapture


class EpisodeTelemetry:
    """Aggregate the real reward response and already-revealed policy errors.

    Prediction errors are zone-mean, one-step snapshots emitted by the policy
    when delayed ground truth arrives. They are not multi-step forecast scores.
    A repeated adaptation counter is ignored so stale snapshots are not counted.
    """

    def __init__(self, env, rolling_window=288):
        reward_function = getattr(env, "reward_function", None)
        self.capture = (RewardCapture(reward_function)
                        if callable(getattr(reward_function, "compute_reward", None)) else None)
        self.component_sum = np.zeros(3)
        self.weighted_sum = np.zeros(3)
        self.reward_samples = self.weighted_samples = 0
        self.reconstruction_error_sum = self.reconstruction_error_max = 0.0
        self.previous_action = None
        self.intervals = self.continuous_values = self.discrete_values = 0
        self.continuous_variation = self.continuous_max_change = 0.0
        self.discrete_switches = 0
        self.last_update = 0
        self.error_samples = 0
        self.error_sum = np.zeros(2)
        self.rolling_errors = deque(maxlen=rolling_window)

    def __enter__(self):
        if self.capture is not None:
            self.capture.__enter__()
        return self

    def __exit__(self, *exc):
        if self.capture is not None:
            self.capture.__exit__(*exc)

    def before_step(self, action, diagnostics=None):
        if self.previous_action is not None:
            change = np.abs(action["continuous_action"] - self.previous_action["continuous_action"])
            self.continuous_variation += float(change.sum())
            self.continuous_values += change.size
            if change.size:
                self.continuous_max_change = max(self.continuous_max_change, float(change.max()))
            switches = action["discrete_action"] != self.previous_action["discrete_action"]
            self.discrete_switches += int(switches.sum())
            self.discrete_values += switches.size
            self.intervals += 1
        self.previous_action = {name: np.array(values, copy=True) for name, values in action.items()}
        if isinstance(diagnostics, dict):
            update = diagnostics.get("adaptation_updates", 0)
            pair = (diagnostics.get("last_prior_mae_kelvin"),
                    diagnostics.get("last_adapted_mae_kelvin"))
            if (isinstance(update, (int, float)) and update > self.last_update
                    and all(isinstance(value, (int, float)) and np.isfinite(value) for value in pair)):
                errors = np.asarray(pair, dtype=float)
                self.error_samples += 1
                self.error_sum += errors
                self.rolling_errors.append(errors)
                self.last_update = update
        if self.capture is not None:
            self.capture.begin_step()

    def after_step(self, reward):
        if self.capture is None:
            return
        components = self.capture.components()
        self.component_sum += components
        self.reward_samples += 1
        response = self.capture.response
        weights = [getattr(response, name, None) for name in
                   ("productivity_weight", "energy_cost_weight", "carbon_emission_weight")]
        if all(isinstance(value, (int, float)) and np.isfinite(value) for value in weights):
            weights = np.asarray(weights, dtype=float)
            if np.sum(weights) > 0:
                weighted = components * weights / weights.sum()
                self.weighted_sum += weighted
                self.weighted_samples += 1
                error = abs(float(reward) + float(weighted.sum()))
                self.reconstruction_error_sum += error
                self.reconstruction_error_max = max(self.reconstruction_error_max, error)

    def summary(self):
        reward = {
            "available": self.capture is not None,
            "samples": self.reward_samples,
            "normalized_component_totals": dict(zip(COMPONENT_NAMES, self.component_sum.tolist()))
                if self.reward_samples else None,
            "normalized_component_means": dict(zip(COMPONENT_NAMES,
                (self.component_sum / self.reward_samples).tolist())) if self.reward_samples else None,
            "weighted_samples": self.weighted_samples,
            "weighted_penalty_totals": dict(zip(COMPONENT_NAMES, self.weighted_sum.tolist()))
                if self.weighted_samples else None,
            "reconstructed_reward_total": -float(self.weighted_sum.sum())
                if self.weighted_samples else None,
            "reward_reconstruction_mean_absolute_error": self.reconstruction_error_sum / self.weighted_samples
                if self.weighted_samples else None,
            "reward_reconstruction_max_absolute_error": self.reconstruction_error_max
                if self.weighted_samples else None,
        }
        if self.capture is None:
            reward["unavailable_reason"] = "Environment has no reward_function.compute_reward"
        errors = {
            "available": self.error_samples > 0,
            "samples": self.error_samples,
            "aggregation": "time mean of causal one-step zone-mean MAE snapshots; unique adaptation updates",
            "rolling_sample_window": self.rolling_errors.maxlen,
            "prior_mae_sum_kelvin": float(self.error_sum[0]),
            "adapted_mae_sum_kelvin": float(self.error_sum[1]),
            "episode_mean_prior_mae_kelvin": float(self.error_sum[0] / self.error_samples)
                if self.error_samples else None,
            "episode_mean_adapted_mae_kelvin": float(self.error_sum[1] / self.error_samples)
                if self.error_samples else None,
            "rolling_mean_prior_mae_kelvin": float(np.mean(self.rolling_errors, axis=0)[0])
                if self.rolling_errors else None,
            "rolling_mean_adapted_mae_kelvin": float(np.mean(self.rolling_errors, axis=0)[1])
                if self.rolling_errors else None,
        }
        if not self.error_samples:
            errors["unavailable_reason"] = "Policy emitted no new causal adaptation-error snapshots"
        return {
            "schema_version": 1,
            "reward_components": reward,
            "action_changes": {
                "intervals": self.intervals,
                "continuous_total_variation_l1": self.continuous_variation,
                "continuous_mean_absolute_change": self.continuous_variation / self.continuous_values
                    if self.continuous_values else 0.0,
                "continuous_max_absolute_change": self.continuous_max_change,
                "discrete_switch_count": self.discrete_switches,
                "discrete_comparisons": self.discrete_values,
                "discrete_switch_fraction": self.discrete_switches / self.discrete_values
                    if self.discrete_values else 0.0,
            },
            "prediction_errors": errors,
        }

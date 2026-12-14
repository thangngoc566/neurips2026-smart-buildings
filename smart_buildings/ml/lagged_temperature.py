"""One causal scalar RLS per room, separate from the four thermal coefficients."""

import numpy as np


class LaggedTemperature:
    """Use a previously observed, signed forecast error to correct the next forecast.

    The observation at t settles the forecast made at t-1. Keep a raw forecast
    for the learning target and two candidate forecasts for the local error gate.
    The gate never compares a newly fitted prediction to its own target.
    """

    forgetting = 0.999
    beta_limit_k = 0.40
    feedback_limit_k = 0.10
    max_blend = 0.50
    error_alpha = 0.05

    def __init__(self, thermal, feedback=True):
        self.thermal = thermal
        self.feedback = feedback
        n = thermal.n_zones
        self.beta = np.zeros(n)
        self.P = np.full(n, 2.0)
        self.last_error = np.zeros(n)
        self.last_valid = np.zeros(n, dtype=bool)
        self.raw = None
        self.applied = np.zeros(n)
        self.errors = np.zeros((3, n))
        self.error_totals = np.zeros(3)
        self.samples = self.steps = self.updates = 0
        self.corrected_steps = self.corrected_rooms = self.invalid = 0
        self.max_delta = 0.0

    def _settle(self, observed):
        # e[t] is the error of the uncorrected RLS forecast, not the error
        # of the applied blend and not an environment reward.
        error = observed - self.raw
        losses = np.abs(observed - self.previous)
        valid = np.isfinite(error) & np.all(np.isfinite(losses), axis=0)
        self.invalid += int((~valid).sum())
        losses[:, ~valid] = 0.0
        self.error_totals += losses.sum(axis=1)
        self.samples += int(valid.sum())
        self.errors += self.error_alpha * (losses - self.errors)
        x = self.last_error
        paired = valid & self.last_valid
        error = np.where(valid, error, 0.0)
        if self.steps:
            gain = self.P * x / (self.forgetting + self.P * x * x)
            innovation = np.clip(error - self.beta * x, -0.5, 0.5)
            self.beta += np.where(paired, gain * innovation, 0.0)
            posterior = (1.0 - gain * x) * self.P / self.forgetting
            self.P = np.where(paired, np.clip(posterior, 1e-12, 1e6), self.P)
            self.updates += int(paired.any())
        self.last_error = error
        self.last_valid = valid
        self.steps += 1

    def refine(self, actuator, observed, baseline):
        """Called after advancing the measured mass, before planning HVAC."""
        if self.raw is not None:
            self._settle(observed)
        # At this point OAT has shifted already. HVAC commands have not.
        # These are exactly the inputs used by thermal.update at the next tick.
        self.raw = self.thermal.predict_next_temp(
            observed, actuator._t_mass_obs, actuator._prev2_oat_k,
            actuator._prev1_c_air, actuator._prev1_t_sup,
            actuator._prev1_reh_w, actuator._prev1_cmode,
        )
        candidate = self.raw + np.clip(self.beta * self.last_error,
                                       -self.beta_limit_k, self.beta_limit_k)
        # Ramp up only when the corrected forecast has beaten the actual
        # V6 actuator in this room. Warm-up is the original 8..56 update ramp.
        base_mae, candidate_mae = self.errors[:2]
        trust = np.clip((base_mae - candidate_mae) / np.maximum(0.1 * base_mae, 1e-5), 0., 1.)
        weight = self.max_blend * self.thermal.confidence() * trust if self.feedback else 0.
        valid = self.last_valid & np.isfinite(candidate)
        delta = np.where(valid, candidate - baseline, 0.0)
        self.applied = np.clip(weight * delta, -self.feedback_limit_k, self.feedback_limit_k)
        result = baseline + self.applied
        self.previous = np.stack((baseline, candidate, result))
        active = int(np.count_nonzero(self.applied))
        if active:
            self.corrected_steps += 1
            self.corrected_rooms += active
            self.max_delta = max(self.max_delta, float(np.abs(self.applied).max()))
        return result

    def diagnostics(self):
        base, proposed, applied = (self.error_totals / max(1, self.samples)).tolist()
        return dict(beta_updates=self.updates, feedback_steps=self.corrected_steps,
                    feedback_room_steps=self.corrected_rooms, max_feedback_k=self.max_delta,
                    invalid_forecasts=self.invalid, forecast_samples=self.samples,
                    actuator_mae_k=base, candidate_mae_k=proposed, applied_mae_k=applied)

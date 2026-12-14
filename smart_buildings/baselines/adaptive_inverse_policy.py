"""Online grey-box inverse controller using public observations and commands.

The four coefficients predict a five-minute zone temperature change from net
heat in kW, outdoor exchange, AHU-neighbour exchange, and the last temperature
change. A separate EWMA estimates unmeasured gains. Geometry/nominal-airflow
priors are approximate; no hidden simulator state or future trajectory is read.

Applied heat is the shared plant mapper's estimate from the bounded action,
including airflow/coil limits, rather than the unconstrained requested heat.
This is still a model of delivery, not a measurement of true zone heat.
"""

from __future__ import annotations

import copy
import numpy as np

from smart_buildings.baselines.zone_demand_policy import ZoneDemandPolicy


def _positive_vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.ndim != 1 or not len(result) or not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError(f"{name} must be a finite positive vector")
    return result.copy()


class ZoneHeatRLS:
    """Bounded, independent four-parameter RLS models and disturbance EWMAs."""

    def __init__(self, areas_m2, nominal_flow_m3s, *, dt_seconds=300.,
                 capacity_kj_m2k=150., loss_hours=12., forgetting=.998,
                 prior_variance=4., disturbance_rate=.02, min_samples=36,
                 confidence_ratio=1.05, max_delta_k=3.):
        self.areas = _positive_vector(areas_m2, "areas_m2")
        self.flow = _positive_vector(nominal_flow_m3s, "nominal_flow_m3s")
        if self.areas.shape != self.flow.shape:
            raise ValueError("Area and nominal-airflow layouts differ")
        values = (dt_seconds, capacity_kj_m2k, loss_hours, forgetting, prior_variance,
                  disturbance_rate, min_samples, confidence_ratio, max_delta_k)
        if not np.isfinite(values).all():
            raise ValueError("Adaptive model settings must be finite")
        if (not 1 <= dt_seconds <= 3600 or not 10 <= capacity_kj_m2k <= 2000
                or not .5 <= loss_hours <= 168 or not .95 <= forgetting <= 1
                or not 0 < prior_variance <= 100 or not 0 <= disturbance_rate <= .2
                or isinstance(min_samples, bool) or int(min_samples) != min_samples or min_samples < 4
                or not 1 <= confidence_ratio <= 2 or not .1 <= max_delta_k <= 10):
            raise ValueError("Adaptive model settings exceed supported bounds")
        self.forgetting, self.prior_variance = float(forgetting), float(prior_variance)
        self.disturbance_rate, self.min_samples = float(disturbance_rate), int(min_samples)
        self.confidence_ratio, self.max_delta_k = float(confidence_ratio), float(max_delta_k)
        # kW divided by kJ/K yields K/s. The area may be an airflow-scaled prior
        # when exact public room geometry is unavailable; it is never inferred
        # from the three-category material raster's labels as if those were IDs.
        gain = dt_seconds / (self.areas * capacity_kj_m2k)
        self.q_scale_kw = np.maximum(1., 1.206 * self.flow * 15.)
        self.feature_scale = np.column_stack((self.q_scale_kw, np.full(len(gain), 20.),
                                               np.full(len(gain), 5.), np.ones(len(gain))))
        raw_prior = np.column_stack((gain, np.full(len(gain), dt_seconds / (loss_hours * 3600.)),
                                     np.full(len(gain), .01), np.zeros(len(gain))))
        self.prior = raw_prior * self.feature_scale
        raw_low = np.column_stack((gain / 8., np.zeros(len(gain)), np.zeros(len(gain)),
                                   np.full(len(gain), -.5)))
        raw_high = np.column_stack((gain * 8., np.full(len(gain), .2), np.full(len(gain), .25),
                                    np.full(len(gain), .5)))
        self.lower, self.upper = raw_low * self.feature_scale, raw_high * self.feature_scale
        self.reset()

    def reset(self):
        n = len(self.areas)
        self.theta = self.prior.copy()
        self.covariance = np.repeat((np.eye(4) * self.prior_variance)[None], n, axis=0)
        self.disturbance = np.zeros(n)
        self.counts = np.zeros(n, dtype=int)
        self.q_mean = np.zeros(n)
        self.q_m2 = np.zeros(n)
        self.mae_prior = np.zeros(n)
        self.mae_adapted = np.zeros(n)
        self.updates = 0
        self.last_prior_mae = self.last_adapted_mae = None

    def _features(self, temperature, previous_temperature, outside, neighbours, heat_kw):
        temperature, previous_temperature, neighbours, heat_kw = (
            np.asarray(value, dtype=float) for value in
            (temperature, previous_temperature, neighbours, heat_kw))
        expected = self.areas.shape
        if any(value.shape != expected for value in
               (temperature, previous_temperature, neighbours, heat_kw)) or not np.isfinite(outside):
            raise ValueError("Adaptive model inputs have the wrong zone layout or outdoor temperature")
        return np.column_stack((heat_kw, outside - temperature, neighbours - temperature,
                                temperature - previous_temperature)) / self.feature_scale

    def coefficients(self, adaptive=True):
        return (self.theta if adaptive else self.prior) / self.feature_scale

    def confident(self):
        excitation = self.q_m2 / np.maximum(self.counts - 1, 1)
        return ((self.counts >= self.min_samples) & (excitation > 1e-5)
                & (self.mae_adapted <= self.confidence_ratio * self.mae_prior + .01)
                & np.isfinite(self.theta).all(axis=1))

    def predict_delta(self, temperature, previous_temperature, outside, neighbours, heat_kw,
                      *, adaptive=None):
        features = self._features(temperature, previous_temperature, outside, neighbours, heat_kw)
        if not np.isfinite(features).all():
            raise ValueError("Non-finite adaptive prediction input")
        use = self.confident() if adaptive is None else np.broadcast_to(bool(adaptive), self.areas.shape)
        theta = np.where(use[:, None], self.theta, self.prior)
        return np.clip(np.sum(features * theta, axis=1) + self.disturbance,
                       -self.max_delta_k, self.max_delta_k)

    def observe(self, temperature, previous_temperature, outside, neighbours, heat_kw, following):
        """Learn only an already-revealed transition, before any new inversion."""
        features = self._features(temperature, previous_temperature, outside, neighbours, heat_kw)
        temperature, previous_temperature, following = (
            np.asarray(value, dtype=float) for value in (temperature, previous_temperature, following))
        if following.shape != self.areas.shape:
            raise ValueError("Adaptive label layout differs from the building")
        target = following - temperature
        valid = (np.isfinite(features).all(axis=1) & np.isfinite(target)
                 & (np.abs(target) <= self.max_delta_k)
                 & (temperature >= 230) & (temperature <= 360)
                 & (previous_temperature >= 230) & (previous_temperature <= 360)
                 & (following >= 230) & (following <= 360))
        if not np.any(valid):
            return False
        x, y = features[valid], target[valid]
        prior_error = y - np.sum(x * self.prior[valid], axis=1) - self.disturbance[valid]
        adapted_error = y - np.sum(x * self.theta[valid], axis=1) - self.disturbance[valid]
        weight = np.where(self.counts[valid] == 0, 1., .05)
        self.mae_prior[valid] += weight * (np.abs(prior_error) - self.mae_prior[valid])
        self.mae_adapted[valid] += weight * (np.abs(adapted_error) - self.mae_adapted[valid])
        self.last_prior_mae = float(np.mean(np.abs(prior_error)))
        self.last_adapted_mae = float(np.mean(np.abs(adapted_error)))
        covariance = self.covariance[valid]
        px = np.einsum("nij,nj->ni", covariance, x)
        gain = px / (self.forgetting + np.sum(x * px, axis=1))[:, None]
        theta = np.clip(self.theta[valid] + gain * np.clip(adapted_error, -1., 1.)[:, None],
                        self.lower[valid], self.upper[valid])
        covariance = (covariance - np.einsum("ni,nj->nij", gain, px)) / self.forgetting
        covariance = .5 * (covariance + covariance.transpose(0, 2, 1))
        largest = np.max(np.diagonal(covariance, axis1=1, axis2=2), axis=1)
        covariance /= np.maximum(largest / 1000., 1.)[:, None, None]
        covariance += np.eye(4)[None] * 1e-10
        if not np.isfinite(theta).all() or not np.isfinite(covariance).all():
            raise ValueError("Non-finite online inverse-model update")
        self.theta[valid], self.covariance[valid] = theta, covariance
        residual = y - np.sum(x * theta, axis=1)
        self.disturbance[valid] = np.clip(
            self.disturbance[valid] + self.disturbance_rate * (residual - self.disturbance[valid]), -.5, .5)
        self.counts[valid] += 1
        q_difference = x[:, 0] - self.q_mean[valid]
        self.q_mean[valid] += q_difference / self.counts[valid]
        self.q_m2[valid] += q_difference * (x[:, 0] - self.q_mean[valid])
        self.updates += 1
        return True

    def required_heat(self, temperature, previous_temperature, outside, neighbours, low, high, horizon=2):
        """Nearest-to-zero constant kW placing the H-step forecast in the band.

        Neighbour/outdoor context stays constant for this short calculation.
        No coefficients or covariance are updated by these imagined states.
        """
        temperature, previous_temperature, neighbours, low, high = (
            np.asarray(value, dtype=float) for value in
            (temperature, previous_temperature, neighbours, low, high))
        if (any(value.shape != self.areas.shape for value in
                (temperature, previous_temperature, neighbours, low, high))
                or not all(np.isfinite(value).all() for value in
                           (temperature, previous_temperature, neighbours, low, high))
                or not np.isfinite(outside) or np.any(low > high)
                or isinstance(horizon, bool) or int(horizon) != horizon or not 1 <= horizon <= 6):
            raise ValueError("Invalid inverse-control horizon or target interval")
        heat_gain, outdoor_gain, neighbour_gain, trend = self.coefficients().T
        a = 1. - outdoor_gain - neighbour_gain + trend
        free, past = temperature.copy(), previous_temperature.copy()
        response, past_response = np.zeros_like(free), np.zeros_like(free)
        forcing = outdoor_gain * outside + neighbour_gain * neighbours + self.disturbance
        for _ in range(int(horizon)):
            free, past = a * free - trend * past + forcing, free
            response, past_response = a * response - trend * past_response + heat_gain, response
        if not np.isfinite(response).all() or np.any(response <= 1e-8):
            raise ValueError("Inverse heat response is not positive and finite")
        q_low, q_high = (low - free) / response, (high - free) / response
        return np.where(q_low > 0, q_low, np.where(q_high < 0, q_high, 0.))


class AdaptiveInversePolicy(ZoneDemandPolicy):
    """Zone demand controller with confidence-gated causal heat inversion."""

    name = "zone_v5_adaptive"

    def __init__(self, building_meta_data, action_spec, *, adaptive_forgetting=.998,
                 adaptive_min_samples=36, adaptive_prior_variance=4.,
                 adaptive_disturbance_rate=.02, adaptive_capacity_kj_m2k=150.,
                 adaptive_loss_hours=12., adaptive_confidence_ratio=1.05,
                 adaptive_horizon_steps=2, adaptive_max_request_factor=4., **plant_config):
        if (isinstance(adaptive_horizon_steps, bool)
                or int(adaptive_horizon_steps) != adaptive_horizon_steps
                or not 1 <= adaptive_horizon_steps <= 6
                or not np.isfinite(adaptive_max_request_factor)
                or not 1 <= adaptive_max_request_factor <= 10):
            raise ValueError("Invalid adaptive horizon or request limit")
        self._model_config = dict(forgetting=adaptive_forgetting, min_samples=adaptive_min_samples,
                                  prior_variance=adaptive_prior_variance,
                                  disturbance_rate=adaptive_disturbance_rate,
                                  capacity_kj_m2k=adaptive_capacity_kj_m2k,
                                  loss_hours=adaptive_loss_hours, confidence_ratio=adaptive_confidence_ratio)
        # Validate before decoding a first observation, including malformed configs.
        ZoneHeatRLS([40.], [.45], **self._model_config)
        self.adaptive_horizon_steps = int(adaptive_horizon_steps)
        self.adaptive_max_request_factor = float(adaptive_max_request_factor)
        self._inverse_model = None
        self._inverse_history = []
        super().__init__(building_meta_data, action_spec, **plant_config)

    def reset(self):
        super().reset()
        self._inverse_model = None
        self._inverse_history = []

    def _neighbours(self, temperature):
        result = np.asarray(temperature, dtype=float).copy()
        for positions in self.ahu_positions.values():
            positions = np.asarray(positions, dtype=int)
            if len(positions):
                result[positions] = np.average(result[positions], weights=self.nominal_flow_m3s[positions])
        return result

    def _ensure_inverse_model(self, state):
        if self._inverse_model is None:
            self._inverse_model = ZoneHeatRLS(self.zone_areas_m2, self.nominal_flow_m3s,
                                              dt_seconds=state.dt_seconds, **self._model_config)
        return self._inverse_model

    def _observe(self, state):
        super()._observe(state)
        if not state.valid:
            return
        model = self._ensure_inverse_model(state)
        if len(self._inverse_history) < 2:
            return
        older, previous = self._inverse_history[-2:]
        if not older["state"].valid or not previous["state"].valid:
            return
        # At t, previous.T_obs is physical T[t-2]; the action that produced
        # current.T_obs is a[t-2], stored with older, never a[t-1]. Recompute
        # its bounded heat estimate using the now-revealed starting temperature.
        base_temperature = previous["state"].temperatures
        applied_kw = self.estimate_delivered_heat_kw(
            older["state"], older["action"], temperatures=base_temperature)
        if model.observe(base_temperature, older["state"].temperatures, older["state"].outside,
                         self._neighbours(base_temperature), applied_kw, state.temperatures):
            self.diagnostics["inverse_updates"] = model.updates
            self.diagnostics["inverse_last_training_action_step"] = older["state"].step
            self.diagnostics["inverse_prior_mae_kelvin"] = model.last_prior_mae
            self.diagnostics["inverse_adapted_mae_kelvin"] = model.last_adapted_mae
            self.diagnostics["adaptation_updates"] = model.updates
            self.diagnostics["last_prior_mae_kelvin"] = model.last_prior_mae
            self.diagnostics["last_adapted_mae_kelvin"] = model.last_adapted_mae

    def _requests(self, state):
        baseline = super()._requests(state)
        if not state.valid:
            return baseline
        model = self._ensure_inverse_model(state)
        trusted = model.confident()
        self.diagnostics["inverse_confident_zones"] = int(np.sum(trusted))
        if not np.any(trusted) or not self._inverse_history:
            return baseline
        try:
            previous = self._inverse_history[-1]
            pending_kw = self.estimate_delivered_heat_kw(
                previous["state"], previous["action"], temperatures=state.temperatures)
            delta = model.predict_delta(state.temperatures, previous["state"].temperatures,
                                        previous["state"].outside, self._neighbours(state.temperatures), pending_kw)
            estimated = np.where(trusted, np.clip(state.temperatures + delta, 230., 360.),
                                 state.estimated_temperatures)
            low, high = self.control_bands(state)
            requested = model.required_heat(estimated, state.temperatures, state.outside,
                                             self._neighbours(estimated), low, high,
                                             self.adaptive_horizon_steps)
            limit = model.q_scale_kw * self.adaptive_max_request_factor
            requested = np.clip(requested, -limit, limit)
            if not np.isfinite(requested).all():
                raise ValueError("Non-finite inverse heat request")
            state.estimated_temperatures = estimated
            # Keep the backup PI's unexecuted increment out of its state while
            # the inverse controller owns a zone, avoiding hidden windup.
            self.integral[trusted] = self._integral_before[trusted]
            return np.where(trusted, requested, baseline)
        except (ValueError, ArithmeticError, FloatingPointError) as error:
            self.diagnostics["fallbacks"] = self.diagnostics.get("fallbacks", 0) + 1
            self.diagnostics["inverse_last_error"] = str(error)
            return baseline

    def _record_action(self, state, action):
        super()._record_action(state, action)
        self._inverse_history.append({"state": copy.deepcopy(state),
                                      "action": {key: np.array(value, copy=True) for key, value in action.items()}})
        del self._inverse_history[:-2]

    def record_applied_action(self, action):
        """Keep causal labels aligned if a supported caller changes the action."""
        super().record_applied_action(action)
        if self._inverse_history:
            bounded = self.adapter.validate_action(action)
            self._inverse_history[-1]["action"] = bounded

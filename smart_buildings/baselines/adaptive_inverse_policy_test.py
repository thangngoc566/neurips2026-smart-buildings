"""Causal identification/inversion checks; no simulator or training run."""

import copy
import unittest
from unittest.mock import patch

import numpy as np

from smart_buildings.baselines.adaptive_inverse_policy import AdaptiveInversePolicy, ZoneHeatRLS
from smart_buildings.baselines.frozen_pid_kp035 import TransferPolicy as FrozenPID
from smart_buildings.baselines.zone_demand_policy_test import fixture


class ZoneHeatRLSTest(unittest.TestCase):
    def test_recovers_known_heat_response_and_beats_the_geometry_prior(self):
        model = ZoneHeatRLS([40., 80.], [.45, .9], disturbance_rate=.01, min_samples=24)
        truth = np.array([[.11, .012, .008, .1], [.055, .020, .015, .1]])
        temperature = np.array([294., 295.])
        previous = temperature.copy()
        rng = np.random.default_rng(41)
        errors = []
        for step in range(800):
            outside = 274. + 4 * np.sin(step / 45.)
            neighbours = np.full(2, np.mean(temperature))
            heat_kw = rng.uniform(0, 8, 2)
            delta = (truth[:, 0] * heat_kw + truth[:, 1] * (outside - temperature)
                     + truth[:, 2] * (neighbours - temperature)
                     + truth[:, 3] * (temperature - previous) + .02)
            if step > 600:
                learned = model.predict_delta(temperature, previous, outside, neighbours, heat_kw, adaptive=True)
                prior = model.predict_delta(temperature, previous, outside, neighbours, heat_kw, adaptive=False)
                errors.append([np.mean(np.abs(delta - learned)), np.mean(np.abs(delta - prior))])
            following = temperature + delta
            model.observe(temperature, previous, outside, neighbours, heat_kw, following)
            previous, temperature = temperature, following
        adapted_mae, prior_mae = np.mean(errors, axis=0)
        self.assertLess(adapted_mae, .1 * prior_mae)
        np.testing.assert_allclose(model.coefficients()[:, 0], truth[:, 0], rtol=.1)
        self.assertTrue(model.confident().all())

    def test_zone_mass_changes_prior_response_per_kw(self):
        model = ZoneHeatRLS([40., 80.], [.45, .9])
        delta = model.predict_delta([295., 295.], [295., 295.], 295., [295., 295.], [1., 1.], adaptive=False)
        self.assertAlmostEqual(delta[0], 2 * delta[1])

    def test_forecasts_and_inverse_rollouts_never_train_on_imagined_states(self):
        model = ZoneHeatRLS([40.], [.45])
        snapshot = copy.deepcopy(model.__dict__)
        for _ in range(10):
            model.predict_delta([293.], [293.1], 275., [293.], [5.])
            requested = model.required_heat([293.], [293.1], 275., [293.], [294.3], [296.7], 2)
            self.assertGreater(requested[0], 0)
        for key, value in snapshot.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(getattr(model, key), value)
            else:
                self.assertEqual(getattr(model, key), value)

    def test_inverse_hits_the_band_with_a_known_linear_model(self):
        model = ZoneHeatRLS([40.], [.45])
        temperature, previous = np.array([292.]), np.array([291.9])
        outside, neighbours = 275., np.array([293.])
        requested = model.required_heat(temperature, previous, outside, neighbours, [294.3], [296.7], 2)
        for _ in range(2):
            following = temperature + model.predict_delta(
                temperature, previous, outside, neighbours, requested, adaptive=True)
            previous, temperature = temperature, following
        self.assertAlmostEqual(temperature[0], 294.3, places=7)

    def test_constant_heat_is_not_treated_as_identified_gain(self):
        model = ZoneHeatRLS([40.], [.45], min_samples=4)
        for _ in range(30):
            model.observe([295.], [295.], 295., [295.], [0.], [295.])
        self.assertFalse(model.confident()[0])

    def test_outliers_are_skipped_and_projected_parameters_stay_bounded(self):
        model = ZoneHeatRLS([40.], [.45], min_samples=4)
        self.assertFalse(model.observe([295.], [295.], 275., [295.], [5.], [0.]))
        self.assertEqual(model.updates, 0)
        for step in range(100):
            model.observe([295.], [295.], 275., [295.], [(-1.) ** step * 20], [297.9])
        self.assertTrue(np.all(model.theta >= model.lower))
        self.assertTrue(np.all(model.theta <= model.upper))
        self.assertTrue(np.linalg.eigvalsh(model.covariance).min() > 0)

    def test_reset_clears_episode_learning(self):
        model = ZoneHeatRLS([40.], [.45])
        model.observe([295.], [295.], 275., [295.], [5.], [295.1])
        model.reset()
        np.testing.assert_array_equal(model.theta, model.prior)
        np.testing.assert_array_equal(model.counts, [0])
        self.assertEqual(model.updates, 0)
        self.assertEqual(model.disturbance[0], 0)

    def test_invalid_settings_are_rejected(self):
        for config in ({"forgetting": .5}, {"prior_variance": 0}, {"min_samples": 1},
                       {"disturbance_rate": 1}, {"capacity_kj_m2k": float("nan")}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                ZoneHeatRLS([40.], [.45], **config)


class AdaptiveInversePolicyTest(unittest.TestCase):
    def test_warmup_serves_all_nine_ahus_without_mean_error_cancellation(self):
        meta, spec, obs = fixture(ahus=9, temperature=np.tile([292., 299.], 9))
        np.testing.assert_array_equal(FrozenPID(meta, spec).get_action(obs)["discrete_action"][:-1], 0)
        policy = AdaptiveInversePolicy(meta, spec)
        action = policy.get_action(obs)
        np.testing.assert_array_equal(action["discrete_action"][:-1], 1)
        policy.adapter.validate_action(action)
        self.assertEqual(policy.diagnostics["inverse_confident_zones"], 0)
        self.assertEqual(policy.diagnostics["fallbacks"], 0)  # Normal warmup is not a model error.

    def test_causal_update_uses_applied_action_t_minus_two_not_pending(self):
        meta, spec, obs = fixture(ahus=1, temperature=293.)
        policy = AdaptiveInversePolicy(meta, spec)
        first = policy.get_action(obs)
        first["discrete_action"][:] = 0  # Caller actually idled; acknowledge that action.
        policy.record_applied_action(first)
        older = copy.deepcopy(policy._inverse_history[-1])
        second = policy.get_action(obs)
        self.assertEqual(second["discrete_action"][0], 1)
        pending_heat = policy.estimate_delivered_heat_kw(policy._inverse_history[-1]["state"], second,
                                                        temperatures=np.full(2, 293.))
        self.assertTrue(np.any(np.abs(pending_heat) > .01))
        following = fixture(ahus=1, temperature=292.9)[2]
        model = policy._inverse_model
        with patch.object(model, "observe", wraps=model.observe) as observe:
            policy.get_action(following)
        observe.assert_called_once()
        arguments = observe.call_args.args
        np.testing.assert_allclose(arguments[0], 293., atol=1e-6)
        np.testing.assert_allclose(arguments[1], 293., atol=1e-6)
        np.testing.assert_array_equal(arguments[4], np.zeros(2))  # Actual old OFF, not pending ON.
        np.testing.assert_allclose(arguments[5], 292.9, atol=1e-5)
        np.testing.assert_array_equal(older["action"]["discrete_action"], 0)
        self.assertEqual(policy.diagnostics["inverse_last_training_action_step"], 0)
        self.assertEqual(model.updates, 1)
        self.assertEqual(len(policy._inverse_history), 2)

    def test_initialization_honours_public_flow_and_supplied_area(self):
        meta, spec, obs = fixture(ahus=1)
        meta["zone_areas_m2"] = {"VAV_1": 20., "VAV_2": 80.}
        fields = meta["observation_field_names"]
        obs[fields.index("VAV_1_supply_air_flowrate_setpoint")] = 3.
        obs[fields.index("VAV_2_supply_air_flowrate_setpoint")] = 1.2
        policy = AdaptiveInversePolicy(meta, spec)
        policy.get_action(obs)
        np.testing.assert_allclose(policy._inverse_model.flow, [3., 1.2])
        np.testing.assert_array_equal(policy._inverse_model.areas, [20., 80.])
        prior = policy._inverse_model.coefficients(adaptive=False)
        self.assertAlmostEqual(prior[0, 0], 4 * prior[1, 0])

    def test_inverse_failure_returns_bounded_pi_action_and_counts_error(self):
        meta, spec, obs = fixture(ahus=1, temperature=293.)
        policy = AdaptiveInversePolicy(meta, spec)
        policy.get_action(obs)
        with patch.object(policy._inverse_model, "confident", return_value=np.ones(2, dtype=bool)), \
                patch.object(policy._inverse_model, "required_heat", side_effect=ValueError("bad response")):
            action = policy.get_action(obs)
        policy.adapter.validate_action(action)
        self.assertEqual(action["discrete_action"][0], 1)
        self.assertEqual(policy.diagnostics["fallbacks"], 1)
        self.assertIn("bad response", policy.diagnostics["inverse_last_error"])

    def test_confident_inverse_executes_without_training_on_its_pending_forecast(self):
        meta, spec, obs = fixture(ahus=1, temperature=293.)
        policy = AdaptiveInversePolicy(meta, spec)
        policy.get_action(obs)
        model = policy._inverse_model
        theta, covariance, integral = model.theta.copy(), model.covariance.copy(), policy.integral.copy()
        with patch.object(model, "confident", return_value=np.ones(2, dtype=bool)):
            action = policy.get_action(obs)
        self.assertEqual(model.updates, 0)  # Only one past action was available before this call.
        np.testing.assert_array_equal(model.theta, theta)
        np.testing.assert_array_equal(model.covariance, covariance)
        np.testing.assert_array_equal(policy.integral, integral)
        self.assertEqual(policy.diagnostics["inverse_confident_zones"], 2)
        self.assertEqual(policy.diagnostics["fallbacks"], 0)
        policy.adapter.validate_action(action)
        self.assertTrue(np.all(np.isfinite(policy._requested_kw)))

    def test_reset_and_invalid_burnin_do_not_keep_or_train_previous_episode(self):
        meta, spec, obs = fixture(ahus=1, temperature=293.)
        policy = AdaptiveInversePolicy(meta, spec)
        for _ in range(3):
            policy.get_action(obs)
        self.assertEqual(policy._inverse_model.updates, 1)
        policy.reset()
        self.assertIsNone(policy._inverse_model)
        self.assertEqual(len(policy._inverse_history), 0)
        self.assertEqual(policy.diagnostics["steps"], 0)
        invalid = fixture(ahus=1, temperature=0.)[2]
        for _ in range(3):
            np.testing.assert_array_equal(policy.get_action(invalid)["discrete_action"], 0)
        self.assertIsNone(policy._inverse_model)
        self.assertEqual(policy.diagnostics["fallbacks"], 0)

    def test_policy_rejects_unsupported_inverse_settings(self):
        meta, spec, _ = fixture(ahus=1)
        for config in ({"adaptive_horizon_steps": 0}, {"adaptive_horizon_steps": True},
                       {"adaptive_max_request_factor": float("inf")}, {"adaptive_min_samples": 0}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                AdaptiveInversePolicy(meta, spec, **config)


if __name__ == "__main__":
    unittest.main()

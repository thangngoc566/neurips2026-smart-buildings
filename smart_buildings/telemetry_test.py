"""Telemetry must observe the same trajectory and count each revealed error once."""

from types import SimpleNamespace
import unittest

import numpy as np

from smart_buildings.run_experiment import run_episode
from smart_buildings.run_experiment_test import Environment, Policy
from smart_buildings.telemetry import EpisodeTelemetry


class RewardFunction:
    def __init__(self):
        self.calls = 0

    def compute_reward(self):
        self.calls += 1
        return SimpleNamespace(normalized_productivity_regret=-0.5,
                               normalized_energy_cost=0.25,
                               normalized_carbon_emission=0.125,
                               productivity_weight=0.6, energy_cost_weight=0.2,
                               carbon_emission_weight=0.2)


class RewardEnvironment(Environment):
    def __init__(self):
        super().__init__()
        self.reward_function = RewardFunction()

    def step(self, action):
        response = self.reward_function.compute_reward()
        reward = (0.6 * response.normalized_productivity_regret
                  - 0.2 * response.normalized_energy_cost - 0.2 * response.normalized_carbon_emission)
        self.count += 1
        return np.array([self.count]), reward, False, False, {}


class TelemetryTest(unittest.TestCase):
    def test_exact_components_do_not_recompute_or_change_reward(self):
        env = RewardEnvironment()
        original = env.reward_function.compute_reward
        result = run_episode(env, Policy(), 3)
        self.assertEqual(env.reward_function.calls, 3)
        self.assertEqual(env.reward_function.compute_reward, original)
        self.assertAlmostEqual(result["total_reward"], -1.125)
        parts = result["telemetry"]["reward_components"]
        self.assertEqual(parts["samples"], 3)
        self.assertEqual(parts["normalized_component_totals"],
                         {"comfort_regret": 1.5, "energy_cost": 0.75, "carbon_emission": 0.375})
        self.assertAlmostEqual(parts["reconstructed_reward_total"], result["total_reward"])
        self.assertLess(parts["reward_reconstruction_max_absolute_error"], 1e-12)

    def test_missing_reward_function_is_explicitly_unavailable(self):
        result = run_episode(Environment(), Policy(), 2)
        parts = result["telemetry"]["reward_components"]
        self.assertFalse(parts["available"])
        self.assertEqual(parts["samples"], 0)
        self.assertIsNone(parts["normalized_component_totals"])
        self.assertIn("reward_function", parts["unavailable_reason"])
        self.assertEqual(result["total_reward"], -3.)

    def test_capture_is_restored_when_step_raises(self):
        env = RewardEnvironment()
        original = env.reward_function.compute_reward
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with EpisodeTelemetry(env):
                raise RuntimeError("interrupted")
        self.assertEqual(env.reward_function.compute_reward, original)

    def test_action_switches_and_variation_ignore_first_action(self):
        telemetry = EpisodeTelemetry(Environment())
        for values, run in (([0., 0.], 0), ([0.5, -0.25], 1), ([0.5, -0.25], 0)):
            action = {"continuous_action": np.array(values), "discrete_action": np.array([run])}
            telemetry.before_step(action)
            action["continuous_action"][:] = -1  # Environment mutation cannot rewrite history.
        summary = telemetry.summary()["action_changes"]
        self.assertEqual(summary["intervals"], 2)
        self.assertEqual(summary["continuous_total_variation_l1"], 0.75)
        self.assertEqual(summary["continuous_mean_absolute_change"], 0.1875)
        self.assertEqual(summary["continuous_max_absolute_change"], 0.5)
        self.assertEqual(summary["discrete_switch_count"], 2)
        self.assertEqual(summary["discrete_switch_fraction"], 1.)

    def test_stale_prediction_errors_are_not_counted_again(self):
        telemetry = EpisodeTelemetry(Environment(), rolling_window=2)
        for update, prior, adapted in ((1, 2., 1.), (1, 2., 1.), (2, 0.5, 0.75), (3, 0.25, 0.5)):
            telemetry.before_step(Policy().get_action(None), {
                "adaptation_updates": update, "last_prior_mae_kelvin": prior,
                "last_adapted_mae_kelvin": adapted,
            })
        errors = telemetry.summary()["prediction_errors"]
        self.assertEqual(errors["samples"], 3)
        self.assertEqual(errors["prior_mae_sum_kelvin"], 2.75)
        self.assertEqual(errors["adapted_mae_sum_kelvin"], 2.25)
        self.assertAlmostEqual(errors["episode_mean_prior_mae_kelvin"], 2.75 / 3)
        self.assertEqual(errors["rolling_mean_prior_mae_kelvin"], 0.375)
        self.assertEqual(errors["rolling_mean_adapted_mae_kelvin"], 0.625)


if __name__ == "__main__":
    unittest.main()

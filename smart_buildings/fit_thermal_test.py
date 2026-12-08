"""Training checks: action/temperature delay and train-only model selection."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from smart_buildings.fit_thermal import episode_training_arrays, load_dataset, select_alpha
from smart_buildings.thermal.features import BuildingAdapter
from smart_buildings.thermal.model import COMPONENT_FEATURES, THERMAL_FEATURES
from smart_buildings.thermal.model_test import fixture


class FitThermalTest(unittest.TestCase):
    def test_thermal_features_use_previous_action_not_current_action(self):
        metadata, spec, obs, action = fixture(1)
        steps = 6
        continuous = np.tile(action["continuous_action"], (steps, 1))
        continuous[:, 1] = [-1, 1, -1, 1, -1, 1]
        episode = {
            "adapter": BuildingAdapter(metadata, spec),
            "observations": np.tile(obs, (steps + 1, 1)),
            "continuous_action": continuous,
            "discrete_action": np.tile(action["discrete_action"], (steps, 1)),
            "rewards": np.zeros(steps), "reward_components": np.zeros((steps, 3)),
        }
        x, y, _, _ = episode_training_arrays(episode)
        # At t=2, the effective action is t=1 (2000 Pa), not t=2 (200 Pa floor).
        self.assertAlmostEqual(x[0, THERMAL_FEATURES.index("air_heat_transfer")], -np.sqrt(2.) / 2)
        np.testing.assert_array_equal(y, 0.)

    def test_validation_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "manifest.json").write_text(json.dumps({
                "schema_version": 1, "split": "validation", "episodes": [], "observation_delay_steps": 1}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "TRAIN"):
                load_dataset(directory)

    def test_cost_features_use_post_action_temperature_and_reward_time(self):
        metadata, spec, obs, action = fixture(1)
        adapter = BuildingAdapter(metadata, spec)
        steps = 6
        observations = np.tile(obs, (steps + 1, 1))
        observations[4, adapter.zone_temp_indices[0]] = 0.6  # 298 K, revealed two observations later.
        observations[3, adapter.field_indices["comfort_mode_now"]] = 1.
        penalties = np.tile([0.2, 0.1, 0.3], (steps, 1))
        episode = {"adapter": adapter, "observations": observations,
                   "continuous_action": np.tile(action["continuous_action"], (steps, 1)),
                   "discrete_action": np.tile(action["discrete_action"], (steps, 1)),
                   "rewards": np.zeros(steps), "reward_components": penalties}
        _, _, cx, cy = episode_training_arrays(episode)
        self.assertAlmostEqual(cx[0, COMPONENT_FEATURES.index("comfort_shortfall")], 0.2)
        self.assertEqual(cx[0, COMPONENT_FEATURES.index("comfort_now")], 1.)
        self.assertEqual(len(cx), steps - 3)
        np.testing.assert_array_equal(cy[0], penalties[2])

    def test_grouped_selection_retains_whole_buildings(self):
        rng = np.random.default_rng(10)
        x = rng.normal(size=(120, len(THERMAL_FEATURES)))
        y = 0.02 * x[:, 2] + 0.01 * x[:, 4]
        groups = np.repeat(["building_a", "building_b", "building_c"], 40)
        alpha, report = select_alpha(x, y, groups, [0.001, 10.])
        self.assertEqual(alpha, 0.001)
        self.assertTrue(report["available"])
        for candidate in report["candidates"]:
            self.assertEqual({fold["building"] for fold in candidate["folds"]}, set(groups))
            self.assertTrue(all(fold["zone_transitions"] == 40 for fold in candidate["folds"]))
        self.assertLess(report["candidates"][0]["mean_building_mae_kelvin"], 1e-4)


if __name__ == "__main__":
    unittest.main()

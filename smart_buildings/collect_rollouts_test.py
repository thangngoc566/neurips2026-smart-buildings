"""Collector correctness without running the building simulator."""

import datetime
from types import SimpleNamespace
import unittest

import numpy as np

from smart_buildings.collect_rollouts import (
    collect_episode, ExplorationProfile, json_value, RewardCapture, train_scenarios,
)


def action_spec():
    return {"continuous_action": SimpleNamespace(shape=(6,), low=-np.ones(6), high=np.ones(6)),
            "discrete_action": SimpleNamespace(shape=(2,), low=np.zeros(2), high=np.ones(2))}


def metadata():
    return {"ahu_zone_assignments": {"ahu_1": ["room_1"]}, "temp_indices": [0],
            "pressure_indices": [1, 4], "recirculation_indices": [2], "water_indices": [3],
            "zone_action_indices": {"VAV_1": {"supply_air_damper_percentage_command": 5}}}


class Reward:
    def __init__(self):
        self.calls = 0

    def compute_reward(self, info):
        self.calls += 1
        return SimpleNamespace(normalized_productivity_regret=-float(info),
                               normalized_energy_cost=2.0, normalized_carbon_emission=3.0)


class Environment:
    def __init__(self, end_at=None, fail_reward=False):
        self.reward_function = Reward()
        self.obs = np.zeros(2, dtype=np.float32)
        self.count = 0
        self.end_at = end_at
        self.fail_reward = fail_reward

    def reset(self):
        self.obs[:] = 0
        self.count = 0
        return self.obs, {}

    def action_spec(self):
        return action_spec()

    def step(self, action):
        self.count += 1
        self.obs[:] = self.count
        self.reward_function.compute_reward(self.count)
        action["continuous_action"][:] = 0.9  # Stored commands must survive mutation.
        reward = float("-inf") if self.fail_reward else -float(self.count)
        return self.obs, reward, self.count == self.end_at, False, {}


class Policy:
    def __init__(self):
        self.calls = 0

    def get_action(self, obs):
        self.calls += 1
        return {"continuous_action": np.zeros(6), "discrete_action": np.zeros(2)}


class CollectorTest(unittest.TestCase):
    def test_metadata_holiday_sets_and_numpy_values_are_json_serializable(self):
        result = json_value({"holidays": {12, 2}, "array": np.array([1, 2]),
                             "value": np.float64(2.5), "time_zone": datetime.timezone.utc})
        self.assertEqual(result, {"holidays": [2, 12], "array": [1, 2], "value": 2.5, "time_zone": "UTC"})

    def test_raw_time_order_and_copies_are_preserved(self):
        env, policy = Environment(), Policy()
        data = collect_episode(env, policy, metadata(), 3, "baseline", 12)
        np.testing.assert_array_equal(data["observations"][:, 0], [0, 1, 2, 3])
        np.testing.assert_array_equal(data["continuous_action"], np.zeros((3, 6)))
        np.testing.assert_array_equal(data["reward_components"], [[1, 2, 3], [2, 2, 3], [3, 2, 3]])
        self.assertEqual(policy.calls, 3)
        self.assertEqual(env.reward_function.calls, 3)
        self.assertEqual(data["observations"].dtype, np.float32)
        self.assertEqual(data["discrete_action"].dtype, np.int32)
        self.assertEqual(data["reward_components"].dtype, np.float64)

    def test_reward_method_is_restored_when_collection_fails(self):
        env = Environment(fail_reward=True)
        original = env.reward_function.compute_reward
        with self.assertRaisesRegex(ValueError, "Non-finite reward"):
            collect_episode(env, Policy(), metadata(), 3, "baseline", 12)
        self.assertEqual(env.reward_function.compute_reward, original)

    def test_early_terminal_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "after 1 of 3"):
            collect_episode(Environment(end_at=1), Policy(), metadata(), 3, "baseline", 12)

    def test_last_step_terminal_is_preserved(self):
        data = collect_episode(Environment(end_at=3), Policy(), metadata(), 3, "baseline", 12)
        np.testing.assert_array_equal(data["terminated"], [False, False, True])

    def test_reward_capture_rejects_missing_or_duplicate_calls(self):
        reward = Reward()
        with RewardCapture(reward) as capture:
            capture.begin_step()
            with self.assertRaises(RuntimeError):
                capture.components()
            reward.compute_reward(1)
            reward.compute_reward(2)
            with self.assertRaises(RuntimeError):
                capture.components()

    def test_exploration_is_reproducible_bounded_and_does_not_modify_pid_action(self):
        original = Policy().get_action(None)
        left, right = ExplorationProfile(metadata(), 42), ExplorationProfile(metadata(), 42)
        for step in range(61):
            a, b = left.apply(original, step), right.apply(original, step)
            np.testing.assert_array_equal(a["continuous_action"], b["continuous_action"])
            self.assertTrue(np.all(np.abs(a["continuous_action"]) <= 1))
            self.assertTrue(np.isin(a["discrete_action"], [0, 1]).all())
        np.testing.assert_array_equal(original["continuous_action"], np.zeros(6))
        np.testing.assert_array_equal(original["discrete_action"], np.zeros(2))

    def test_train_only_selection_and_diverse_climates(self):
        manifest = {"train": [
            {"building": "one", "weather": "cold_1"},
            {"building": "two", "weather": "cold_2"},
            {"building": "three", "weather": "hot_1"},
        ], "validation": [{"building": "hidden", "weather": "hot_9"}]}
        result = train_scenarios(manifest, 2)
        self.assertEqual({row["weather"].split("_")[0] for row in result}, {"cold", "hot"})
        self.assertNotIn("hidden", {row["building"] for row in result})

    def test_unknown_profile_is_rejected(self):
        with self.assertRaises(ValueError):
            collect_episode(Environment(), Policy(), metadata(), 3, "validation", 12)


if __name__ == "__main__":
    unittest.main()

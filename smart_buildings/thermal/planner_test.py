"""Closed-loop invariants: delayed actions, immutable candidates and fallback."""

import copy
from unittest.mock import patch
import unittest

import numpy as np

from smart_buildings.thermal.features import BuildingAdapter
from smart_buildings.thermal.features_test import fixture
from smart_buildings.thermal.planner import CandidatePlanner
from smart_buildings.baselines.mpc_policy import MPCPolicy


def planner_fixture(hour=9.0):
    metadata, spec, obs, action = fixture()
    metadata.update(comfort_temp_window=[294., 298.], eco_temp_window=[289., 303.],
                    morning_start_hour=8, evening_start_hour=18)
    metadata["observation_normalization_metadata"]["zone_air_temperature_sensor"]["sample_std"] = 5.0
    fields = metadata["observation_field_names"]
    angle = hour * 2 * np.pi / 24
    obs[-1] = np.sin(angle)
    fields.extend(["hod_cos_000", "dow_sin_000", "dow_cos_000"])
    obs = np.concatenate([obs, [np.cos(angle), 0.0, 1.0]])
    ranges = {
        "ahu_7_supply_air_static_pressure_setpoint": (0., 2000.),
        "ahu_7_recirculation_percentage_command": (0., 1.),
        "supply_water_temperature_setpoint": (300., 360.),
        "differential_pressure_setpoint": (0., 100.),
        "supply_air_damper_percentage_command": (0., 1.),
        "reheat_valve_percentage_command": (0., 1.),
    }
    for field, (low, high) in ranges.items():
        metadata["action_normalization_metadata"][field] = {
            "min_native_value": low, "max_native_value": high,
            "min_normalized_value": -1., "max_normalized_value": 1.,
        }
    return metadata, spec, obs, action


class FakeModel:
    def __init__(self):
        self.actions = []

    def predict_next(self, adapter, obs, previous_obs, action, metadata=None):
        self.actions.append(copy.deepcopy(action))
        return np.array(obs, copy=True), self.predict_components(adapter, obs, action)

    def predict_components(self, adapter, obs, action):
        pressure_index = adapter.pressure_indices[0]
        return np.array([0., float(action["continuous_action"][pressure_index]) + 1., 0.])


class FakePID:
    def __init__(self, metadata, spec):
        self.action = {"continuous_action": np.zeros(spec["continuous_action"].shape, dtype=np.float32),
                       "discrete_action": np.ones(spec["discrete_action"].shape, dtype=np.int32)}
        self.calls = 0

    def reset(self):
        self.calls = 0

    def get_action(self, obs):
        self.calls += 1
        return copy.deepcopy(self.action)


class PlannerTest(unittest.TestCase):
    def test_candidates_are_independent_and_keep_baseline_unchanged(self):
        metadata, spec, obs, baseline = planner_fixture()
        expected = copy.deepcopy(baseline)
        planner = CandidatePlanner()
        options = planner.candidates(BuildingAdapter(metadata, spec), obs, obs, baseline, metadata)
        self.assertGreater(len(options), 1)
        options[-1][1]["continuous_action"][:] = 1.
        for key in baseline:
            np.testing.assert_array_equal(baseline[key], expected[key])
            np.testing.assert_array_equal(options[0][1][key], expected[key])

    def test_pending_transition_uses_previous_action(self):
        metadata, spec, obs, baseline = planner_fixture()
        adapter, model = BuildingAdapter(metadata, spec), FakeModel()
        pending = copy.deepcopy(baseline)
        pending["continuous_action"][:] = -0.9
        action, info = CandidatePlanner(horizon=2, comfort_guard=False).choose(
            model, adapter, obs, obs, pending, baseline, metadata)
        np.testing.assert_array_equal(model.actions[0]["continuous_action"], pending["continuous_action"])
        self.assertEqual(info["mode"], "eco")
        self.assertLess(action["continuous_action"][0], baseline["continuous_action"][0])

    def test_zero_correction_never_queries_model(self):
        metadata, spec, obs, baseline = planner_fixture()
        for consistent in (False, True):
            with self.subTest(consistent_state_candidates=consistent):
                model = FakeModel()
                action, _ = CandidatePlanner(
                    correction_scale=0, consistent_state_candidates=consistent).choose(
                        model, BuildingAdapter(metadata, spec), obs, obs, baseline, baseline, metadata)
                self.assertEqual(model.actions, [])
                for key in baseline:
                    np.testing.assert_array_equal(action[key], baseline[key])

    def test_consistent_candidates_use_estimated_current_state_and_pending_action(self):
        class PendingHeatingModel(FakeModel):
            def predict_next(self, adapter, obs, previous_obs, action, metadata=None):
                state, components = super().predict_next(adapter, obs, previous_obs, action, metadata)
                if len(self.actions) == 1:
                    state[list(adapter.zone_temp_indices)] += 0.4  # One pending transition: +2 K.
                return state, components

        metadata, spec, obs, baseline = planner_fixture()
        adapter = BuildingAdapter(metadata, spec)
        pending = copy.deepcopy(baseline)
        pending["continuous_action"][:] = -0.9
        for consistent in (False, True):
            with self.subTest(consistent_state_candidates=consistent):
                planner = CandidatePlanner(horizon=1, local_search=True, comfort_guard=False,
                                           consistent_state_candidates=consistent)
                model = PendingHeatingModel()
                with patch.object(planner, "candidates", wraps=planner.candidates) as generate:
                    planner.choose(model, adapter, obs, obs, pending, baseline, metadata)
                expected = np.array(obs, copy=True)
                if consistent:
                    expected[list(adapter.zone_temp_indices)] += 0.4
                np.testing.assert_allclose(generate.call_args_list[0].args[1], expected)
                if consistent:
                    for call in generate.call_args_list:
                        np.testing.assert_allclose(call.args[1], expected)
                np.testing.assert_array_equal(model.actions[0]["continuous_action"],
                                              pending["continuous_action"])

    def test_demand_water_reset_preserves_ordinary_local_candidate_settings(self):
        metadata, spec, obs, baseline = planner_fixture()
        adapter = BuildingAdapter(metadata, spec)
        water = adapter.water_action_indices
        baseline["discrete_action"][:] = 1
        baseline["continuous_action"][water["temperature"]] = adapter.normalized_action_value(
            "supply_water_temperature_setpoint", 320.)
        baseline["continuous_action"][water["pressure"]] = adapter.normalized_action_value(
            "differential_pressure_setpoint", 2.)
        for indices in adapter.zone_action_indices.values():
            baseline["continuous_action"][indices["reheat_valve_percentage_command"]] = (
                adapter.normalized_action_value("reheat_valve_percentage_command", 0.05))
        expected = copy.deepcopy(baseline)
        for demand in (False, True):
            with self.subTest(demand_water_reset=demand):
                planner = CandidatePlanner(demand_water_reset=demand)
                options = dict(planner.local_candidates(adapter, obs, obs, baseline, metadata, "ahu_7"))
                for mode in ("eco", "comfort"):
                    self.assertAlmostEqual(float(adapter.native_action_value(
                        "supply_water_temperature_setpoint",
                        options[mode]["continuous_action"][water["temperature"]])),
                        320. if demand else 340., delta=1e-4)
                    self.assertAlmostEqual(float(adapter.native_action_value(
                        "differential_pressure_setpoint",
                        options[mode]["continuous_action"][water["pressure"]])),
                        2. if demand else 5., delta=1e-4)
                    self.assertEqual(options[mode]["discrete_action"][water["run"]], 1)
                self.assertEqual(options["rest"]["discrete_action"][water["run"]], 0)
                self.assertAlmostEqual(float(options["rest"]["continuous_action"][water["temperature"]]),
                                       float(baseline["continuous_action"][water["temperature"]]), delta=1e-7)
        for key in baseline:
            np.testing.assert_array_equal(baseline[key], expected[key])

    def test_local_rest_keeps_shared_pump_for_another_heating_ahu(self):
        metadata, spec, obs, baseline = planner_fixture()
        metadata.update(n_continuous_action=12, n_discrete_action=3,
                        ahu_zone_assignments={"ahu_7": ["room_1"], "ahu_8": ["room_2"]},
                        temp_indices=[2, 9], pressure_indices=[0, 10, 4],
                        recirculation_indices=[1, 11])
        spec["continuous_action"].shape = (12,)
        spec["discrete_action"].shape = (3,)
        for suffix in ("supply_air_temperature_setpoint", "supply_air_static_pressure_setpoint",
                       "recirculation_percentage_command"):
            metadata["action_normalization_metadata"][f"ahu_8_{suffix}"] = dict(
                metadata["action_normalization_metadata"][f"ahu_7_{suffix}"])
        adapter = BuildingAdapter(metadata, spec)
        baseline["continuous_action"] = np.zeros(12, dtype=np.float32)
        baseline["discrete_action"] = np.ones(3, dtype=np.int32)
        water = adapter.water_action_indices
        baseline["continuous_action"][water["temperature"]] = adapter.normalized_action_value(
            "supply_water_temperature_setpoint", 320.)
        baseline["continuous_action"][water["pressure"]] = adapter.normalized_action_value(
            "differential_pressure_setpoint", 2.)
        options = dict(CandidatePlanner(demand_water_reset=True).local_candidates(
            adapter, obs, obs, baseline, metadata, "ahu_7"))
        rest = options["rest"]
        self.assertEqual(rest["discrete_action"][adapter.ahu_action_indices["ahu_7"]["run"]], 0)
        self.assertEqual(rest["discrete_action"][adapter.ahu_action_indices["ahu_8"]["run"]], 1)
        self.assertEqual(rest["discrete_action"][water["run"]], 1)
        self.assertEqual(rest["continuous_action"][water["temperature"]],
                         baseline["continuous_action"][water["temperature"]])
        self.assertEqual(rest["continuous_action"][water["pressure"]],
                         baseline["continuous_action"][water["pressure"]])

    def test_demand_water_reset_retains_strong_preheat_and_assist_recovery(self):
        metadata, spec, obs, baseline = planner_fixture(hour=7.5)
        adapter = BuildingAdapter(metadata, spec)
        obs[list(adapter.zone_temp_indices)] = -2.0  # 285 K, requiring recovery.
        baseline["continuous_action"][:] = -1.
        baseline["discrete_action"][:] = 0
        water = adapter.water_action_indices
        options = dict(CandidatePlanner(demand_water_reset=True).local_candidates(
            adapter, obs, obs, baseline, metadata, "ahu_7"))
        for mode in ("precondition", "assist"):
            self.assertEqual(options[mode]["discrete_action"][water["run"]], 1)
            self.assertGreaterEqual(float(adapter.native_action_value(
                "supply_water_temperature_setpoint",
                options[mode]["continuous_action"][water["temperature"]])), 340. - 1e-4)
            self.assertGreaterEqual(float(adapter.native_action_value(
                "differential_pressure_setpoint",
                options[mode]["continuous_action"][water["pressure"]])), 5. - 1e-4)

    def test_pid_advances_once_per_action_with_both_v4_flags(self):
        metadata, spec, obs, _ = planner_fixture()
        with patch("smart_buildings.baselines.mpc_policy.FrozenPID", FakePID):
            policy = MPCPolicy(metadata, spec, model=FakeModel(), horizon=1,
                               local_search=True, comfort_guard=False,
                               demand_water_reset=True, consistent_state_candidates=True)
        for _ in range(3):
            policy.get_action(obs)
        self.assertEqual(policy.baseline.calls, 3)
        self.assertEqual(policy.diagnostics["steps"], 3)
        self.assertEqual(policy.diagnostics["fallbacks"], 0)

    def test_precondition_can_turn_an_idle_handler_on(self):
        metadata, spec, obs, baseline = planner_fixture(hour=7.5)
        adapter = BuildingAdapter(metadata, spec)
        obs[list(adapter.zone_temp_indices)] = 2.0  # 305 K, above comfort band.
        baseline["discrete_action"][:] = 0
        options = dict(CandidatePlanner().candidates(adapter, obs, obs, baseline, metadata))
        self.assertIn("precondition", options)
        self.assertEqual(options["precondition"]["discrete_action"][0], 1)

    def test_preheat_supplies_water_and_reheat_when_pid_is_idle(self):
        metadata, spec, obs, baseline = planner_fixture(hour=7.5)
        adapter = BuildingAdapter(metadata, spec)
        obs[list(adapter.zone_temp_indices)] = -2.0  # 285 K.
        baseline["discrete_action"][:] = 0
        baseline["continuous_action"][:] = -1.
        candidate = dict(CandidatePlanner().candidates(adapter, obs, obs, baseline, metadata))["precondition"]
        self.assertEqual(candidate["discrete_action"][-1], 1)
        self.assertGreaterEqual(float(adapter.native_action_value("supply_water_temperature_setpoint", candidate["continuous_action"][3])), 340.)
        self.assertGreaterEqual(float(adapter.native_action_value("reheat_valve_percentage_command", candidate["continuous_action"][5])), 0.5)

    def test_invalid_prediction_falls_back_and_updates_pid_once(self):
        class BadModel(FakeModel):
            def predict_components(self, adapter, obs, action):
                return np.array([np.nan, 0., 0.])
        metadata, spec, obs, _ = planner_fixture()
        with patch("smart_buildings.baselines.mpc_policy.FrozenPID", FakePID):
            policy = MPCPolicy(metadata, spec, model=BadModel())
        policy.get_action(obs)
        actual = policy.get_action(obs)
        self.assertEqual(policy.baseline.calls, 2)
        self.assertEqual(policy.diagnostics["fallbacks"], 1)
        for key in actual:
            np.testing.assert_array_equal(actual[key], policy.baseline.action[key])

    def test_programming_errors_are_not_hidden_as_model_fallback(self):
        class BrokenModel(FakeModel):
            def predict_next(self, *args, **kwargs):
                raise KeyError("unexpected field")
        metadata, spec, obs, _ = planner_fixture()
        with patch("smart_buildings.baselines.mpc_policy.FrozenPID", FakePID):
            policy = MPCPolicy(metadata, spec, model=BrokenModel())
        policy.get_action(obs)
        with self.assertRaises(KeyError):
            policy.get_action(obs)


if __name__ == "__main__":
    unittest.main()

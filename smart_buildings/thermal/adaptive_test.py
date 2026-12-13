"""Causal learning and independent handler control, including portable export."""

import copy
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest

import numpy as np

from smart_buildings.baselines.mpc_policy import MPCPolicy
from smart_buildings.thermal.features import BuildingAdapter
from smart_buildings.thermal.model import AdaptiveThermalModel, ThermalModel
from smart_buildings.thermal.model_test import fixture, toy_model
from smart_buildings.thermal.planner import CandidatePlanner
from smart_buildings.thermal.planner_test import FakePID


def two_handlers():
    metadata, spec, obs, _ = fixture(3)
    metadata.update(n_continuous_action=14, n_discrete_action=3,
                    ahu_zone_assignments={'ahu_1': ['room_1'], 'ahu_2': ['room_2', 'room_3']},
                    temp_indices=[0, 3], pressure_indices=[1, 4, 7],
                    recirculation_indices=[2, 5], water_indices=[6])
    metadata['zone_action_indices'] = {
        f'VAV_{i + 1}': {'supply_air_damper_percentage_command': 8 + 2 * i,
                         'reheat_valve_percentage_command': 9 + 2 * i} for i in range(3)}
    for field, constants in list(metadata['action_normalization_metadata'].items()):
        if field.startswith('ahu_1_'):
            metadata['action_normalization_metadata'][field.replace('ahu_1_', 'ahu_2_')] = constants.copy()
    spec['continuous_action'].shape = (14,)
    spec['discrete_action'].shape = (3,)
    action = {'continuous_action': np.zeros(14, dtype=np.float32),
              'discrete_action': np.ones(3, dtype=np.int32)}
    return metadata, spec, obs, action


class AdaptiveTest(unittest.TestCase):
    def test_confidence_gate_warms_up_then_rejects_harmful_corrections(self):
        metadata, spec, obs, action = fixture()
        action['discrete_action'][:] = 0
        adapter, prior = BuildingAdapter(metadata, spec), toy_model()
        model = AdaptiveThermalModel(prior, confidence_gate=True, gate_min_samples=16,
                                     error_decay=0.5, forgetting=1.0)
        following = obs.copy()
        following[list(adapter.zone_temp_indices)] += 0.3 / 5.0
        for _ in range(8):
            model.observe(adapter, obs, obs, action, following)
        self.assertFalse(model.trusted_zones().any())
        np.testing.assert_array_equal(model.predict_delta(adapter, obs, obs, action),
                                      prior.predict_delta(adapter, obs, obs, action))
        for _ in range(72):
            model.observe(adapter, obs, obs, action, following)
        self.assertTrue(model.trusted_zones().all())
        self.assertLess(np.mean(np.abs(model.predict_delta(adapter, obs, obs, action) - 0.3)), 0.03)
        for _ in range(3):
            model.observe(adapter, obs, obs, action, obs)
        self.assertFalse(model.trusted_zones().any())
        np.testing.assert_array_equal(model.predict_delta(adapter, obs, obs, action),
                                      prior.predict_delta(adapter, obs, obs, action))

    def test_imagined_predictions_do_not_update_confidence_gate(self):
        metadata, spec, obs, action = fixture()
        adapter = BuildingAdapter(metadata, spec)
        model = AdaptiveThermalModel(toy_model(), confidence_gate=True)
        model.observe(adapter, obs, obs, action, obs)
        before = [x.copy() for x in (model.counts, model.prior_error_ewma, model.adapted_error_ewma)]
        for _ in range(8):
            model.predict_next(adapter, obs, obs, action, metadata)
        for expected, actual in zip(before, (model.counts, model.prior_error_ewma, model.adapted_error_ewma)):
            np.testing.assert_array_equal(expected, actual)
        model.reset()
        self.assertIsNone(model.prior_error_ewma)
        self.assertEqual(len(model.trusted_zones()), 0)

    def test_learns_different_room_biases_without_changing_shared_prior(self):
        metadata, spec, obs, action = fixture()
        adapter, prior = BuildingAdapter(metadata, spec), toy_model()
        frozen = prior.thermal_coef.copy()
        model = AdaptiveThermalModel(prior)
        target = np.array([0.3, -0.2])
        following = obs.copy()
        following[list(adapter.zone_temp_indices)] += target / 5.0
        before = np.mean(np.abs(prior.predict_delta(adapter, obs, obs, action) - target))
        for _ in range(80):
            model.observe(adapter, obs, obs, action, following)
        after = np.mean(np.abs(model.predict_delta(adapter, obs, obs, action) - target))
        self.assertLess(after, before * 0.05)
        np.testing.assert_array_equal(prior.thermal_coef, frozen)

    def test_imagined_rollouts_never_train_and_reset_forgets_previous_building(self):
        metadata, spec, obs, action = fixture()
        adapter, model = BuildingAdapter(metadata, spec), AdaptiveThermalModel(toy_model())
        model.observe(adapter, obs, obs, action, obs)
        theta, covariance, counts = model.theta.copy(), model.covariance.copy(), model.counts.copy()
        previous, state = obs, obs
        for _ in range(12):
            following, _ = model.predict_next(adapter, state, previous, action, metadata)
            previous, state = state, following
        np.testing.assert_array_equal(model.theta, theta)
        np.testing.assert_array_equal(model.covariance, covariance)
        np.testing.assert_array_equal(model.counts, counts)
        model.reset()
        self.assertIsNone(model.theta)
        self.assertEqual(model.updates, 0)
        np.testing.assert_array_equal(model.predict_delta(adapter, obs, obs, action),
                                      toy_model().predict_delta(adapter, obs, obs, action))

    def test_rejects_initialization_artifacts_and_bounds_corrections(self):
        metadata, spec, obs, action = fixture()
        adapter, prior = BuildingAdapter(metadata, spec), toy_model()
        model = AdaptiveThermalModel(prior, correction_limit=0.2)
        invalid = obs.copy()
        invalid[list(adapter.zone_temp_indices)] = -59.0  # decoded zero Kelvin
        self.assertFalse(model.observe(adapter, invalid, invalid, action, obs))
        self.assertEqual(model.updates, 0)
        following = obs.copy()
        following[list(adapter.zone_temp_indices)] += 0.4  # +2 Kelvin
        for _ in range(100):
            model.observe(adapter, obs, obs, action, following)
        correction = model.predict_delta(adapter, obs, obs, action) - prior.predict_delta(adapter, obs, obs, action)
        self.assertTrue(np.all(np.abs(correction) <= 0.2 + 1e-9))

    def test_policy_uses_action_two_steps_ago_and_updates_pid_once(self):
        metadata, spec, obs, _ = fixture()
        with patch('smart_buildings.baselines.mpc_policy.FrozenPID', FakePID):
            policy = MPCPolicy(metadata, spec, model=toy_model(), adaptive=True, correction_scale=0)
        first = policy.get_action(obs)
        policy.baseline.action['continuous_action'][:] = 0.4
        second = policy.get_action(obs)
        with patch.object(policy.model, 'observe', wraps=policy.model.observe) as observe:
            policy.get_action(obs)
        self.assertEqual(observe.call_count, 1)
        supplied_action = observe.call_args.args[3]
        np.testing.assert_array_equal(supplied_action['continuous_action'], first['continuous_action'])
        self.assertFalse(np.array_equal(supplied_action['continuous_action'], second['continuous_action']))
        self.assertEqual(policy.baseline.calls, 3)
        policy.reset()
        self.assertEqual(policy.model.updates, 0)
        self.assertIsNone(policy.older_action)

    def test_adaptive_local_export_matches_live_stateful_controller(self):
        from smart_buildings.export_mpc import MODULE_PATHS, build_bundle
        from smart_buildings.export_mpc_test import real_policy_fixture
        root = Path(__file__).resolve().parents[2]
        config = dict(adaptive=True, adaptation_confidence_gate=True,
                      demand_water_reset=True, consistent_state_candidates=True,
                      local_search=True, horizon=2, local_max_candidates=8)
        model = toy_model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.npz'
            model.save(path)
            sources = {name: (root / name).read_text(encoding='utf-8') for name in MODULE_PATHS}
            source, _ = build_bundle(path.read_bytes(), sources, config, 'adaptive_parity')
        namespace = {'__name__': 'adaptive_bundle_test'}
        exec(compile(source, 'standalone.py', 'exec'), namespace)
        metadata, spec, obs = real_policy_fixture()
        live = MPCPolicy(metadata, spec, model=model, **config)
        exported = namespace['TransferPolicy'](metadata, spec)
        for t in range(48):
            current = obs.copy()
            current[:2] += 0.03 * np.sin(t / 3.0)
            expected, actual = live.get_action(current), exported.get_action(current)
            for key in expected:
                np.testing.assert_array_equal(expected[key], actual[key])
        self.assertGreater(live.model.updates, 0)
        self.assertEqual(live.model.updates, exported.model.updates)
        self.assertEqual(live.diagnostics['fallbacks'], 0)
        self.assertEqual(exported.diagnostics['fallbacks'], 0)

    def test_local_rest_preserves_other_handler_and_shared_heating(self):
        metadata, spec, obs, baseline = two_handlers()
        adapter = BuildingAdapter(metadata, spec)
        planner = CandidatePlanner(local_search=True)
        original = copy.deepcopy(baseline)
        rest = dict(planner.local_candidates(adapter, obs, obs, baseline, metadata, 'ahu_2'))['rest']
        self.assertEqual(rest['discrete_action'][0], 1)
        self.assertEqual(rest['discrete_action'][1], 0)
        self.assertEqual(rest['discrete_action'][2], 1)  # AHU 1 still needs hot water.
        np.testing.assert_array_equal(rest['continuous_action'][[0, 1, 2, 8, 9]],
                                      baseline['continuous_action'][[0, 1, 2, 8, 9]])
        for key in baseline:
            np.testing.assert_array_equal(baseline[key], original[key])

    def test_assist_can_start_one_idle_handler_for_a_hot_room(self):
        metadata, spec, obs, baseline = two_handlers()
        adapter = BuildingAdapter(metadata, spec)
        obs[adapter.zone_temp_indices[1]] = 2.0
        baseline['discrete_action'][:] = 0
        options = dict(CandidatePlanner(local_search=True).local_candidates(
            adapter, obs, obs, baseline, metadata, 'ahu_2'))
        self.assertNotIn('rest', options)
        assist = options['assist']
        np.testing.assert_array_equal(assist['discrete_action'][:2], [0, 1])
        self.assertEqual(float(adapter.native_action_value(
            'ahu_2_supply_air_temperature_setpoint', assist['continuous_action'][3])), 285.0)

    def test_local_search_budget_and_lower_energy_decision(self):
        class EnergyModel:
            def predict_next(self, adapter, obs, previous_obs, action, metadata=None):
                return obs.copy(), np.array([0.0, float(np.sum(action['discrete_action'][:2])), 0.0])
        metadata, spec, obs, baseline = two_handlers()
        adapter = BuildingAdapter(metadata, spec)
        action, info = CandidatePlanner(local_search=True, local_max_ahus=1,
                                        local_max_candidates=6, horizon=1, comfort_guard=False).choose(
            EnergyModel(), adapter, obs, obs, baseline, baseline, metadata)
        self.assertLessEqual(info['candidate_count'], 6)
        self.assertIn('rest@', info['mode'])
        self.assertEqual(int(np.sum(action['discrete_action'][:2])), 1)


if __name__ == '__main__':
    unittest.main()

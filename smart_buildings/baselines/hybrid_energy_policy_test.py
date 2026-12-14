"""Physical, causal and geometry checks without long simulator rollouts."""

import copy
import unittest
from unittest.mock import patch
import numpy as np

from smart_buildings.baselines.adaptive_inverse_policy import AdaptiveInversePolicy
from smart_buildings.baselines.hybrid_energy_policy import HybridEnergyPolicy
from smart_buildings.baselines.zone_demand_policy_test import fixture


class HybridEnergyPolicyTest(unittest.TestCase):
    def test_mixed_zones_and_nine_ahus_remain_valid(self):
        meta, spec, obs = fixture(ahus=9, temperature=np.tile([292., 299.], 9))
        p = HybridEnergyPolicy(meta, spec)
        action = p.get_action(obs)
        p.adapter.validate_action(action)
        self.assertTrue(np.all(action["discrete_action"][:9] == 1))
        self.assertEqual(p.diagnostics["fallbacks"], 0)

    def test_shared_water_pressure_can_drop_without_losing_requested_heat(self):
        meta, spec, obs = fixture(ahus=1, temperature=294., outside=294., water_temperature=340.)
        p = HybridEnergyPolicy(meta, spec)
        state = p._decode_state(obs)
        request = np.array([1., 1.])
        action, delivered = p._allocate_demands(request, state)
        pressure = p.adapter.native_action_value("differential_pressure_setpoint",
                    action["continuous_action"][p.adapter.water_action_indices["pressure"]])
        self.assertLess(pressure, 5.)
        np.testing.assert_allclose(delivered, request, atol=.06)
        self.assertGreater(p.diagnostics["energy_alternatives_selected"], 0)

    def test_commanded_water_does_not_create_instant_heating_capacity(self):
        meta, spec, obs = fixture(ahus=1, temperature=285., outside=260., water_temperature=290.)
        p = HybridEnergyPolicy(meta, spec)
        state = p._decode_state(obs)
        action = p._candidate(np.array([10., 10.]), state, "capacity")
        _, flows, _, discharge = p._plant(state, action)
        self.assertTrue(np.all(discharge[flows > 0] <= 290. + 1e-6))

    def test_candidate_search_does_not_train_or_mutate_model(self):
        meta, spec, obs = fixture(ahus=1, temperature=293.)
        p = HybridEnergyPolicy(meta, spec)
        state = p._decode_state(obs)
        model = p._ensure_inverse_model(state)
        before = copy.deepcopy(model.__dict__)
        p._allocate_demands(np.array([3., 2.]), state)
        for key, value in before.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(model.__dict__[key], value)
            else:
                self.assertEqual(model.__dict__[key], value)

    def test_geometry_preserves_mean_capacity_and_room_size_ratios(self):
        meta, spec, obs = fixture(ahus=1)
        meta["zone_areas_m2"] = {"VAV_1": 80., "VAV_2": 240.}
        p = HybridEnergyPolicy(meta, spec, use_geometry=True)
        state = p._decode_state(obs)
        model = p._ensure_inverse_model(state)
        np.testing.assert_allclose(model.areas, [80., 240.])
        self.assertAlmostEqual(p._geometry_capacity * np.mean(model.areas), 150. * 40.)
        gains = model.coefficients(False)[:, 0]
        self.assertAlmostEqual(gains[0] / gains[1], 3.)

    def test_missing_geometry_is_explicit_and_uses_existing_priors(self):
        meta, spec, obs = fixture(ahus=1)
        p = HybridEnergyPolicy(meta, spec, use_geometry=True)
        p.get_action(obs)
        self.assertFalse(p.diagnostics["geometry_available"])
        self.assertTrue(p.diagnostics["geometry_requested"])
        self.assertEqual(p.diagnostics["fallbacks"], 0)

    def test_actual_action_hook_and_two_step_labels_survive_energy_search(self):
        meta, spec, obs = fixture(ahus=1, temperature=293.)
        p = HybridEnergyPolicy(meta, spec)
        action = p.get_action(obs)
        actual = {key: value.copy() for key, value in action.items()}
        actual["discrete_action"][:] = 0
        p.record_applied_action(actual)
        p.get_action(fixture(ahus=1, temperature=293.1)[2])
        model = p._inverse_model
        with patch.object(model, "observe", wraps=model.observe) as observe:
            p.get_action(fixture(ahus=1, temperature=293.2)[2])
        np.testing.assert_array_equal(observe.call_args.args[4], 0.)
        self.assertEqual(model.updates, 1)

    def test_reset_and_invalid_burnin_are_safe(self):
        meta, spec, obs = fixture(ahus=1, temperature=293.)
        p = HybridEnergyPolicy(meta, spec)
        p.get_action(obs)
        p.reset()
        self.assertIsNone(p._inverse_model)
        action = p.get_action(fixture(ahus=1, temperature=0.)[2])
        np.testing.assert_array_equal(action["discrete_action"], 0)
        self.assertEqual(p.diagnostics["energy_searches"], 0)


if __name__ == "__main__":
    unittest.main()

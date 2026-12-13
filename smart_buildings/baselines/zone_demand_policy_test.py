"""Public-interface checks for zone demand allocation and delayed feedback."""

from types import SimpleNamespace
import unittest

import numpy as np

from smart_buildings.baselines.zone_demand_policy import AIR_KW_PER_M3S_K, ZoneDemandPolicy
from smart_buildings.thermal.features import BuildingAdapter


def fixture(ahus=3, zones_per_ahu=2, temperature=295.5, occupancy=10., hour=12.,
            outside=285., water_temperature=340.):
    fields = ["hod_sin_000", "hod_cos_000", "dow_sin_000", "dow_cos_000",
              "comfort_mode_now", "comfort_mode_soon", "num_occupants", "hws_supply_water_temperature_sensor"]
    values = [np.sin(hour * np.pi / 12), np.cos(hour * np.pi / 12), 0., 1.,
              float(6 <= hour < 19), float(5 <= hour < 19), occupancy, (water_temperature - 330) / 20]
    n = ahus * zones_per_ahu
    temperatures = np.broadcast_to(temperature, (n,))
    for ahu in range(1, ahus + 1):
        fields.append(f"ahs_ahu_{ahu}_outside_air_temperature_sensor")
        values.append(outside)
    for zone in range(1, n + 1):
        fields.extend([f"VAV_{zone}_zone_air_temperature_sensor", f"VAV_{zone}_zone_air_heating_temperature_setpoint_sensor",
                       f"VAV_{zone}_zone_air_cooling_temperature_setpoint_sensor", f"VAV_{zone}_supply_air_flowrate_setpoint"])
        values.extend([(temperatures[zone - 1] - 295) / 5, 294., 297., 2.])
    def norm(low, high):
        return {"min_native_value": low, "max_native_value": high,
                "min_normalized_value": -1., "max_normalized_value": 1.}
    normalizers = {"supply_water_temperature_setpoint": norm(310, 350),
                   "differential_pressure_setpoint": norm(0, 20),
                   "supply_air_damper_percentage_command": norm(0, 1),
                   "reheat_valve_percentage_command": norm(0, 1)}
    for ahu in range(1, ahus + 1):
        for field, bounds in (("supply_air_temperature_setpoint", (285, 305)),
                              ("supply_air_static_pressure_setpoint", (0, 2000)),
                              ("recirculation_percentage_command", (0, 1))):
            normalizers[f"ahu_{ahu}_{field}"] = norm(*bounds)
    meta = {"observation_field_names": fields, "n_continuous_action": 3 * ahus + 2 + 2 * n,
            "n_discrete_action": ahus + 1, "temp_indices": [3 * i for i in range(ahus)],
            "pressure_indices": [3 * i + 1 for i in range(ahus)] + [3 * ahus + 1],
            "recirculation_indices": [3 * i + 2 for i in range(ahus)], "water_indices": [3 * ahus],
            "ahu_zone_assignments": {f"ahu_{i + 1}": [f"room_{i * zones_per_ahu + j + 1}" for j in range(zones_per_ahu)] for i in range(ahus)},
            "zone_action_indices": {f"VAV_{i + 1}": {"supply_air_damper_percentage_command": 3 * ahus + 2 + 2 * i,
                                                      "reheat_valve_percentage_command": 3 * ahus + 3 + 2 * i} for i in range(n)},
            "observation_normalization_metadata": {"zone_air_temperature_sensor": {"sample_mean": 295., "sample_std": 5., "sample_variance": 25.},
                                                    "supply_water_temperature_sensor": {"sample_mean": 330., "sample_variance": 400.}},
            "action_normalization_metadata": normalizers, "morning_start_hour": 6, "evening_start_hour": 19,
            "comfort_temp_window": [294., 297.], "eco_temp_window": [289., 300.]}
    spec = {"continuous_action": SimpleNamespace(shape=(meta["n_continuous_action"],), minimum=-1., maximum=1.),
            "discrete_action": SimpleNamespace(shape=(meta["n_discrete_action"],), minimum=0, maximum=1)}
    return meta, spec, np.asarray(values, dtype=np.float32)


class ZoneDemandPolicyTest(unittest.TestCase):
    def test_mixed_hot_cold_zones_do_not_cancel_nine_ahus(self):
        meta, spec, obs = fixture(ahus=9, temperature=np.tile([292., 299.], 9))
        policy = ZoneDemandPolicy(meta, spec)
        action = policy.get_action(obs)
        np.testing.assert_array_equal(action["discrete_action"], np.ones(10, dtype=int))
        self.assertGreater(policy._requested_kw[0], 0)
        self.assertLess(policy._requested_kw[1], 0)
        self.assertEqual(policy.diagnostics["fallbacks"], 0)

    def test_preventive_drift_starts_inside_actual_band(self):
        meta, spec, obs = fixture(ahus=1, temperature=[294.4, 295.5])
        policy = ZoneDemandPolicy(meta, spec)
        self.assertEqual(policy.get_action(obs)["discrete_action"][0], 0)
        next_obs = fixture(ahus=1, temperature=[294.2, 295.5])[2]
        self.assertEqual(policy.get_action(next_obs)["discrete_action"][0], 1)
        self.assertGreater(policy._requested_kw[0], 0)
        self.assertGreater(policy.adapter.zone_temperatures(next_obs)[0], 294.)

    def test_empty_setback_and_signal_gated_prestart(self):
        meta, spec, obs = fixture(ahus=1, occupancy=0, hour=12.)
        policy = ZoneDemandPolicy(meta, spec)
        np.testing.assert_array_equal(policy.get_action(obs)["discrete_action"], 0)
        cold = fixture(ahus=1, occupancy=0, hour=5.5, temperature=290.)[2]
        action = policy.get_action(cold)
        np.testing.assert_array_equal(action["discrete_action"], 1)
        self.assertEqual(policy.diagnostics["prestart_steps"], 1)
        policy.reset()
        holiday = cold.copy()
        holiday[policy.adapter.field_indices["comfort_mode_soon"]] = 0
        np.testing.assert_array_equal(policy.get_action(holiday)["discrete_action"], 0)

    def test_occupied_uses_per_zone_live_bands_but_prestart_uses_future_band(self):
        meta, spec, obs = fixture(ahus=1, temperature=294.5)
        policy = ZoneDemandPolicy(meta, spec)
        obs[policy.adapter.field_indices["VAV_1_zone_air_heating_temperature_setpoint_sensor"]] = 296.
        obs[policy.adapter.field_indices["VAV_1_zone_air_cooling_temperature_setpoint_sensor"]] = 299.
        obs[policy.adapter.field_indices["VAV_2_zone_air_heating_temperature_setpoint_sensor"]] = 292.
        obs[policy.adapter.field_indices["VAV_2_zone_air_cooling_temperature_setpoint_sensor"]] = 296.
        state = policy._decode_state(obs)
        np.testing.assert_array_equal(state.low, [296., 292.])
        self.assertGreater(policy._requests(state)[0], 0)
        self.assertEqual(policy._requests(state)[1], 0)
        after_hours = fixture(ahus=1, hour=22., occupancy=2., temperature=290.)[2]
        for indices, value in zip(policy.adapter._band_indices, (289., 300.)):
            after_hours[indices] = value
        np.testing.assert_array_equal(policy._decode_state(after_hours).low, 289.)
        before_start = fixture(ahus=1, hour=5.5, occupancy=0., temperature=290.)[2]
        for indices, value in zip(policy.adapter._band_indices, (289., 300.)):
            before_start[indices] = value
        future = policy._decode_state(before_start)
        self.assertTrue(future.prestart)
        np.testing.assert_array_equal(future.low, 294.)

    def test_zone_mode_has_distinct_entry_and_exit_thresholds(self):
        meta, spec, obs = fixture(ahus=1, temperature=294.10)
        policy = ZoneDemandPolicy(meta, spec, trend_lookahead_steps=0.)
        policy.get_action(obs)
        np.testing.assert_array_equal(policy._zone_modes, 1)
        policy.get_action(fixture(ahus=1, temperature=294.16)[2])
        np.testing.assert_array_equal(policy._zone_modes, 1)
        policy.get_action(fixture(ahus=1, temperature=294.20)[2])
        np.testing.assert_array_equal(policy._zone_modes, 0)
        policy.get_action(fixture(ahus=1, temperature=294.14)[2])
        np.testing.assert_array_equal(policy._zone_modes, 0)

    def test_flow_preserving_minimum_pressure_and_plant_caps(self):
        meta, spec, obs = fixture(ahus=1, temperature=300., outside=310.)
        policy = ZoneDemandPolicy(meta, spec)
        state = policy._decode_state(obs)
        action, _ = policy._allocate_demands(np.array([-2., -2.]), state)
        _, flow, _, discharge = policy._plant(state, action)
        roles = policy.adapter.ahu_action_indices["ahu_1"]
        pressure = policy.adapter.native_action_value("ahu_1_supply_air_static_pressure_setpoint", action["continuous_action"][roles["pressure"]])
        self.assertAlmostEqual(pressure, 200., places=3)
        np.testing.assert_allclose(flow, 2 / (AIR_KW_PER_M3S_K * 7), rtol=1e-5)
        self.assertTrue(np.all(discharge <= 308.15))
        capped = ZoneDemandPolicy(meta, spec, ahu_capacity_m3s=.2)
        action, _ = capped._allocate_demands(np.array([-100., -100.]), capped._decode_state(obs))
        self.assertLessEqual(capped._plant(capped._decode_state(obs), action)[1].sum(), .2 + 1e-9)
        capped.adapter.validate_action(action)

    def test_observed_cold_tank_is_not_instantly_commanded_hot(self):
        meta, spec, obs = fixture(ahus=1, water_temperature=290.)
        policy = ZoneDemandPolicy(meta, spec)
        state = policy._decode_state(obs)
        action, delivered = policy._allocate_demands(np.array([5., 5.]), state)
        _, _, supply, discharge = policy._plant(state, action)
        self.assertEqual(action["discrete_action"][-1], 1)
        np.testing.assert_allclose(discharge, supply, atol=1e-7)
        self.assertTrue(np.all(delivered <= 0))
        index = policy.adapter.water_action_indices["temperature"]
        self.assertGreater(policy.adapter.native_action_value("supply_water_temperature_setpoint", action["continuous_action"][index]), 320.)

    def test_integrator_freezes_when_unreachable_and_clears_empty(self):
        meta, spec, obs = fixture(ahus=1, temperature=280., water_temperature=285., outside=250.)
        policy = ZoneDemandPolicy(meta, spec)
        for _ in range(50):
            policy.get_action(obs)
        np.testing.assert_array_equal(policy.integral, 0)
        empty = fixture(ahus=1, occupancy=0, temperature=295.5)[2]
        np.testing.assert_array_equal(policy.get_action(empty)["discrete_action"], 0)

    def test_burnin_does_not_heat_zero_kelvin_or_learn(self):
        meta, spec, obs = fixture(ahus=1, temperature=0.)
        policy = ZoneDemandPolicy(meta, spec)
        for _ in range(2):
            action = policy.get_action(obs)
            np.testing.assert_array_equal(action["discrete_action"], 0)
            np.testing.assert_array_equal(policy.integral, 0)
        valid = policy._decode_state(fixture(ahus=1)[2])
        self.assertIsNone(policy.revealed_transition(valid))
        self.assertEqual(policy.diagnostics["invalid_observations"], 2)
        self.assertEqual(policy.diagnostics["fallbacks"], 0)

    def test_revealed_transition_uses_two_step_old_executed_action(self):
        class Recording(ZoneDemandPolicy):
            def _requests(self, state):
                return np.full(len(self.zone_ids), float(state.step + 1))
        meta, spec, obs = fixture(ahus=1)
        policy = Recording(meta, spec)
        first = policy.get_action(obs)
        executed = {name: value.copy() for name, value in first.items()}
        executed["discrete_action"][:] = 0
        policy.record_applied_action(executed)
        second_obs = fixture(ahus=1, temperature=295.6)[2]
        policy.get_action(second_obs)
        current = policy._decode_state(fixture(ahus=1, temperature=295.7)[2])
        transition = policy.revealed_transition(current)
        np.testing.assert_array_equal(transition["action"]["discrete_action"], 0)
        np.testing.assert_allclose(transition["before"].temperatures, 295.6, atol=1e-5)
        np.testing.assert_allclose(transition["context"].temperatures, 295.5, atol=1e-5)
        self.assertEqual(len(policy._history), 2)

    def test_native_action_bounds_and_physical_floors(self):
        rng = np.random.default_rng(11)
        meta, spec, obs = fixture(ahus=9, temperature=rng.uniform(280., 310., 18))
        policy = ZoneDemandPolicy(meta, spec)
        action = policy.get_action(obs)
        policy.adapter.validate_action(action)
        for ahu, roles in policy.adapter.ahu_action_indices.items():
            if action["discrete_action"][roles["run"]]:
                pressure = policy.adapter.native_action_value(f"{ahu}_supply_air_static_pressure_setpoint", action["continuous_action"][roles["pressure"]])
                self.assertGreaterEqual(pressure, 200. - 1e-4)
            recirc = policy.adapter.native_action_value(f"{ahu}_recirculation_percentage_command", action["continuous_action"][roles["recirculation"]])
            self.assertLessEqual(recirc, .7 + 1e-6)
        for indices in policy.adapter.zone_action_indices.values():
            damper = policy.adapter.native_action_value("supply_air_damper_percentage_command", action["continuous_action"][indices["supply_air_damper_percentage_command"]])
            self.assertGreaterEqual(damper, .1 - 1e-6)


if __name__ == "__main__":
    unittest.main()

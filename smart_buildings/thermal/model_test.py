"""Checks for physical forcing, portable weights and public-interface rollouts."""

from io import BytesIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from smart_buildings.thermal.features import BuildingAdapter
from smart_buildings.thermal.model import (
    COMPONENT_FEATURES, THERMAL_FEATURES, ThermalModel, forcing, with_time_context, zone_features,
)


def fixture(zones=2):
    fields = ["ahs_ahu_1_outside_air_temperature_sensor", "hod_sin_000", "hod_cos_000",
              "dow_sin_000", "dow_cos_000", "comfort_mode_now", "comfort_mode_soon", "num_occupants"]
    values = [305., 0., 1., 0., 1., 0., 0., -125. / 126.]
    for z in range(1, zones + 1):
        fields += [f"VAV_{z}_zone_air_temperature_sensor",
                   f"VAV_{z}_zone_air_heating_temperature_setpoint_sensor",
                   f"VAV_{z}_zone_air_cooling_temperature_setpoint_sensor"]
        values += [0., 294., 297.]
    norm = lambda low, high: {"min_native_value": low, "max_native_value": high,
                              "min_normalized_value": -1., "max_normalized_value": 1.}
    metadata = {
        "observation_field_names": fields,
        "n_continuous_action": 5 + 2 * zones, "n_discrete_action": 2,
        "ahu_zone_assignments": {"ahu_1": [f"room_{z}" for z in range(1, zones + 1)]},
        "temp_indices": [0], "pressure_indices": [1, 4],
        "recirculation_indices": [2], "water_indices": [3],
        "zone_action_indices": {f"VAV_{z}": {"supply_air_damper_percentage_command": 5 + 2 * (z - 1),
                                                "reheat_valve_percentage_command": 6 + 2 * (z - 1)} for z in range(1, zones + 1)},
        "observation_normalization_metadata": {"zone_air_temperature_sensor": {"sample_mean": 295., "sample_variance": 25.}},
        "action_normalization_metadata": {
            "ahu_1_supply_air_temperature_setpoint": norm(285, 305),
            "ahu_1_supply_air_static_pressure_setpoint": norm(0, 2000),
            "ahu_1_recirculation_percentage_command": norm(0, 1),
            "supply_water_temperature_setpoint": norm(300, 360),
            "differential_pressure_setpoint": norm(0, 20),
            "supply_air_damper_percentage_command": norm(0, 1),
            "reheat_valve_percentage_command": norm(0, 1),
        },
        "morning_start_hour": 6, "evening_start_hour": 19,
        "comfort_temp_window": [294, 297], "eco_temp_window": [289, 298],
    }
    spec = {"continuous_action": SimpleNamespace(shape=(5 + 2 * zones,), low=-1., high=1.),
            "discrete_action": SimpleNamespace(shape=(2,), low=0, high=1)}
    action = {"continuous_action": np.full(5 + 2 * zones, -1.), "discrete_action": np.array([1, 0])}
    action["continuous_action"][1] = 1.
    action["continuous_action"][2] = 1.
    for z in range(zones):
        action["continuous_action"][5 + 2 * z] = 1.
    return metadata, spec, np.asarray(values), action


def toy_model():
    thermal = np.zeros(len(THERMAL_FEATURES) + 1)
    thermal[1 + THERMAL_FEATURES.index("air_heat_transfer")] = 0.25
    component = np.zeros((len(COMPONENT_FEATURES) + 1, 3))
    component[1 + COMPONENT_FEATURES.index("fan_power"), 1:] = 0.1
    return ThermalModel(np.zeros(len(THERMAL_FEATURES)), np.ones(len(THERMAL_FEATURES)), thermal,
                        np.zeros(len(COMPONENT_FEATURES)), np.ones(len(COMPONENT_FEATURES)), component)


class ThermalModelTest(unittest.TestCase):
    def test_time_context_does_not_replace_temperature_or_mutate_input(self):
        metadata, spec, obs, _ = fixture(2)
        adapter = BuildingAdapter(metadata, spec)
        older = obs.copy()
        older[adapter.field_indices["hod_sin_000"]] = 0.5
        older[list(adapter.zone_temp_indices)] = -1.
        actual = with_time_context(adapter, obs, older)
        np.testing.assert_array_equal(adapter.zone_temperatures(actual), adapter.zone_temperatures(obs))
        self.assertEqual(actual[adapter.field_indices["hod_sin_000"]], 0.5)
        self.assertEqual(obs[adapter.field_indices["hod_sin_000"]], 0.)
    def test_exact_prefixed_action_normalizers_drive_air_forcing(self):
        metadata, spec, obs, action = fixture()
        adapter = BuildingAdapter(metadata, spec)
        values = forcing(adapter, obs, action)
        self.assertEqual(values["pressure"][0], 2000.)
        self.assertEqual(values["supply"][0], 285.)
        self.assertEqual(values["recirculation"][0], 0.7)
        np.testing.assert_allclose(values["airflow"], np.sqrt(2.))
        action["discrete_action"][0] = 0
        np.testing.assert_array_equal(forcing(adapter, obs, action)["airflow"], 0.)

    def test_shared_model_supports_different_zone_counts(self):
        model = toy_model()
        for zones in (1, 5):
            metadata, spec, obs, action = fixture(zones)
            adapter = BuildingAdapter(metadata, spec)
            delta = model.predict_delta(adapter, obs, obs, action)
            self.assertEqual(delta.shape, (zones,))
            self.assertTrue(np.all(delta < 0))
            following, costs = model.predict_next(adapter, obs, obs, action, metadata)
            self.assertEqual(following.shape, obs.shape)
            np.testing.assert_allclose(adapter.zone_temperatures(following), 295 + delta, atol=2e-5)
            self.assertTrue(np.all(costs >= 0))
            self.assertEqual(costs.shape, (3,))

    def test_prediction_does_not_mutate_inputs(self):
        metadata, spec, obs, action = fixture()
        original_obs = obs.copy()
        original_action = action["continuous_action"].copy()
        toy_model().predict_next(BuildingAdapter(metadata, spec), obs, obs, action, metadata)
        np.testing.assert_array_equal(obs, original_obs)
        np.testing.assert_array_equal(action["continuous_action"], original_action)

    def test_clock_and_comfort_band_advance(self):
        metadata, spec, obs, action = fixture()
        adapter = BuildingAdapter(metadata, spec)
        hour = 5 + 55 / 60
        obs[adapter.field_indices["hod_sin_000"]] = np.sin(hour * 2 * np.pi / 24)
        obs[adapter.field_indices["hod_cos_000"]] = np.cos(hour * 2 * np.pi / 24)
        obs[adapter.field_indices["comfort_mode_soon"]] = 1.
        obs = obs.astype(np.float32)
        following, _ = toy_model().predict_next(adapter, obs, obs, action, metadata)
        self.assertEqual(following[adapter.field_indices["comfort_mode_now"]], 1.)
        low, high = adapter.zone_bands(following)
        np.testing.assert_array_equal(low, 294.)
        np.testing.assert_array_equal(high, 297.)

    def test_save_load_roundtrip_and_embedded_bytes(self):
        model = toy_model()
        metadata, spec, obs, action = fixture()
        adapter = BuildingAdapter(metadata, spec)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            model.save(path)
            loaded = ThermalModel.load(BytesIO(path.read_bytes()))
        np.testing.assert_array_equal(loaded.predict_delta(adapter, obs, obs, action),
                                      model.predict_delta(adapter, obs, obs, action))

    def test_invalid_model_and_nonfinite_observations_rejected(self):
        model = toy_model()
        with self.assertRaises(ValueError):
            ThermalModel(model.thermal_mean, np.zeros_like(model.thermal_scale), model.thermal_coef,
                         model.component_mean, model.component_scale, model.component_coef)
        metadata, spec, obs, action = fixture()
        obs[0] = np.nan
        with self.assertRaises(ValueError):
            model.predict_delta(BuildingAdapter(metadata, spec), obs, obs, action)


if __name__ == "__main__":
    unittest.main()

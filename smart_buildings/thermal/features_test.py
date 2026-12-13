"""Contract checks for feature decoding and strict hybrid action validation."""

import unittest
from types import SimpleNamespace

import numpy as np

from smart_buildings.thermal.features import BuildingAdapter, validate_action


def fixture(zone_count=2):
    fields = ["ahs_ahu_7_supply_air_temperature_sensor", "hws_differential_pressure_setpoint"]
    for zone in range(zone_count):
        fields.append(f"VAV_{zone + 1}_zone_air_temperature_sensor")
    fields.extend(["VAV_1_zone_air_heating_temperature_setpoint_sensor", "hod_sin_000"])
    n_continuous = 5 + 2 * zone_count
    spec = {
        "continuous_action": SimpleNamespace(shape=(n_continuous,), minimum=-1.0, maximum=1.0),
        "discrete_action": SimpleNamespace(shape=(2,), minimum=0, maximum=1),
    }
    metadata = {
        "observation_field_names": fields,
        "n_continuous_action": n_continuous,
        "n_discrete_action": 2,
        "ahu_zone_assignments": {"ahu_7": [f"room_{i + 1}" for i in range(zone_count)]},
        "temp_indices": [2], "pressure_indices": [0, 4],
        "recirculation_indices": [1], "water_indices": [3],
        "zone_action_indices": {f"VAV_{i + 1}": {
            "reheat_valve_percentage_command": 5 + 2 * i,
            "supply_air_damper_percentage_command": 6 + 2 * i,
        } for i in range(zone_count)},
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_variance": 25.0},
            "supply_air_temperature_sensor": {"sample_mean": 290.0, "sample_variance": 25.0},
            "differential_pressure_setpoint": {"sample_mean": 10.0, "sample_variance": 36.0},
        },
        "action_normalization_metadata": {
            "ahu_7_supply_air_temperature_setpoint": {
                "min_native_value": 285.0, "max_native_value": 305.0,
                "min_normalized_value": -1.0, "max_normalized_value": 1.0,
            },
        },
    }
    obs = np.array([288.0, 0.5] + [0.2 * (i + 1) for i in range(zone_count)] + [294.0, 0.25])
    action = {"continuous_action": np.zeros(n_continuous), "discrete_action": np.array([1, 0])}
    return metadata, spec, obs, action


class BuildingAdapterTest(unittest.TestCase):
    def test_exact_measurement_normalization_keeps_grouped_ahu_raw(self):
        metadata, spec, obs, _ = fixture()
        adapter = BuildingAdapter(metadata, spec)
        decoded = adapter.decode_observation(obs)
        self.assertEqual(decoded["ahs_ahu_7_supply_air_temperature_sensor"], 288.0)
        self.assertEqual(decoded["hws_differential_pressure_setpoint"], 13.0)
        np.testing.assert_allclose(adapter.zone_temperatures(obs), [296.0, 297.0])
        self.assertEqual(decoded["hod_sin_000"], 0.25)

    def test_exact_prefixed_normalizer_is_used_when_provided(self):
        metadata, spec, obs, _ = fixture()
        metadata["observation_normalization_metadata"]["ahu_7_supply_air_temperature_sensor"] = {
            "sample_mean": 290.0, "sample_std": 5.0,
        }
        obs[0] = -0.4
        adapter = BuildingAdapter(metadata, spec)
        self.assertEqual(adapter.decode_observation(obs)["ahs_ahu_7_supply_air_temperature_sensor"], 288.0)

    def test_interleaved_action_indices_and_room_mapping(self):
        metadata, spec, _, _ = fixture()
        adapter = BuildingAdapter(metadata, spec)
        self.assertEqual(adapter.zone_to_ahu["VAV_2"], "ahu_7")
        self.assertEqual(adapter.ahu_action_indices["ahu_7"]["temperature"], 2)
        self.assertEqual(adapter.ahu_action_indices["ahu_7"]["pressure"], 0)
        self.assertEqual(adapter.water_action_indices["pressure"], 4)
        self.assertEqual(adapter.zone_action_indices["VAV_2"]["supply_air_damper_percentage_command"], 8)

    def test_multiple_ahus_follow_metadata_role_order(self):
        metadata, spec, _, _ = fixture()
        spec["continuous_action"].shape = (12,)
        spec["discrete_action"].shape = (3,)
        metadata.update({
            "n_continuous_action": 12, "n_discrete_action": 3,
            "ahu_zone_assignments": {"ahu_7": ["room_2"], "ahu_2": ["room_1"]},
            "temp_indices": [8, 1], "pressure_indices": [4, 9, 0],
            "recirculation_indices": [2, 5], "water_indices": [3],
            "zone_action_indices": {
                "VAV_1": {"reheat_valve_percentage_command": 6,
                          "supply_air_damper_percentage_command": 7},
                "VAV_2": {"reheat_valve_percentage_command": 10,
                          "supply_air_damper_percentage_command": 11},
            },
        })
        adapter = BuildingAdapter(metadata, spec)
        self.assertEqual(adapter.ahu_ids, ("ahu_7", "ahu_2"))
        self.assertEqual(adapter.ahu_action_indices["ahu_7"]["temperature"], 8)
        self.assertEqual(adapter.ahu_action_indices["ahu_2"]["temperature"], 1)
        self.assertEqual(adapter.ahu_action_indices["ahu_2"]["run"], 1)
        self.assertEqual(adapter.water_action_indices["run"], 2)
        self.assertEqual(adapter.zone_to_ahu, {"VAV_2": "ahu_7", "VAV_1": "ahu_2"})

    def test_optional_band_sensor_missing_and_variable_zone_count(self):
        for count in (1, 5):
            metadata, spec, obs, _ = fixture(count)
            adapter = BuildingAdapter(metadata, spec)
            self.assertEqual(len(adapter.zone_ids), count)
            low, high = adapter.zone_bands(obs)
            self.assertEqual(low[0], 294.0)
            self.assertTrue(np.all(np.isnan(high)))
            self.assertEqual(adapter.decode_history([obs, obs]).shape, (2, len(obs)))
            self.assertEqual(adapter.decode_history([]).shape, (0, len(obs)))

    def test_native_action_roundtrip_and_bounds(self):
        metadata, spec, _, _ = fixture()
        adapter = BuildingAdapter(metadata, spec)
        field = "ahu_7_supply_air_temperature_setpoint"
        normalized = np.array([-1.0, 0.0, 0.7, 1.0])
        native = adapter.native_action_value(field, normalized)
        np.testing.assert_allclose(adapter.normalized_action_value(field, native), normalized)
        with self.assertRaises(ValueError):
            adapter.normalized_action_value(field, 310.0)
        with self.assertRaises(KeyError):
            adapter.native_action_value("supply_air_temperature_setpoint", 0.0)

    def test_scalar_action_conversions_match_arrays_and_reject_invalid_values(self):
        metadata, spec, _, _ = fixture()
        adapter = BuildingAdapter(metadata, spec)
        field = "ahu_7_supply_air_temperature_setpoint"
        for value in (-1.0, -0.3, np.float32(0.7), 1.0):
            scalar = adapter.native_action_value(field, value)
            vector = adapter.native_action_value(field, np.array([value]))
            self.assertEqual(scalar, vector[0])
            self.assertEqual(adapter.normalized_action_value(field, scalar),
                             adapter.normalized_action_value(field, vector)[0])
        for value in (np.nan, np.inf, -1.01, 1.01):
            with self.subTest(value=value), self.assertRaises(ValueError):
                adapter.native_action_value(field, value)
        for value in (np.nan, np.inf, 284.0, 306.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                adapter.normalized_action_value(field, value)

    def test_custom_device_requires_explicit_measurement_mapping(self):
        metadata, spec, obs, _ = fixture()
        metadata["observation_field_names"][0] = "custom_device_supply_air_temperature_sensor"
        obs[0] = -0.4
        unmapped = BuildingAdapter(metadata, spec)
        self.assertEqual(unmapped.decode_observation(obs)[metadata["observation_field_names"][0]], -0.4)
        metadata["observation_measurement_names"] = {
            "custom_device_supply_air_temperature_sensor": "supply_air_temperature_sensor"
        }
        obs[0] = -0.4
        adapter = BuildingAdapter(metadata, spec)
        self.assertEqual(adapter.decode_observation(obs)[metadata["observation_field_names"][0]], 288.0)

    def test_zero_variance_inverse_matches_sensor_normalizer(self):
        metadata, spec, obs, _ = fixture()
        metadata["observation_normalization_metadata"]["zone_air_temperature_sensor"] = {
            "sample_mean": 296.0, "sample_variance": 0.0,
        }
        adapter = BuildingAdapter(metadata, spec)
        np.testing.assert_array_equal(adapter.zone_temperatures(obs), [296.0, 296.0])

    def test_invalid_observation_and_metadata_are_rejected(self):
        metadata, spec, obs, _ = fixture()
        adapter = BuildingAdapter(metadata, spec)
        with self.assertRaises(ValueError):
            adapter.zone_temperatures(obs[:-1])
        obs[0] = np.nan
        with self.assertRaises(ValueError):
            adapter.decode_observation(obs)
        metadata["temp_indices"] = [999]
        with self.assertRaises(ValueError):
            BuildingAdapter(metadata, spec)


class ValidateActionTest(unittest.TestCase):
    def test_valid_result_has_independent_correctly_typed_arrays(self):
        _, spec, _, action = fixture()
        checked = validate_action(action, spec)
        self.assertEqual(checked["continuous_action"].dtype, np.float32)
        self.assertEqual(checked["discrete_action"].dtype, np.int32)
        checked["continuous_action"][0] = 0.5
        self.assertEqual(action["continuous_action"][0], 0.0)

    def test_fractional_nonbinary_nan_and_out_of_bounds_are_rejected_before_cast(self):
        _, spec, _, action = fixture()
        for bits in ([0.5, 1], [0, 2], [0, np.nan], [0, np.inf]):
            with self.subTest(bits=bits), self.assertRaises(ValueError):
                validate_action({**action, "discrete_action": bits}, spec)
        for value in (np.nan, np.inf, 1.0 + 1e-9, -1.01):
            candidate = action["continuous_action"].copy()
            candidate[0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_action({**action, "continuous_action": candidate}, spec)

    def test_wrong_shapes_and_non_numeric_actions_are_rejected(self):
        _, spec, _, action = fixture()
        for values in ([[0, 1]], [0], ["0", "1"], [0j, 1j]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_action({**action, "discrete_action": values}, spec)

    def test_box_low_high_bounds_are_respected(self):
        _, spec, _, action = fixture()
        spec["continuous_action"] = SimpleNamespace(
            shape=action["continuous_action"].shape,
            low=np.full(action["continuous_action"].shape, -0.2),
            high=np.full(action["continuous_action"].shape, 0.3),
        )
        validate_action(action, spec)
        action["continuous_action"][0] = 0.31
        with self.assertRaises(ValueError):
            validate_action(action, spec)


if __name__ == "__main__":
    unittest.main()

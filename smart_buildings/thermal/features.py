"""Decode the competition interface without accessing simulator internals.

Sensor normalization applies to exact measurement names, not temperature-name
suffixes. In particular ``ahs_ahu_1_supply_air_temperature_sensor`` contains
the measurement ``ahu_1_supply_air_temperature_sensor``; it must not inherit
the normalizer for ``supply_air_temperature_sensor``.

This adapter is stateless. Keep observation/action history in the collector or
policy so delayed sensors can be aligned explicitly during model fitting.
Auxiliary features (time encodings, comfort flags and encoded occupancy) retain
their provided encoding; the sensor normalizer does not describe these fields.
"""

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np


CONTINUOUS = "continuous_action"
DISCRETE = "discrete_action"
_ZONE_TEMP = "zone_air_temperature_sensor"
_HEATING_BAND = "zone_air_heating_temperature_setpoint_sensor"
_COOLING_BAND = "zone_air_cooling_temperature_setpoint_sensor"
_ZONE_ACTIONS = (
    "supply_air_damper_percentage_command",
    "reheat_valve_percentage_command",
)


def _numeric_array(value, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "buif":
        raise ValueError(f"{name} must contain real numeric values")
    array = array.astype(np.float64, copy=False)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains a non-finite value")
    return array


def validate_action(action: Mapping[str, Any], action_spec) -> dict[str, np.ndarray]:
    """Check the original values before casting binary actions to integers.

    Returns independent, correctly typed arrays. This rejects fractional run
    bits and values that an integer/float32 cast could silently truncate.
    """
    if not isinstance(action, Mapping):
        raise ValueError("action must be a mapping")
    if set(action) != {CONTINUOUS, DISCRETE}:
        raise ValueError("action must have continuous_action and discrete_action only")
    result = {}
    for name, dtype in ((CONTINUOUS, np.float32), (DISCRETE, np.int32)):
        values = _numeric_array(action[name], name)
        spec = action_spec[name]
        expected_shape = tuple(spec.shape)
        if values.shape != expected_shape:
            raise ValueError(f"{name} shape {values.shape}, expected {expected_shape}")
        if name == DISCRETE and not np.all((values == 0) | (values == 1)):
            raise ValueError("discrete_action must contain only 0 or 1")
        lower = getattr(spec, "minimum", None)
        if lower is None:
            lower = getattr(spec, "low", -1.0 if name == CONTINUOUS else 0)
        upper = getattr(spec, "maximum", None)
        if upper is None:
            upper = getattr(spec, "high", 1.0)
        if np.any(values < lower) or np.any(values > upper):
            raise ValueError(f"{name} is outside action_spec bounds")
        result[name] = values.astype(dtype, copy=True)
    return result


class BuildingAdapter:
    """Metadata-driven indices and sensor/action conversions for one building.

    ``zone_ids`` follows the temperature sensor order in field_names. AHU role
    indices follow the AHU order supplied by the metadata, never flat action
    offsets. Missing optional zone band sensors are represented by NaN.

    For a custom device whose flat field identifier is ambiguous, metadata may
    supply ``observation_measurement_names`` (full field -> exact measurement).
    Standard VAV/AHU/HWS names used by the starter kit need no extra metadata.
    """

    def __init__(self, metadata: Mapping[str, Any], action_spec):
        self.action_spec = action_spec
        self.field_names = tuple(metadata["observation_field_names"])
        if len(set(self.field_names)) != len(self.field_names):
            raise ValueError("observation_field_names contains duplicate fields")
        self.field_indices = {name: i for i, name in enumerate(self.field_names)}
        self.n_continuous = int(action_spec[CONTINUOUS].shape[0])
        self.n_discrete = int(action_spec[DISCRETE].shape[0])
        for key, actual in (("n_continuous_action", self.n_continuous),
                            ("n_discrete_action", self.n_discrete)):
            if key in metadata and int(metadata[key]) != actual:
                raise ValueError(f"{key} does not match action_spec")

        suffix = "_" + _ZONE_TEMP
        self.zone_ids = tuple(name[:-len(suffix)] for name in self.field_names
                              if name.endswith(suffix))
        if not self.zone_ids:
            raise ValueError("no zone temperature sensors in observation metadata")
        self.zone_temp_indices = tuple(self.field_indices[f"{z}_{_ZONE_TEMP}"]
                                       for z in self.zone_ids)
        self.zone_action_indices = {
            str(zone): {str(field): self._action_index(index)
                        for field, index in fields.items()}
            for zone, fields in metadata.get("zone_action_indices", {}).items()
        }
        assignments = metadata.get("ahu_zone_assignments", {})
        self.ahu_ids = tuple(assignments)
        self.ahu_zone_ids = {
            ahu: tuple("VAV_" + room[len("room_"):] if room.startswith("room_")
                       else room for room in rooms)
            for ahu, rooms in assignments.items()
        }
        self.zone_to_ahu = {}
        for ahu, zones in self.ahu_zone_ids.items():
            for zone in zones:
                if zone in self.zone_to_ahu:
                    raise ValueError(f"zone {zone} is assigned to multiple AHUs")
                self.zone_to_ahu[zone] = ahu

        self.temp_indices = self._action_indices(metadata.get("temp_indices", []))
        self.pressure_indices = self._action_indices(metadata.get("pressure_indices", []))
        self.recirculation_indices = self._action_indices(metadata.get("recirculation_indices", []))
        self.water_indices = self._action_indices(metadata.get("water_indices", []))
        self.ahu_action_indices = {}
        roles = (("temperature", self.temp_indices),
                 ("pressure", self.pressure_indices),
                 ("recirculation", self.recirculation_indices))
        for index, ahu in enumerate(self.ahu_ids):
            self.ahu_action_indices[ahu] = {
                role: indices[index] for role, indices in roles if index < len(indices)
            }
            if index < self.n_discrete - 1:
                self.ahu_action_indices[ahu]["run"] = index
        self.water_action_indices = {}
        if self.water_indices:
            self.water_action_indices["temperature"] = self.water_indices[0]
        if len(self.pressure_indices) == len(self.ahu_ids) + 1:
            self.water_action_indices["pressure"] = self.pressure_indices[-1]
        if self.n_discrete:
            self.water_action_indices["run"] = self.n_discrete - 1

        self._observation_normalizers = metadata.get("observation_normalization_metadata", {})
        self._action_normalizers = metadata.get("action_normalization_metadata", {})
        overrides = metadata.get("observation_measurement_names", {})
        self.measurement_names = {
            name: str(overrides[name]) if name in overrides else self._measurement_name(name)
            for name in self.field_names
        }
        transforms = [self._sensor_transform(self.measurement_names[name])
                      for name in self.field_names]
        self._means = np.asarray([item[0] for item in transforms], dtype=np.float64)
        self._stds = np.asarray([item[1] for item in transforms], dtype=np.float64)
        self._zone_indices = np.asarray(self.zone_temp_indices, dtype=int)
        self._band_indices = tuple(np.asarray([
            self.field_indices.get(f"{zone}_{field}", -1) for zone in self.zone_ids
        ], dtype=int) for field in (_HEATING_BAND, _COOLING_BAND))
        # Metadata is fixed for the lifetime of a building policy.
        self._action_transforms = {}

    def _action_index(self, value) -> int:
        if isinstance(value, (bool, np.bool_)) or int(value) != value:
            raise ValueError(f"invalid action index {value!r}")
        index = int(value)
        if not 0 <= index < self.n_continuous:
            raise ValueError(f"continuous action index {index} is outside the spec")
        return index

    def _action_indices(self, values) -> tuple[int, ...]:
        return tuple(self._action_index(value) for value in values)

    def _measurement_name(self, field: str) -> str:
        # Strip the actual device prefix only. In AHS fields the child-AHU
        # prefix belongs to the measurement and must survive this operation.
        for zone in sorted(self.zone_ids, key=len, reverse=True):
            if field.startswith(zone + "_"):
                return field[len(zone) + 1:]
        if field.startswith("ahs_"):
            return field[len("ahs_"):]
        if field.startswith("hws_"):
            return field[len("hws_"):]
        for ahu in sorted(self.ahu_ids, key=len, reverse=True):
            if field.startswith(ahu + "_"):
                return field[len(ahu) + 1:]
        # Auxiliary/unknown fields stay as encoded rather than guessing a
        # normalizer by a suffix. Custom devices can use the explicit mapping.
        return field

    def _sensor_transform(self, measurement: str) -> tuple[float, float]:
        normalizer = self._observation_normalizers.get(measurement)
        if normalizer is None:
            return 0.0, 1.0
        mean = float(normalizer.get("sample_mean", 0.0))
        if "sample_variance" in normalizer:
            variance = float(normalizer["sample_variance"])
            if not np.isfinite(variance) or variance < 0:
                raise ValueError(f"invalid normalization variance for {measurement}")
            std = float(np.sqrt(variance))
        else:
            std = float(normalizer["sample_std"])
        if not np.isfinite(mean) or not np.isfinite(std) or std < 0:
            raise ValueError(f"invalid observation normalizer for {measurement}")
        return mean, std

    def _observation(self, obs) -> np.ndarray:
        values = _numeric_array(obs, "observation")
        if values.shape != (len(self.field_names),):
            raise ValueError(f"observation shape {values.shape}, expected {(len(self.field_names),)}")
        return values

    def native_observation(self, obs) -> np.ndarray:
        """Return native sensor values, retaining auxiliary feature encodings."""
        return self._observation(obs) * self._stds + self._means

    def decode_observation(self, obs) -> dict[str, float]:
        return dict(zip(self.field_names, map(float, self.native_observation(obs))))

    def zone_temperatures(self, obs) -> np.ndarray:
        """Return zone temperature sensor readings in Kelvin, in zone_ids order."""
        return self.native_observation(obs)[self._zone_indices]

    def zone_bands(self, obs) -> tuple[np.ndarray, np.ndarray]:
        """Return sensor comfort bands; leave missing optional sensors as NaN."""
        native = self.native_observation(obs)
        return tuple(np.where(indices >= 0, native[indices], np.nan)
                     for indices in self._band_indices)

    def decode_history(self, observations: Sequence) -> np.ndarray:
        """Stack chronological observations without choosing an action/target lag."""
        if len(observations) == 0:
            return np.empty((0, len(self.field_names)), dtype=np.float64)
        return np.stack([self.native_observation(obs) for obs in observations])

    def validate_action(self, action) -> dict[str, np.ndarray]:
        return validate_action(action, self.action_spec)

    def _action_transform(self, field: str) -> tuple[float, float, float, float]:
        if field in self._action_transforms:
            return self._action_transforms[field]
        if field not in self._action_normalizers:
            raise KeyError(f"no exact action normalizer for {field!r}")
        values = self._action_normalizers[field]
        result = tuple(float(values[key]) for key in (
            "min_native_value", "max_native_value",
            "min_normalized_value", "max_normalized_value"))
        if not np.all(np.isfinite(result)) or result[1] <= result[0] or result[3] <= result[2]:
            raise ValueError(f"invalid action normalizer for {field!r}")
        self._action_transforms[field] = result
        return result

    def native_action_value(self, field: str, value):
        """Convert a normalized scalar/array using an exact setpoint name."""
        low, high, norm_low, norm_high = self._action_transform(field)
        if isinstance(value, (float, int, np.floating, np.integer)):
            scalar = float(value)
            if not math.isfinite(scalar) or not norm_low <= scalar <= norm_high:
                raise ValueError(f"normalized {field} value is out of bounds")
            return low + (scalar - norm_low) * (high - low) / (norm_high - norm_low)
        values = _numeric_array(value, field)
        if np.any(values < norm_low) or np.any(values > norm_high):
            raise ValueError(f"normalized {field} value is out of bounds")
        return low + (values - norm_low) * (high - low) / (norm_high - norm_low)

    def normalized_action_value(self, field: str, value):
        """Convert a native scalar/array without clipping an invalid setpoint."""
        low, high, norm_low, norm_high = self._action_transform(field)
        if isinstance(value, (float, int, np.floating, np.integer)):
            scalar = float(value)
            if not math.isfinite(scalar) or not low <= scalar <= high:
                raise ValueError(f"native {field} value is out of bounds")
            return norm_low + (scalar - low) * (norm_high - norm_low) / (high - low)
        values = _numeric_array(value, field)
        if np.any(values < low) or np.any(values > high):
            raise ValueError(f"native {field} value is out of bounds")
        return norm_low + (values - low) * (norm_high - norm_low) / (high - low)

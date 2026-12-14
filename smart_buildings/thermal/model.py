"""Small shared ARX thermal model using only the public policy interface.

The model predicts a single *effective-action* thermal transition. The caller
handles the measured one-step observation delay; fitting uses a[t-1] to predict
T_obs[t+1] from T_obs[t]. No simulator state is used by this module.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from smart_buildings.thermal.features import BuildingAdapter

SCHEMA_VERSION = 2
THERMAL_FEATURES = (
    "temperature_centered", "last_temperature_delta", "outside_minus_zone",
    "return_minus_zone", "air_heat_transfer", "reheat_transfer", "airflow_proxy",
    "reheat_fraction", "ahu_run", "pump_run", "occupancy_signal_per_zone",
    "comfort_now", "hod_sin", "hod_cos", "dow_sin", "dow_cos",
)
COMPONENT_FEATURES = (
    "comfort_shortfall", "comfort_tail", "occupied_shortfall", "fan_power",
    "cooling_power", "reheat_power", "pump_power", "run_fraction",
    "outside_centered", "occupancy_signal_per_zone", "comfort_now", "hod_sin", "hod_cos",
    "temperature_centered", "water_temperature_centered",
)


def _context(adapter):
    """Cache vectorized index/normalization tables, never dynamic state."""
    cached = getattr(adapter, "_thermal_model_context", None)
    if cached is not None:
        return cached
    zone_lookup = {zone: index for index, zone in enumerate(adapter.zone_ids)}
    groups = []
    for ahu in adapter.ahu_ids:
        groups.append(np.asarray([zone_lookup[z] for z in adapter.ahu_zone_ids[ahu]
                                  if z in zone_lookup], dtype=int))
    zone_ahu = np.zeros(len(adapter.zone_ids), dtype=int)
    for index, group in enumerate(groups):
        zone_ahu[group] = index
    def transforms(entries):
        indices, slopes, offsets = [], [], []
        for index, field, default in entries:
            indices.append(0 if index is None else index)
            if index is None or field not in adapter._action_normalizers:
                slopes.append(0.0)
                offsets.append(default)
            else:
                low, high, norm_low, norm_high = adapter._action_transform(field)
                slope = (high - low) / (norm_high - norm_low)
                slopes.append(slope)
                offsets.append(low - slope * norm_low)
        return np.asarray(indices, dtype=int), np.asarray(slopes), np.asarray(offsets)

    roles = [adapter.ahu_action_indices[ahu] for ahu in adapter.ahu_ids]
    cached = {"groups": groups, "zone_ahu": zone_ahu,
              "zone_observations": np.asarray(adapter.zone_temp_indices, dtype=int),
              "outside_observations": np.asarray([i for name, i in adapter.field_indices.items()
                                                  if name.endswith("outside_air_temperature_sensor")], dtype=int),
              "auxiliary": {name: adapter.field_indices[name] for name in (
                  "num_occupants", "comfort_mode_now", "hod_sin_000", "hod_cos_000",
                  "dow_sin_000", "dow_cos_000") if name in adapter.field_indices},
              "run_indices": np.asarray([role.get("run", 0) for role in roles], dtype=int),
              "run_present": np.asarray(["run" in role for role in roles], dtype=bool)}
    for role, suffix, default in (("temperature", "supply_air_temperature_setpoint", 295.0),
                                  ("pressure", "supply_air_static_pressure_setpoint", 200.0),
                                  ("recirculation", "recirculation_percentage_command", 0.7)):
        cached[role] = transforms([(mapping.get(role), f"{ahu}_{suffix}", default)
                                   for ahu, mapping in zip(adapter.ahu_ids, roles)])
    cached["damper"] = transforms([
        (adapter.zone_action_indices.get(zone, {}).get("supply_air_damper_percentage_command"),
         "supply_air_damper_percentage_command", 0.1) for zone in adapter.zone_ids])
    cached["reheat"] = transforms([
        (adapter.zone_action_indices.get(zone, {}).get("reheat_valve_percentage_command"),
         "reheat_valve_percentage_command", 0.0) for zone in adapter.zone_ids])
    cached["water"] = transforms([
        (adapter.water_action_indices.get("temperature"), "supply_water_temperature_setpoint", 320.0),
        (adapter.water_action_indices.get("pressure"), "differential_pressure_setpoint", 1.0)])
    cached["time_observations"] = np.asarray([
        index for field, index in adapter.field_indices.items()
        if field.startswith(("hod_", "dow_")) or
        field in ("comfort_mode_now", "comfort_mode_soon", "num_occupants") or
        field.endswith(("outside_air_temperature_sensor", "zone_air_heating_temperature_setpoint_sensor",
                        "zone_air_cooling_temperature_setpoint_sensor"))
    ], dtype=int)
    updates = {}
    for suffix, role in (("supply_air_temperature_sensor", "supply"),
                         ("supply_air_static_pressure_sensor", "pressure"), ("fan_run_status", "ahu_run")):
        updates[role] = [(adapter.field_indices[f"ahs_{ahu}_{suffix}"], index)
                         for index, ahu in enumerate(adapter.ahu_ids)
                         if f"ahs_{ahu}_{suffix}" in adapter.field_indices]
    for suffix, role in (("supply_air_damper_percentage_command", "damper"),
                         ("reheat_valve_percentage_command", "reheat")):
        updates[role] = [(adapter.field_indices[f"{zone}_{suffix}"], index)
                         for index, zone in enumerate(adapter.zone_ids)
                         if f"{zone}_{suffix}" in adapter.field_indices]
    cached["actuator_observations"] = {
        role: (np.asarray([a for a, _ in entries], dtype=int),
               np.asarray([b for _, b in entries], dtype=int))
        for role, entries in updates.items()
    }
    adapter._thermal_model_context = cached
    return cached


def with_time_context(adapter, state_obs, time_obs):
    """Attach the physical timestamp's public context to delayed temperatures.

    Only sensor/history values are used. Training pairs T_obs[t] with the time,
    weather and occupancy at t-1; the planner uses the same convention while
    estimating the pending thermal transition.
    """
    result = np.array(state_obs, copy=True)
    reference = np.asarray(time_obs)
    if result.shape != reference.shape or result.shape != (len(adapter.field_names),):
        raise ValueError("Time context must match the building observation layout")
    indices = _context(adapter)["time_observations"]
    result[indices] = reference[indices]
    return result


def forcing(adapter, obs, action):
    """Derive action-dependent air/water forcing from metadata and commands."""
    action = adapter.validate_action(action)
    context = _context(adapter)
    native_obs = adapter.native_observation(obs)
    decoded = {name: float(native_obs[index]) for name, index in context["auxiliary"].items()}
    temperatures = native_obs[context["zone_observations"]]
    n_zones = len(temperatures)
    n_ahus = len(adapter.ahu_ids)
    continuous, discrete = action["continuous_action"], action["discrete_action"]
    outside_values = native_obs[context["outside_observations"]]
    outside = float(np.mean(outside_values)) if len(outside_values) else float(np.mean(temperatures))

    def native_values(role):
        indices, slopes, offsets = context[role]
        return continuous[indices] * slopes + offsets

    ahu_run = np.where(context["run_present"], discrete[context["run_indices"]], 0.0)
    pressure = np.maximum(200.0, native_values("pressure"))
    recirculation = np.clip(native_values("recirculation"), 0.0, 0.7)
    return_temp = np.full(n_ahus, np.mean(temperatures))
    for index, group in enumerate(context["groups"]):
        if len(group):
            return_temp[index] = np.mean(temperatures[group])
    mixed = recirculation * return_temp + (1.0 - recirculation) * outside
    supply = np.minimum(mixed, native_values("temperature"))
    pump = float(discrete[adapter.water_action_indices["run"]]) if "run" in adapter.water_action_indices else 0.0
    water_temp, pump_pressure = map(float, native_values("water"))
    dampers = np.maximum(0.1, native_values("damper"))
    reheat = native_values("reheat")
    if n_ahus:
        indices = context["zone_ahu"]
        zone_run, zone_pressure = ahu_run[indices], pressure[indices]
        zone_supply, zone_return = supply[indices], return_temp[indices]
    else:
        zone_run, zone_pressure = np.zeros(n_zones), np.zeros(n_zones)
        zone_supply, zone_return = temperatures.copy(), temperatures.copy()
    airflow = zone_run * dampers * np.sqrt(np.maximum(zone_pressure, 0.0) / 1000.0)
    # Auxiliary occupancy encoding is not described by sensor normalization
    # metadata. Preserve the supplied signal instead of guessing an inverse.
    occupancy_signal = decoded.get("num_occupants", 0.0) / n_zones
    return {
        "native": native_obs,
        "decoded": decoded, "temperature": temperatures, "outside": outside,
        "ahu_run": ahu_run, "pressure": pressure, "recirculation": recirculation,
        "supply": supply, "mixed": mixed, "return_temp": zone_return,
        "zone_run": zone_run, "zone_supply": zone_supply, "airflow": airflow,
        "damper": dampers, "reheat": reheat, "pump": pump,
        "water_temp": water_temp, "pump_pressure": pump_pressure,
        "occupancy_signal": occupancy_signal,
    }


def zone_features(adapter, obs, previous_obs, action, *, values=None):
    """One feature row per zone; layout is independent of zone/AHU counts."""
    if values is None:
        values = forcing(adapter, obs, action)
    temperatures = values["temperature"]
    previous = temperatures if previous_obs is None else adapter.zone_temperatures(previous_obs)
    decoded = values["decoded"]
    n = len(temperatures)
    broadcast = lambda value: np.full(n, float(value))
    features = np.column_stack((
        (temperatures - 295.0) / 10.0,
        np.clip(temperatures - previous, -10.0, 10.0),
        (values["outside"] - temperatures) / 20.0,
        (values["return_temp"] - temperatures) / 10.0,
        values["airflow"] * (values["zone_supply"] - temperatures) / 20.0,
        values["airflow"] * values["reheat"] * values["pump"] * np.maximum(values["water_temp"] - temperatures, 0.0) / 40.0,
        values["airflow"], values["reheat"], values["zone_run"],
        broadcast(values["pump"]), broadcast(values["occupancy_signal"]),
        broadcast(decoded.get("comfort_mode_now", 0.0)),
        broadcast(decoded.get("hod_sin_000", 0.0)), broadcast(decoded.get("hod_cos_000", 0.0)),
        broadcast(decoded.get("dow_sin_000", 0.0)), broadcast(decoded.get("dow_cos_000", 0.0)),
    ))
    if not np.isfinite(features).all():
        raise ValueError("Non-finite thermal features")
    return features


def component_features(adapter, obs, action):
    values = forcing(adapter, obs, action)
    temperatures = values["temperature"]
    low, high = adapter.zone_bands(obs)
    low = np.where(np.isfinite(low), low, 294.0)
    high = np.where(np.isfinite(high), high, 297.0)
    deviation = np.maximum(low - temperatures, 0.0) + np.maximum(temperatures - high, 0.0)
    shortfall = np.where(deviation <= 5.0, deviation / 5.0,
                         1.0 + ((deviation - 5.0) / 5.0) ** 2)
    occupied = float(values["decoded"].get("num_occupants", 0.0) > 0.0
                     or values["decoded"].get("comfort_mode_now", 0.0) > 0.5)
    pressure = values["pressure"]
    run = values["ahu_run"]
    fan = float(np.mean(run * np.maximum(pressure, 0.0) ** 1.5 / 1000.0 ** 1.5)) if len(run) else 0.0
    cooling = float(np.mean(run * np.sqrt(pressure / 1000.0) * np.maximum(values["mixed"] - values["supply"], 0.0) / 20.0)) if len(run) else 0.0
    heating = float(np.mean(values["airflow"] * values["reheat"] * values["pump"] * np.maximum(values["water_temp"] - temperatures, 0.0) / 40.0))
    decoded = values["decoded"]
    return np.asarray([
        np.mean(shortfall), np.max(shortfall), occupied * np.mean(shortfall), fan,
        cooling, heating, values["pump"] * max(values["pump_pressure"], 0.0) / 10.0,
        np.mean(run) if len(run) else 0.0, (values["outside"] - 295.0) / 20.0,
        values["occupancy_signal"], decoded.get("comfort_mode_now", 0.0),
        decoded.get("hod_sin_000", 0.0), decoded.get("hod_cos_000", 0.0),
        (np.mean(temperatures) - 295.0) / 10.0, (values["water_temp"] - 320.0) / 40.0,
    ], dtype=float)


def fit_ridge(features, targets, alpha=1.0):
    features, targets = np.asarray(features, dtype=float), np.asarray(targets, dtype=float)
    if features.ndim != 2 or len(features) != len(targets) or not len(features):
        raise ValueError("Ridge training requires nonempty aligned features and targets")
    if not np.isfinite(features).all() or not np.isfinite(targets).all():
        raise ValueError("Ridge data must be finite")
    mean, scale = np.mean(features, axis=0), np.std(features, axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    design = np.column_stack((np.ones(len(features)), (features - mean) / scale))
    penalty = np.eye(design.shape[1]) * float(alpha)
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
    return mean, scale, coef


class ThermalModel:
    """Shared linear dynamics and learned nonnegative reward-component proxy."""

    def __init__(self, thermal_mean, thermal_scale, thermal_coef,
                 component_mean, component_scale, component_coef,
                 metadata=None, max_delta=3.0):
        self.thermal_mean, self.thermal_scale, self.thermal_coef = (
            np.asarray(x, dtype=float).copy() for x in (thermal_mean, thermal_scale, thermal_coef))
        self.component_mean, self.component_scale, self.component_coef = (
            np.asarray(x, dtype=float).copy() for x in (component_mean, component_scale, component_coef))
        self.metadata = dict(metadata or {})
        self.max_delta = float(max_delta)
        shapes = ((self.thermal_mean, (len(THERMAL_FEATURES),)),
                  (self.thermal_scale, (len(THERMAL_FEATURES),)),
                  (self.thermal_coef, (len(THERMAL_FEATURES) + 1,)),
                  (self.component_mean, (len(COMPONENT_FEATURES),)),
                  (self.component_scale, (len(COMPONENT_FEATURES),)),
                  (self.component_coef, (len(COMPONENT_FEATURES) + 1, 3)))
        if any(value.shape != shape or not np.isfinite(value).all() for value, shape in shapes):
            raise ValueError("Invalid thermal model coefficient shapes or values")
        if np.any(self.thermal_scale <= 0) or np.any(self.component_scale <= 0) or not 0 < self.max_delta <= 20:
            raise ValueError("Invalid thermal model scales or prediction limit")

    @classmethod
    def fit(cls, x, y, cx, cy, alpha=1.0, metadata=None):
        return cls(*fit_ridge(x, y, alpha), *fit_ridge(cx, cy, alpha), metadata=metadata)

    def predict_delta(self, adapter, obs, previous_obs, action):
        features = zone_features(adapter, obs, previous_obs, action)
        return self._delta_from_features(features)

    def _delta_from_features(self, features):
        delta = self.thermal_coef[0] + ((features - self.thermal_mean) / self.thermal_scale) @ self.thermal_coef[1:]
        return np.clip(delta, -self.max_delta, self.max_delta)

    def predict_components(self, adapter, obs, action):
        features = component_features(adapter, obs, action)
        result = self.component_coef[0] + ((features - self.component_mean) / self.component_scale) @ self.component_coef[1:]
        return np.maximum(result, 0.0)

    def predict_next(self, adapter, obs, previous_obs, action, metadata=None):
        values = forcing(adapter, obs, action)
        features = zone_features(adapter, obs, previous_obs, action, values=values)
        native = values["native"]
        native[adapter._zone_indices] = np.clip(
            values["temperature"] + self._delta_from_features(features), 230.0, 360.0)
        # Update actuator observations from candidate commands, rather than
        # holding the real trajectory's stale AHU/valve readings during planning.
        for role, (indices, positions) in _context(adapter)["actuator_observations"].items():
            native[indices] = values[role][positions]
        self._advance_clock(adapter, native, metadata)
        encoded = np.asarray(obs, dtype=float).copy()
        varying = adapter._stds > 0
        encoded[varying] = (native[varying] - adapter._means[varying]) / adapter._stds[varying]
        encoded = encoded.astype(np.float32)
        return encoded, self.predict_components(adapter, encoded, action)

    @staticmethod
    def _advance_clock(adapter, native, metadata):
        indices = adapter.field_indices
        if "hod_sin_000" not in indices or "hod_cos_000" not in indices:
            return
        sin_index, cos_index = indices["hod_sin_000"], indices["hod_cos_000"]
        hour = (np.arctan2(native[sin_index], native[cos_index]) % (2 * np.pi)) * 24 / (2 * np.pi)
        # Sensor sine/cosine values are float32; quantize to the known five-
        # minute grid so a 05:55 value cannot land just below 06:00 after a step.
        hour = (int(np.rint(hour * 12)) % 288) / 12
        next_hour = hour + 1 / 12
        angle = next_hour * 2 * np.pi / 24
        native[sin_index], native[cos_index] = np.sin(angle), np.cos(angle)
        day = None
        if "dow_sin_000" in indices and "dow_cos_000" in indices:
            si, co = indices["dow_sin_000"], indices["dow_cos_000"]
            day = int(np.rint((np.arctan2(native[si], native[co]) % (2 * np.pi)) * 7 / (2 * np.pi))) % 7
            if next_hour >= 24.0:
                day = (day + 1) % 7
                native[si], native[co] = np.sin(day * 2 * np.pi / 7), np.cos(day * 2 * np.pi / 7)
        if metadata is None or day is None:
            return
        next_hour %= 24
        start, end = metadata.get("morning_start_hour", 6), metadata.get("evening_start_hour", 19)
        active = day < 5 and start <= next_hour < end
        soon = active or day < 5 and start <= next_hour + 1 < end
        # The live comfort flags carry information (including holidays) absent
        # from cyclical time. Preserve a reported schedule exception rather
        # than overwriting it with a weekday-only reconstruction.
        now_index, soon_index = indices.get("comfort_mode_now"), indices.get("comfort_mode_soon")
        if now_index is not None and native[now_index] < 0.5:
            exception = start <= hour < end or (
                start - 1 <= hour < start and soon_index is not None and native[soon_index] < 0.5)
            if exception and next_hour >= hour:
                active, soon = False, False
        for key, value in (("comfort_mode_now", active), ("comfort_mode_soon", soon)):
            if key in indices:
                native[indices[key]] = float(value)
        band = metadata.get("comfort_temp_window" if active else "eco_temp_window")
        if band is not None:
            for band_indices, value in zip(adapter._band_indices, band):
                native[band_indices[band_indices >= 0]] = float(value)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, schema_version=np.asarray(SCHEMA_VERSION),
                            thermal_features=np.asarray(THERMAL_FEATURES),
                            component_features=np.asarray(COMPONENT_FEATURES),
                            thermal_mean=self.thermal_mean, thermal_scale=self.thermal_scale,
                            thermal_coef=self.thermal_coef, component_mean=self.component_mean,
                            component_scale=self.component_scale, component_coef=self.component_coef,
                            max_delta=np.asarray(self.max_delta),
                            metadata_json=np.asarray(json.dumps(self.metadata, sort_keys=True)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if int(data["schema_version"]) != SCHEMA_VERSION or tuple(data["thermal_features"].tolist()) != THERMAL_FEATURES or tuple(data["component_features"].tolist()) != COMPONENT_FEATURES:
                raise ValueError("Unsupported thermal model feature schema")
            return cls(*(np.array(data[name], copy=True) for name in (
                "thermal_mean", "thermal_scale", "thermal_coef", "component_mean",
                "component_scale", "component_coef")),
                metadata=json.loads(str(data["metadata_json"])), max_delta=float(data["max_delta"]))


class AdaptiveThermalModel(ThermalModel):
    """Per-zone, causal RLS correction to a frozen shared thermal prior.

    Only observe() learns. Imagined MPC trajectories cannot change the fit.
    The reward proxy and the shared coefficients stay frozen across buildings.
    """

    residual_columns = (1, 2, 4, 5)  # trend, outside, air and water forcing

    def __init__(self, prior, forgetting=0.995, prior_variance=4.0,
                 correction_limit=0.75, min_samples=8, confidence_gate=False,
                 error_decay=0.98, error_ratio=1.0, gate_min_samples=32):
        super().__init__(prior.thermal_mean, prior.thermal_scale, prior.thermal_coef,
                         prior.component_mean, prior.component_scale, prior.component_coef,
                         metadata=prior.metadata, max_delta=prior.max_delta)
        if not np.isfinite([forgetting, prior_variance, correction_limit, min_samples]).all():
            raise ValueError("Adaptive settings must be finite")
        if not 0.9 <= forgetting <= 1 or not 0 < prior_variance <= 100 or not 0 < correction_limit <= 3:
            raise ValueError("Invalid adaptive forgetting, variance or correction limit")
        if isinstance(min_samples, bool) or int(min_samples) != min_samples or min_samples < 1:
            raise ValueError("Adaptive min_samples must be a positive integer")
        self.forgetting = float(forgetting)
        self.prior_variance = float(prior_variance)
        self.correction_limit = float(correction_limit)
        self.min_samples = int(min_samples)
        if not np.isfinite([error_decay, error_ratio, gate_min_samples]).all():
            raise ValueError("Adaptive confidence settings must be finite")
        if not 0 < error_decay < 1 or not 0 < error_ratio <= 2:
            raise ValueError("Invalid adaptive confidence decay or error ratio")
        if isinstance(gate_min_samples, bool) or int(gate_min_samples) != gate_min_samples or gate_min_samples < 1:
            raise ValueError("Adaptive gate_min_samples must be a positive integer")
        self.confidence_gate = bool(confidence_gate)
        self.error_decay, self.error_ratio = float(error_decay), float(error_ratio)
        self.gate_min_samples = int(gate_min_samples)
        self.reset()

    def reset(self):
        self.theta = self.covariance = self.counts = None
        self.updates = 0
        self.last_mae_before = self.last_mae_after = None
        self.prior_error_ewma = self.adapted_error_ewma = None

    def _features(self, features):
        return np.column_stack((np.ones(len(features)),
                                np.clip(features[:, self.residual_columns], -3.0, 3.0)))

    def _prior_delta(self, features):
        return np.clip(self.thermal_coef[0] +
                       ((features - self.thermal_mean) / self.thermal_scale) @ self.thermal_coef[1:],
                       -self.max_delta, self.max_delta)

    def _raw_correction(self, features):
        if self.theta is None:
            return np.zeros(len(features))
        if len(features) != len(self.theta):
            raise ValueError("Reset adaptive state before changing buildings")
        raw = np.sum(self._features(features) * self.theta, axis=1)
        weight = np.minimum(self.counts / self.min_samples, 1.0)
        return weight * np.clip(raw, -self.correction_limit, self.correction_limit)

    def trusted_zones(self):
        if self.theta is None:
            return np.zeros(0, dtype=bool)
        if not self.confidence_gate:
            return np.ones(len(self.theta), dtype=bool)
        return ((self.counts >= self.gate_min_samples) &
                (self.adapted_error_ewma <= self.error_ratio * self.prior_error_ewma + 1e-8))

    def _correction(self, features):
        result = self._raw_correction(features)
        if self.confidence_gate and self.theta is not None:
            result = result * self.trusted_zones()
        return result

    def _delta_from_features(self, features):
        return np.clip(self._prior_delta(features) + self._correction(features),
                       -self.max_delta, self.max_delta)

    def observe(self, adapter, obs, previous_obs, action, following_obs):
        """Fit one already-revealed, effective-action transition (no lookahead)."""
        features = zone_features(adapter, obs, previous_obs, action)
        temperatures = adapter.zone_temperatures(obs)
        following = adapter.zone_temperatures(following_obs)
        previous = temperatures if previous_obs is None else adapter.zone_temperatures(previous_obs)
        target = following - temperatures
        valid = (np.isfinite(target) & (np.abs(target) <= self.max_delta) &
                 (temperatures >= 230) & (temperatures <= 360) &
                 (previous >= 230) & (previous <= 360) &
                 (following >= 230) & (following <= 360))
        if not np.any(valid):
            return False
        if self.theta is None:
            n, p = len(features), 1 + len(self.residual_columns)
            self.theta = np.zeros((n, p))
            self.covariance = np.repeat((np.eye(p) * self.prior_variance)[None], n, axis=0)
            self.counts = np.zeros(n, dtype=int)
            self.prior_error_ewma = np.zeros(n)
            self.adapted_error_ewma = np.zeros(n)
        if len(features) != len(self.theta):
            raise ValueError("Reset adaptive state before changing buildings")
        prior = self._prior_delta(features)
        correction = self._correction(features)
        self.last_mae_before = float(np.mean(np.abs(target[valid] - prior[valid])))
        self.last_mae_after = float(np.mean(np.abs(target[valid] - prior[valid] - correction[valid])))
        if self.confidence_gate:
            # Score the ungated correction before this sample's update. Labels
            # are already revealed; imagined planning never changes the gate.
            raw_correction = self._raw_correction(features)
            before = np.abs(target[valid] - prior[valid])
            after = np.abs(target[valid] - prior[valid] - raw_correction[valid])
            decay = self.error_decay
            self.prior_error_ewma[valid] = decay * self.prior_error_ewma[valid] + (1 - decay) * before
            self.adapted_error_ewma[valid] = decay * self.adapted_error_ewma[valid] + (1 - decay) * after
        x = self._features(features)[valid]
        covariance = self.covariance[valid]
        px = np.einsum('nij,nj->ni', covariance, x)
        gain = px / (self.forgetting + np.sum(x * px, axis=1))[:, None]
        residual = target[valid] - prior[valid] - np.sum(x * self.theta[valid], axis=1)
        theta = self.theta[valid] + gain * np.clip(residual, -1.0, 1.0)[:, None]
        updated = (covariance - np.einsum('ni,nj->nij', gain, px)) / self.forgetting
        updated = (updated + updated.transpose(0, 2, 1)) * 0.5
        # Unexcited feature directions must not grow exponentially over a
        # month-long episode with forgetting. Scalar rescaling preserves PSD.
        largest = np.max(np.diagonal(updated, axis1=1, axis2=2), axis=1)
        updated /= np.maximum(largest / 1000.0, 1.0)[:, None, None]
        updated += np.eye(updated.shape[1])[None] * 1e-10
        if not np.isfinite(theta).all() or not np.isfinite(updated).all():
            raise ValueError("Non-finite adaptive update")
        self.theta[valid] = np.clip(theta, -3.0, 3.0)
        self.covariance[valid] = updated
        self.counts[valid] += 1
        self.updates += 1
        return True

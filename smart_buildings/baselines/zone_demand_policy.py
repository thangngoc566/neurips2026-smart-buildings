"""Zone PI requests with a flow-preserving, demand-driven HVAC allocator.

Only public metadata/observations are used. Flow capacities come from public
VAV design-flow sensors. AHU capacity, coil Kv and room area are configurable
engineering priors when metadata omits them; estimated heat is NOT measured
simulator heat. Water availability uses the observed tank, not an instantly
realized temperature command. All quantities below use K, m3/s, Pa, bar, kW.
"""

from dataclasses import dataclass
import math

import numpy as np

from smart_buildings.thermal.features import BuildingAdapter


AIR_KW_PER_M3S_K = 1.2 * 1006.0 / 1000.0
WATER_KW_PER_M3S_K = 1000.0 * 4180.0 / 1000.0


@dataclass
class ZoneState:
    obs: np.ndarray
    native: np.ndarray
    temperatures: np.ndarray
    estimated_temperatures: np.ndarray
    trend_k_per_step: np.ndarray
    low: np.ndarray
    high: np.ndarray
    outside: float
    occupancy: float
    occupied: bool
    comfort: bool
    soon: bool
    prestart: bool
    dt_seconds: float
    step: int
    valid: bool
    valid_mask: np.ndarray
    hour: float
    day: int


class ZoneDemandPolicy:
    name = "zone_demand"
    DEFAULTS = {
        "kp": .65, "ki": .025, "integral_limit_k": 2., "integral_decay": .95,
        "maintenance_margin_k": .15, "hysteresis_k": .04, "full_error_k": 2.,
        "trend_clip_k": .4, "trend_weight": .5, "trend_lookahead_steps": 1.,
        "pressure_min_pa": 200., "pressure_max_pa": 2000., "damper_min": .1,
        "damper_utilization": .9, "recirculation_max": .7,
        "ahu_capacity_m3s": 20., "nominal_flow_fallback_m3s": 2.,
        "zone_area_prior_m2": 40., "max_discharge_k": 308.15,
        "cooling_delta_k": 7., "water_min_active_k": 330., "water_headroom_k": 20.,
        "water_pressure_bar": 5., "reheat_kv_m3h": .108, "header_resistance": 0.,
        "max_heating_flow_fraction": .75, "prestart_max_minutes": 60.,
        "prestart_recovery_k_per_step": .15, "request_deadband_kw": .02,
    }

    def __init__(self, building_meta_data, action_spec, **config):
        unknown = config.keys() - self.DEFAULTS.keys()
        if unknown:
            raise ValueError(f"Unknown zone-controller settings: {sorted(unknown)}")
        self.config = {**self.DEFAULTS, **config}
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
               for x in self.config.values()):
            raise ValueError("Zone-controller settings must be finite numeric values")
        c = self.config
        if (any(x < 0 for x in c.values()) or c["full_error_k"] <= 0 or c["integral_limit_k"] <= 0
                or c["prestart_recovery_k_per_step"] <= 0 or c["ahu_capacity_m3s"] <= 0
                or c["nominal_flow_fallback_m3s"] <= 0 or c["zone_area_prior_m2"] <= 0
                or c["reheat_kv_m3h"] <= 0 or not 0 < c["damper_utilization"] <= 1
                or not 0 < c["damper_min"] <= c["damper_utilization"]
                or not 0 < c["max_heating_flow_fraction"] <= 1
                or c["pressure_min_pa"] < 200 or c["pressure_max_pa"] < c["pressure_min_pa"]
                or c["pressure_max_pa"] > 2000 or c["recirculation_max"] > .7
                or c["max_discharge_k"] > 308.15 or c["max_discharge_k"] < 300
                or c["prestart_max_minutes"] > 60
                or c["integral_decay"] > 1 or c["trend_weight"] > 1):
            raise ValueError("Invalid zone-controller settings or physical bounds")
        self.metadata, self.adapter = building_meta_data, BuildingAdapter(building_meta_data, action_spec)
        self.zone_ids = self.adapter.zone_ids
        self._zone_lookup = {zone: i for i, zone in enumerate(self.zone_ids)}
        self.ahu_positions = {ahu: np.asarray([self._zone_lookup[z] for z in zones if z in self._zone_lookup], dtype=int)
                              for ahu, zones in self.adapter.ahu_zone_ids.items()}
        if any(not len(group) for group in self.ahu_positions.values()) or not self.ahu_positions:
            raise ValueError("Expected AHU-to-zone assignments")
        if set(np.concatenate(list(self.ahu_positions.values())).tolist()) != set(range(len(self.zone_ids))):
            raise ValueError("Each temperature zone needs an AHU assignment")
        self._flow_indices = np.asarray([self.adapter.field_indices.get(f"{zone}_supply_air_flowrate_setpoint", -1)
                                         for zone in self.zone_ids])
        self.nominal_flow_m3s = np.full(len(self.zone_ids), c["nominal_flow_fallback_m3s"])
        # zone_map is a semantic wall/interior mask in the public data, not a
        # VAV-id map. Do not misinterpret its labels as room identities.
        supplied_areas = building_meta_data.get("zone_areas_m2", {})
        self.zone_areas_m2 = np.asarray([float(supplied_areas.get(zone, c["zone_area_prior_m2"]))
                                         for zone in self.zone_ids])
        if not np.isfinite(self.zone_areas_m2).all() or np.any(self.zone_areas_m2 <= 0):
            raise ValueError("Zone areas must be positive")
        self._explicit_areas = bool(supplied_areas)
        self._water_temperature_index = self.adapter.field_indices.get("hws_supply_water_temperature_sensor")
        self.reset()

    def reset(self):
        n = len(self.zone_ids)
        self.integral = np.zeros(n)
        self._zone_modes = np.zeros(n, dtype=np.int8)
        self._integral_before = self.integral.copy()
        self._last_temperatures = None
        self._trend = np.zeros(n)
        self._recovery_rate = np.full(n, self.config["prestart_recovery_k_per_step"])
        self._history = []
        self._step = 0
        self._requested_kw = np.zeros(n)
        self.diagnostics = {"steps": 0, "fallbacks": 0, "invalid_observations": 0,
                            "prestart_steps": 0, "occupied_steps": 0,
                            "water_sensor_available": self._water_temperature_index is not None,
                            "heat_estimate_scope": "Public command mapping with configurable AHU/Kv/area priors"}

    def _clock(self, native):
        result = []
        for prefix, period in (("hod", 24), ("dow", 7)):
            si, co = (self.adapter.field_indices.get(f"{prefix}_{part}_000") for part in ("sin", "cos"))
            if si is None or co is None:
                raise ValueError("Expected public cyclic clock features")
            value = (np.arctan2(native[si], native[co]) % (2 * np.pi)) * period / (2 * np.pi)
            result.append(value)
        return float(result[0]), int(np.rint(result[1])) % 7

    def _decode_state(self, obs):
        native = self.adapter.native_observation(obs)
        temperature = native[self.adapter._zone_indices].copy()
        valid_mask = (temperature >= 230) & (temperature <= 360)
        valid = bool(np.all(valid_mask))
        hour, day = self._clock(native)
        fields = self.adapter.field_indices
        get = lambda field, default: float(native[fields[field]]) if field in fields else default
        comfort = get("comfort_mode_now", float(day < 5 and self.metadata["morning_start_hour"] <= hour < self.metadata["evening_start_hour"])) > .5
        soon = get("comfort_mode_soon", float(comfort)) > .5
        occupancy = get("num_occupants", 0.)
        # The current public gateway leaves occupancy normalization at zero.
        # Preserve that public signal; do not invent a 125/126 inverse.
        occupied = occupancy > 0
        raw_trend = np.zeros(len(temperature)) if self._last_temperatures is None else temperature - self._last_temperatures
        raw_trend = np.clip(raw_trend, -self.config["trend_clip_k"], self.config["trend_clip_k"])
        weight = self.config["trend_weight"]
        trend = weight * raw_trend + (1 - weight) * self._trend if valid else np.zeros(len(temperature))
        estimate = temperature + self.config["trend_lookahead_steps"] * trend
        comfort_low, comfort_high = map(float, self.metadata["comfort_temp_window"])
        shortfall = np.maximum(np.maximum(comfort_low - estimate, estimate - comfort_high), 0.)
        required_minutes = 5 * float(np.max(shortfall / self._recovery_rate)) if valid else 0.
        lead = min(self.config["prestart_max_minutes"], max(5., required_minutes))
        until_start = (float(self.metadata["morning_start_hour"]) - hour) * 60
        prestart = bool(valid and not occupied and not comfort and soon and day < 5
                        and 0 < until_start <= lead and np.max(shortfall) > 0)
        band = self.metadata["comfort_temp_window" if occupied or prestart else "eco_temp_window"]
        low, high = (np.full(len(temperature), float(x)) for x in band)
        if occupied and not prestart:
            # Current reward bands can differ by zone and can be eco bands
            # when someone is present outside scheduled comfort mode.
            sensor_low, sensor_high = self.adapter.zone_bands(obs)
            usable_band = (np.isfinite(sensor_low) & np.isfinite(sensor_high)
                           & (sensor_low >= 230) & (sensor_high <= 360) & (sensor_low < sensor_high))
            low, high = np.where(usable_band, sensor_low, low), np.where(usable_band, sensor_high, high)
        outside_fields = [i for name, i in fields.items() if name.endswith("outside_air_temperature_sensor")]
        outside = float(np.mean(native[outside_fields])) if outside_fields else float(np.mean(temperature[valid_mask])) if np.any(valid_mask) else 295.
        observed_flow = np.where(self._flow_indices >= 0, native[np.maximum(self._flow_indices, 0)], 0.)
        usable = (self._flow_indices >= 0) & (observed_flow > .001) & (observed_flow < 100)
        self.nominal_flow_m3s[usable] = observed_flow[usable]
        if not self._explicit_areas:
            self.zone_areas_m2 = self.config["zone_area_prior_m2"] * self.nominal_flow_m3s / np.mean(self.nominal_flow_m3s)
        return ZoneState(np.asarray(obs).copy(), native, temperature, estimate, trend, low, high, outside,
                         occupancy, occupied, comfort, soon, prestart, 300., self._step, valid,
                         valid_mask, hour, day)

    def control_bands(self, state):
        margin = self.config["maintenance_margin_k"] if state.occupied or state.prestart else 0.
        margin = np.minimum(margin, (state.high - state.low) * .25)
        return state.low + margin, state.high - margin

    def revealed_transition(self, state):
        """Tobs[t]-Tobs[t-1] reveals a[t-2], never pending a[t-1]."""
        if len(self._history) < 2 or not state.valid or any(not row["state"].valid for row in self._history):
            return None
        older, previous = self._history[-2:]
        return {"before": previous["state"], "context": older["state"], "after": state,
                "action": older["action"],
                "delivered_kw": self.estimate_delivered_heat_kw(older["state"], older["action"],
                                                               temperatures=previous["state"].temperatures)}

    def _observe(self, state):
        transition = self.revealed_transition(state)
        if transition is not None:
            change = state.temperatures - transition["before"].temperatures
            useful = (transition["delivered_kw"] > .1) & (change > .02) & (change < .5)
            self._recovery_rate[useful] = .95 * self._recovery_rate[useful] + .05 * change[useful]
            self._recovery_rate = np.clip(self._recovery_rate, .02, .5)

    def _requests(self, state):
        self._integral_before = self.integral.copy()
        if not state.valid:
            return np.zeros(len(self.zone_ids))
        low, high = self.control_bands(state)
        t = state.estimated_temperatures
        hysteresis = self.config["hysteresis_k"]
        heating = (t < low - hysteresis) | ((self._zone_modes > 0) & (t < low + hysteresis))
        cooling = (t > high + hysteresis) | ((self._zone_modes < 0) & (t > high - hysteresis))
        self._zone_modes = np.where(heating, 1, np.where(cooling, -1, 0)).astype(np.int8)
        error = np.where(heating, low - t, np.where(cooling, high - t, 0.))
        self.integral = np.where(error == 0, self.integral * self.config["integral_decay"],
                                 self.integral + self.config["ki"] * error)
        self.integral = np.clip(self.integral, -self.config["integral_limit_k"], self.config["integral_limit_k"])
        # Empty, in-band buildings may idle. An old occupied integral must not
        # run the plant through an empty afternoon or the next night.
        if not state.occupied and not state.prestart:
            self.integral[error == 0] = 0.
        gain = self.nominal_flow_m3s * AIR_KW_PER_M3S_K * 10 / self.config["full_error_k"]
        request = gain * (self.config["kp"] * error + self.integral)
        request = np.where(heating, np.maximum(request, 0.), np.where(cooling, np.minimum(request, 0.), request))
        request[np.abs(request) < self.config["request_deadband_kw"]] = 0.
        return request

    def _set_native(self, action, index, field, value):
        low, high, _, _ = self.adapter._action_transform(field)
        action["continuous_action"][index] = self.adapter.normalized_action_value(field, float(np.clip(value, low, high)))

    def _idle_action(self):
        a = self.adapter
        action = {"continuous_action": np.full(a.n_continuous, -1., dtype=np.float32),
                  "discrete_action": np.zeros(a.n_discrete, dtype=np.int32)}
        for ahu, roles in a.ahu_action_indices.items():
            for role, suffix, value in (("pressure", "supply_air_static_pressure_setpoint", 0.),
                                         ("temperature", "supply_air_temperature_setpoint", 305.),
                                         ("recirculation", "recirculation_percentage_command", self.config["recirculation_max"])):
                if role in roles:
                    self._set_native(action, roles[role], f"{ahu}_{suffix}", value)
        for indices in a.zone_action_indices.values():
            for field, index in indices.items():
                self._set_native(action, index, field, self.config["damper_min"] if field.startswith("supply_air_damper") else 0.)
        return action

    def _tank_temperature(self, state, command=None):
        if self._water_temperature_index is not None:
            value = float(state.native[self._water_temperature_index])
            if 230 <= value <= 380:
                return value
            return 295.  # Uninitialized sensor cannot supply commanded hot water.
        return float(command if command is not None else self.config["water_min_active_k"])

    def _plant(self, state, action, temperatures=None):
        """Map bounded commands to capped flows and an estimated coil heat."""
        a, c = self.adapter, self.config
        action = a.validate_action(action)
        temperature = state.estimated_temperatures if temperatures is None else np.asarray(temperatures, dtype=float)
        if temperature.shape != (len(self.zone_ids),) or not np.isfinite(temperature).all():
            raise ValueError("Expected finite zone temperatures")
        continuous, discrete = action["continuous_action"], action["discrete_action"]
        flow, supply = np.zeros(len(temperature)), np.zeros(len(temperature))
        valve = np.zeros(len(temperature))
        for zone, position in self._zone_lookup.items():
            index = a.zone_action_indices.get(zone, {}).get("reheat_valve_percentage_command")
            if index is not None:
                valve[position] = a.native_action_value("reheat_valve_percentage_command", continuous[index])
        for ahu, positions in self.ahu_positions.items():
            roles = a.ahu_action_indices[ahu]
            if not discrete[roles["run"]]:
                supply[positions] = temperature[positions]
                continue
            pressure = max(c["pressure_min_pa"], a.native_action_value(f"{ahu}_supply_air_static_pressure_setpoint", continuous[roles["pressure"]]))
            recirc = min(c["recirculation_max"], a.native_action_value(f"{ahu}_recirculation_percentage_command", continuous[roles["recirculation"]]))
            sat = a.native_action_value(f"{ahu}_supply_air_temperature_setpoint", continuous[roles["temperature"]])
            damper = np.asarray([max(c["damper_min"], a.native_action_value("supply_air_damper_percentage_command",
                        continuous[a.zone_action_indices[self.zone_ids[i]]["supply_air_damper_percentage_command"]])) for i in positions])
            local_flow = self.nominal_flow_m3s[positions] * damper * math.sqrt(pressure / 2000.)
            local_flow *= min(1., c["ahu_capacity_m3s"] / max(float(np.sum(local_flow)), 1e-9))
            flow[positions] = local_flow
            return_temperature = float(np.average(temperature[positions], weights=np.maximum(local_flow, 1e-9)))
            mixed = recirc * return_temperature + (1 - recirc) * state.outside
            supply[positions] = min(mixed, sat)
        water = a.water_action_indices
        pump = bool("run" in water and discrete[water["run"]])
        pressure = a.native_action_value("differential_pressure_setpoint", continuous[water["pressure"]]) if "pressure" in water else 0.
        command_water = a.native_action_value("supply_water_temperature_setpoint", continuous[water["temperature"]]) if "temperature" in water else c["water_min_active_k"]
        actual_water = self._tank_temperature(state, command_water)
        factors = valve * c["reheat_kv_m3h"] * (flow > 0)
        header = math.sqrt(max(pressure, 0) / (1 + float(np.sum(factors)) ** 2 * c["header_resistance"]))
        water_flow = factors * header / 3600 if pump else np.zeros(len(flow))
        air_capacity, water_capacity = AIR_KW_PER_M3S_K * flow, WATER_KW_PER_M3S_K * water_flow
        effectiveness = np.minimum(1., water_capacity / np.maximum(air_capacity, 1e-12))
        discharge = supply + effectiveness * (actual_water - supply)
        discharge = np.where(actual_water > supply, np.minimum(discharge, np.maximum(supply, c["max_discharge_k"])), discharge)
        heat = air_capacity * (discharge - temperature)
        heat[flow == 0] = 0.
        return heat, flow, supply, discharge

    def estimate_delivered_heat_kw(self, state, action, temperatures=None):
        if not state.valid and temperatures is None:
            return np.zeros(len(self.zone_ids))
        return self._plant(state, action, temperatures)[0]

    def _allocate_demands(self, request_kw, state):
        request = np.asarray(request_kw, dtype=float)
        if request.shape != (len(self.zone_ids),) or not np.isfinite(request).all():
            raise ValueError("Expected finite per-zone kW requests")
        action = self._idle_action()
        if not state.valid:
            return self.adapter.validate_action(action), np.zeros(len(request))
        a, c = self.adapter, self.config
        temperature = state.estimated_temperatures
        desired_discharge = temperature.copy()
        supply_guess = np.zeros(len(request))
        for ahu, positions in self.ahu_positions.items():
            if np.max(np.abs(request[positions])) < c["request_deadband_kw"]:
                continue
            roles = a.ahu_action_indices[ahu]
            action["discrete_action"][roles["run"]] = 1
            cooling = positions[request[positions] < -c["request_deadband_kw"]]
            recirc = c["recirculation_max"]
            sat = float(np.min(temperature[cooling]) - c["cooling_delta_k"]) if len(cooling) else 305.
            return_temp = float(np.average(temperature[positions], weights=self.nominal_flow_m3s[positions]))
            sat_lo, sat_hi, _, _ = a._action_transform(f"{ahu}_supply_air_temperature_setpoint")
            sat = float(np.clip(sat, sat_lo, sat_hi))
            if len(cooling) and state.outside < sat < return_temp:
                recirc = min(c["recirculation_max"], max(0., (sat - state.outside) / (return_temp - state.outside)))
            mixed = recirc * return_temp + (1 - recirc) * state.outside
            supply = min(mixed, sat)
            supply_guess[positions] = supply
            required_flow = np.zeros(len(positions))
            water = self._tank_temperature(state)
            full_water_capacity = WATER_KW_PER_M3S_K * c["reheat_kv_m3h"] * math.sqrt(c["water_pressure_bar"]) / 3600
            for local, i in enumerate(positions):
                if request[i] > 0:
                    discharge = max(temperature[i] + .1, min(c["max_discharge_k"], water))
                    desired_discharge[i] = discharge
                    required_flow[local] = request[i] / (AIR_KW_PER_M3S_K * max(discharge - temperature[i], .1))
                    # Above this coil-limited flow, more cold outdoor air can
                    # REDUCE heating. Do not solve a heating deficit by blindly
                    # raising fan pressure beyond the coil's useful authority.
                    useful_flow = full_water_capacity * max(water - supply, 0.) / (AIR_KW_PER_M3S_K * max(discharge - supply, .1))
                    required_flow[local] = min(required_flow[local], useful_flow,
                                               self.nominal_flow_m3s[i] * c["max_heating_flow_fraction"])
                elif request[i] < 0:
                    required_flow[local] = -request[i] / (AIR_KW_PER_M3S_K * max(temperature[i] - supply, .1))
                    desired_discharge[i] = supply
                else:
                    desired_discharge[i] = max(supply, temperature[i])
            ratios = required_flow / (self.nominal_flow_m3s[positions] * c["damper_utilization"])
            pressure = float(np.clip(2000. * np.max(ratios) ** 2,
                                     c["pressure_min_pa"], c["pressure_max_pa"]))
            for role, suffix, value in (("pressure", "supply_air_static_pressure_setpoint", pressure),
                                         ("temperature", "supply_air_temperature_setpoint", sat),
                                         ("recirculation", "recirculation_percentage_command", recirc)):
                self._set_native(action, roles[role], f"{ahu}_{suffix}", value)
            for local, i in enumerate(positions):
                field = "supply_air_damper_percentage_command"
                damper = np.clip(required_flow[local] / (self.nominal_flow_m3s[i] * math.sqrt(pressure / 2000.)), c["damper_min"], 1.)
                self._set_native(action, a.zone_action_indices[self.zone_ids[i]][field], field, damper)
        # Determine reheat needed for requested net heat after actual airflow.
        _, flows, supply, _ = self._plant(state, action)
        required_coil = np.maximum(request - AIR_KW_PER_M3S_K * flows * (supply - temperature), 0.)
        # Neutral zones at the ventilation floor must not be chilled by a
        # neighbouring zone's cooling request. Their reheat offsets that flow.
        active = flows > 0
        water = a.water_action_indices
        needs_water = bool(np.any((required_coil > .01) & active))
        if "run" in water:
            action["discrete_action"][water["run"]] = int(needs_water)
        if needs_water:
            target_water = max(c["water_min_active_k"], float(np.max(desired_discharge[active])) + c["water_headroom_k"])
            self._set_native(action, water["temperature"], "supply_water_temperature_setpoint", target_water)
            self._set_native(action, water["pressure"], "differential_pressure_setpoint", c["water_pressure_bar"])
            actual_water = self._tank_temperature(state, target_water)
            capacity_per_valve = (WATER_KW_PER_M3S_K * c["reheat_kv_m3h"] * math.sqrt(c["water_pressure_bar"])
                                  * np.maximum(actual_water - supply, 0.) / 3600)
            valves = np.where(actual_water > supply,
                              np.clip(required_coil / np.maximum(capacity_per_valve, .01), 0., 1.), 0.)
            for i, zone in enumerate(self.zone_ids):
                index = a.zone_action_indices[zone].get("reheat_valve_percentage_command")
                if index is not None:
                    self._set_native(action, index, "reheat_valve_percentage_command", valves[i] if active[i] else 0.)
        action = a.validate_action(action)
        return action, self.estimate_delivered_heat_kw(state, action)

    def _record_action(self, state, action):
        action = self.adapter.validate_action(action)
        delivered = self.estimate_delivered_heat_kw(state, action)
        if state.valid:
            increment = self.integral - self._integral_before
            saturated = (((self._requested_kw > 0) & (delivered < self._requested_kw - .05) & (increment > 0))
                         | ((self._requested_kw < 0) & (delivered > self._requested_kw + .05) & (increment < 0)))
            self.integral[saturated] = self._integral_before[saturated]
            self._last_temperatures, self._trend = state.temperatures.copy(), state.trend_k_per_step.copy()
        self._history.append({"state": state, "action": action, "delivered_kw": delivered.copy()})
        self._history = self._history[-2:]

    def record_applied_action(self, action):
        """Optional exploration hook: acknowledge the actual executed command."""
        if not self._history:
            raise ValueError("No proposed action to replace")
        action = self.adapter.validate_action(action)
        latest = self._history[-1]
        latest["action"] = action
        latest["delivered_kw"] = self.estimate_delivered_heat_kw(latest["state"], action)

    def get_action(self, obs):
        state = self._decode_state(obs)
        self._observe(state)
        request = self._requests(state)
        self._requested_kw = np.asarray(request, dtype=float).copy()
        action, delivered = self._allocate_demands(request, state)
        self._record_action(state, action)
        self._step += 1
        self.diagnostics["steps"] += 1
        self.diagnostics["invalid_observations"] += int(not state.valid)
        self.diagnostics["prestart_steps"] += int(state.prestart)
        self.diagnostics["occupied_steps"] += int(state.occupied)
        self.diagnostics["last_requested_heat_kw"] = float(np.sum(np.abs(request)))
        self.diagnostics["last_estimated_heat_kw"] = float(np.sum(np.abs(delivered)))
        return action

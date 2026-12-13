"""Causal V5 heat requests with a constrained energy allocator.

Candidate forecasts never update RLS. All alternatives use the same public
plant mapper and measured tank temperature. Power is an engineering proxy,
not the competition reward or a claim about hidden equipment parameters.
"""

from __future__ import annotations

import importlib
import math
import numpy as np

from smart_buildings.baselines.adaptive_inverse_policy import AdaptiveInversePolicy, ZoneHeatRLS
from smart_buildings.baselines.zone_demand_policy import AIR_KW_PER_M3S_K, WATER_KW_PER_M3S_K


def public_room_areas(metadata, zone_ids):
    supplied = metadata.get("zone_areas_m2", {})
    areas = [supplied.get(zone) for zone in zone_ids]
    if not all(value is not None for value in areas):
        floor = metadata.get("floor_plan")
        if floor is None:
            return None
        try:
            # Keep the official SDK import outside the frozen controller namespace.
            module = importlib.import_module("smart_" + "buildings.smart_control.simulator.building_utils")
            floor = np.asarray(floor)
            zones = np.asarray(metadata.get("zone_map", floor))
            rooms, _, _, _, _ = module.construct_building_data_types(floor, zones)
            areas = [len(rooms[zone.replace("VAV_", "room_")]) * .04 for zone in zone_ids]
        except (ImportError, KeyError, ValueError, TypeError):
            return None
    areas = np.asarray(areas, dtype=float)
    return areas if np.isfinite(areas).all() and np.all((areas >= 1.) & (areas <= 10000.)) else None


class HybridEnergyPolicy(AdaptiveInversePolicy):
    name = "hybrid_v6_energy"

    def __init__(self, building_meta_data, action_spec, *, use_geometry=False,
                 tracking_weight=12., energy_delivery_tolerance_kw=.06,
                 energy_prediction_tolerance_k=.015, **config):
        values = (tracking_weight, energy_delivery_tolerance_kw, energy_prediction_tolerance_k)
        if (not np.isfinite(values).all() or not 1 <= tracking_weight <= 100
                or not 0 <= energy_delivery_tolerance_kw <= .5
                or not 0 <= energy_prediction_tolerance_k <= .1):
            raise ValueError("Invalid hybrid allocation settings")
        self.use_geometry = bool(use_geometry)
        self.tracking_weight = float(tracking_weight)
        self.delivery_tolerance = float(energy_delivery_tolerance_kw)
        self.prediction_tolerance = float(energy_prediction_tolerance_k)
        self._geometry = None
        self._geometry_capacity = None
        super().__init__(building_meta_data, action_spec, **config)
        if self.use_geometry:
            self._geometry = public_room_areas(building_meta_data, self.zone_ids)
            if self._geometry is not None:
                # Preserve the old average total-capacity prior while introducing
                # real room-size ratios. Do not multiply total mass by changing
                # area alone. RLS can subsequently identify individual responses.
                self._geometry_capacity = float(np.clip(
                    self._model_config["capacity_kj_m2k"] * self.config["zone_area_prior_m2"]
                    / float(np.mean(self._geometry)), 10., 2000.))
        self._set_geometry_diagnostics()

    def _set_geometry_diagnostics(self):
        self.diagnostics.update(geometry_requested=self.use_geometry,
            geometry_available=self._geometry is not None,
            geometry_capacity_kj_m2k=self._geometry_capacity)

    def reset(self):
        super().reset()
        self.diagnostics.update(energy_searches=0, energy_candidate_evaluations=0,
            energy_candidates_rejected=0, energy_alternatives_selected=0,
            energy_choice_counts={"baseline": 0, "flow": 0, "balanced": 0, "capacity": 0})
        self._set_geometry_diagnostics()

    def _decode_state(self, obs):
        state = super()._decode_state(obs)
        if self._geometry is not None:
            self.zone_areas_m2 = self._geometry.copy()
        return state

    def _ensure_inverse_model(self, state):
        if self._inverse_model is None and self._geometry is not None:
            settings = dict(self._model_config, capacity_kj_m2k=self._geometry_capacity)
            self._inverse_model = ZoneHeatRLS(self._geometry, self.nominal_flow_m3s,
                                             dt_seconds=state.dt_seconds, **settings)
        return super()._ensure_inverse_model(state)

    def _candidate(self, request, state, mode):
        a, c = self.adapter, self.config
        action = self._idle_action()
        temperature = state.estimated_temperatures
        water_actual = self._tank_temperature(state)
        water_target = {"flow": 330., "balanced": 330., "capacity": 348.}[mode]
        delta = 5. if mode == "balanced" else c["cooling_delta_k"]
        kv_kw = WATER_KW_PER_M3S_K * c["reheat_kv_m3h"] / 3600.
        _, dp_max, _, _ = a._action_transform("differential_pressure_setpoint")
        coil_at_full_valve = kv_kw * math.sqrt(max(0., dp_max))
        for ahu, positions in self.ahu_positions.items():
            local = request[positions]
            if np.max(np.abs(local)) < c["request_deadband_kw"]:
                continue
            roles = a.ahu_action_indices[ahu]
            action["discrete_action"][roles["run"]] = 1
            cooling = positions[local < -c["request_deadband_kw"]]
            neutral = positions[np.abs(local) <= c["request_deadband_kw"]]
            sat = float(np.min(temperature[cooling]) - delta) if len(cooling) else 305.
            if mode == "balanced" and len(cooling) and len(neutral):
                sat = max(sat, min(float(np.max(temperature[neutral]) - 1.),
                                   float(np.min(temperature[cooling]) - 2.)))
            lo, hi, _, _ = a._action_transform(f"{ahu}_supply_air_temperature_setpoint")
            sat = float(np.clip(sat, lo, hi))
            return_t = float(np.average(temperature[positions], weights=self.nominal_flow_m3s[positions]))
            recirc = c["recirculation_max"]
            if len(cooling) and state.outside < sat < return_t:
                recirc = min(recirc, max(0., (sat - state.outside) / (return_t - state.outside)))
            supply = min(sat, recirc * return_t + (1 - recirc) * state.outside)
            desired_flow = np.zeros(len(positions))
            for j, i in enumerate(positions):
                if request[i] > c["request_deadband_kw"]:
                    discharge = min(c["max_discharge_k"], water_actual)
                    if discharge > temperature[i] + .1:
                        desired_flow[j] = request[i] / (AIR_KW_PER_M3S_K * (discharge - temperature[i]))
                        useful = coil_at_full_valve * max(0., water_actual - supply) / (
                            AIR_KW_PER_M3S_K * max(.1, discharge - supply))
                        flow_fraction = min(1., c["max_heating_flow_fraction"] + (.2 if mode == "capacity" else 0.))
                        desired_flow[j] = min(desired_flow[j], .98 * useful,
                                              self.nominal_flow_m3s[i] * flow_fraction)
                elif request[i] < -c["request_deadband_kw"]:
                    desired_flow[j] = -request[i] / (AIR_KW_PER_M3S_K * max(.1, temperature[i] - supply))
            ratios = desired_flow / (self.nominal_flow_m3s[positions] * .98)
            pressure = float(np.clip(2000. * float(np.max(ratios)) ** 2,
                                     c["pressure_min_pa"], c["pressure_max_pa"]))
            for role, field, value in (("pressure", "supply_air_static_pressure_setpoint", pressure),
                                      ("temperature", "supply_air_temperature_setpoint", sat),
                                      ("recirculation", "recirculation_percentage_command", recirc)):
                self._set_native(action, roles[role], f"{ahu}_{field}", value)
            for j, i in enumerate(positions):
                opening = np.clip(desired_flow[j] / (self.nominal_flow_m3s[i] * math.sqrt(pressure / 2000.)),
                                  c["damper_min"], 1.)
                self._set_native(action, a.zone_action_indices[self.zone_ids[i]]["supply_air_damper_percentage_command"],
                                 "supply_air_damper_percentage_command", opening)

        _, flow, supply, _ = self._plant(state, action)
        required_coil = np.maximum(0., request - AIR_KW_PER_M3S_K * flow * (supply - temperature))
        active = (flow > 0) & (required_coil > .01) & (water_actual > supply)
        water = a.water_action_indices
        if np.any(active):
            # s = valve * sqrt(dp_bar); solve one shared pressure with valve
            # reserve. Actual tank temperature, never a commanded hot tank.
            s = np.where(active, required_coil / np.maximum(.001, kv_kw * (water_actual - supply)), 0.)
            pressure = float(np.clip((float(np.max(s)) / .95) ** 2, .25, dp_max))
            action["discrete_action"][water["run"]] = 1
            self._set_native(action, water["temperature"], "supply_water_temperature_setpoint", water_target)
            self._set_native(action, water["pressure"], "differential_pressure_setpoint", pressure)
            for i, zone in enumerate(self.zone_ids):
                self._set_native(action, a.zone_action_indices[zone]["reheat_valve_percentage_command"],
                                 "reheat_valve_percentage_command", min(1., s[i] / math.sqrt(pressure)))
        return a.validate_action(action)

    def _power_proxy_kw(self, state, action):
        """Steady-state fan/chiller/pump/coil and warm-water holding proxy."""
        a = self.adapter
        heat, flow, supply, discharge = self._plant(state, action)
        fan = cooling = 0.
        for ahu, positions in self.ahu_positions.items():
            roles = a.ahu_action_indices[ahu]
            if not action["discrete_action"][roles["run"]]:
                continue
            pressure = max(200., a.native_action_value(f"{ahu}_supply_air_static_pressure_setpoint",
                                                       action["continuous_action"][roles["pressure"]]))
            recirc = min(.7, max(0., a.native_action_value(f"{ahu}_recirculation_percentage_command",
                                                         action["continuous_action"][roles["recirculation"]])))
            total = float(np.sum(flow[positions]))
            ret = float(np.average(state.estimated_temperatures[positions], weights=np.maximum(flow[positions], 1e-9)))
            mixed = recirc * ret + (1 - recirc) * state.outside
            fan += pressure * total * (2 - recirc) / .9 / 1000.
            cooling += AIR_KW_PER_M3S_K * total * max(0., mixed - float(supply[positions[0]])) / 3.
        water = a.water_action_indices
        pump = coil = holding = 0.
        if "run" in water and action["discrete_action"][water["run"]]:
            pressure = max(0., a.native_action_value("differential_pressure_setpoint",
                                                    action["continuous_action"][water["pressure"]]))
            valves = np.array([a.native_action_value("reheat_valve_percentage_command", action["continuous_action"]
                          [a.zone_action_indices[z]["reheat_valve_percentage_command"]]) for z in self.zone_ids])
            water_flow = float(np.sum(valves[flow > 0])) * self.config["reheat_kv_m3h"] * math.sqrt(pressure) / 3600.
            pump = pressure * 100000. * water_flow / .98 / 1000.
            coil = float(np.sum(AIR_KW_PER_M3S_K * flow * np.maximum(0., discharge - supply)))
            target = a.native_action_value("supply_water_temperature_setpoint", action["continuous_action"][water["temperature"]])
            holding = .12 * max(0., target - 310.)
        # Relative fuel weight is a fixed engineering prior, not a price forecast.
        return fan + cooling + pump + .65 * (coil + holding)

    def _allocate_demands(self, request_kw, state):
        baseline, base_heat = super()._allocate_demands(request_kw, state)
        if not state.valid or not np.any(np.abs(request_kw) > self.config["request_deadband_kw"]):
            self.diagnostics["energy_choice_counts"]["baseline"] += 1
            return baseline, base_heat
        request = np.asarray(request_kw, dtype=float)
        model = self._ensure_inverse_model(state)
        previous_t = self._inverse_history[-1]["state"].temperatures if self._inverse_history else state.temperatures
        neighbours = self._neighbours(state.estimated_temperatures)
        low, high = self.control_bands(state)

        def deviation(heat):
            following = state.estimated_temperatures + model.predict_delta(
                state.estimated_temperatures, previous_t, state.outside, neighbours, heat)
            return np.maximum(np.maximum(low - following, following - high), 0.)

        base_error = np.abs(base_heat - request)
        base_deviation = deviation(base_heat)
        best, best_heat, choice = baseline, base_heat, "baseline"
        best_objective = self._power_proxy_kw(state, baseline) + self.tracking_weight * float(np.sum(base_error))
        self.diagnostics["energy_searches"] += 1
        for mode in ("flow", "balanced", "capacity"):
            action = self._candidate(request, state, mode)
            heat = self.estimate_delivered_heat_kw(state, action)
            error = np.abs(heat - request)
            self.diagnostics["energy_candidate_evaluations"] += 1
            if (np.any(error > base_error + self.delivery_tolerance)
                    or np.any(deviation(heat) > base_deviation + self.prediction_tolerance)):
                self.diagnostics["energy_candidates_rejected"] += 1
                continue
            objective = self._power_proxy_kw(state, action) + self.tracking_weight * float(np.sum(error))
            if objective < best_objective - .001:
                best, best_heat, choice, best_objective = action, heat, mode, objective
        self.diagnostics["energy_choice_counts"][choice] += 1
        self.diagnostics["energy_alternatives_selected"] += int(choice != "baseline")
        self.diagnostics["last_energy_proxy_objective"] = float(best_objective)
        return best, best_heat

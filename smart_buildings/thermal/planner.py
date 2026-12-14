"""Small receding-horizon candidate search around a frozen feedback controller.

Candidates hold an action over the prediction horizon. The real policy replans
every step. The first predicted transition consumes the previous real action,
accounting for the measured one-step delay of zone-temperature observations.
"""

from __future__ import annotations

import numpy as np

from smart_buildings.thermal.model import with_time_context


def copy_action(action):
    return {key: np.array(value, copy=True) for key, value in action.items()}


def clock(adapter, obs):
    return _clock_from_native(adapter, adapter.native_observation(obs))


def _clock_from_native(adapter, native):
    values = []
    for prefix, period in (("hod", 24), ("dow", 7)):
        sine, cosine = (adapter.field_indices.get(f"{prefix}_{part}_000") for part in ("sin", "cos"))
        if sine is None or cosine is None:
            return None
        values.append(float((np.arctan2(native[sine], native[cosine]) % (2 * np.pi)) * period / (2 * np.pi)))
    return values[0], int(np.floor(values[1] + 1e-6)) % 7


def comfort_penalty(adapter, obs, metadata):
    """Occupancy/schedule approximation used as a conservative planning guard."""
    native = adapter.native_observation(obs)
    comfort_index = adapter.field_indices.get("comfort_mode_now")
    if comfort_index is not None and native[comfort_index] < 0.5:
        return 0.0
    now = _clock_from_native(adapter, native)
    if now is None:
        return 0.0
    hour, day = now
    if day >= 5 or not metadata["morning_start_hour"] <= hour < metadata["evening_start_hour"]:
        return 0.0
    low, high = map(float, metadata["comfort_temp_window"])
    temperatures = native[adapter._zone_indices]
    deviation = np.maximum(np.maximum(low - temperatures, temperatures - high), 0.0)
    scaled = deviation / 5.0
    losses = np.where(deviation <= 5.0, scaled, 1.0 + (scaled - 1.0) ** 2)
    return float(np.mean(losses))


class CandidatePlanner:
    def __init__(self, horizon=6, discount=0.99, correction_scale=1.0,
                 modes=("baseline", "eco", "comfort", "precondition"),
                 pressure_step=0.15, temperature_step_k=1.0, water_step_k=2.0,
                 damper_step=0.1, switch_penalty=0.0005,
                 change_penalty=0.0001, minimum_gain=0.0001, comfort_guard=True,
                 local_search=False, local_max_ahus=2, local_max_candidates=12,
                 allow_off=True, rest_tolerance_k=0.25,
                 demand_water_reset=False, consistent_state_candidates=False):
        if isinstance(horizon, bool) or int(horizon) != horizon or not 1 <= horizon <= 24:
            raise ValueError("MPC horizon must be an integer in 1..24")
        scalars = (discount, correction_scale, pressure_step, temperature_step_k,
                   water_step_k, damper_step, switch_penalty, change_penalty, minimum_gain)
        if not np.isfinite(scalars).all() or not 0 < discount <= 1 or any(x < 0 for x in scalars[1:]):
            raise ValueError("MPC settings must be finite, nonnegative and discount in (0,1]")
        if correction_scale > 2 or pressure_step > 1 or damper_step > 1:
            raise ValueError("MPC correction settings exceed their supported ranges")
        self.horizon = int(horizon)
        self.discount = float(discount)
        self.correction_scale = float(correction_scale)
        self.modes = tuple(modes)
        if not self.modes or self.modes[0] != "baseline" or len(set(self.modes)) != len(self.modes):
            raise ValueError("MPC modes must be distinct and start with baseline")
        if not set(self.modes) <= {"baseline", "eco", "comfort", "precondition"}:
            raise ValueError("Unknown MPC candidate mode")
        self.pressure_step = float(pressure_step)
        self.temperature_step_k = float(temperature_step_k)
        self.water_step_k = float(water_step_k)
        self.damper_step = float(damper_step)
        self.switch_penalty = float(switch_penalty)
        self.change_penalty = float(change_penalty)
        self.minimum_gain = float(minimum_gain)
        self.comfort_guard = bool(comfort_guard)
        if any(isinstance(x, bool) or int(x) != x for x in (local_max_ahus, local_max_candidates)):
            raise ValueError("Local search budgets must be integers")
        if not 1 <= local_max_ahus <= 16 or not 4 <= local_max_candidates <= 64:
            raise ValueError("Local search budgets exceed supported ranges")
        if not np.isfinite(rest_tolerance_k) or not 0 <= rest_tolerance_k <= 1:
            raise ValueError("Invalid local rest tolerance")
        self.local_search = bool(local_search)
        self.local_max_ahus = int(local_max_ahus)
        self.local_max_candidates = int(local_max_candidates)
        self.allow_off = bool(allow_off)
        self.rest_tolerance_k = float(rest_tolerance_k)
        self.demand_water_reset = bool(demand_water_reset)
        self.consistent_state_candidates = bool(consistent_state_candidates)

    @staticmethod
    def _change_native(adapter, continuous, index, field, *, offset=0.0, factor=1.0, minimum=None):
        native = float(adapter.native_action_value(field, continuous[index]))
        low, high, _, _ = adapter._action_transform(field)
        value = native * factor + offset
        if minimum is not None:
            value = max(value, minimum)
        value = min(max(value, low), high)
        continuous[index] = adapter.normalized_action_value(field, value)

    def _layout(self, adapter):
        """Cache static layout indices, never observations or candidate actions."""
        if getattr(self, "_layout_adapter", None) is not adapter:
            self._layout_adapter = adapter
            lookup = {zone: index for index, zone in enumerate(adapter.zone_ids)}
            groups, actions = {}, {}
            for ahu, roles in adapter.ahu_action_indices.items():
                zones = adapter.ahu_zone_ids[ahu]
                groups[ahu] = [lookup[z] for z in zones if z in lookup]
                actions[ahu] = [index for role, index in roles.items() if role != "run"]
                actions[ahu] += [index for zone in zones
                                 for index in adapter.zone_action_indices.get(zone, {}).values()]
            self._layout_cache = lookup, groups, actions
        return self._layout_cache

    def candidates(self, adapter, obs, previous_obs, baseline, metadata):
        candidates = [("baseline", adapter.validate_action(baseline))]
        if self.correction_scale == 0:
            return candidates
        temperatures = adapter.zone_temperatures(obs)
        low, high = adapter.zone_bands(obs)
        comfort_low, comfort_high = map(float, metadata["comfort_temp_window"])
        low = np.where(np.isfinite(low), low, comfort_low)
        high = np.where(np.isfinite(high), high, comfort_high)
        zone_index, groups, _ = self._layout(adapter)
        now = clock(adapter, obs)
        before_work = now is not None and now[1] < 5 and metadata["morning_start_hour"] - 1 <= now[0] < metadata["morning_start_hour"]
        decoded = adapter.decode_observation(obs)
        if "comfort_mode_soon" in decoded and decoded["comfort_mode_soon"] < 0.5:
            before_work = False
        scale = self.correction_scale
        for mode in self.modes[1:]:
            if mode == "precondition" and not before_work:
                continue
            action = copy_action(baseline)
            continuous, discrete = action["continuous_action"], action["discrete_action"]
            heating = False
            for ahu, roles in adapter.ahu_action_indices.items():
                zones = groups[ahu]
                if not zones:
                    continue
                cold = float(np.max(low[zones] - temperatures[zones]))
                hot = float(np.max(temperatures[zones] - high[zones]))
                if mode == "precondition":
                    trend = np.zeros_like(temperatures) if previous_obs is None else temperatures - adapter.zone_temperatures(previous_obs)
                    anticipated = temperatures[zones] + self.horizon * trend[zones]
                    cold = float(comfort_low - np.min(anticipated))
                    hot = float(np.max(anticipated) - comfort_high)
                    if max(cold, hot) <= 0.25:
                        continue
                    discrete[roles["run"]] = 1
                if not discrete[roles["run"]]:
                    continue
                active_heating = cold > max(hot, 0.0)
                heating |= active_heating
                if "pressure" in roles:
                    self._change_native(adapter, continuous, roles["pressure"], f"{ahu}_supply_air_static_pressure_setpoint",
                                        factor=1.0 + (-1 if mode == "eco" else 1) * scale * self.pressure_step,
                                        minimum=400.0 if mode == "precondition" else None)
                if "temperature" in roles:
                    offset = self.temperature_step_k * scale
                    if mode != "eco" and not active_heating:
                        offset = -offset
                    self._change_native(adapter, continuous, roles["temperature"], f"{ahu}_supply_air_temperature_setpoint", offset=offset)
                for zone in adapter.ahu_zone_ids[ahu]:
                    indices = adapter.zone_action_indices.get(zone, {})
                    index = indices.get("supply_air_damper_percentage_command")
                    if index is not None:
                        self._change_native(adapter, continuous, index, "supply_air_damper_percentage_command",
                                            factor=1.0 + (-1 if mode == "eco" else 1) * scale * self.damper_step)
                        if mode == "precondition":
                            continuous[index] = max(continuous[index], -0.2)
                    index = indices.get("reheat_valve_percentage_command")
                    position = zone_index.get(zone)
                    zone_cold = position is not None and temperatures[position] < low[position]
                    if mode == "precondition" and position is not None:
                        zone_cold = temperatures[position] + self.horizon * trend[position] < comfort_low
                    if index is not None and active_heating and zone_cold and mode != "eco":
                        self._change_native(adapter, continuous, index, "reheat_valve_percentage_command", offset=scale * self.damper_step,
                                            minimum=0.5 if mode == "precondition" else None)
            water = adapter.water_action_indices
            if heating and mode == "precondition" and "run" in water:
                discrete[water["run"]] = 1
                if "pressure" in water:
                    continuous[water["pressure"]] = max(continuous[water["pressure"]], 0.0)
            if "temperature" in water and "run" in water and discrete[water["run"]]:
                self._change_native(adapter, continuous, water["temperature"], "supply_water_temperature_setpoint",
                                    offset=(-1 if mode == "eco" else 1) * scale * self.water_step_k,
                                    minimum=340.0 if heating and mode == "precondition" else None)
            action = adapter.validate_action(action)
            if not any(all(np.array_equal(action[key], old[key]) for key in action) for _, old in candidates):
                candidates.append((mode, action))
        return candidates

    @staticmethod
    def _same_action(first, second):
        return all(np.array_equal(first[key], second[key]) for key in first)

    def _coordinate_water(self, adapter, action, *, strong_recovery=False):
        """Coordinate the shared pump, preserving a demand reset unless recovering.

        The legacy path raises water temperature/pressure for every local
        adjustment. Demand-reset mode keeps the incumbent water settings for
        ordinary adjustments; preconditioning/assistance explicitly request
        stronger recovery when a running handler actually uses reheat.
        """
        needs_heat = False
        for ahu, roles in adapter.ahu_action_indices.items():
            if not action["discrete_action"][roles["run"]]:
                continue
            for zone in adapter.ahu_zone_ids[ahu]:
                index = adapter.zone_action_indices.get(zone, {}).get("reheat_valve_percentage_command")
                if index is not None:
                    needs_heat |= float(adapter.native_action_value(
                        "reheat_valve_percentage_command", action["continuous_action"][index])) > 0.01
        water = adapter.water_action_indices
        if "run" in water:
            action["discrete_action"][water["run"]] = int(needs_heat)
        if needs_heat and (not self.demand_water_reset or strong_recovery):
            for role, field, minimum in (("temperature", "supply_water_temperature_setpoint", 340.0),
                                         ("pressure", "differential_pressure_setpoint", 5.0)):
                if role in water:
                    self._change_native(adapter, action["continuous_action"], water[role], field, minimum=minimum)
        return adapter.validate_action(action)

    def local_candidates(self, adapter, obs, previous_obs, incumbent, metadata, ahu):
        """Change one AHU and its own zones; coordinate the shared water loop."""
        roles = adapter.ahu_action_indices[ahu]
        zones = adapter.ahu_zone_ids[ahu]
        lookup, groups, action_indices = self._layout(adapter)
        indices = action_indices[ahu]
        options = []
        for mode, template in self.candidates(adapter, obs, previous_obs, incumbent, metadata)[1:]:
            local = copy_action(incumbent)
            local["continuous_action"][indices] = template["continuous_action"][indices]
            local["discrete_action"][roles["run"]] = template["discrete_action"][roles["run"]]
            options.append((mode, self._coordinate_water(
                adapter, local, strong_recovery=mode == "precondition")))

        positions = groups[ahu]
        if not positions:
            return options
        temperatures = adapter.zone_temperatures(obs)
        low, high = adapter.zone_bands(obs)
        low = np.where(np.isfinite(low), low, float(metadata["comfort_temp_window"][0]))
        high = np.where(np.isfinite(high), high, float(metadata["comfort_temp_window"][1]))
        cold = float(np.max(low[positions] - temperatures[positions]))
        hot = float(np.max(temperatures[positions] - high[positions]))
        if self.allow_off and max(cold, hot) <= self.rest_tolerance_k and incumbent["discrete_action"][roles["run"]]:
            rest = copy_action(incumbent)
            rest["discrete_action"][roles["run"]] = 0
            if "pressure" in roles:
                rest["continuous_action"][roles["pressure"]] = -1.0
            for zone in zones:
                index = adapter.zone_action_indices.get(zone, {}).get("reheat_valve_percentage_command")
                if index is not None:
                    rest["continuous_action"][index] = -1.0
            options.append(("rest", self._coordinate_water(adapter, rest)))
        if max(cold, hot) > self.rest_tolerance_k:
            assist = copy_action(incumbent)
            continuous = assist["continuous_action"]
            assist["discrete_action"][roles["run"]] = 1
            heating = cold > hot
            for role, suffix, value in (("temperature", "supply_air_temperature_setpoint", 305.0 if heating else 285.0),
                                         ("recirculation", "recirculation_percentage_command", 0.7)):
                if role in roles:
                    self._change_native(adapter, continuous, roles[role], f"{ahu}_{suffix}", factor=0.0, offset=value)
            if "pressure" in roles:
                self._change_native(adapter, continuous, roles["pressure"], f"{ahu}_supply_air_static_pressure_setpoint", minimum=400.0)
            for zone in zones:
                mapping = adapter.zone_action_indices.get(zone, {})
                damper = mapping.get("supply_air_damper_percentage_command")
                if damper is not None:
                    self._change_native(adapter, continuous, damper, "supply_air_damper_percentage_command", minimum=0.4)
                reheat = mapping.get("reheat_valve_percentage_command")
                if reheat is not None:
                    zone_cold = zone in lookup and temperatures[lookup[zone]] < low[lookup[zone]]
                    if zone_cold:
                        self._change_native(adapter, continuous, reheat, "reheat_valve_percentage_command", minimum=0.5)
                    else:
                        continuous[reheat] = -1.0
            options.append(("assist", self._coordinate_water(adapter, assist, strong_recovery=True)))
        return options

    def _cost(self, model, adapter, current, obs, action, baseline, metadata):
        state, past = np.array(current, copy=True), np.array(obs, copy=True)
        total = 0.0
        for step in range(self.horizon):
            next_state, predicted_components = model.predict_next(adapter, state, past, action, metadata=metadata)
            components = np.asarray(predicted_components, dtype=float)
            if components.shape != (3,) or not np.isfinite(components).all() or not np.isfinite(next_state).all():
                raise ValueError("Non-finite or incorrectly shaped thermal-model prediction")
            components = np.maximum(components, 0.0)
            if self.comfort_guard:
                components[0] = max(components[0], comfort_penalty(adapter, next_state, metadata))
            total += self.discount ** step * float(np.dot([0.6, 0.2, 0.2], components))
            past, state = state, next_state
        total += self.switch_penalty * float(np.mean(action["discrete_action"] != baseline["discrete_action"]))
        total += self.change_penalty * float(np.mean((action["continuous_action"] - baseline["continuous_action"]) ** 2))
        return float(total)

    @staticmethod
    def _estimate_current(model, adapter, obs, previous_obs, previous_action, baseline, metadata):
        pending = previous_action if previous_action is not None else baseline
        delayed = obs if previous_obs is None else with_time_context(adapter, obs, previous_obs)
        current, _ = model.predict_next(adapter, delayed, previous_obs, pending, metadata=metadata)
        # Temperature is delayed, whereas the clock/bands already describe now.
        # Estimating the pending thermal transition must not advance that clock
        # a second time before evaluating the action we are about to send.
        return with_time_context(adapter, current, obs)

    def choose(self, model, adapter, obs, previous_obs, previous_action, baseline, metadata):
        current = None
        if self.consistent_state_candidates and self.correction_scale != 0:
            current = self._estimate_current(
                model, adapter, obs, previous_obs, previous_action, baseline, metadata)
            options = self.candidates(adapter, current, obs, baseline, metadata)
        else:
            options = self.candidates(adapter, obs, previous_obs, baseline, metadata)
        if self.correction_scale == 0 or len(options) == 1 and not self.local_search:
            return copy_action(baseline), {"mode": "baseline", "candidate_count": 1, "predicted_costs": {}}
        if current is None:
            current = self._estimate_current(
                model, adapter, obs, previous_obs, previous_action, baseline, metadata)
        costs = {}
        actions = dict(options)
        for mode, action in options:
            costs[mode] = self._cost(model, adapter, current, obs, action, baseline, metadata)
        best = min(costs, key=costs.get)
        if self.local_search:
            temperatures = adapter.zone_temperatures(current)
            low, high = adapter.zone_bands(current)
            low = np.where(np.isfinite(low), low, float(metadata["comfort_temp_window"][0]))
            high = np.where(np.isfinite(high), high, float(metadata["comfort_temp_window"][1]))
            lookup, groups, _ = self._layout(adapter)
            priorities = []
            for ahu, roles in adapter.ahu_action_indices.items():
                group = groups[ahu]
                if not group:
                    continue
                deviation = max(float(np.max(low[group] - temperatures[group])),
                                float(np.max(temperatures[group] - high[group])), 0.0)
                pressure = float(actions[best]["continuous_action"][roles["pressure"]]) + 1 if "pressure" in roles else 0.0
                priorities.append((deviation + 0.05 * pressure, ahu))
            for _, ahu in sorted(priorities, reverse=True)[:self.local_max_ahus]:
                parent = best
                for tag, action in self.local_candidates(adapter, current, obs, actions[parent], metadata, ahu):
                    if len(costs) >= self.local_max_candidates:
                        break
                    if any(self._same_action(action, old) for old in actions.values()):
                        continue
                    mode = f"{parent}|{tag}@{ahu}"
                    costs[mode] = self._cost(model, adapter, current, obs, action, baseline, metadata)
                    actions[mode] = action
                    if costs[best] - costs[mode] >= self.minimum_gain:
                        best = mode
        if costs["baseline"] - costs[best] < self.minimum_gain:
            best = "baseline"
        return copy_action(actions[best]), {"mode": best, "candidate_count": len(costs), "predicted_costs": costs}

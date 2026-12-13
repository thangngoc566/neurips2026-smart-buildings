"""Build an isolated V7 coast candidate from the frozen V6 Energy export."""


def build(source: str) -> str:
    """Keep V6's observer and search, including their causal action history."""
    marker = "_NAMESPACE = '_sb_hybrid_"
    old = ('previous_t = self._inverse_history[-1]["state"].temperatures '
           'if self._inverse_history else state.temperatures')
    if (source.count(marker) != 1 or source.count(old) != 1
            or "    name = 'hybrid_v6_energy'" not in source):
        raise ValueError("Expected the frozen hybrid_v6_energy submission")
    # The candidate search starts at T_est[t]. Its preceding point is the
    # current measurement T[t-1], not the previous measurement T[t-2].
    source = source.replace(marker, "_NAMESPACE = '_sb_coast_")
    source = source.replace(old, "previous_t = state.temperatures")
    return source + _COAST


_COAST = '''

import numpy as np

_FrozenEnergy = TransferPolicy


class TransferPolicy(_FrozenEnergy):
    name = 'v7_coast'

    def _decode_state(self, obs):
        s = super()._decode_state(obs)
        if not s.valid:
            return s
        minute = round(s.hour * 60) % 1440
        lead = self.metadata["morning_start_hour"] * 60 - minute
        close = self.metadata["evening_start_hour"] * 60 - minute
        low, high = self.metadata["comfort_temp_window"]
        # Observed occupancy trails the interval charged for this action.
        # At closing ignore the last two stale readings, not later evidence
        # of genuine out-of-hours occupancy.
        if 0 <= close <= 5:
            s.occupied = False
            s.prestart = False
        opening = (0 < lead <= 5 and s.soon) or (-10 <= lead <= 0 and s.comfort)

        # The public soon bit only looks one hour ahead. Extend the lead
        # for a weekday with substantial cold deficit by at most one hour.
        cold = float(np.clip((275. - s.outside) / 18., 0., 1.))
        if not s.occupied and s.day < 5 and 60 < lead <= 60 + 60 * cold:
            deficit = low - s.estimated_temperatures
            s.prestart = bool(np.any(deficit > np.maximum(1., self._recovery_rate * lead / 5.)))
        if opening or s.prestart:
            s.prestart = not s.occupied
            s.low.fill(low)
            s.high.fill(high)
        elif not s.occupied:
            # Retain a recovery reserve in severe cold. A wider empty
            # interval avoids running the plant just to track eco setpoints.
            eco_low, eco_high = self.metadata["eco_temp_window"]
            s.low.fill(eco_low - (5. - 4. * cold))
            s.high.fill(eco_high + 5.)
        return s

    def _requests(self, state):
        if state.valid and not (state.occupied or state.prestart):
            t = state.estimated_temperatures
            idle = (state.low <= t) & (t <= state.high)
            self.integral[idle] = 0.
            self._zone_modes[idle] = 0
            if np.all(idle):
                self._integral_before = self.integral.copy()
                return np.zeros_like(t)
            request = super()._requests(state)
            return np.where(idle, 0., request)
        return super()._requests(state)

    def _allocate_demands(self, request_kw, state):
        action, heat = super()._allocate_demands(request_kw, state)
        a = self.adapter
        water = a.water_action_indices
        if not state.valid or "run" not in water or not action["discrete_action"][water["run"]]:
            return action, heat
        neutral = np.abs(request_kw) <= self.config["request_deadband_kw"]
        if not np.any(neutral):
            return action, heat

        # Leave the chosen AHU flow and every active room's valve untouched.
        # A neutral room can accept some passive cooling from shared air.
        field = "reheat_valve_percentage_command"
        indices = [a.zone_action_indices[z][field] for z in self.zone_ids]
        commands = action["continuous_action"]
        valves = a.native_action_value(field, commands[indices])
        candidates = neutral & (valves > 1e-6)
        if not np.any(candidates):
            return action, heat
        trial = {key: values.copy() for key, values in action.items()}
        trial["continuous_action"][np.asarray(indices)[candidates]] = a.normalized_action_value(field, 0.)
        free = self.estimate_delivered_heat_kw(state, trial)
        t = state.estimated_temperatures
        model = self._ensure_inverse_model(state)
        next_t = t + model.predict_delta(t, state.temperatures, state.outside,
                                         self._neighbours(t), free)
        low, high = self.control_bands(state)
        # Reserve additional headroom when outdoor air is cold. Use only
        # all-or-nothing closures so a saturated coil cannot mask the effect
        # of changing a partially open valve.
        reserve = .12 + .25 * float(np.clip((285. - state.outside) / 20., 0., 1.))
        coast = (candidates & (free < heat - .001) & (t >= low + reserve)
                 & (next_t >= low + reserve) & (next_t <= high))
        if not np.any(coast):
            return action, heat
        commands[np.asarray(indices)[coast]] = a.normalized_action_value(field, 0.)
        if not np.any((valves > 1e-6) & ~coast):
            # The boiler can still burn gas with its pump stopped.
            action["discrete_action"][water["run"]] = 0
            for key, name in (("temperature", "supply_water_temperature_setpoint"),
                              ("pressure", "differential_pressure_setpoint")):
                self._set_native(action, water[key], name, a._action_transform(name)[0])
        action = a.validate_action(action)
        return action, self.estimate_delivered_heat_kw(state, action)
'''

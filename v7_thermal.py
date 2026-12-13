"""Build a self-contained V7 variant from the pinned TeamV2 v4.2 source."""


def build(source: str) -> str:
    # Keep the untreated controller intact for paired measurement. Fail closed
    # if an upstream change makes any edit ambiguous.
    def replace(old, new, count=1):
        nonlocal source
        if source.count(old) != count:
            raise ValueError(f"Unexpected TeamV2 source near {old!r}")
        source = source.replace(old, new)

    replace("4184.0 * 1000.0", "4180.0 * 1000.0", 2)
    replace("125.52 W", "125.40 W")
    # The pressure margin keeps spare valve travel. Applying it a second time
    # to the valve opening would command more heat than requested.
    replace("kv_req * p.water_valve_safety_mult /", "kv_req /")
    replace("max(t_water_k, 320.0 - 5.0 * arctic_w) - t_sup_act", "t_water_k - t_sup_act")
    # Avoid charging the full tank for one small call for heat. Size the
    # water temperature for the most demanding *water lift* across all AHUs.
    replace("max_q_reh_zone = 0.0", "t_required = self.water_temp_bounds[0]")
    replace("        worst_tsup_reh = 295.0\n", "")
    start = source.index("                        if qr_val > max_q_reh_zone:")
    end = source.index("                        kv_req =", start)
    source = source[:start] + """                        t_required = max(
                            t_required, t_sup_act + qr_val / max(1.0, c_w_max)
                        )
""" + source[end:]
    start = source.index("            if oat_k > 276.0 and self._oat_ema > 280.0:")
    end = source.index("            if self.water_temp_idx is not None:", start)
    source = source[:start] + """            # Preserve capacity during cold starts. In steady state, lower
            # the target for small loads and draw on stored heat near close.
            reserve = 4.0 + 6.0 * cold_prewarm_w
            if cmode_now and self._cmode_no_occ_steps == 0:
                t_water_sp = min(t_water_sp, max(316.0 + 12.0 * cold_prewarm_w,
                                                 t_required + reserve))
                floor = t_required + 2.0 + 2.0 * arctic_w
                usable_j = _TANK_CAP_J_PER_K * max(0.0, t_water_k - floor)
                draw_w = max(3000.0, tot_reh_est, self._est_reheat_w)
                if rem_mins * 60.0 <= min(p.evening_harvest_max_sec, usable_j / draw_w):
                    t_water_sp = self.water_temp_bounds[0]

""" + source[end:]
    # Update per-zone margins from the observed innovation of the delayed
    # observer, not the result of any hypothetical action. No future data.
    replace("self._step_idx = 0", "self._step_idx = 0\n        self._err_k = np.full(self.n_zones, 0.05)")
    replace('"step_idx": int(self._step_idx),', '"step_idx": int(self._step_idx), "err_k": self._err_k.copy(),')
    replace('self._step_idx = int(state.get("step_idx", 0))',
            'self._step_idx = int(state.get("step_idx", 0))\n'
            '        self._err_k = np.array(state.get("err_k", np.full(self.n_zones, .05)), dtype=float).copy()')
    replace("                self._q_ext = (1.0 - p.q_alpha)", """                innovation_k = (q_ext_obs - self._q_ext) / (self.g_tot + self._prev2_c_air)
                self._err_k = .88 * self._err_k + .12 * np.minimum(.4, np.abs(innovation_k))
                self._q_ext = (1.0 - p.q_alpha)""")
    replace("lo_z + buf_h,", "lo_z + buf_h * np.clip(0.32 + 9.0 * self._err_k, .36, 1.5),")
    replace("hi_z - buf_c,", "hi_z - buf_c * np.clip(0.32 + 12.0 * self._err_k, .36, 1.75),")
    start = source.index("    def _optimize_cool_ahu(")
    end = source.index("    def get_action(", start)
    return source[:start] + COOLING + source[end:] + "\n\nclass TransferPolicy(TeamV2Policy):\n    name = 'v7_thermal'\n"


COOLING = '''
    def _optimize_cool_ahu(self, tz, tm, lo, hi, vf, ga, um, gt, qt,
                           target, want, outside, p_max):
        """Joint search over feasible airflows, mixing fractions and SATs."""
        load = ga * tz + um * tm + qt
        coast = load / gt
        q = np.where(want, np.maximum(0., load - gt * target), 0.)
        if not np.any(q > 20.):
            return None
        lower = self.sat_bounds[0]
        upper = max(lower, min(self.sat_bounds[1], 296., float(np.min(target[want])) - .8))
        # Include exact points at which the limiting damper changes pressure,
        # as well as ambient and mixed-air free cooling boundaries.
        edge = target[want] - q[want] / (vf[want] * _AIR_CP_RHO * math.sqrt(.1))
        sat = np.clip(np.r_[np.linspace(lower, upper, 19), outside,
                            .7 * np.mean(tz) + .3 * outside, np.min(edge)], lower, upper)
        # Row per candidate, column per room. Re-size airflow if the outdoor
        # mixture itself is colder than the coil setpoint.
        sat = np.tile(sat, 3)
        mode = np.repeat(np.arange(3), len(sat) // 3)
        supply = sat.copy()
        for _ in range(2):
            requested = q / (_AIR_CP_RHO * np.maximum(.8, target - supply[:, None]))
            pressure = np.clip(2000. * np.max(requested / vf, axis=1)**2, 200., p_max)
            capacity = np.sqrt(pressure[:, None] / 2000.) * vf
            damper = np.clip(requested / capacity, .1, 1.)
            flow = capacity * damper
            total = np.maximum(1e-6, flow.sum(axis=1))
            ret = (flow * tz).sum(axis=1) / total
            exact = np.clip((sat - outside) / np.maximum(.01, ret - outside), 0., .7)
            mix = np.where((mode == 0) | (ret <= outside), .7, np.where(mode == 1, exact, 0.))
            mixed = outside + mix * (ret - outside)
            supply = np.minimum(mixed, sat)
        c_air = flow * np.minimum(1., _AHU_MAX_FLOW_M3S / total[:, None]) * _AIR_CP_RHO
        after = (load + c_air * supply[:, None]) / (gt + c_air)
        # Estimate billed cooling from the post-step return temperature.
        ret_after = (flow * after).sum(axis=1) / total
        lift = np.maximum(0., outside + mix * (ret_after - outside) - sat)
        power = np.minimum(total, _AHU_MAX_FLOW_M3S) * (
            _AIR_CP_RHO * lift / _COOLING_COP + (2. - mix) * pressure / _FAN_EFF)
        # Harder penalty beyond the actual band, softer penalty for missing
        # the internal safety margin. The same loss evaluates the OFF action.
        def loss(temp):
            hot = np.maximum(0., temp - hi) * want
            cold = np.maximum(0., lo - temp)
            slack = np.maximum(0., temp - target) * want + np.maximum(0., lo + .04 - temp)
            return (140000. * (hot + cold) + 24000. * slack).sum(axis=-1)

        cost = power + loss(after)
        i = int(np.argmin(cost))
        if loss(coast) <= cost[i]:
            return None
        return float(sat[i]), float(pressure[i]), float(mix[i]), damper[i], c_air[i], float(supply[i])

'''

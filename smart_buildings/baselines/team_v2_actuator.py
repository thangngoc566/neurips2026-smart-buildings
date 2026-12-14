"""Tầng chấp hành vật lý tham số hóa cho Hybrid Physics + ML v6.0 (`TeamV2Actuator`).

Kế thừa trọn vẹn `TeamV2Policy v4.2` (không chỉnh sửa `team_v2.py`) để giải tối ưu cấp thấp
(`SAT*, P*, recirc*, damper_z*, reheat_z*, dp_bar*`) và mở 5 nhóm lệnh chiến lược tinh gọn,
khớp chặt vật lý Simulator:
- Theo từng AHU (`ahu_cmd` kích thước `(K, 3)` thuộc `[-1, 1]`):
  0. `buf_cool_u`   : Tinh chỉnh biên làm mát (`<0` siết sát `hi` tới `0.01 K` giảm truyền nhiệt;
                      `>0` nới đệm tới `0.50 K` đón nhiễu đột biến giữ `OccC = 0`).
  1. `buf_heat_u`   : Tinh chỉnh biên sưởi (`<0` siết sát `lo` tới `0.015 K` cắt Gas;
                      `>0` nới đệm tới `0.60 K` chống tụt nhiệt khi trời chuyển rét).
  2. `free_flush_u` : `>0` xả gió trời miễn phí 100% OA (`OAT < hi - 2 K`, `AC = 0 W`, áp thấp `<=250 Pa`)
                      hoặc tiền làm mát nhẹ `16¢` lúc `05:25–05:55` ở miền nóng; `<0` kéo giãn tắt tải cuối chiều.
- Toàn tòa nhà (`global_cmd` kích thước `(2,)` thuộc `[-1, 1]`):
  0. `precond_shift_u` : Dịch thời điểm `PRE_CONDITION` buổi sáng (`[-30, +40]` phút).
  1. `tank_shift_u`    : Dịch nhiệt độ bồn nước nóng & ngưỡng xả cuối chiều (`[-25, +5]` K).

Bảo đảm toán học: khi `ahu_cmd = 0`, `global_cmd = 0`, `thermal_override = None`,
`TeamV2Actuator` ủy quyền trực tiếp cho `TeamV2Policy v4.2` -> khớp bit-exact 100%.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from smart_buildings.baselines.team_v2 import (
    TeamV2Params,
    TeamV2Policy,
    _AHU_MAX_FLOW_M3S,
    _AIR_CP_RHO,
    _COOLING_COP,
    _T_DIS_MAX,
    _TANK_CAP_J_PER_K,
    _WATER_KV_FACTOR,
)


def decode_strategic_action(
    ahu_cmd: np.ndarray | None,
    global_cmd: np.ndarray | None,
    n_ahu: int,
) -> dict[str, np.ndarray | float]:
    """Giải mã lệnh chuẩn hóa `[-1, 1]` sang các tham số chiến lược dễ hiểu."""
    ahu = (
        np.zeros((n_ahu, 3), dtype=np.float64)
        if ahu_cmd is None
        else np.clip(np.asarray(ahu_cmd, dtype=np.float64), -1.0, 1.0).reshape(n_ahu, 3)
    )
    glob = (
        np.zeros(2, dtype=np.float64)
        if global_cmd is None
        else np.clip(np.asarray(global_cmd, dtype=np.float64), -1.0, 1.0).reshape(2,)
    )
    pre_u = float(glob[0])
    tank_u = float(glob[1])
    return {
        "ahu_cmd": ahu,
        "global_cmd": glob,
        "buf_cool_u": ahu[:, 0],
        "buf_heat_u": ahu[:, 1],
        "free_flush_u": ahu[:, 2],
        "precond_shift_mins": 40.0 * pre_u if pre_u >= 0.0 else 30.0 * pre_u,
        "tank_shift_k": 5.0 * tank_u if tank_u >= 0.0 else 25.0 * tank_u,
    }


def strategic_heuristic(info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Heuristic tham chiếu dựa trên phát hiện vật lý (sưởi sát biên, xả gió trời miễn phí, hạ nhiệt bồn nhẹ)."""
    n_ahu = int(info.get("n_ahu", 1))
    hod = float(info.get("hod_float", 12.0))
    oat_k = float(info.get("oat_k", 293.0))
    ahu_cmd = np.zeros((n_ahu, 3), dtype=np.float32)
    global_cmd = np.zeros(2, dtype=np.float32)

    if oat_k < 285.15:
        # Miền lạnh: siết sát biên sưởi (chặn quá nhiệt nhẹ), hạ nhẹ nhiệt độ bồn dư
        ahu_cmd[:, 0] = -0.30
        ahu_cmd[:, 1] = -0.60
        ahu_cmd[:, 2] = -0.25
        global_cmd[0] = -0.15 if oat_k > 263.15 else 0.0
        global_cmd[1] = -0.35 if oat_k > 263.15 else -0.15
    elif oat_k < 294.5:
        # Sáng mát / ôn hòa: tận dụng free economizer flush khi trước trưa, chiều siết biên + taper
        ahu_cmd[:, 0] = -0.35
        ahu_cmd[:, 1] = -0.50
        ahu_cmd[:, 2] = 0.60 if hod < 11.5 else -0.20
        global_cmd[1] = -0.25
    else:
        # Nắng nóng: bám sát biên hi, giữ nguyên pré-cool nhẹ cuối giờ sáng sớm (16c)
        ahu_cmd[:, 0] = -0.30
        ahu_cmd[:, 1] = -0.30
        ahu_cmd[:, 2] = 0.40 if 5.0 <= hod < 6.0 else -0.15
    return ahu_cmd, global_cmd


class TeamV2Actuator(TeamV2Policy):
    """Tầng chấp hành MPC v4.2 mở rộng nhận lệnh chiến lược chính xác và `thermal_override`."""

    name = "team_v2_actuator"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        params: TeamV2Params | dict[str, Any] | None = None,
    ) -> None:
        super().__init__(building_meta_data, action_spec, params=params)

    def reset(self) -> None:
        super().reset()
        self._ahu_duty_ema = np.zeros(self.n_ahu, dtype=np.float64)
        self._dfloor_ema = np.zeros(self.n_ahu, dtype=np.float64)
        self._prev1_oat_k = 293.0
        self._prev2_oat_k = 293.0
        self._last_info: dict[str, Any] = {}

    def get_state(self) -> dict[str, Any]:
        state = super().get_state()
        state["ahu_duty_ema"] = self._ahu_duty_ema.copy()
        state["dfloor_ema"] = self._dfloor_ema.copy()
        state["prev1_oat_k"] = float(self._prev1_oat_k)
        state["prev2_oat_k"] = float(self._prev2_oat_k)
        state["last_info"] = dict(self._last_info)
        return state

    def set_state(self, state: dict[str, Any]) -> None:
        super().set_state(state)
        self._ahu_duty_ema = np.array(
            state.get("ahu_duty_ema", np.zeros(self.n_ahu, dtype=np.float64)), dtype=np.float64
        ).copy()
        self._dfloor_ema = np.array(
            state.get("dfloor_ema", np.zeros(self.n_ahu, dtype=np.float64)), dtype=np.float64
        ).copy()
        self._prev1_oat_k = float(state.get("prev1_oat_k", 293.0))
        self._prev2_oat_k = float(state.get("prev2_oat_k", 293.0))
        self._last_info = dict(state.get("last_info", {}))

    def get_rls_inputs(self, obs: np.ndarray) -> dict[str, Any]:
        """Trích xuất tensor đầu vào căn thẳng hàng 2 bước cho `OnlineThermalID` trước khi xoay bộ đệm."""
        tz_obs = (
            (obs[self.zone_obs_idx] * self.zone_t_std + self.zone_t_mean).astype(np.float64)
            if self.n_zones > 0
            else np.empty(0, dtype=np.float64)
        )
        oat_k = self._decode_oat_readonly(obs)
        return {
            "step_idx": int(self._step_idx),
            "tz_obs": tz_obs,
            "prev_tz": None if self._prev_tz is None else self._prev_tz.copy(),
            "t_mass_obs": None if self._t_mass_obs is None else self._t_mass_obs.copy(),
            "oat_k": float(oat_k),
            "oat_k_prev2": float(self._prev2_oat_k),
            "prev2_c_air": self._prev2_c_air.copy(),
            "prev2_t_sup": self._prev2_t_sup.copy(),
            "prev2_reh_w": self._prev2_reh_w.copy(),
            "prev2_cmode": bool(self._prev2_cmode),
        }

    def get_feature_context(self, obs: np.ndarray) -> dict[str, Any]:
        """Trả về ngữ cảnh nội bộ hiện tại của actuator cho tầng trích xuất đặc trưng ML."""
        hod_float, dow, cmode_now, cmode_soon, is_occ, oat_k, t_water_k = self._decode_time_and_env(obs)
        return {
            "n_ahu": int(self.n_ahu),
            "hod_float": float(hod_float),
            "dow": int(dow),
            "cmode_now": bool(cmode_now),
            "cmode_soon": bool(cmode_soon),
            "is_occ": bool(is_occ),
            "oat_k": float(oat_k),
            "t_water_k": float(t_water_k),
            "ahu_duty_ema": self._ahu_duty_ema.copy(),
            "dfloor_ema": self._dfloor_ema.copy(),
            "last_info": dict(self._last_info),
        }

    def _decode_oat_readonly(self, obs: np.ndarray) -> float:
        for ctrl in self.ahus:
            if ctrl["oat_idx"] >= 0:
                v = float(obs[ctrl["oat_idx"]])
                if np.isfinite(v):
                    return v if v > 100.0 else (v * self.oat_std + self.oat_mean)
        return 293.0

    def _update_telemetry_emas(
        self,
        act: dict[str, np.ndarray],
        info: dict[str, Any],
        oat_k: float,
    ) -> None:
        """Cập nhật EMA tỷ lệ bật AHU & tỷ lệ damper chạm sàn 0.1 để đưa vào GNN."""
        disc = act["discrete_action"]
        cont = act["continuous_action"]
        alpha = 0.08
        for k, ctrl in enumerate(self.ahus):
            ahu_on = 1.0 if int(disc[ctrl["run_discrete_idx"]]) > 0 else 0.0
            self._ahu_duty_ema[k] = (1.0 - alpha) * self._ahu_duty_ema[k] + alpha * ahu_on
            z_idxs = ctrl["zone_indices"]
            if ahu_on > 0.5 and len(z_idxs) > 0:
                d_idx = self.zone_damper_act_idx[z_idxs]
                valid = d_idx >= 0
                if np.any(valid):
                    d_norm = (cont[d_idx[valid]] + 1.0) * 0.5
                    dfloor_frac = float(np.mean(d_norm <= 0.12))
                else:
                    dfloor_frac = 0.0
                self._dfloor_ema[k] = (1.0 - alpha) * self._dfloor_ema[k] + alpha * dfloor_frac
            else:
                self._dfloor_ema[k] = (1.0 - alpha) * self._dfloor_ema[k]

        info["ahu_duty_ema"] = self._ahu_duty_ema.copy()
        info["dfloor_ema"] = self._dfloor_ema.copy()
        info["oat_k"] = float(oat_k)
        self._last_info = info

    def get_action(
        self,
        obs: np.ndarray,
        ahu_cmd: np.ndarray | None = None,
        global_cmd: np.ndarray | None = None,
        thermal_override: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        is_zero_cmd = (
            (ahu_cmd is None or not np.any(ahu_cmd))
            and (global_cmd is None or not np.any(global_cmd))
            and thermal_override is None
        )
        if is_zero_cmd:
            oat_k = self._decode_oat_readonly(obs)
            self._prev2_oat_k = self._prev1_oat_k
            self._prev1_oat_k = float(oat_k)
            act = super().get_action(obs)
            cmode_now = bool(self._prev1_cmode)
            cmode_soon = float(obs[self.cmode_soon_idx]) > 0.5 if self.cmode_soon_idx >= 0 else False
            self._update_telemetry_emas(
                act,
                {
                    "n_ahu": self.n_ahu,
                    "step_idx": int(self._step_idx),
                    "cmode_now": cmode_now,
                    "cmode_soon": cmode_soon,
                    "q_ext": self._q_ext.copy(),
                    "is_active_step": bool(cmode_now or cmode_soon or np.any(act["discrete_action"] > 0)),
                },
                oat_k,
            )
            return act

        return self._get_strategic_action(
            obs=obs,
            ahu_cmd=ahu_cmd,
            global_cmd=global_cmd,
            thermal_override=thermal_override,
        )

    def _get_strategic_action(
        self,
        obs: np.ndarray,
        ahu_cmd: np.ndarray | None,
        global_cmd: np.ndarray | None,
        thermal_override: dict[str, np.ndarray] | None,
    ) -> dict[str, np.ndarray]:
        p = self.params
        cmd = decode_strategic_action(ahu_cmd, global_cmd, self.n_ahu)
        ahu_arr: np.ndarray = cmd["ahu_cmd"]  # type: ignore[assignment]
        precond_shift_mins = float(cmd["precond_shift_mins"])
        tank_shift_k = float(cmd["tank_shift_k"])
        pre_u = float(cmd["global_cmd"][0])  # type: ignore[index]
        tank_u = float(cmd["global_cmd"][1])  # type: ignore[index]

        hod_float, dow, cmode_now, cmode_soon, is_occ, oat_k, t_water_k = self._decode_time_and_env(obs)
        self._oat_ema = oat_k if self._oat_ema is None else (0.99 * self._oat_ema + 0.01 * oat_k)
        self._prev2_oat_k = self._prev1_oat_k
        self._prev1_oat_k = float(oat_k)

        if self.n_zones > 0:
            tz_obs = (obs[self.zone_obs_idx] * self.zone_t_std + self.zone_t_mean).astype(np.float64)
            vav_max_flow = np.full(self.n_zones, 2.0, dtype=np.float64)
            vf_valid = self.zone_vav_flow_idx >= 0
            if np.any(vf_valid):
                raw_vf = obs[np.maximum(0, self.zone_vav_flow_idx)]
                ok_vf = vf_valid & np.isfinite(raw_vf) & (raw_vf > 0.1) & (raw_vf < 20.0)
                vav_max_flow[ok_vf] = raw_vf[ok_vf]

            if self._t_mass_obs is None:
                self._t_mass_obs = tz_obs.copy()

            u_mass_eff = self.u_mass
            if thermal_override is not None and "u_mass" in thermal_override:
                u_mass_eff = np.asarray(thermal_override["u_mass"], dtype=np.float64)
            g_tot_eff = self.g_air + u_mass_eff

            if self._step_idx >= 2 and self._prev_tz is not None:
                q_hvac_2 = self._prev2_c_air * (self._prev2_t_sup - tz_obs) + self._prev2_reh_w
                q_ext_obs = np.clip(
                    self.g_air * (tz_obs - self._prev_tz)
                    + u_mass_eff * (tz_obs - self._t_mass_obs)
                    - q_hvac_2
                    - self._q_int(self._prev2_cmode),
                    -120000.0,
                    120000.0,
                )
                self._q_ext = (1.0 - p.q_alpha) * self._q_ext + p.q_alpha * q_ext_obs
                self._t_mass_obs = (self.c_mass * self._t_mass_obs + u_mass_eff * tz_obs) / (
                    self.c_mass + u_mass_eff
                )

            q_ext_eff = self._q_ext
            if thermal_override is not None and "q_ext" in thermal_override:
                q_ext_eff = np.asarray(thermal_override["q_ext"], dtype=np.float64)

            if self._step_idx >= 1:
                t_hat = (
                    self.g_air * tz_obs
                    + u_mass_eff * self._t_mass_obs
                    + self._prev1_c_air * self._prev1_t_sup
                    + self._prev1_reh_w
                    + q_ext_eff
                    + self._q_int(self._prev1_cmode)
                ) / (g_tot_eff + self._prev1_c_air)
                t_mass_hat = (self.c_mass * self._t_mass_obs + u_mass_eff * t_hat) / (
                    self.c_mass + u_mass_eff
                )
            else:
                t_hat = tz_obs.copy()
                t_mass_hat = self._t_mass_obs.copy()

            self._prev_tz = tz_obs.copy()
            self._prev2_c_air = self._prev1_c_air.copy()
            self._prev2_t_sup = self._prev1_t_sup.copy()
            self._prev2_reh_w = self._prev1_reh_w.copy()
            self._prev2_cmode = self._prev1_cmode
            self._prev1_c_air[:] = 0.0
            self._prev1_t_sup[:] = t_hat
            self._prev1_reh_w[:] = 0.0
            self._prev1_cmode = cmode_now
            self._step_idx += 1
        else:
            u_mass_eff = self.u_mass
            g_tot_eff = self.g_tot
            q_ext_eff = self._q_ext
            t_hat = np.empty(0, dtype=np.float64)
            t_mass_hat = np.empty(0, dtype=np.float64)
            vav_max_flow = np.empty(0, dtype=np.float64)

        if dow != self._last_dow:
            self._last_dow = dow
            self._seen_occ_today = False
            self._cmode_no_occ_steps = 0
            self._pre_woke[:] = False
        if cmode_now and not self._was_cmode:
            self._seen_occ_today = False
            self._cmode_no_occ_steps = 0
            self._pre_woke[:] = False
        self._was_cmode = cmode_now

        if is_occ and cmode_now:
            self._seen_occ_today = True
            self._cmode_no_occ_steps = 0
        elif cmode_now and not self._seen_occ_today:
            self._cmode_no_occ_steps += 1

        mins_to_start = 1e6
        if not cmode_now and dow < 5 and hod_float < float(self.morning_start_hour):
            mins_to_start = max(0.0, (float(self.morning_start_hour) - hod_float) * 60.0)
        elif cmode_soon and not cmode_now:
            mins_to_start = 60.0
        rem_mins = max(0.0, (float(self.evening_start_hour) - hod_float) * 60.0) if cmode_now else 999.0

        arctic_w = float(np.clip((p.arctic_oat_k - oat_k) / max(1.0, p.arctic_oat_span_k), 0.0, 1.0))
        eff_preheat_max = p.preheat_max_mins + p.arctic_preheat_extra_mins * arctic_w
        eff_precool_max = p.precool_max_mins
        if abs(pre_u) > 1e-6:
            eff_preheat_max = float(np.clip(eff_preheat_max + precond_shift_mins, 5.0, 180.0))
            eff_precool_max = float(np.clip(eff_precool_max + precond_shift_mins, 5.0, 140.0))
        max_pre_window = max(eff_preheat_max, eff_precool_max)

        if cmode_now:
            if rem_mins <= p.evening_cutoff_mins:
                op_mode = "IDLE_OFF"
            elif is_occ:
                op_mode = "OCCUPIED"
            elif not self._seen_occ_today and self._cmode_no_occ_steps < p.holiday_detect_steps:
                op_mode = "MORNING_ARRIVAL"
            else:
                op_mode = "IDLE_OFF"
        elif cmode_soon or mins_to_start <= max_pre_window:
            op_mode = "PRE_CONDITION"
        else:
            op_mode = "IDLE_OFF"

        if op_mode == "IDLE_OFF":
            self._ahu_active[:] = False
            self._pre_woke[:] = False
            self._ahu_mode = ["off"] * self.n_ahu
            act = self._full_off_action()
            self._update_telemetry_emas(
                act,
                {
                    "n_ahu": self.n_ahu,
                    "step_idx": int(self._step_idx),
                    "cmode_now": cmode_now,
                    "cmode_soon": cmode_soon,
                    "q_ext": q_ext_eff.copy(),
                    "is_active_step": False,
                },
                oat_k,
            )
            return act

        is_pre = op_mode == "PRE_CONDITION"
        lo_z, hi_z = self._read_zone_bands(obs, is_pre=is_pre)
        lo_def, hi_def = self.comfort_temp_window
        q_tot_now = q_ext_eff + self._q_int(cmode_now)
        t_coast = (
            (self.g_air * t_hat + u_mass_eff * t_mass_hat + q_tot_now) / g_tot_eff
            if self.n_zones > 0
            else t_hat
        )

        charge_taper = float(np.clip((rem_mins - 10.0) / 40.0, 0.0, 1.0)) if cmode_now else 1.0
        t_tgt_h = np.empty_like(t_hat)
        t_tgt_c = np.empty_like(t_hat)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        for idx in self.temp_indices:
            continuous[idx] = 1.0
        for idx in self.recirc_indices:
            continuous[idx] = 1.0
        discrete = np.zeros(self.n_discrete, dtype=np.int32)

        hot_no_heat = (oat_k > p.hot_no_heat_oat_k) or (self._oat_ema > p.hot_ema_no_heat_k)
        c_w_max = _WATER_KV_FACTOR * math.sqrt(max(1.0, self.water_dp_bounds[1]))
        any_reheat = False
        boiler_prewarm_only = False
        kv_req_all: list[float] = []
        kv_zone_map: list[tuple[int, float, float, float]] = []
        max_q_reh_zone = 0.0
        worst_tsup_reh = 295.0
        cold_prewarm_w = float(np.clip((283.15 - oat_k) / 15.0, 0.0, 1.0))
        t_prewarm_tgt = min(
            self.water_temp_bounds[1],
            320.0 + 28.0 * cold_prewarm_w + p.arctic_water_temp_extra_k * arctic_w,
        )
        if abs(tank_u) > 1e-6:
            t_prewarm_tgt = float(
                np.clip(t_prewarm_tgt + tank_shift_k, self.water_temp_bounds[0], self.water_temp_bounds[1])
            )

        for k, ctrl in enumerate(self.ahus):
            z_idxs = ctrl["zone_indices"]
            if len(z_idxs) == 0:
                self._set_ahu_off(k, ctrl, continuous, discrete)
                continue

            buf_cool_u = float(ahu_arr[k, 0])
            buf_heat_u = float(ahu_arr[k, 1])
            free_flush_u = float(ahu_arr[k, 2])

            taper_mins_k = p.evening_taper_mins
            if free_flush_u < -0.05:
                taper_mins_k = p.evening_taper_mins + 45.0 * (-free_flush_u)
            eve_taper_k = float(np.clip((rem_mins - 5.0) / max(1.0, taper_mins_k), 0.0, 1.0)) if cmode_now else 1.0

            wake_lo_base = p.wake_lo_k * (0.25 + 0.75 * eve_taper_k)
            wake_hi_base = p.wake_hi_k * (0.25 + 0.75 * eve_taper_k)
            buf_h_base = p.buf_heat_k * (0.10 + 0.90 * eve_taper_k)
            buf_c_base = p.buf_cool_k * (0.10 + 0.90 * eve_taper_k)

            if buf_cool_u < 0.0:
                buf_c_k = max(0.01, buf_c_base * (1.0 + 0.85 * buf_cool_u))
                wake_hi_k = max(0.002, wake_hi_base * (1.0 + 0.70 * buf_cool_u))
            elif buf_cool_u > 0.0:
                buf_c_k = min(0.50, buf_c_base + (0.50 - buf_c_base) * buf_cool_u * charge_taper)
                wake_hi_k = wake_hi_base + 0.25 * (buf_c_k - buf_c_base)
            else:
                buf_c_k = buf_c_base
                wake_hi_k = wake_hi_base

            if buf_heat_u < 0.0:
                buf_h_k = max(0.015, buf_h_base * (1.0 + 0.88 * buf_heat_u))
                wake_lo_k = max(0.003, wake_lo_base * (1.0 + 0.70 * buf_heat_u))
            elif buf_heat_u > 0.0:
                buf_h_k = min(0.60, buf_h_base + (0.60 - buf_h_base) * buf_heat_u * charge_taper)
                wake_lo_k = wake_lo_base + 0.25 * (buf_h_k - buf_h_base)
            else:
                buf_h_k = buf_h_base
                wake_lo_k = wake_lo_base

            tz_a = t_hat[z_idxs]
            tm_a = t_mass_hat[z_idxs]
            tc_a = t_coast[z_idxs]
            lo_a = lo_z[z_idxs]
            hi_a = hi_z[z_idxs]
            vf_a = vav_max_flow[z_idxs]
            ga_a = self.g_air[z_idxs]
            um_a = u_mass_eff[z_idxs]
            gt_a = g_tot_eff[z_idxs]
            cm_a = self.c_mass[z_idxs]
            qt_a = q_tot_now[z_idxs]

            if is_pre:
                t_tgt_h[z_idxs] = lo_a + p.pre_buf_heat_k + 0.08 * arctic_w
                eff_pre_c = p.pre_buf_cool_k
                if free_flush_u > 0.05 and mins_to_start <= 35.0 and oat_k > 296.0:
                    eff_pre_c = min(0.92, p.pre_buf_cool_k + 0.80 * free_flush_u)
                t_tgt_c[z_idxs] = np.maximum(hi_a - eff_pre_c, lo_a + 0.20)
            else:
                t_tgt_h[z_idxs] = np.minimum(lo_a + buf_h_k, hi_a - 0.25)
                t_tgt_c[z_idxs] = np.maximum(hi_a - buf_c_k, lo_a + 0.25)

            t_ret = float(np.mean(tz_a))
            raw_cold_a = float(np.max(np.maximum(0.0, lo_a - tz_a)))
            need_h_wake = (not hot_no_heat or raw_cold_a >= p.hot_emerg_cold_k) and (
                float(np.max(np.maximum(0.0, lo_a + wake_lo_k - tc_a))) > 0.0
            )
            need_c_wake = float(np.max(np.maximum(0.0, tc_a - (hi_a - wake_hi_k)))) > 0.0

            # Kiểm tra điều kiện xả gió trời miễn phí 100% OA (Economizer Flush, AC = 0 W)
            can_free_flush_z = np.zeros(len(z_idxs), dtype=bool)
            free_flush_active = False
            if (
                not is_pre
                and free_flush_u > 0.05
                and oat_k < hi_def - 2.0
                and oat_k > lo_def - 10.0
                and hod_float < 13.0
                and not need_h_wake
                and raw_cold_a < 0.05
            ):
                t_tgt_flush = np.maximum(lo_a + 0.35, hi_a - (buf_c_k + 1.8 * free_flush_u * charge_taper))
                can_free_flush_z = (tz_a > oat_k + 1.5) & (tz_a > lo_a + 0.55) & (tc_a > t_tgt_flush + 0.08)
                if np.any(can_free_flush_z):
                    t_tgt_c[z_idxs] = np.where(can_free_flush_z, t_tgt_flush, t_tgt_c[z_idxs])
                    free_flush_active = True

            jit_pre_mask_h = np.ones(len(z_idxs), dtype=bool)
            jit_pre_mask_c = np.ones(len(z_idxs), dtype=bool)
            if is_pre:
                def_h = np.maximum(0.0, t_tgt_h[z_idxs] - tz_a) if not hot_no_heat else np.zeros_like(tz_a)
                def_c = np.maximum(0.0, tz_a - t_tgt_c[z_idxs])
                max_dh = float(np.max(def_h))
                max_dc = float(np.max(def_c))

                if max_dh > 0.08:
                    t_sup_sim = 0.7 * max(t_ret, 285.0) + 0.3 * oat_k
                    w_sim = min(self.water_temp_bounds[1], t_prewarm_tgt)
                    c_air_sim = np.minimum(
                        c_w_max * max(1.0, w_sim - t_sup_sim) / max(1.0, _T_DIS_MAX - t_sup_sim),
                        _AIR_CP_RHO * vf_a * math.sqrt((1000.0 + 1000.0 * arctic_w) / 2000.0),
                    )
                    act_m = def_h > 0.08
                    csum = float(np.sum(c_air_sim[act_m]))
                    if csum > _AHU_MAX_FLOW_M3S * _AIR_CP_RHO:
                        c_air_sim = c_air_sim * (_AHU_MAX_FLOW_M3S * _AIR_CP_RHO / csum)
                    q_ext_sim = np.where(qt_a < 0.0, qt_a * (1.0 + 0.15 * arctic_w), qt_a)
                    ta_s = tz_a.copy()
                    tm_s = tm_a.copy()
                    max_s = int(math.ceil(eff_preheat_max / 5.0))
                    n_st = np.zeros(len(z_idxs), dtype=np.float64)
                    still = act_m.copy()
                    for s_i in range(1, max_s + 1):
                        if not np.any(still):
                            break
                        ta_n = (ga_a * ta_s + um_a * tm_s + q_ext_sim + c_air_sim * _T_DIS_MAX) / (
                            gt_a + c_air_sim
                        )
                        ta_s = np.where(still, np.minimum(t_tgt_h[z_idxs], ta_n), ta_s)
                        tm_s = (cm_a * tm_s + um_a * ta_s) / (cm_a + um_a)
                        done = still & (ta_s >= t_tgt_h[z_idxs] - 0.08)
                        n_st = np.where(done, float(s_i), n_st)
                        still = still & (~done)
                    n_st = np.where(still, float(max_s), n_st)
                    need_h_mins_z = np.where(act_m, np.minimum(eff_preheat_max, n_st * 5.0 + 5.0), 0.0)
                    need_h_mins = float(np.max(need_h_mins_z))
                else:
                    need_h_mins_z = np.zeros(len(z_idxs), dtype=np.float64)
                    need_h_mins = 0.0

                q_max_c = _AIR_CP_RHO * vf_a * math.sqrt(450.0 / 2000.0) * np.maximum(4.0, tz_a - 285.0)
                q_gain_c = um_a * np.maximum(0.0, tm_a - t_tgt_c[z_idxs]) + np.maximum(0.0, qt_a)
                steps_c_z = np.where(
                    def_c > 0.1,
                    (ga_a * def_c + 0.35 * q_gain_c) / np.maximum(2000.0, q_max_c - 0.55 * q_gain_c),
                    0.0,
                )
                need_c_mins_z = np.where(
                    def_c > 0.1,
                    np.minimum(eff_precool_max, steps_c_z * 5.0 * 1.12 + 5.0),
                    0.0,
                )
                need_c_mins = float(np.max(need_c_mins_z)) if max_dc > 0.1 else 0.0

                if abs(pre_u) > 1e-6:
                    need_h_mins_z = np.where(def_h > 0.05, np.clip(need_h_mins_z + precond_shift_mins, 5.0, eff_preheat_max), 0.0)
                    need_c_mins_z = np.where(def_c > 0.05, np.clip(need_c_mins_z + precond_shift_mins, 5.0, eff_precool_max), 0.0)
                    need_h_mins = float(np.max(need_h_mins_z)) if max_dh > 0.05 else 0.0
                    need_c_mins = float(np.max(need_c_mins_z)) if max_dc > 0.05 else 0.0

                if mins_to_start > 10.5:
                    jit_pre_mask_h = mins_to_start <= need_h_mins_z + 5.0
                    jit_pre_mask_c = mins_to_start <= need_c_mins_z + 5.0

                if mins_to_start <= 6.0:
                    ahu_on = bool(need_h_wake or need_c_wake)
                else:
                    ahu_on = bool(
                        (max_dh > 0.05 and mins_to_start <= need_h_mins)
                        or (max_dc > 0.05 and mins_to_start <= need_c_mins)
                    )
                if (
                    not ahu_on
                    and max_dh > 1.2
                    and oat_k < 283.15
                    and mins_to_start <= (need_h_mins + p.boiler_prewarm_lead_mins + p.arctic_boiler_prewarm_extra_mins * arctic_w)
                    and t_water_k < (t_prewarm_tgt - 2.0)
                ):
                    boiler_prewarm_only = True
            else:
                self._pre_woke[k] = False
                ahu_on = bool(need_h_wake or need_c_wake or free_flush_active)

            if not ahu_on:
                self._set_ahu_off(k, ctrl, continuous, discrete)
                continue

            self._ahu_active[k] = True
            discrete[ctrl["run_discrete_idx"]] = 1

            max_h_sig = 0.0 if (hot_no_heat and raw_cold_a < p.hot_emerg_cold_k) else float(
                np.max(np.maximum(0.0, t_tgt_h[z_idxs] - tc_a))
            )
            max_c_sig = float(np.max(np.maximum(0.0, tc_a - t_tgt_c[z_idxs])))
            if hot_no_heat and raw_cold_a < p.hot_emerg_cold_k:
                is_heating_dom = False
            elif oat_k < p.winter_econ_min_oat_k and max_h_sig > 0.05:
                is_heating_dom = True
            elif oat_k < 285.0 and (raw_cold_a > 0.05 or max_h_sig >= max_c_sig):
                is_heating_dom = True
            else:
                is_heating_dom = max_h_sig > max_c_sig

            if is_heating_dom:
                self._ahu_mode[k] = "heat"
                recirc_frac = 0.0 if oat_k > t_ret + p.free_heat_margin_k else 0.7
                t_sup = min(recirc_frac * t_ret + (1.0 - recirc_frac) * oat_k, self.sat_bounds[1])

                q_req = ga_a * (t_tgt_h[z_idxs] - tz_a) + um_a * (t_tgt_h[z_idxs] - tm_a) - qt_a
                want_heat = (tc_a < t_tgt_h[z_idxs]) & (q_req > 0.0) & jit_pre_mask_h
                if hot_no_heat:
                    want_heat = want_heat & ((lo_a - tz_a) >= p.hot_emerg_cold_k)

                t_dis = min(_T_DIS_MAX, max(t_sup + 2.0, t_water_k - 0.5 if t_water_k >= 312.0 else 330.0))
                v_req = np.where(want_heat, q_req / (_AIR_CP_RHO * np.maximum(4.0, t_dis - t_tgt_h[z_idxs])), 0.0)

                c_air_opt = c_w_max * max(0.0, max(t_water_k, 312.0) - t_sup) / max(1.0, _T_DIS_MAX - t_sup)
                v_req = np.where(want_heat, np.minimum(v_req, max(0.15, 0.98 * c_air_opt / _AIR_CP_RHO)), v_req)

                want_pcool = (~want_heat) & (tc_a > hi_a - p.passive_cool_margin_k) & (t_sup < tz_a - 1.0) & (not is_pre)
                if np.any(want_pcool):
                    q_pcool = ga_a * (tz_a - t_tgt_c[z_idxs]) + um_a * (tm_a - t_tgt_c[z_idxs]) + qt_a
                    v_req = np.where(
                        want_pcool,
                        np.maximum(0.0, q_pcool) / (_AIR_CP_RHO * np.maximum(2.0, t_tgt_c[z_idxs] - t_sup)),
                        v_req,
                    )

                p_lim = (
                    min(self.press_bounds[1], p.pre_press_heat_early_pa)
                    if (is_pre and mins_to_start > 10.5)
                    else self.press_bounds[1]
                )
                p_pa = float(np.clip(2000.0 * (float(np.max(v_req / vf_a)) ** 2), 200.0, p_lim))
                flow_scale = math.sqrt(p_pa / 2000.0)
                d_frac = np.clip(v_req / (vf_a * flow_scale), 0.1, 1.0)
                v_unr = d_frac * vf_a * flow_scale
                v_sum = float(np.sum(v_unr))
                t_ret_act = float(np.sum(v_unr * tz_a) / max(1e-6, v_sum))
                t_sup_act = min(recirc_frac * t_ret_act + (1.0 - recirc_frac) * oat_k, self.sat_bounds[1])
                c_air_act = v_unr * min(1.0, _AHU_MAX_FLOW_M3S / max(1e-6, v_sum)) * _AIR_CP_RHO

                t_after_air = (ga_a * tz_a + um_a * tm_a + qt_a + c_air_act * t_sup_act) / (gt_a + c_air_act)
                need_temper = (
                    (~want_heat)
                    & (~want_pcool)
                    & (t_after_air < lo_a + 0.08)
                    & (not hot_no_heat)
                    & ((not is_pre) or mins_to_start <= 6.0)
                )
                q_reh = np.where(want_heat, np.maximum(0.0, q_req - c_air_act * (t_sup_act - t_tgt_h[z_idxs])), 0.0)
                if np.any(need_temper):
                    t_tp = lo_a + 0.14
                    q_tmp = ga_a * (t_tp - tz_a) + um_a * (t_tp - tm_a) - qt_a - c_air_act * (t_sup_act - t_tp)
                    q_reh = np.where(need_temper, np.maximum(0.0, q_tmp), q_reh)
                q_reh = np.minimum(q_reh, c_air_act * np.maximum(0.0, min(_T_DIS_MAX, max(t_water_k, 314.0)) - t_sup_act))

                w_gap = max(5.0, max(t_water_k, 320.0 - 5.0 * arctic_w) - t_sup_act)
                for idx_loc, z_g in enumerate(z_idxs):
                    d_idx = self.zone_damper_act_idx[z_g]
                    if d_idx >= 0:
                        continuous[d_idx] = self._norm_action(
                            float(d_frac[idx_loc]), self.damper_bounds[0], self.damper_bounds[1]
                        )
                    ca_val = float(c_air_act[idx_loc])
                    self._prev1_c_air[z_g] = ca_val
                    self._prev1_t_sup[z_g] = t_sup_act
                    qr_val = float(q_reh[idx_loc])
                    if qr_val > 50.0:
                        any_reheat = True
                        if qr_val > max_q_reh_zone:
                            max_q_reh_zone = qr_val
                            worst_tsup_reh = t_sup_act
                        kv_req = min(1.0, qr_val / max(1.0, ca_val * w_gap)) * ca_val / _WATER_KV_FACTOR
                        kv_req_all.append(kv_req)
                        kv_zone_map.append((int(z_g), kv_req, ca_val, t_sup_act))
                    else:
                        r_idx = self.zone_reheat_act_idx[z_g]
                        if r_idx >= 0:
                            continuous[r_idx] = -1.0

                continuous[ctrl["temp_idx"]] = 1.0
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = self._norm_action(p_pa, self.press_bounds[0], self.press_bounds[1])
                if ctrl["recirc_idx"] is not None:
                    continuous[ctrl["recirc_idx"]] = -1.0 if recirc_frac < 0.5 else 1.0

            else:
                self._ahu_mode[k] = "cool"
                want_cool = (tc_a > t_tgt_c[z_idxs]) & jit_pre_mask_c
                if not np.any(want_cool):
                    want_cool[int(np.argmax(tc_a - hi_a))] = True

                # Khi chỉ chạy Xả gió trời (voluntary free flush), khóa Chiller & giới hạn áp 250 Pa
                voluntary_flush = free_flush_active and (not need_c_wake)
                p_cap_cool = min(self.press_bounds[1], p.pre_press_cool_max_pa if is_pre else p.cool_press_max_pa)
                if voluntary_flush:
                    p_cap_cool = min(p_cap_cool, 250.0)
                    want_cool = want_cool & can_free_flush_z

                cool_plan = self._optimize_cool_ahu(
                    tz_a, tm_a, lo_a, hi_a, vf_a, ga_a, um_a, gt_a, qt_a,
                    t_tgt_c[z_idxs], want_cool, oat_k, p_cap_cool,
                )
                if cool_plan is None:
                    self._set_ahu_off(k, ctrl, continuous, discrete)
                    continue

                target_sat, p_pa, recirc_cmd, d_frac, c_air_act, t_sup_act = cool_plan
                if voluntary_flush:
                    # Chỉ giữ xung xả gió trời nếu không bật Chiller (SAT >= OAT)
                    sat_free = max(target_sat, oat_k + 0.1)
                    if sat_free > self.sat_bounds[1]:
                        self._set_ahu_off(k, ctrl, continuous, discrete)
                        continue
                    target_sat = float(np.clip(sat_free, self.sat_bounds[0], self.sat_bounds[1]))
                    recirc_cmd = 0.0
                    t_sup_act = oat_k

                recirc_act = (
                    1.0
                    if recirc_cmd >= 0.699
                    else self._norm_action(recirc_cmd, self.recirc_bounds[0], self.recirc_bounds[1])
                )
                continuous[ctrl["temp_idx"]] = self._norm_action(target_sat, self.sat_bounds[0], self.sat_bounds[1])
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = self._norm_action(p_pa, self.press_bounds[0], self.press_bounds[1])
                if ctrl["recirc_idx"] is not None:
                    continuous[ctrl["recirc_idx"]] = recirc_act

                for idx_loc, z_g in enumerate(z_idxs):
                    d_idx = self.zone_damper_act_idx[z_g]
                    if d_idx >= 0:
                        continuous[d_idx] = self._norm_action(
                            float(d_frac[idx_loc]), self.damper_bounds[0], self.damper_bounds[1]
                        )
                    r_idx = self.zone_reheat_act_idx[z_g]
                    if r_idx >= 0:
                        continuous[r_idx] = -1.0
                    self._prev1_c_air[z_g] = float(c_air_act[idx_loc])
                    self._prev1_t_sup[z_g] = t_sup_act

        if any_reheat:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 1
            dp_min = max(p.water_dp_min_bar, self.water_dp_bounds[0])
            dp_bar = float(np.clip((max(kv_req_all) * p.water_valve_safety_mult) ** 2, dp_min, self.water_dp_bounds[1]))
            sqrt_dp = math.sqrt(dp_bar)
            tot_reh_est = 0.0
            for z_g, kv_req, ca_val, t_sup_z in kv_zone_map:
                r_frac = float(np.clip(kv_req * p.water_valve_safety_mult / max(1e-4, sqrt_dp), 0.0, 1.0))
                r_idx = self.zone_reheat_act_idx[z_g]
                if r_idx >= 0:
                    continuous[r_idx] = self._norm_action(r_frac, self.reheat_bounds[0], self.reheat_bounds[1])
                eff = min(1.0, _WATER_KV_FACTOR * r_frac * sqrt_dp / max(1.0, ca_val))
                gap = t_water_k - t_sup_z
                if gap > 0.0:
                    eff = min(eff, max(0.0, _T_DIS_MAX - t_sup_z) / gap)
                    act_qr = eff * ca_val * gap
                else:
                    act_qr = 0.0
                self._prev1_reh_w[z_g] = act_qr
                tot_reh_est += act_qr
            self._est_reheat_w = 0.7 * self._est_reheat_w + 0.3 * max(1000.0, tot_reh_est)

            t_water_sp = min(self.water_temp_bounds[1], p.water_temp_heat_k + p.arctic_water_temp_extra_k * arctic_w)
            if oat_k > 276.0 and self._oat_ema > 280.0:
                t_water_sp = float(
                    np.clip(
                        290.0 + max_q_reh_zone / max(1.0, _WATER_KV_FACTOR * math.sqrt(12.0)) * 1.15,
                        315.0,
                        t_water_sp,
                    )
                )
            t_w_need = worst_tsup_reh + max_q_reh_zone / max(1.0, c_w_max) * 1.05
            if abs(tank_u) > 1e-6:
                t_w_floor = min(self.water_temp_bounds[1], max(313.0, t_w_need + 2.0))
                t_water_sp = float(np.clip(t_water_sp + tank_shift_k, t_w_floor, self.water_temp_bounds[1]))

            if cmode_now:
                rem_sec = max(0.0, (float(self.evening_start_hour) - hod_float) * 3600.0)
                harvest_floor = min(
                    p.evening_harvest_floor_max_k,
                    max(self.water_temp_bounds[0] + 3.0, t_w_need + 2.0),
                )
                if abs(tank_u) > 1e-6:
                    harvest_floor = float(
                        np.clip(
                            harvest_floor + 0.5 * tank_shift_k,
                            self.water_temp_bounds[0] + 2.0,
                            p.evening_harvest_floor_max_k,
                        )
                    )
                harvest_sec = min(
                    p.evening_harvest_max_sec,
                    _TANK_CAP_J_PER_K * max(0.0, t_water_k - harvest_floor) / max(3000.0, self._est_reheat_w),
                )
                if rem_sec <= harvest_sec and t_water_k > harvest_floor:
                    t_water_sp = self.water_temp_bounds[0]

            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = self._norm_action(
                    t_water_sp, self.water_temp_bounds[0], self.water_temp_bounds[1]
                )
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = self._norm_action(
                    dp_bar, self.water_dp_bounds[0], self.water_dp_bounds[1]
                )
        elif boiler_prewarm_only:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 0
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = self._norm_action(
                    t_prewarm_tgt, self.water_temp_bounds[0], self.water_temp_bounds[1]
                )
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = -1.0
        else:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 0
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = -1.0

        act = {
            "continuous_action": np.clip(continuous, -1.0, 1.0).astype(np.float32),
            "discrete_action": np.clip(discrete, 0, 1).astype(np.int32),
        }
        self._update_telemetry_emas(
            act,
            {
                "n_ahu": self.n_ahu,
                "step_idx": int(self._step_idx),
                "cmode_now": cmode_now,
                "cmode_soon": cmode_soon,
                "q_ext": q_ext_eff.copy(),
                "is_active_step": bool(cmode_now or cmode_soon or is_pre or np.any(act["discrete_action"] > 0)),
            },
            oat_k,
        )
        return act

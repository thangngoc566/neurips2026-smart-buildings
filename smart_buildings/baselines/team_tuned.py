"""TeamV1 có tham số chỉnh được (TeamTunedPolicy) để tối ưu bằng CMA-ES.

Với `DEFAULT_PARAMS`, policy này cho ra hành động GIỐNG HỆT `TeamV1Policy` (đã kiểm
bằng `python train_cmaes.py --selftest`). Mỗi tham số là một "núm chỉnh" vật lý của
TeamV1; CMA-ES dò các núm này trên nhiều tòa nhà x thời tiết để giảm điểm phạt.

QUAN TRỌNG: lớp `TeamTunedPolicy` được chép nguyên văn vào `kaggle_submit_tuned.py`
(file nộp bài chạy offline, không import được file này). Sửa ở đây thì phải sửa
bên kia; `--selftest` sẽ báo lỗi nếu hai bản lệch nhau.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from smart_buildings.baselines.pid_plus import (
    ECON_K_PER_PA,
    MIN_STATIC_PRESSURE_PA,
    STATIC_PRESSURE_MAX_PA,
    SUPPLY_AIR_MAX_K,
    SUPPLY_AIR_MIN_K,
    PIDWaterResetPolicy,
)

# (tên, mặc định = TeamV1, cận dưới, cận trên, bước chuẩn hóa cho CMA-ES)
PARAM_SPEC: list[tuple[str, float, float, float, float]] = [
    # Dải nhiệt độ mục tiêu (K) cộng thêm vào cửa sổ comfort / eco của tòa nhà
    ("comfort_lo_off", 0.0, -1.5, 1.5, 0.5),
    ("comfort_hi_off", 0.0, -1.5, 1.5, 0.5),
    ("eco_lo_off", 0.0, -2.5, 2.5, 0.8),
    ("eco_hi_off", 0.0, -2.5, 2.5, 0.8),
    ("precond_soon", 1.0, 0.0, 1.0, 0.4),  # > 0.5: làm mát/sưởi sớm theo comfort_mode_soon
    # Vùng chết trước khi AHU vào sưởi / làm mát (K)
    ("heat_db", 0.0, 0.0, 1.5, 0.4),
    ("cool_db", 0.0, 0.0, 1.5, 0.4),
    # Cách gộp nhiệt độ phòng của 1 AHU: 0 = trung bình, 1 = phòng cực trị
    ("heat_min_mix", 0.0, 0.0, 1.0, 0.3),
    ("cool_max_mix", 1.0, 0.0, 1.0, 0.3),
    # Hộp VAV từng phòng
    ("damper_full_k_hot", 3.0, 0.5, 8.0, 1.0),
    ("damper_full_k_cold", 2.0, 0.5, 8.0, 1.0),
    ("damper_min", 0.0, 0.0, 0.6, 0.15),
    ("reheat_full_k", 2.0, 0.5, 6.0, 0.8),
    # PID nhánh sưởi
    ("kp", 0.5, 0.1, 2.0, 0.3),
    ("ki", 0.02, 0.0, 0.15, 0.03),
    ("kd", 0.1, 0.0, 0.6, 0.12),
    ("heat_press_gain", 1.0, 0.3, 2.5, 0.4),
    # Nhánh làm mát êm
    ("sat_offset", 1.0, -1.0, 5.0, 1.0),
    ("sat_gain", 3.0, 0.5, 8.0, 1.5),
    ("pfrac_dead", 0.5, 0.0, 2.5, 0.5),
    ("pfrac_span", 3.0, 0.5, 8.0, 1.5),
    ("econ_scale", 1.0, 0.2, 3.0, 0.4),
    # Nước nóng (HWS)
    ("hws_off_oat", 289.0, 278.0, 298.0, 3.0),
    ("reset_full_k", 4.0, 1.0, 10.0, 1.5),
    ("reset_effort_w", 1.0, 0.0, 1.5, 0.3),
    ("reset_effort_q", 0.25, 0.0, 1.0, 0.2),
    ("water_frac_bias", 0.0, -0.5, 0.5, 0.15),
]

PARAM_NAMES: list[str] = [p[0] for p in PARAM_SPEC]
DEFAULT_PARAMS: dict[str, float] = {p[0]: p[1] for p in PARAM_SPEC}


def clip_params(params: dict[str, float]) -> dict[str, float]:
    """Điền giá trị mặc định cho tham số thiếu và kẹp vào [cận dưới, cận trên]."""
    out: dict[str, float] = {}
    for name, default, lo, hi, _ in PARAM_SPEC:
        out[name] = float(np.clip(float(params.get(name, default)), lo, hi))
    return out


class TeamTunedPolicy(PIDWaterResetPolicy):
    """TeamV1 với các núm chỉnh vật lý (mặc định = TeamV1 nguyên bản)."""

    USE_SENSOR_BAND = False
    USE_WORST_ZONE = False

    def __init__(self, building_meta_data, action_spec, params: dict[str, float] | None = None):
        super().__init__(building_meta_data, action_spec)
        names = list(self.field_names)
        self.cmode_now_idx = names.index("comfort_mode_now") if "comfort_mode_now" in names else None
        self.cmode_soon_idx = names.index("comfort_mode_soon") if "comfort_mode_soon" in names else None
        self.oat_indices = [i for i, n in enumerate(names) if "outside_air_temperature_sensor" in n]

        p = dict(DEFAULT_PARAMS)
        if params:
            p.update({k: float(v) for k, v in params.items() if k in p})
        self.p = p
        self.kp = p["kp"]
        self.ki = p["ki"]
        self.kd = p["kd"]
        self.REHEAT_FULL_K = p["reheat_full_k"]
        self.RESET_FULL_K = p["reset_full_k"]
        self.RESET_EFFORT_WEIGHT = p["reset_effort_w"]
        self.RESET_EFFORT_QUANTILE = p["reset_effort_q"]

    @property
    def name(self) -> str:
        return "team_tuned"

    def _active_window(self, obs: np.ndarray):
        p = self.p
        comfort = (self.comfort_temp_window[0] + p["comfort_lo_off"], self.comfort_temp_window[1] + p["comfort_hi_off"])
        eco = (self.eco_temp_window[0] + p["eco_lo_off"], self.eco_temp_window[1] + p["eco_hi_off"])
        if self.cmode_now_idx is not None and self.cmode_soon_idx is not None:
            soon = p["precond_soon"] > 0.5 and obs[self.cmode_soon_idx] > 0.5
            if obs[self.cmode_now_idx] > 0.5 or soon:
                return comfort
            return eco
        hour, day = self._get_hour_and_day(obs)
        if day < 5 and self.morning_start_hour <= hour < self.evening_start_hour:
            return comfort
        return eco

    def _recirculation(self, obs, ctrl, u: float, low: float, high: float) -> float:
        oat_idx = ctrl.get("oat_idx")
        if u >= 0.0 or oat_idx is None:
            return 1.0
        outside = float(obs[oat_idx])
        inside = float(np.mean([self._denormalize_zone_temp(obs[j]) for j in ctrl["zone_obs_indices"]]))
        if not np.isfinite(outside) or outside >= inside:
            return 1.0
        pressure_pa = (self._commanded_pressure(u) + 1.0) * 0.5 * STATIC_PRESSURE_MAX_PA
        pressure_pa = max(pressure_pa, MIN_STATIC_PRESSURE_PA)
        breakeven_k = pressure_pa * ECON_K_PER_PA * self.p["econ_scale"]
        if (inside - outside) <= breakeven_k:
            return 1.0
        target = SUPPLY_AIR_MIN_K + (u + 1.0) * 0.5 * (SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K)
        target = max(target, low)
        if inside <= target:
            return 1.0
        f = (inside - target) / (inside - outside)
        recirculation = float(np.clip(1.0 - f, 0.0, 1.0))
        return 2.0 * recirculation - 1.0

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        p = self.p
        low_temp, high_temp = self._active_window(obs)
        oat = float(obs[self.oat_indices[0]]) if self.oat_indices else 293.0

        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        any_heating = False
        any_active = False
        self._last_efforts: list[float] = []

        for idx in self.recirculation_indices:
            continuous[idx] = 1.0

        for i, ctrl in enumerate(self.ahu_controllers):
            if not ctrl["zone_obs_indices"]:
                continue

            temps = [self._denormalize_zone_temp(obs[j]) for j in ctrl["zone_obs_indices"]]
            avg_temp = float(np.mean(temps))
            max_temp = float(np.max(temps))
            min_temp = float(np.min(temps))

            t_hot = p["cool_max_mix"] * max_temp + (1.0 - p["cool_max_mix"]) * avg_temp
            t_cold = (1.0 - p["heat_min_mix"]) * avg_temp + p["heat_min_mix"] * min_temp
            hot_err = min(0.0, high_temp - t_hot)
            cold_err = max(0.0, low_temp - t_cold)

            for _, obs_idx, action_indices in ctrl["zones"]:
                if not action_indices:
                    continue
                t_z = self._denormalize_zone_temp(obs[obs_idx])
                z_err = self._deadband_error(t_z, low_temp, high_temp)
                full_k = p["damper_full_k_hot"] if z_err < 0 else p["damper_full_k_cold"]
                damper = max(p["damper_min"], min(1.0, abs(z_err) / full_k))

                d_idx = action_indices.get("supply_air_damper_percentage_command")
                if d_idx is not None:
                    continuous[d_idx] = 2.0 * damper - 1.0
                r_idx = action_indices.get("reheat_valve_percentage_command")
                if r_idx is not None:
                    opening = min(1.0, max(0.0, z_err) / self.REHEAT_FULL_K)
                    continuous[r_idx] = 2.0 * opening - 1.0

            state = self.pid_state[i]

            if cold_err > p["heat_db"] and cold_err >= abs(hot_err):
                error = cold_err
                state["integral"] = float(np.clip(state["integral"] + error, -self.integral_limit, self.integral_limit))
                derivative = error - state["prev_error"]
                state["prev_error"] = error
                u = float(np.clip(self.kp * error + self.ki * state["integral"] + self.kd * derivative, 0.0, 1.0))
                continuous[ctrl["temp_idx"]] = 1.0
                self._last_efforts.append(u)
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = float(
                        np.clip(2.0 * min(1.0, abs(u) * p["heat_press_gain"]) - 1.0, -1.0, 1.0)
                    )
                discrete[ctrl["run_discrete_idx"]] = 1
                if ctrl.get("recirc_idx") is not None:
                    continuous[ctrl["recirc_idx"]] = 1.0
                any_active = True
                any_heating = True
            elif hot_err < -p["cool_db"]:
                state["integral"] *= 0.5
                state["prev_error"] = 0.0
                zone_hot_max = -hot_err
                target_sat = max(285.0, (high_temp - p["sat_offset"]) - p["sat_gain"] * zone_hot_max)
                u = float(np.clip((target_sat - 285.0) / 10.0 - 1.0, -1.0, 1.0))
                p_frac = float(np.clip((zone_hot_max - p["pfrac_dead"]) / p["pfrac_span"], 0.0, 1.0))

                continuous[ctrl["temp_idx"]] = u
                self._last_efforts.append(u)
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = 2.0 * p_frac - 1.0
                discrete[ctrl["run_discrete_idx"]] = 1
                if ctrl.get("recirc_idx") is not None:
                    continuous[ctrl["recirc_idx"]] = self._recirculation(obs, ctrl, u, low_temp, high_temp)
                any_active = True
            else:
                state["integral"] *= 0.5
                state["prev_error"] = 0.0
                continuous[ctrl["temp_idx"]] = -1.0
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = -1.0
                discrete[ctrl["run_discrete_idx"]] = 0

        shortfall = self._heating_shortfall(obs, low_temp, high_temp)
        any_zone_cold = any(
            self._denormalize_zone_temp(obs[obs_idx]) < low_temp
            for ctrl in self.ahu_controllers
            for _, obs_idx, _ in ctrl["zones"]
        )

        if not any_heating and not any_zone_cold and oat > p["hws_off_oat"]:
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = -1.0
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 0
        elif any_heating or any_zone_cold:
            frac = self._water_fraction(shortfall)
            if p["water_frac_bias"] != 0.0:
                frac = float(np.clip(frac + p["water_frac_bias"], 0.0, 1.0))
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = np.float32(2.0 * frac - 1.0)
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = 1.0
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 1
        else:
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = 1.0 if any_active else -1.0
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 1 if any_active else 0

        return {
            "continuous_action": np.clip(continuous, -1.0, 1.0).astype(np.float32),
            "discrete_action": discrete.astype(np.int32),
        }

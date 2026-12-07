"""Bộ điều khiển vật lý tối ưu thế hệ 2 (TeamV2Policy) cho Smart Buildings.

Khắc phục triệt để 4 nguyên nhân gây lãng phí ở các baseline/PPO đời trước:
1. Tắt sạch toàn bộ AHU + Bơm + Hạ nước nóng về 310 K (để Burner = 0 W) khi
   tòa nhà không có người (ban đêm, cuối tuần, ngày lễ tự phát hiện) và chỉ
   pre-heat / pre-cool vừa đủ thời gian trước 6h sáng ngày thường.
2. Điều khiển dự báo 1 bước (T_pred = T + k*dT) + biên an toàn thích nghi theo OAT
   theo từng cụm phòng xấu nhất (không bỏ rơi phòng cực trị như TeamV1 dùng mean).
3. ASHRAE Trim & Respond: giữ áp suất tĩnh quạt ở sàn 200 Pa (-1.0) và mở van VAV
   trước để tiết kiệm điện quạt (P_fan ~ damper * P^(3/2)); chỉ tăng áp suất khi
   nhu cầu nhiệt/lạnh thực sự vượt ngưỡng. Tương tự cho áp suất bơm nước nóng.
4. Economizer hòa vốn vật lý theo áp suất quạt + miễn phí sưởi gió ngoài khi trời ấm,
   hạ nhiệt độ nước nóng thích nghi theo tải & xả nhiệt cuối giờ (Evening Harvest).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from typing import Any

import numpy as np


_ECON_K_PER_PA = 0.00322


@dataclass
class TeamV2Params:
    """Siêu tham số vật lý của TeamV2Policy (hỗ trợ lưu/nạp JSON để tune thêm)."""

    margin_low_base: float = 0.45
    margin_low_cold: float = 0.60
    margin_low_warm: float = 0.25
    margin_high_base: float = 0.45
    margin_high_hot: float = 0.60
    margin_high_cold: float = 0.25
    pred_lead_steps: float = 0.75
    ahu_off_hyst_k: float = 0.15
    damper_heat_full_k: float = 0.90
    reheat_full_k: float = 1.00
    damper_cool_full_k: float = 1.00
    press_start_k: float = 1.20
    press_span_k: float = 3.50
    econ_margin_k: float = 0.30
    free_heat_margin_k: float = 2.00
    water_temp_min_heat_k: float = 318.0
    water_temp_max_heat_k: float = 348.0
    water_temp_full_k: float = 2.50
    water_dp_min_bar: float = 2.50
    water_dp_max_bar: float = 16.00
    water_dp_full_k: float = 3.00
    holiday_detect_steps: int = 12
    evening_harvest_hours: float = 0.75
    preheat_max_mins: float = 240.0
    precool_max_mins: float = 90.0
    boiler_prewarm_lead_mins: float = 25.0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "TeamV2Params":
        if not data:
            return cls()
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TeamV2Policy:
    """Bộ điều khiển vật lý thuần NumPy tối ưu hóa theo đúng cơ chế chấm điểm BTC."""

    name = "team_v2"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        params: TeamV2Params | dict[str, Any] | None = None,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec
        if isinstance(params, TeamV2Params):
            self.params = params
        elif isinstance(params, dict):
            self.params = TeamV2Params.from_dict(params)
        else:
            self.params = TeamV2Params()

        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.recirc_indices = list(building_meta_data["recirculation_indices"])
        self.zone_action_map = building_meta_data["zone_action_indices"]
        self.field_names = list(building_meta_data["observation_field_names"])
        self.name_to_idx = {n: i for i, n in enumerate(self.field_names)}

        self.comfort_temp_window = tuple(float(x) for x in building_meta_data["comfort_temp_window"])
        self.eco_temp_window = tuple(float(x) for x in building_meta_data["eco_temp_window"])
        self.morning_start_hour = int(building_meta_data["morning_start_hour"])
        self.evening_start_hour = int(building_meta_data["evening_start_hour"])

        obs_norm = building_meta_data.get("observation_normalization_metadata", {})
        z_norm = obs_norm.get("zone_air_temperature_sensor", {})
        self.zone_t_mean = float(z_norm.get("sample_mean", 295.0))
        self.zone_t_std = float(z_norm.get("sample_std", 5.0))

        oat_norm = obs_norm.get("outside_air_temperature_sensor", {})
        self.oat_mean = float(oat_norm.get("sample_mean", 295.0))
        self.oat_std = float(oat_norm.get("sample_std", 10.0))

        self.sat_bounds = self._action_bounds("supply_air_temperature_setpoint", 285.0, 305.0)
        self.press_bounds = self._action_bounds("supply_air_static_pressure_setpoint", 0.0, 2000.0)
        self.recirc_bounds = self._action_bounds("recirculation_percentage_command", 0.0, 1.0)
        self.water_temp_bounds = self._action_bounds("supply_water_temperature_setpoint", 310.0, 350.0)
        self.water_dp_bounds = self._action_bounds("differential_pressure_setpoint", 0.0, 20.0)
        self.damper_bounds = self._action_bounds("supply_air_damper_percentage_command", 0.0, 1.0)
        self.reheat_bounds = self._action_bounds("reheat_valve_percentage_command", 0.0, 1.0)

        self.hod_sin_idx = self.name_to_idx.get("hod_sin_000", -1)
        self.hod_cos_idx = self.name_to_idx.get("hod_cos_000", -1)
        self.dow_sin_idx = self.name_to_idx.get("dow_sin_000", -1)
        self.dow_cos_idx = self.name_to_idx.get("dow_cos_000", -1)
        self.cmode_now_idx = self.name_to_idx.get("comfort_mode_now", -1)
        self.cmode_soon_idx = self.name_to_idx.get("comfort_mode_soon", -1)
        self.occ_idx = self.name_to_idx.get("num_occupants", -1)
        self.hws_temp_sensor_idx = self._find_first_field(
            ("hws_supply_water_temperature_sensor",),
            suffix="supply_water_temperature_sensor",
        )

        ahu_assignments = building_meta_data["ahu_zone_assignments"]
        ahu_ids = sorted(ahu_assignments.keys(), key=self._num_suffix)
        self.n_ahu = min(len(self.temp_indices), len(ahu_ids))
        self.ahu_ids = ahu_ids[: self.n_ahu]

        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_idx = (
            self.pressure_indices[-1] if len(self.pressure_indices) > self.n_ahu else None
        )
        self.water_discrete_idx = self.n_discrete - 1

        self.ahus: list[dict[str, Any]] = []
        zone_obs_list: list[int] = []
        zone_hsp_list: list[int] = []
        zone_csp_list: list[int] = []
        zone_damp_act_list: list[int] = []
        zone_reh_act_list: list[int] = []
        zone_to_ahu_list: list[int] = []

        for k, ahu_id in enumerate(self.ahu_ids):
            oat_field = f"ahs_{ahu_id}_outside_air_temperature_sensor"
            oat_idx = self.name_to_idx.get(oat_field, -1)
            if oat_idx < 0:
                oat_idx = self._find_first_field((), suffix="outside_air_temperature_sensor")

            z_local_indices: list[int] = []
            for room in ahu_assignments[ahu_id]:
                vav_id = room.replace("room_", "VAV_")
                t_field = f"{vav_id}_zone_air_temperature_sensor"
                if t_field not in self.name_to_idx:
                    continue
                act_dict = self.zone_action_map.get(vav_id, {})
                g_z = len(zone_obs_list)
                zone_obs_list.append(self.name_to_idx[t_field])
                zone_hsp_list.append(
                    self.name_to_idx.get(f"{vav_id}_zone_air_heating_temperature_setpoint_sensor", -1)
                )
                zone_csp_list.append(
                    self.name_to_idx.get(f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor", -1)
                )
                zone_damp_act_list.append(act_dict.get("supply_air_damper_percentage_command", -1))
                zone_reh_act_list.append(act_dict.get("reheat_valve_percentage_command", -1))
                zone_to_ahu_list.append(k)
                z_local_indices.append(g_z)

            self.ahus.append(
                {
                    "ahu_id": ahu_id,
                    "temp_idx": self.temp_indices[k],
                    "pressure_idx": self.pressure_indices[k] if k < len(self.pressure_indices) else None,
                    "recirc_idx": self.recirc_indices[k] if k < len(self.recirc_indices) else None,
                    "run_discrete_idx": k,
                    "oat_idx": oat_idx,
                    "zone_indices": np.array(z_local_indices, dtype=np.int32),
                }
            )

        self.n_zones = len(zone_obs_list)
        self.zone_obs_idx = np.array(zone_obs_list, dtype=np.int32)
        self.zone_hsp_idx = np.array(zone_hsp_list, dtype=np.int32)
        self.zone_csp_idx = np.array(zone_csp_list, dtype=np.int32)
        self.zone_damper_act_idx = np.array(zone_damp_act_list, dtype=np.int32)
        self.zone_reheat_act_idx = np.array(zone_reh_act_list, dtype=np.int32)
        self.zone_to_ahu = np.array(zone_to_ahu_list, dtype=np.int32)

        self.reset()

    @staticmethod
    def _num_suffix(name: str) -> int:
        m = re.search(r"(\d+)", name)
        return int(m.group(1)) if m else 0

    def _find_first_field(self, candidates: tuple[str, ...], suffix: str) -> int:
        for name in candidates:
            if name in self.name_to_idx:
                return self.name_to_idx[name]
        for idx, name in enumerate(self.field_names):
            if name.endswith(suffix):
                return idx
        return -1

    def _action_bounds(self, key_substr: str, def_lo: float, def_hi: float) -> tuple[float, float]:
        act_norm = self.metadata.get("action_normalization_metadata", {})
        if key_substr in act_norm:
            info = act_norm[key_substr]
            return float(info.get("min_native_value", def_lo)), float(info.get("max_native_value", def_hi))
        for k, info in act_norm.items():
            if key_substr in k:
                return float(info.get("min_native_value", def_lo)), float(info.get("max_native_value", def_hi))
        return def_lo, def_hi

    @staticmethod
    def _norm_action(val: float, lo: float, hi: float) -> float:
        span = max(1e-6, hi - lo)
        return float(np.clip(2.0 * (val - lo) / span - 1.0, -1.0, 1.0))

    @staticmethod
    def _cyclic_angle(sin_v: float, cos_v: float) -> float:
        ang = math.atan2(sin_v, cos_v)
        if ang < 0.0:
            ang += 2.0 * math.pi
        return ang / (2.0 * math.pi)

    def reset(self) -> None:
        self._prev_zone_temps: np.ndarray | None = None
        self._ahu_active = np.zeros(self.n_ahu, dtype=bool)
        self._seen_occ_today = False
        self._cmode_no_occ_steps = 0
        self._was_cmode = False
        self._min_occ_seen = 0.0
        self._last_dow = -1

    def _decode_time_and_env(self, obs: np.ndarray) -> tuple[float, int, bool, bool, bool, float, float]:
        if self.hod_sin_idx >= 0 and self.hod_cos_idx >= 0:
            hod_float = 24.0 * self._cyclic_angle(float(obs[self.hod_sin_idx]), float(obs[self.hod_cos_idx]))
        else:
            hod_float = 12.0

        if self.dow_sin_idx >= 0 and self.dow_cos_idx >= 0:
            dow = int(round(7.0 * self._cyclic_angle(float(obs[self.dow_sin_idx]), float(obs[self.dow_cos_idx])))) % 7
        else:
            dow = 0

        if self.cmode_now_idx >= 0:
            cmode_now = float(obs[self.cmode_now_idx]) > 0.5
        else:
            cmode_now = dow < 5 and self.morning_start_hour <= hod_float < self.evening_start_hour

        if self.cmode_soon_idx >= 0:
            cmode_soon = float(obs[self.cmode_soon_idx]) > 0.5
        else:
            hod_next = (hod_float + 1.0) % 24.0
            cmode_soon = dow < 5 and self.morning_start_hour <= hod_next < self.evening_start_hour

        raw_occ = float(obs[self.occ_idx]) if self.occ_idx >= 0 else 1.0
        if raw_occ < self._min_occ_seen:
            self._min_occ_seen = raw_occ
        is_occ = raw_occ > (self._min_occ_seen + 0.004) if self.occ_idx >= 0 else cmode_now

        oat_k = 293.0
        for ctrl in self.ahus:
            if ctrl["oat_idx"] >= 0:
                v = float(obs[ctrl["oat_idx"]])
                if np.isfinite(v):
                    oat_k = v if v > 100.0 else (v * self.oat_std + self.oat_mean)
                    break

        t_water_k = 310.0
        if self.hws_temp_sensor_idx >= 0:
            vw = float(obs[self.hws_temp_sensor_idx])
            if np.isfinite(vw):
                t_water_k = vw if vw > 150.0 else (vw * 20.0 + 330.0)

        return hod_float, dow, cmode_now, cmode_soon, is_occ, oat_k, t_water_k

    def _adaptive_margins(self, oat_k: float, is_pre: bool) -> tuple[float, float]:
        p = self.params
        if is_pre:
            return 0.25, 0.25
        oat_c = oat_k - 273.15
        if oat_c <= 5.0:
            m_lo, m_hi = p.margin_low_cold, p.margin_high_cold
        elif oat_c <= 17.5:
            w = (oat_c - 5.0) / 12.5
            m_lo = (1.0 - w) * p.margin_low_cold + w * p.margin_low_base
            m_hi = (1.0 - w) * p.margin_high_cold + w * p.margin_high_base
        elif oat_c < 28.0:
            w = (oat_c - 17.5) / 10.5
            m_lo = (1.0 - w) * p.margin_low_base + w * p.margin_low_warm
            m_hi = (1.0 - w) * p.margin_high_base + w * p.margin_high_hot
        else:
            m_lo, m_hi = p.margin_low_warm, p.margin_high_hot
        return float(m_lo), float(m_hi)

    def _read_zone_bands(self, obs: np.ndarray, is_pre: bool) -> tuple[np.ndarray, np.ndarray]:
        lo_def, hi_def = self.comfort_temp_window
        lo = np.full(self.n_zones, lo_def, dtype=np.float32)
        hi = np.full(self.n_zones, hi_def, dtype=np.float32)
        if is_pre or self.n_zones == 0:
            return lo, hi
        valid_lo = self.zone_hsp_idx >= 0
        valid_hi = self.zone_csp_idx >= 0
        if np.any(valid_lo):
            raw_lo = obs[np.maximum(0, self.zone_hsp_idx)]
            ok_lo = valid_lo & np.isfinite(raw_lo) & (raw_lo > 150.0) & (raw_lo < 400.0)
            lo[ok_lo] = raw_lo[ok_lo]
        if np.any(valid_hi):
            raw_hi = obs[np.maximum(0, self.zone_csp_idx)]
            ok_hi = valid_hi & np.isfinite(raw_hi) & (raw_hi > 150.0) & (raw_hi < 400.0)
            hi[ok_hi] = raw_hi[ok_hi]
        inv = hi <= lo + 0.2
        if np.any(inv):
            lo[inv] = lo_def
            hi[inv] = hi_def
        return lo, hi

    def _full_off_action(self) -> dict[str, np.ndarray]:
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        for idx in self.temp_indices:
            continuous[idx] = 1.0  # 305 K -> không bao giờ kích máy lạnh chiller khi tắt
        for idx in self.recirc_indices:
            continuous[idx] = 1.0  # giữ tối đa gió hồi
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}

    def _set_ahu_off(self, ctrl: dict[str, Any], continuous: np.ndarray, discrete: np.ndarray) -> None:
        discrete[ctrl["run_discrete_idx"]] = 0
        continuous[ctrl["temp_idx"]] = 1.0
        if ctrl["pressure_idx"] is not None:
            continuous[ctrl["pressure_idx"]] = -1.0
        if ctrl["recirc_idx"] is not None:
            continuous[ctrl["recirc_idx"]] = 1.0
        z_idxs = ctrl["zone_indices"]
        if len(z_idxs) > 0:
            d_act = self.zone_damper_act_idx[z_idxs]
            r_act = self.zone_reheat_act_idx[z_idxs]
            vd = d_act >= 0
            vr = r_act >= 0
            if np.any(vd):
                continuous[d_act[vd]] = -1.0
            if np.any(vr):
                continuous[r_act[vr]] = -1.0

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        p = self.params
        hod_float, dow, cmode_now, cmode_soon, is_occ, oat_k, t_water_k = self._decode_time_and_env(obs)

        if dow != self._last_dow:
            self._last_dow = dow
            self._seen_occ_today = False
            self._cmode_no_occ_steps = 0
        if cmode_now and not self._was_cmode:
            self._seen_occ_today = False
            self._cmode_no_occ_steps = 0
        self._was_cmode = cmode_now

        if is_occ:
            self._seen_occ_today = True
            self._cmode_no_occ_steps = 0
        elif cmode_now and not self._seen_occ_today:
            self._cmode_no_occ_steps += 1

        # Cập nhật nhiệt độ phòng & đạo hàm 1 bước dù ở chế độ tắt (tránh vọt dT khi bật lại)
        if self.n_zones > 0:
            t_zones = obs[self.zone_obs_idx] * self.zone_t_std + self.zone_t_mean
            if self._prev_zone_temps is None:
                z_dt = np.zeros_like(t_zones)
            else:
                z_dt = np.clip(t_zones - self._prev_zone_temps, -1.5, 1.5)
            self._prev_zone_temps = t_zones.copy()
            t_pred = t_zones + p.pred_lead_steps * z_dt
        else:
            t_zones = np.empty(0, dtype=np.float32)
            t_pred = np.empty(0, dtype=np.float32)

        mins_to_start = 1e6
        if not cmode_now and dow < 5 and hod_float < float(self.morning_start_hour):
            mins_to_start = max(0.0, (float(self.morning_start_hour) - hod_float) * 60.0)
        elif cmode_soon and not cmode_now:
            mins_to_start = 60.0

        # Xác định chế độ vận hành
        max_pre_window = max(p.preheat_max_mins, p.precool_max_mins)
        if is_occ:
            op_mode = "OCCUPIED"
        elif cmode_now and not self._seen_occ_today and self._cmode_no_occ_steps < p.holiday_detect_steps:
            op_mode = "MORNING_ARRIVAL"
        elif (not cmode_now) and (cmode_soon or mins_to_start <= max_pre_window):
            op_mode = "PRE_CONDITION"
        else:
            op_mode = "IDLE_OFF"

        if op_mode == "IDLE_OFF":
            self._ahu_active[:] = False
            return self._full_off_action()

        is_pre = op_mode == "PRE_CONDITION"
        lo_z, hi_z = self._read_zone_bands(obs, is_pre=is_pre)
        m_lo, m_hi = self._adaptive_margins(oat_k, is_pre=is_pre)
        target_lo = np.minimum(lo_z + m_lo, 0.5 * (lo_z + hi_z) - 0.1)
        target_hi = np.maximum(hi_z - m_hi, 0.5 * (lo_z + hi_z) + 0.1)

        heat_need = np.maximum(0.0, target_lo - t_pred)
        cool_need = np.maximum(0.0, t_pred - target_hi)
        raw_cold = np.maximum(0.0, lo_z - t_zones)

        heat_rate = max(0.035, 0.085 - 0.0012 * max(0.0, 290.0 - oat_k))
        cool_rate = max(0.045, 0.095 - 0.0012 * max(0.0, oat_k - 295.0))

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)

        any_reheat = False
        reheat_demands: list[float] = []
        boiler_prewarm_only = False

        for k, ctrl in enumerate(self.ahus):
            z_idxs = ctrl["zone_indices"]
            if len(z_idxs) == 0:
                self._ahu_active[k] = False
                self._set_ahu_off(ctrl, continuous, discrete)
                continue

            h_arr = heat_need[z_idxs]
            c_arr = cool_need[z_idxs]
            max_h = float(np.max(h_arr))
            max_c = float(np.max(c_arr))
            t_ret = float(np.mean(t_zones[z_idxs]))

            if is_pre:
                need_h_mins = min(p.preheat_max_mins, max_h / heat_rate + 10.0) if max_h > 0.05 else 0.0
                need_c_mins = min(p.precool_max_mins, max_c / cool_rate + 8.0) if max_c > 0.05 else 0.0
                ahu_on = (max_h > 0.02 and mins_to_start <= need_h_mins) or (
                    max_c > 0.02 and mins_to_start <= need_c_mins
                )
                if (
                    not ahu_on
                    and max_h > 0.8
                    and mins_to_start <= (need_h_mins + p.boiler_prewarm_lead_mins)
                    and t_water_k < 332.0
                ):
                    boiler_prewarm_only = True
            else:
                if max_h > 0.0 or max_c > 0.0:
                    ahu_on = True
                elif self._ahu_active[k]:
                    # Trễ cắt máy nhẹ 0.15K bên trong target để tránh bật/tắt liên tục
                    near_lo = float(np.max(target_lo[z_idxs] + p.ahu_off_hyst_k - t_pred[z_idxs])) > 0.0
                    near_hi = float(np.max(t_pred[z_idxs] - (target_hi[z_idxs] - p.ahu_off_hyst_k))) > 0.0
                    ahu_on = near_lo or near_hi
                else:
                    ahu_on = False

            self._ahu_active[k] = ahu_on
            if not ahu_on:
                self._set_ahu_off(ctrl, continuous, discrete)
                continue

            discrete[ctrl["run_discrete_idx"]] = 1

            is_heating_dom = max_h > 0.0 and max_c == 0.0
            is_cooling_dom = max_c > 0.0 and max_h == 0.0

            if is_heating_dom or (max_h == 0.0 and max_c == 0.0 and oat_k < t_ret):
                # NHÁNH SƯỞI THUẦN: không chạy chiller (SAT = +1.0), giữ áp quạt thấp trước
                sat_act = 1.0
                if oat_k > t_ret + p.free_heat_margin_k:
                    recirc_act = -1.0  # Trời ấm hơn trong nhà -> lấy gió ngoài sưởi miễn phí
                else:
                    recirc_act = 1.0
                need_press_k = max_h
                if is_pre and max_h > 0.5:
                    # Nếu sát giờ mở cửa mà phòng còn thiếu nhiều K -> cho phép tăng áp để kéo kịp
                    req_rate = max_h / max(5.0, mins_to_start)
                    if req_rate > 0.055:
                        need_press_k = max(need_press_k, p.press_start_k + 0.5 * min(1.0, (req_rate - 0.055) / 0.06) * p.press_span_k)
                p_frac = float(np.clip((need_press_k - p.press_start_k) / max(0.1, p.press_span_k), 0.0, 1.0))
                p_act = -1.0 if p_frac <= 0.0 else (-0.8 + 1.8 * p_frac)
                p_pa = self.press_bounds[0] + (p_act + 1.0) * 0.5 * (self.press_bounds[1] - self.press_bounds[0])

            elif is_cooling_dom or (max_h == 0.0 and max_c == 0.0):
                # NHÁNH LÀM MÁT THUẦN: áp thấp + chiller lạnh sâu giảm lưu lượng gió (giảm fan P^(3/2))
                need_press_k = max_c
                if is_pre and max_c > 0.5:
                    req_rate = max_c / max(5.0, mins_to_start)
                    if req_rate > 0.065:
                        need_press_k = max(need_press_k, p.press_start_k + 0.5 * min(1.0, (req_rate - 0.065) / 0.06) * p.press_span_k)
                p_frac = float(np.clip((need_press_k - p.press_start_k) / max(0.1, p.press_span_k), 0.0, 1.0))
                p_act = -1.0 if p_frac <= 0.0 else (-0.8 + 1.8 * p_frac)
                p_pa = max(200.0, self.press_bounds[0] + (p_act + 1.0) * 0.5 * (self.press_bounds[1] - self.press_bounds[0]))

                breakeven = p_pa * _ECON_K_PER_PA + p.econ_margin_k
                if max_c <= 0.25:
                    target_sat = 289.0 - 16.0 * max_c  # 289 K -> 285 K mượt ở biên trên
                else:
                    target_sat = self.sat_bounds[0]

                if oat_k < t_ret - breakeven and (t_ret - oat_k) > 0.5:
                    # Economizer hòa vốn vật lý
                    f_oa = float(np.clip((t_ret - target_sat) / (t_ret - oat_k), 0.0, 1.0))
                    recirc_val = 1.0 - f_oa
                    recirc_act = self._norm_action(recirc_val, self.recirc_bounds[0], self.recirc_bounds[1])
                else:
                    recirc_act = 1.0
                sat_act = self._norm_action(target_sat, self.sat_bounds[0], self.sat_bounds[1])

            else:
                # NHÁNH HỖN HỢP (vừa có phòng lạnh vừa có phòng nóng trên cùng AHU)
                need_k = max(max_h, max_c)
                p_frac = float(np.clip((need_k - p.press_start_k) / max(0.1, p.press_span_k), 0.0, 1.0))
                p_act = -1.0 if p_frac <= 0.0 else (-0.8 + 1.8 * p_frac)
                p_pa = max(200.0, self.press_bounds[0] + (p_act + 1.0) * 0.5 * (self.press_bounds[1] - self.press_bounds[0]))

                hi_ref = float(np.mean(hi_z[z_idxs]))
                target_sat = float(np.clip((hi_ref - 2.5) - 4.0 * max_c, self.sat_bounds[0], 295.0))
                breakeven = p_pa * _ECON_K_PER_PA + p.econ_margin_k
                if oat_k < t_ret - breakeven and (t_ret - oat_k) > 0.5:
                    f_oa = float(np.clip((t_ret - target_sat) / (t_ret - oat_k), 0.0, 1.0))
                    recirc_act = self._norm_action(1.0 - f_oa, self.recirc_bounds[0], self.recirc_bounds[1])
                else:
                    recirc_act = 1.0
                sat_act = self._norm_action(target_sat, self.sat_bounds[0], self.sat_bounds[1])

            continuous[ctrl["temp_idx"]] = float(sat_act)
            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = float(p_act)
            if ctrl["recirc_idx"] is not None:
                continuous[ctrl["recirc_idx"]] = float(recirc_act)

            # Lệnh từng hộp VAV: chỉ mở van & damper ở phòng cần điều hòa
            for z_g in z_idxs:
                hz = float(heat_need[z_g])
                cz = float(cool_need[z_g])
                if hz > 0.0 and hz >= cz:
                    d_frac = float(np.clip(hz / max(0.1, p.damper_heat_full_k), 0.0, 1.0))
                    r_frac = float(np.clip(hz / max(0.1, p.reheat_full_k), 0.0, 1.0))
                    if r_frac > 0.01:
                        any_reheat = True
                        reheat_demands.append(hz)
                elif cz > 0.0:
                    d_frac = float(np.clip(cz / max(0.1, p.damper_cool_full_k), 0.0, 1.0))
                    r_frac = 0.0
                else:
                    d_frac = 0.0
                    r_frac = 0.0

                d_idx = self.zone_damper_act_idx[z_g]
                if d_idx >= 0:
                    continuous[d_idx] = self._norm_action(d_frac, self.damper_bounds[0], self.damper_bounds[1])
                r_idx = self.zone_reheat_act_idx[z_g]
                if r_idx >= 0:
                    continuous[r_idx] = self._norm_action(r_frac, self.reheat_bounds[0], self.reheat_bounds[1])

        # Hệ thống nước nóng (HWS): đặt nước 310 K khi không sưởi để Burner tiêu thụ = 0 W
        if any_reheat:
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 1
            max_dem = max(reheat_demands)
            mean_cold = float(np.mean(raw_cold)) if len(raw_cold) > 0 else 0.0
            global_raw_cold = float(np.max(raw_cold)) if len(raw_cold) > 0 else 0.0
            h_dem = max(max_dem, 0.5 * mean_cold)

            cold_boost = 0.35 if oat_k < 278.0 else 0.0
            w_frac = float(np.clip(h_dem / max(0.1, p.water_temp_full_k) + cold_boost, 0.0, 1.0))
            t_water_sp = p.water_temp_min_heat_k + (p.water_temp_max_heat_k - p.water_temp_min_heat_k) * w_frac

            # Evening harvest: hạ setpoint về 310 K vào cuối ngày để dùng nốt nhiệt dư trong bồn
            if (
                cmode_now
                and hod_float >= float(self.evening_start_hour) - p.evening_harvest_hours
                and (t_water_k > 316.0 or global_raw_cold < 0.25)
            ):
                t_water_sp = self.water_temp_bounds[0]

            dp_frac = float(np.clip(h_dem / max(0.1, p.water_dp_full_k), 0.0, 1.0))
            dp_bar = p.water_dp_min_bar + (p.water_dp_max_bar - p.water_dp_min_bar) * dp_frac
            if global_raw_cold > 2.0:
                dp_bar = max(dp_bar, min(self.water_dp_bounds[1], 20.0))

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
                    342.0, self.water_temp_bounds[0], self.water_temp_bounds[1]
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

        return {
            "continuous_action": np.clip(continuous, -1.0, 1.0).astype(np.float32),
            "discrete_action": np.clip(discrete, 0, 1).astype(np.int32),
        }

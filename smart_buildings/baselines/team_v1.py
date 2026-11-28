"""Bộ điều khiển nền tảng v1 của nhóm (TeamV1Policy).

Cải tiến vượt trội so với PIDWaterResetPolicy của ban tổ chức:
1. Đọc trực tiếp cờ `comfort_mode_now` và `comfort_mode_soon` để làm mát/sưởi sớm
   trước giờ đón khách, xóa bỏ cú sốc chuyển giao lúc 6h sáng.
2. Tách nhánh Làm lạnh êm (Smooth Anti-Overshoot Cooling) và giảm áp suất quạt
   (tiết kiệm điện quạt tăng theo hàm mũ 1.5 của áp suất), triệt tiêu hoàn toàn
   vòng lặp dao động quá lạnh (17C) -> bật sưởi ngược lại (29C) ở khí hậu nóng.
3. Bảo toàn sức mạnh nhánh Sưởi + Reset nước nóng ở khí hậu cực lạnh, chỉ tắt hẳn
   lò hơi & bơm HWS khi trời ngoài ấm (> 289K) và không có phòng nào thiếu nhiệt.
"""

from typing import Any

import numpy as np

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy


class TeamV1Policy(PIDWaterResetPolicy):
    """Bộ điều khiển vật lý nền tảng v1 đã khử dao động của nhóm."""

    USE_SENSOR_BAND = False
    USE_WORST_ZONE = False

    @property
    def name(self) -> str:
        return "team_v1"

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        names = list(self.field_names)
        self.cmode_now_idx = (
            names.index("comfort_mode_now") if "comfort_mode_now" in names else None
        )
        self.cmode_soon_idx = (
            names.index("comfort_mode_soon") if "comfort_mode_soon" in names else None
        )
        self.oat_indices = [
            i for i, n in enumerate(names) if "outside_air_temperature_sensor" in n
        ]

    def _active_window(self, obs: np.ndarray):
        if self.cmode_now_idx is not None and self.cmode_soon_idx is not None:
            if obs[self.cmode_now_idx] > 0.5 or obs[self.cmode_soon_idx] > 0.5:
                return self.comfort_temp_window
            return self.eco_temp_window
        hour, day = self._get_hour_and_day(obs)
        if day < 5 and self.morning_start_hour <= hour < self.evening_start_hour:
            return self.comfort_temp_window
        return self.eco_temp_window

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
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

            temps = [
                self._denormalize_zone_temp(obs[j]) for j in ctrl["zone_obs_indices"]
            ]
            avg_temp = float(np.mean(temps))
            max_temp = float(np.max(temps))

            # Theo dõi phòng nóng nhất khi làm mát (chống vọt >5K ở phòng góc nắng),
            # và trung bình phòng khi sưởi (tránh 1 phòng thiếu gió kéo căng quạt cả cụm).
            hot_err = min(0.0, high_temp - max_temp)
            cold_err = max(0.0, low_temp - avg_temp)

            # Điều khiển từng hộp VAV tại mỗi phòng
            for _, obs_idx, action_indices in ctrl["zones"]:
                if not action_indices:
                    continue
                t_z = self._denormalize_zone_temp(obs[obs_idx])
                z_err = self._deadband_error(t_z, low_temp, high_temp)
                full_k = 3.0 if z_err < 0 else 2.0
                damper = min(1.0, abs(z_err) / full_k)

                d_idx = action_indices.get("supply_air_damper_percentage_command")
                if d_idx is not None:
                    continuous[d_idx] = 2.0 * damper - 1.0
                r_idx = action_indices.get("reheat_valve_percentage_command")
                if r_idx is not None:
                    opening = min(1.0, max(0.0, z_err) / self.REHEAT_FULL_K)
                    continuous[r_idx] = 2.0 * opening - 1.0

            state = self.pid_state[i]

            if cold_err > 0.0 and cold_err >= abs(hot_err):
                # NHÁNH SƯỞI: Giữ nguyên động lực học PID + không làm lạnh gió trộn ở AHU
                error = cold_err
                state["integral"] = float(
                    np.clip(
                        state["integral"] + error,
                        -self.integral_limit,
                        self.integral_limit,
                    )
                )
                derivative = error - state["prev_error"]
                state["prev_error"] = error
                u = float(
                    np.clip(
                        self.kp * error
                        + self.ki * state["integral"]
                        + self.kd * derivative,
                        0.0,
                        1.0,
                    )
                )
                continuous[ctrl["temp_idx"]] = 1.0
                self._last_efforts.append(u)
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = float(
                        np.clip(2.0 * abs(u) - 1.0, -1.0, 1.0)
                    )
                discrete[ctrl["run_discrete_idx"]] = 1
                if ctrl.get("recirc_idx") is not None:
                    continuous[ctrl["recirc_idx"]] = 1.0
                any_active = True
                any_heating = True

            elif hot_err < 0.0:
                # NHÁNH LÀM MÁT ÊM: Hạ nhiệt độ gió cấp từ từ & giữ áp suất quạt thấp
                state["integral"] *= 0.5
                state["prev_error"] = 0.0
                zone_hot_max = -hot_err
                target_sat = max(285.0, (high_temp - 1.0) - 3.0 * zone_hot_max)
                u = float(np.clip((target_sat - 285.0) / 10.0 - 1.0, -1.0, 1.0))
                p_frac = float(np.clip((zone_hot_max - 0.5) / 3.0, 0.0, 1.0))

                continuous[ctrl["temp_idx"]] = u
                self._last_efforts.append(u)
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = 2.0 * p_frac - 1.0
                discrete[ctrl["run_discrete_idx"]] = 1
                if ctrl.get("recirc_idx") is not None:
                    continuous[ctrl["recirc_idx"]] = self._recirculation(
                        obs, ctrl, u, low_temp, high_temp
                    )
                any_active = True

            else:
                # NẰM TRONG VÙNG THOẢI MÁI -> TẮT NGHỈ AHU
                state["integral"] *= 0.5
                state["prev_error"] = 0.0
                continuous[ctrl["temp_idx"]] = -1.0
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = -1.0
                discrete[ctrl["run_discrete_idx"]] = 0

        # ĐIỀU KHIỂN HỆ THỐNG NƯỚC NÓNG (HWS)
        shortfall = self._heating_shortfall(obs, low_temp, high_temp)
        any_zone_cold = any(
            self._denormalize_zone_temp(obs[obs_idx]) < low_temp
            for ctrl in self.ahu_controllers
            for _, obs_idx, _ in ctrl["zones"]
        )

        if not any_heating and not any_zone_cold and oat > 289.0:
            # Trời ấm và không phòng nào cần sưởi -> Tắt hẳn lò hơi & bơm HWS
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = -1.0
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 0
        elif any_heating or any_zone_cold:
            frac = self._water_fraction(shortfall)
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
from __future__ import annotations

from collections import deque
import re
from typing import Any

import numpy as np


GLOBAL_DIM = 12
AHU_DIM = 10
ZONE_DIM = 10


class BuildingGraphExtractor:
    """Trích xuất đặc trưng O(1) tốc độ cao dùng bảng tra chỉ mục dựng sẵn 1 lần."""

    def __init__(self, building_meta_data: dict[str, Any]):
        self.meta = building_meta_data
        self.field_names: list[str] = list(building_meta_data["observation_field_names"])
        self.name_to_idx: dict[str, int] = {
            name: i for i, name in enumerate(self.field_names)
        }

        self.comfort_window = tuple(building_meta_data["comfort_temp_window"])
        self.eco_window = tuple(building_meta_data["eco_temp_window"])

        norm = building_meta_data["observation_normalization_metadata"]
        self.zone_t_mean = float(norm["zone_air_temperature_sensor"]["sample_mean"])
        self.zone_t_std = float(norm["zone_air_temperature_sensor"]["sample_std"])

        # 1. Chỉ mục cảm biến cấp độ Toàn tòa nhà (Global & HWS)
        self.cmode_now_idx = self.name_to_idx.get("comfort_mode_now", -1)
        self.cmode_soon_idx = self.name_to_idx.get("comfort_mode_soon", -1)
        self.occ_idx = self.name_to_idx.get("num_occupants", -1)
        self.hod_sin_idx = self.name_to_idx.get("hod_sin_000", -1)
        self.hod_cos_idx = self.name_to_idx.get("hod_cos_000", -1)
        self.dow_sin_idx = self.name_to_idx.get("dow_sin_000", -1)
        self.dow_cos_idx = self.name_to_idx.get("dow_cos_000", -1)
        self.hws_temp_idx = self.name_to_idx.get(
            "hws_supply_water_temperature_sensor", -1
        )
        self.hws_run_idx = self.name_to_idx.get("hws_run_status", -1)

        # 2. Chỉ mục cảm biến & hành động cấp độ AHU và Zone
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.recirc_indices = list(building_meta_data["recirculation_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.zone_action_map = building_meta_data["zone_action_indices"]

        ahu_assignments = building_meta_data["ahu_zone_assignments"]
        ahu_ids = sorted(ahu_assignments.keys(), key=self._num_suffix)
        self.n_ahu = min(len(self.temp_indices), len(ahu_ids))
        self.ahu_ids = ahu_ids[: self.n_ahu]

        self._ahu_sat_idx = np.full(self.n_ahu, -1, dtype=np.int32)
        self._ahu_sp_idx = np.full(self.n_ahu, -1, dtype=np.int32)
        self._ahu_recirc_obs_idx = np.full(self.n_ahu, -1, dtype=np.int32)
        self._ahu_flow_idx = np.full(self.n_ahu, -1, dtype=np.int32)
        self._ahu_run_obs_idx = np.full(self.n_ahu, -1, dtype=np.int32)
        self._ahu_oat_idx = np.full(self.n_ahu, -1, dtype=np.int32)

        zone_temp_idx_list: list[int] = []
        zone_damper_obs_list: list[int] = []
        zone_reheat_obs_list: list[int] = []
        zone_damper_act_list: list[int] = []
        zone_reheat_act_list: list[int] = []
        zone_to_ahu_list: list[int] = []

        for k, ahu_id in enumerate(self.ahu_ids):
            p = f"ahs_{ahu_id}_"
            self._ahu_sat_idx[k] = self.name_to_idx.get(
                p + "supply_air_temperature_sensor", -1
            )
            self._ahu_sp_idx[k] = self.name_to_idx.get(
                p + "supply_air_static_pressure_sensor", -1
            )
            self._ahu_recirc_obs_idx[k] = self.name_to_idx.get(
                p + "recirculation_percentage_command", -1
            )
            self._ahu_flow_idx[k] = self.name_to_idx.get(
                p + "supply_air_flowrate_sensor", -1
            )
            self._ahu_run_obs_idx[k] = self.name_to_idx.get(
                p + "supervisor_run_command", -1
            )
            self._ahu_oat_idx[k] = self.name_to_idx.get(
                p + "outside_air_temperature_sensor", -1
            )

            for room in ahu_assignments[ahu_id]:
                vav_id = room.replace("room_", "VAV_")
                t_field = f"{vav_id}_zone_air_temperature_sensor"
                if t_field not in self.name_to_idx:
                    continue
                act_dict = self.zone_action_map.get(vav_id, {})
                zone_temp_idx_list.append(self.name_to_idx[t_field])
                zone_damper_obs_list.append(
                    self.name_to_idx.get(
                        f"{vav_id}_supply_air_damper_percentage_command", -1
                    )
                )
                zone_reheat_obs_list.append(
                    self.name_to_idx.get(
                        f"{vav_id}_reheat_valve_percentage_command", -1
                    )
                )
                zone_damper_act_list.append(
                    act_dict.get("supply_air_damper_percentage_command", -1)
                )
                zone_reheat_act_list.append(
                    act_dict.get("reheat_valve_percentage_command", -1)
                )
                zone_to_ahu_list.append(k)

        self.n_zones = len(zone_temp_idx_list)
        self.zone_temp_obs_idx = np.array(zone_temp_idx_list, dtype=np.int32)
        self.zone_damper_obs_idx = np.array(zone_damper_obs_list, dtype=np.int32)
        self.zone_reheat_obs_idx = np.array(zone_reheat_obs_list, dtype=np.int32)
        self.zone_damper_act_idx = np.array(zone_damper_act_list, dtype=np.int32)
        self.zone_reheat_act_idx = np.array(zone_reheat_act_list, dtype=np.int32)
        self.zone_to_ahu = np.array(zone_to_ahu_list, dtype=np.int64)

        # Số lượng phòng thuộc mỗi AHU (tránh chia cho 0)
        self.ahu_zone_counts = np.maximum(
            1.0, np.bincount(self.zone_to_ahu, minlength=self.n_ahu).astype(np.float32)
        )

        self._prev_zone_temps: np.ndarray | None = None
        self._oat_history: deque[float] = deque(maxlen=13)

    @staticmethod
    def _num_suffix(name: str) -> int:
        m = re.search(r"(\d+)", name)
        return int(m.group(1)) if m else 0

    def _safe_read(self, obs: np.ndarray, idx: int, default: float = 0.0) -> float:
        return float(obs[idx]) if idx >= 0 else default

    def reset_state(self) -> None:
        self._prev_zone_temps = None
        self._oat_history.clear()

    def extract(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Trích xuất đồ thị đặc trưng chuẩn hóa tại bước thời gian hiện tại."""
        cmode_now = self._safe_read(obs, self.cmode_now_idx, 0.0)
        cmode_soon = self._safe_read(obs, self.cmode_soon_idx, 0.0)
        low_k, high_k = (
            self.comfort_window
            if (cmode_now > 0.5 or cmode_soon > 0.5)
            else self.eco_window
        )

        # Nhiệt độ ngoài trời & xu hướng biến thiên 1 giờ (12 bước)
        oat_idx0 = int(self._ahu_oat_idx[0]) if self.n_ahu > 0 else -1
        oat_k = self._safe_read(obs, oat_idx0, 293.0)
        self._oat_history.append(oat_k)
        oat_delta_1h = oat_k - self._oat_history[0]

        # 1. Đặc trưng từng Zone: (V, 10)
        z_temps_k = obs[self.zone_temp_obs_idx] * self.zone_t_std + self.zone_t_mean
        if self._prev_zone_temps is None:
            z_dt = np.zeros_like(z_temps_k)
        else:
            z_dt = z_temps_k - self._prev_zone_temps
        self._prev_zone_temps = z_temps_k.copy()

        cold_shortfall = np.maximum(0.0, low_k - z_temps_k)
        hot_excess = np.maximum(0.0, z_temps_k - high_k)
        band_center = 0.5 * (low_k + high_k)

        z_damper = np.where(
            self.zone_damper_obs_idx >= 0, obs[np.maximum(0, self.zone_damper_obs_idx)], -0.8
        )
        z_reheat = np.where(
            self.zone_reheat_obs_idx >= 0, obs[np.maximum(0, self.zone_reheat_obs_idx)], -1.0
        )

        zone_feats = np.stack(
            [
                (z_temps_k - 295.0) / 5.0,
                (z_temps_k - band_center) / 3.0,
                cold_shortfall / 5.0,
                hot_excess / 5.0,
                z_dt * 2.0,
                z_damper,
                z_reheat,
                np.full(self.n_zones, (oat_k - 295.0) / 15.0, dtype=np.float32),
                np.full(self.n_zones, cmode_now, dtype=np.float32),
                np.full(self.n_zones, cmode_soon, dtype=np.float32),
            ],
            axis=-1,
        ).astype(np.float32)

        # 2. Tổng hợp thống kê từ các Zone lên cụm AHU cha: (K, 10)
        ahu_mean_t = np.zeros(self.n_ahu, dtype=np.float32)
        ahu_max_cold = np.zeros(self.n_ahu, dtype=np.float32)
        ahu_max_hot = np.zeros(self.n_ahu, dtype=np.float32)
        np.add.at(ahu_mean_t, self.zone_to_ahu, (z_temps_k - 295.0) / 5.0)
        ahu_mean_t /= self.ahu_zone_counts
        np.maximum.at(ahu_max_cold, self.zone_to_ahu, cold_shortfall / 5.0)
        np.maximum.at(ahu_max_hot, self.zone_to_ahu, hot_excess / 5.0)

        ahu_sat = np.where(
            self._ahu_sat_idx >= 0,
            (obs[np.maximum(0, self._ahu_sat_idx)] - 295.0) / 10.0,
            0.0,
        )
        ahu_sp = np.where(
            self._ahu_sp_idx >= 0,
            obs[np.maximum(0, self._ahu_sp_idx)] / 2000.0,
            0.0,
        )
        ahu_recirc = np.where(
            self._ahu_recirc_obs_idx >= 0,
            obs[np.maximum(0, self._ahu_recirc_obs_idx)],
            0.5,
        )
        ahu_flow = np.where(
            self._ahu_flow_idx >= 0,
            obs[np.maximum(0, self._ahu_flow_idx)] / 20.0,
            0.0,
        )
        ahu_run = np.where(
            self._ahu_run_obs_idx >= 0,
            obs[np.maximum(0, self._ahu_run_obs_idx)],
            0.0,
        )

        ahu_feats = np.stack(
            [
                ahu_sat,
                ahu_sp,
                ahu_recirc,
                ahu_flow,
                ahu_run,
                np.full(self.n_ahu, (oat_k - 295.0) / 15.0, dtype=np.float32),
                ahu_mean_t,
                ahu_max_cold,
                ahu_max_hot,
                self.ahu_zone_counts / 15.0,
            ],
            axis=-1,
        ).astype(np.float32)

        # 3. Đặc trưng Global / HWS: (12,)
        hws_t = (self._safe_read(obs, self.hws_temp_idx, 310.0) - 330.0) / 20.0
        hws_run = self._safe_read(obs, self.hws_run_idx, 0.0)
        occ = float(np.clip(self._safe_read(obs, self.occ_idx, 0.0), -1.0, 150.0)) / 100.0
        hod_sin = self._safe_read(obs, self.hod_sin_idx, 0.0)
        hod_cos = self._safe_read(obs, self.hod_cos_idx, 1.0)
        dow_sin = self._safe_read(obs, self.dow_sin_idx, 0.0)
        dow_cos = self._safe_read(obs, self.dow_cos_idx, 1.0)

        global_feat = np.array(
            [
                (oat_k - 295.0) / 15.0,
                oat_delta_1h / 5.0,
                hws_t,
                hws_run,
                cmode_now,
                cmode_soon,
                occ,
                hod_sin,
                hod_cos,
                dow_sin,
                dow_cos,
                (high_k - low_k) / 10.0,
            ],
            dtype=np.float32,
        )

        return {
            "global_feat": np.nan_to_num(global_feat, nan=0.0, posinf=2.0, neginf=-2.0),
            "ahu_feats": np.nan_to_num(ahu_feats, nan=0.0, posinf=2.0, neginf=-2.0),
            "zone_feats": np.nan_to_num(zone_feats, nan=0.0, posinf=2.0, neginf=-2.0),
            "zone_to_ahu": self.zone_to_ahu,
        }
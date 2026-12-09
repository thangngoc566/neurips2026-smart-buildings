"""Bộ trích xuất đặc trưng đồ thị không-thời gian đầy đủ 100% cảm biến (BuildingGraphExtractor v4).

Nạp toàn bộ thông tin vật lý và cảm biến của Ban tổ chức:
1. Toàn bộ cảm biến VAV (6/6), AHU (15/15), HWS (7/7), Occupancy, Comfort flags,
   và đầy đủ 48 sóng hài thời gian `hod_sin/cos_000..011` + `dow_sin/cos_000..011`.
2. Phân tích hình học từ `floor_plan` & `zone_map`:
   - Diện tích thực tế từng phòng (`m^2`), tỷ lệ tiếp xúc tường bao ngoài trời (đón bức xạ/nhiệt),
     và vị trí dọc chuẩn hóa trên sơ đồ đa tầng.
   - Dựng danh sách cạnh truyền nhiệt trực tiếp `zone_edge_index (2, E)` giữa các phòng
     chung vách ngăn nội thất (`Zone <-> Zone` spatial adjacency).
3. Trích xuất cấu trúc hành động nền `base_cont`/`base_disc` để mạng GNN điều khiển toàn dải.
"""

from __future__ import annotations

from collections import deque
import math
import re
from typing import Any

import numpy as np
from scipy import ndimage

from smart_buildings.smart_control.simulator import building_utils


GLOBAL_DIM = 64
AHU_DIM = 18
ZONE_DIM = 16


class BuildingGraphExtractor:
    """Trích xuất đồ thị dị thể đầy đủ cảm biến + cạnh vách ngăn không gian O(1)."""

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

        # 1. Chỉ mục cảm biến Global, HWS (đủ 7 trường) & 48 sóng hài thời gian
        self.cmode_now_idx = self.name_to_idx.get("comfort_mode_now", -1)
        self.cmode_soon_idx = self.name_to_idx.get("comfort_mode_soon", -1)
        self.occ_idx = self.name_to_idx.get("num_occupants", -1)

        self.hws_temp_sensor_idx = self.name_to_idx.get("hws_supply_water_temperature_sensor", -1)
        self.hws_temp_sp_idx = self.name_to_idx.get("hws_supply_water_temperature_setpoint", -1)
        self.hws_dp_sensor_idx = self.name_to_idx.get("hws_differential_pressure_sensor", -1)
        self.hws_dp_sp_idx = self.name_to_idx.get("hws_differential_pressure_setpoint", -1)
        self.hws_heat_req_idx = self.name_to_idx.get("hws_heating_request_count", -1)
        self.hws_run_status_idx = self.name_to_idx.get("hws_run_status", -1)
        self.hws_run_cmd_idx = self.name_to_idx.get("hws_supervisor_run_command", -1)

        time_fields = (
            [f"hod_cos_{i:03d}" for i in range(12)]
            + [f"hod_sin_{i:03d}" for i in range(12)]
            + [f"dow_cos_{i:03d}" for i in range(12)]
            + [f"dow_sin_{i:03d}" for i in range(12)]
        )
        self.time_harmonic_idx = np.array(
            [self.name_to_idx.get(fn, -1) for fn in time_fields], dtype=np.int32
        )

        # 2. Chỉ mục hành động chuẩn hóa của tòa nhà
        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.water_discrete_idx = self.n_discrete - 1

        raw_temp_idx = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.recirc_indices = list(building_meta_data["recirculation_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.zone_action_map = building_meta_data["zone_action_indices"]

        ahu_assignments = building_meta_data["ahu_zone_assignments"]
        ahu_ids = sorted(ahu_assignments.keys(), key=self._num_suffix)
        self.n_ahu = min(len(raw_temp_idx), len(ahu_ids))
        self.ahu_ids = ahu_ids[: self.n_ahu]
        self.temp_indices = raw_temp_idx[: self.n_ahu]

        # 3. Đủ 15 trường cảm biến cho mỗi cụm AHU
        ahu_suffixes = [
            "supply_air_temperature_sensor",
            "supply_air_temperature_setpoint",
            "supply_air_static_pressure_sensor",
            "supply_air_static_pressure_setpoint",
            "supply_air_flowrate_sensor",
            "supply_air_flowrate_setpoint",
            "outside_air_flowrate_sensor",
            "outside_air_temperature_sensor",
            "recirculation_percentage_command",
            "cooling_request_count",
            "supply_fan_speed_percentage_command",
            "discharge_fan_speed_percentage_command",
            "supply_fan_run_command",
            "exhaust_fan_run_command",
            "supervisor_run_command",
        ]
        self._ahu_field_idx = np.full((self.n_ahu, len(ahu_suffixes)), -1, dtype=np.int32)

        # 4. Đủ 6 trường cảm biến cho mỗi VAV / Zone
        zone_room_names: list[str] = []
        z_temp_idx: list[int] = []
        z_heat_sp_idx: list[int] = []
        z_cool_sp_idx: list[int] = []
        z_damper_obs: list[int] = []
        z_reheat_obs: list[int] = []
        z_flow_sp_obs: list[int] = []
        z_damper_act: list[int] = []
        z_reheat_act: list[int] = []
        z_to_ahu: list[int] = []

        for k, ahu_id in enumerate(self.ahu_ids):
            p = f"ahs_{ahu_id}_"
            for f_i, suf in enumerate(ahu_suffixes):
                self._ahu_field_idx[k, f_i] = self.name_to_idx.get(p + suf, -1)

            for room in ahu_assignments[ahu_id]:
                vav_id = room.replace("room_", "VAV_")
                t_field = f"{vav_id}_zone_air_temperature_sensor"
                if t_field not in self.name_to_idx:
                    continue
                act_dict = self.zone_action_map.get(vav_id, {})
                zone_room_names.append(room)
                z_temp_idx.append(self.name_to_idx[t_field])
                z_heat_sp_idx.append(
                    self.name_to_idx.get(
                        f"{vav_id}_zone_air_heating_temperature_setpoint_sensor", -1
                    )
                )
                z_cool_sp_idx.append(
                    self.name_to_idx.get(
                        f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor", -1
                    )
                )
                z_damper_obs.append(
                    self.name_to_idx.get(
                        f"{vav_id}_supply_air_damper_percentage_command", -1
                    )
                )
                z_reheat_obs.append(
                    self.name_to_idx.get(
                        f"{vav_id}_reheat_valve_percentage_command", -1
                    )
                )
                z_flow_sp_obs.append(
                    self.name_to_idx.get(
                        f"{vav_id}_supply_air_flowrate_setpoint", -1
                    )
                )
                z_damper_act.append(
                    act_dict.get("supply_air_damper_percentage_command", -1)
                )
                z_reheat_act.append(
                    act_dict.get("reheat_valve_percentage_command", -1)
                )
                z_to_ahu.append(k)

        self.n_zones = len(z_temp_idx)
        self.zone_room_names = zone_room_names
        self.zone_temp_obs_idx = np.array(z_temp_idx, dtype=np.int32)
        self.zone_heat_sp_idx = np.array(z_heat_sp_idx, dtype=np.int32)
        self.zone_cool_sp_idx = np.array(z_cool_sp_idx, dtype=np.int32)
        self.zone_damper_obs_idx = np.array(z_damper_obs, dtype=np.int32)
        self.zone_reheat_obs_idx = np.array(z_reheat_obs, dtype=np.int32)
        self.zone_flow_sp_idx = np.array(z_flow_sp_obs, dtype=np.int32)
        self.zone_damper_act_idx = np.array(z_damper_act, dtype=np.int32)
        self.zone_reheat_act_idx = np.array(z_reheat_act, dtype=np.int32)
        self.zone_to_ahu = np.array(z_to_ahu, dtype=np.int64)

        self.ahu_zone_counts = np.maximum(
            1.0, np.bincount(self.zone_to_ahu, minlength=self.n_ahu).astype(np.float32)
        )

        # 5. Phân tích hình học mặt bằng & dựng đồ thị cạnh vách ngăn Zone <-> Zone
        (
            self.zone_area_norm,
            self.zone_ext_ratio,
            self.zone_pos_norm,
            self.zone_edge_index,
        ) = self._build_spatial_topology(
            building_meta_data.get("floor_plan"),
            building_meta_data.get("zone_map"),
            zone_room_names,
        )

        self._prev_zone_temps: np.ndarray | None = None
        self._oat_history: deque[float] = deque(maxlen=13)

    @staticmethod
    def _num_suffix(name: str) -> int:
        m = re.search(r"(\d+)", name)
        return int(m.group(1)) if m else 0

    @staticmethod
    def _build_spatial_topology(
        floor_plan: np.ndarray | None,
        zone_map: np.ndarray | None,
        zone_room_names: list[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Tính diện tích phòng, tỷ lệ vách nắng ngoài trời và cạnh truyền nhiệt vách ngăn."""
        n_zones = len(zone_room_names)
        area_norm = np.ones(n_zones, dtype=np.float32) * 0.5
        ext_ratio = np.zeros(n_zones, dtype=np.float32)
        pos_norm = np.linspace(0.0, 1.0, max(1, n_zones), dtype=np.float32)[:n_zones]
        empty_edges = np.zeros((2, 0), dtype=np.int64)

        if floor_plan is None or n_zones == 0:
            return area_norm, ext_ratio, pos_norm, empty_edges

        try:
            fp_arr = np.asarray(floor_plan)
            zm_arr = np.asarray(zone_map) if zone_map is not None else fp_arr
            room_dict, ext_walls, _, ext_space, _ = (
                building_utils.construct_building_data_types(fp_arr, zm_arr)
            )
        except Exception:
            return area_norm, ext_ratio, pos_norm, empty_edges

        h_grid, w_grid = ext_walls.shape
        zone_grid = np.full((h_grid, w_grid), -1, dtype=np.int32)
        ext_wall_dilated = ndimage.binary_dilation(ext_walls != 0, iterations=2)
        ext_space_mask = ext_space != 0

        for z_idx, r_name in enumerate(zone_room_names):
            coords = room_dict.get(r_name)
            if not coords:
                continue
            rc = np.asarray(coords, dtype=np.int32)
            rows, cols = rc[:, 0], rc[:, 1]
            zone_grid[rows, cols] = z_idx

            # Mỗi ô CV kích thước 20cm x 20cm = 0.04 m2
            area_m2 = float(len(coords)) * 0.04
            area_norm[z_idx] = min(3.0, area_m2 / 50.0)

            ext_touch = float(ext_wall_dilated[rows, cols].sum())
            perim_ref = max(1.0, 4.0 * math.sqrt(float(len(coords))))
            ext_ratio[z_idx] = min(2.0, ext_touch / perim_ref)
            pos_norm[z_idx] = float(rows.mean()) / max(1.0, float(h_grid))

        # Tìm các cặp phòng chia sẻ vách ngăn nội thất (độ dày tường ngăn 1..3 CVs)
        edge_set: set[tuple[int, int]] = set()
        for shift in (1, 2, 3, 4):
            if shift < w_grid:
                u = zone_grid[:, :-shift]
                v = zone_grid[:, shift:]
                mid = ~ext_space_mask[:, shift // 2 : w_grid - (shift - shift // 2)]
                mask = (u >= 0) & (v >= 0) & (u != v) & mid
                if np.any(mask):
                    pairs = np.stack([u[mask], v[mask]], axis=-1)
                    for a, b in np.unique(pairs, axis=0):
                        edge_set.add((int(a), int(b)))
                        edge_set.add((int(b), int(a)))

            if shift < h_grid:
                u = zone_grid[:-shift, :]
                v = zone_grid[shift:, :]
                mid = ~ext_space_mask[shift // 2 : h_grid - (shift - shift // 2), :]
                mask = (u >= 0) & (v >= 0) & (u != v) & mid
                if np.any(mask):
                    pairs = np.stack([u[mask], v[mask]], axis=-1)
                    for a, b in np.unique(pairs, axis=0):
                        edge_set.add((int(a), int(b)))
                        edge_set.add((int(b), int(a)))

        if not edge_set:
            return area_norm, ext_ratio, pos_norm, empty_edges

        sorted_edges = sorted(edge_set)
        edge_index = np.array(sorted_edges, dtype=np.int64).T  # (2, E)
        return area_norm, ext_ratio, pos_norm, edge_index

    def _safe_read(self, obs: np.ndarray, idx: int, default: float = 0.0) -> float:
        return float(obs[idx]) if idx >= 0 else default

    def _safe_vec(self, obs: np.ndarray, idx_arr: np.ndarray, default: float = 0.0) -> np.ndarray:
        return np.where(
            idx_arr >= 0, obs[np.maximum(0, idx_arr)], default
        ).astype(np.float32)

    def reset_state(self) -> None:
        self._prev_zone_temps = None
        self._oat_history.clear()

    def decompose_base_action(
        self, base_act: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Tách hành động nền TeamV1 thành các tensor theo thực thể (AHU, Water, Zone)."""
        cont = base_act["continuous_action"]
        disc = base_act["discrete_action"]

        base_ahu_cont = np.zeros((self.n_ahu, 3), dtype=np.float32)
        for k in range(self.n_ahu):
            base_ahu_cont[k, 0] = cont[self.temp_indices[k]]
            base_ahu_cont[k, 1] = cont[self.pressure_indices[k]] if k < len(self.pressure_indices) else -1.0
            base_ahu_cont[k, 2] = cont[self.recirc_indices[k]] if k < len(self.recirc_indices) else 1.0

        base_water_cont = np.array(
            [
                cont[self.water_indices[0]] if self.water_indices else -1.0,
                cont[self.pressure_indices[-1]]
                if len(self.pressure_indices) > self.n_ahu
                else -1.0,
            ],
            dtype=np.float32,
        )

        base_zone_cont = np.full((self.n_zones, 2), -1.0, dtype=np.float32)
        valid_d = self.zone_damper_act_idx >= 0
        base_zone_cont[valid_d, 0] = cont[self.zone_damper_act_idx[valid_d]]
        valid_r = self.zone_reheat_act_idx >= 0
        base_zone_cont[valid_r, 1] = cont[self.zone_reheat_act_idx[valid_r]]

        base_ahu_disc = disc[: self.n_ahu].astype(np.float32)
        base_hws_disc = np.float32(
            disc[self.water_discrete_idx]
            if 0 <= self.water_discrete_idx < self.n_discrete
            else 0.0
        )

        return {
            "base_ahu_cont": base_ahu_cont,
            "base_water_cont": base_water_cont,
            "base_zone_cont": base_zone_cont,
            "base_ahu_disc": base_ahu_disc,
            "base_hws_disc": base_hws_disc,
        }

    def compose_env_action(
        self,
        base_act: dict[str, np.ndarray],
        ahu_cont: np.ndarray,
        water_cont: np.ndarray,
        zone_cont: np.ndarray,
        ahu_disc: np.ndarray,
        hws_disc: int,
    ) -> dict[str, np.ndarray]:
        """Ghép các hành động thực thể thành dictionary hành động hợp lệ cho Simulator."""
        cont = base_act["continuous_action"].copy()
        base_disc = base_act["discrete_action"]
        disc = base_disc.copy()

        for k in range(self.n_ahu):
            disc[k] = int(ahu_disc[k])
            if disc[k] == 0:
                # Chỉ ép về -1/+1 nếu model tự tắt một AHU mà base đang bật; giữ nguyên base_act khi base cũng đang OFF (VD: IDLE_OFF SAT=+1.0 của TeamV2)
                if int(base_disc[k]) != 0:
                    cont[self.temp_indices[k]] = -1.0
                    if k < len(self.pressure_indices):
                        cont[self.pressure_indices[k]] = -1.0
                    if k < len(self.recirc_indices):
                        cont[self.recirc_indices[k]] = 1.0
            else:
                cont[self.temp_indices[k]] = ahu_cont[k, 0]
                if k < len(self.pressure_indices):
                    cont[self.pressure_indices[k]] = ahu_cont[k, 1]
                if k < len(self.recirc_indices):
                    cont[self.recirc_indices[k]] = ahu_cont[k, 2]

        hws_on = bool(hws_disc == 1)
        base_hws_on = (
            bool(int(base_disc[self.water_discrete_idx]) == 1)
            if 0 <= self.water_discrete_idx < self.n_discrete
            else False
        )
        if 0 <= self.water_discrete_idx < self.n_discrete:
            disc[self.water_discrete_idx] = 1 if hws_on else 0

        if hws_on:
            if self.water_indices:
                cont[self.water_indices[0]] = water_cont[0]
            if len(self.pressure_indices) > self.n_ahu:
                cont[self.pressure_indices[-1]] = water_cont[1]
        elif base_hws_on:
            if self.water_indices:
                cont[self.water_indices[0]] = -1.0
            if len(self.pressure_indices) > self.n_ahu:
                cont[self.pressure_indices[-1]] = -1.0

        valid_d = self.zone_damper_act_idx >= 0
        if valid_d.any():
            if self.n_ahu > 0:
                valid_parent = (self.zone_to_ahu >= 0) & (self.zone_to_ahu < self.n_ahu)
                parent_on = np.zeros(len(self.zone_damper_act_idx), dtype=bool)
                parent_was_on = np.zeros(len(self.zone_damper_act_idx), dtype=bool)
                parent_on[valid_parent] = disc[self.zone_to_ahu[valid_parent]] > 0
                parent_was_on[valid_parent] = base_disc[self.zone_to_ahu[valid_parent]] > 0
                write_on = valid_d & (parent_on | (~valid_parent))
                write_flip_off = valid_d & valid_parent & (~parent_on) & parent_was_on
                cont[self.zone_damper_act_idx[write_on]] = zone_cont[write_on, 0]
                cont[self.zone_damper_act_idx[write_flip_off]] = -1.0
            else:
                cont[self.zone_damper_act_idx[valid_d]] = zone_cont[valid_d, 0]

        valid_r = self.zone_reheat_act_idx >= 0
        if hws_on:
            cont[self.zone_reheat_act_idx[valid_r]] = zone_cont[valid_r, 1]
        else:
            cont[self.zone_reheat_act_idx[valid_r]] = -1.0

        return {
            "continuous_action": np.clip(cont, -1.0, 1.0).astype(np.float32),
            "discrete_action": np.clip(disc, 0, 1).astype(np.int32),
        }

    def extract(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Trích xuất toàn bộ đồ thị đặc trưng tại bước hiện tại."""
        cmode_now = self._safe_read(obs, self.cmode_now_idx, 0.0)
        cmode_soon = self._safe_read(obs, self.cmode_soon_idx, 0.0)
        low_k, high_k = (
            self.comfort_window
            if (cmode_now > 0.5 or cmode_soon > 0.5)
            else self.eco_window
        )

        oat_idx0 = int(self._ahu_field_idx[0, 7]) if self.n_ahu > 0 else -1
        oat_k = self._safe_read(obs, oat_idx0, 293.0)
        self._oat_history.append(oat_k)
        oat_delta_1h = oat_k - self._oat_history[0]

        # 1. Đặc trưng Zone: (V, 16) — Đủ 6 cảm biến VAV + vận tốc nhiệt + hình học mặt bằng
        z_temps_k = obs[self.zone_temp_obs_idx] * self.zone_t_std + self.zone_t_mean
        if self._prev_zone_temps is None:
            z_dt = np.zeros_like(z_temps_k)
        else:
            z_dt = z_temps_k - self._prev_zone_temps
        self._prev_zone_temps = z_temps_k.copy()

        cold_shortfall = np.maximum(0.0, low_k - z_temps_k)
        hot_excess = np.maximum(0.0, z_temps_k - high_k)
        band_center = 0.5 * (low_k + high_k)

        z_heat_sp = (self._safe_vec(obs, self.zone_heat_sp_idx, low_k) - 292.0) / 5.0
        z_cool_sp = (self._safe_vec(obs, self.zone_cool_sp_idx, high_k) - 297.0) / 5.0
        z_damper = self._safe_vec(obs, self.zone_damper_obs_idx, -0.8)
        z_reheat = self._safe_vec(obs, self.zone_reheat_obs_idx, -1.0)
        z_flow_sp = self._safe_vec(obs, self.zone_flow_sp_idx, 2.0) / 2.5

        zone_feats = np.stack(
            [
                (z_temps_k - 295.0) / 5.0,
                (z_temps_k - band_center) / 3.0,
                cold_shortfall / 5.0,
                hot_excess / 5.0,
                np.clip(z_dt * 2.0, -3.0, 3.0),
                z_heat_sp,
                z_cool_sp,
                z_damper,
                z_reheat,
                z_flow_sp,
                self.zone_area_norm,
                self.zone_ext_ratio,
                self.zone_pos_norm,
                np.full(self.n_zones, (oat_k - 295.0) / 15.0, dtype=np.float32),
                np.full(self.n_zones, cmode_now, dtype=np.float32),
                np.full(self.n_zones, cmode_soon, dtype=np.float32),
            ],
            axis=-1,
        ).astype(np.float32)

        # 2. Đặc trưng AHU: (K, 18) — Đủ 15 cảm biến AHU + 3 thống kê gom từ Zone con
        ahu_raw = np.where(
            self._ahu_field_idx >= 0,
            obs[np.maximum(0, self._ahu_field_idx)],
            0.0,
        ).astype(np.float32)

        ahu_mean_t = np.zeros(self.n_ahu, dtype=np.float32)
        ahu_max_cold = np.zeros(self.n_ahu, dtype=np.float32)
        ahu_max_hot = np.zeros(self.n_ahu, dtype=np.float32)
        np.add.at(ahu_mean_t, self.zone_to_ahu, (z_temps_k - 295.0) / 5.0)
        ahu_mean_t /= self.ahu_zone_counts
        np.maximum.at(ahu_max_cold, self.zone_to_ahu, cold_shortfall / 5.0)
        np.maximum.at(ahu_max_hot, self.zone_to_ahu, hot_excess / 5.0)

        ahu_feats = np.stack(
            [
                (ahu_raw[:, 0] - 295.0) / 10.0,  # supply_air_temperature_sensor
                (ahu_raw[:, 1] - 295.0) / 10.0,  # supply_air_temperature_setpoint
                ahu_raw[:, 2] / 2000.0,          # static_pressure_sensor
                ahu_raw[:, 3] / 2000.0,          # static_pressure_setpoint
                ahu_raw[:, 4] / 20.0,            # supply_air_flowrate_sensor
                ahu_raw[:, 5] / 20.0,            # supply_air_flowrate_setpoint
                ahu_raw[:, 6] / 15.0,            # outside_air_flowrate_sensor
                (ahu_raw[:, 7] - 295.0) / 15.0,  # outside_air_temperature_sensor
                ahu_raw[:, 8],                   # recirculation_percentage_command
                ahu_raw[:, 9] / 20.0,            # cooling_request_count
                ahu_raw[:, 10],                  # supply_fan_speed_percentage
                ahu_raw[:, 11],                  # discharge_fan_speed_percentage
                ahu_raw[:, 12],                  # supply_fan_run_command
                ahu_raw[:, 13],                  # exhaust_fan_run_command
                ahu_raw[:, 14],                  # supervisor_run_command
                ahu_mean_t,
                ahu_max_cold,
                ahu_max_hot,
            ],
            axis=-1,
        ).astype(np.float32)

        # 3. Đặc trưng Global: (64,) — Đủ 7 cảm biến HWS + 9 ngữ cảnh + 48 sóng hài thời gian
        occ = float(np.clip(self._safe_read(obs, self.occ_idx, 0.0), -1.0, 200.0)) / 100.0
        harmonics = self._safe_vec(obs, self.time_harmonic_idx, 0.0)

        header = np.array(
            [
                (self._safe_read(obs, self.hws_temp_sensor_idx, 310.0) - 330.0) / 20.0,
                (self._safe_read(obs, self.hws_temp_sp_idx, 310.0) - 330.0) / 20.0,
                self._safe_read(obs, self.hws_dp_sensor_idx, 0.0) / 20.0,
                self._safe_read(obs, self.hws_dp_sp_idx, 0.0) / 20.0,
                self._safe_read(obs, self.hws_heat_req_idx, 0.0) / 50.0,
                self._safe_read(obs, self.hws_run_status_idx, 0.0),
                self._safe_read(obs, self.hws_run_cmd_idx, 0.0),
                (oat_k - 295.0) / 15.0,
                float(np.clip(oat_delta_1h / 5.0, -3.0, 3.0)),
                cmode_now,
                cmode_soon,
                occ,
                (low_k - 295.0) / 5.0,
                (high_k - 295.0) / 5.0,
                float(self.n_ahu) / 10.0,
                float(self.n_zones) / 100.0,
            ],
            dtype=np.float32,
        )
        global_feat = np.concatenate([header, harmonics], axis=0).astype(np.float32)

        return {
            "global_feat": np.nan_to_num(global_feat, nan=0.0, posinf=3.0, neginf=-3.0),
            "ahu_feats": np.nan_to_num(ahu_feats, nan=0.0, posinf=3.0, neginf=-3.0),
            "zone_feats": np.nan_to_num(zone_feats, nan=0.0, posinf=3.0, neginf=-3.0),
            "zone_to_ahu": self.zone_to_ahu,
            "zone_edge_index": self.zone_edge_index,
        }

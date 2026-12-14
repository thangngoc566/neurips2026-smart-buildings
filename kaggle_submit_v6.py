"""File nộp bài chuẩn Kaggle v6.0 (`kaggle_submit_v6.py` — Hybrid Physics + ML v6.0 hoàn toàn độc lập offline).

Tự đóng gói đầy đủ 4 tầng mà không import các module `smart_buildings.ml` / `smart_buildings.baselines`:
1. `TeamV2Core` (v4.2) + `TeamV2ActuatorCore` (v6.0): MPC 2-Node Smith + Optimal SAT* + 5 nhóm lệnh chiến lược.
2. `OnlineThermalID`: Nhận dạng nhiệt hai thang thời gian Dual-Timescale Residual RLS theo từng phòng.
3. `OATForecasterNet` + `OnlineWeatherForecaster`: Dự báo xu hướng OAT [+1h, +3h, +6h, +12h] trong 24h trượt.
4. `HierarchicalGNN`: Mạng HeteroGNN + GRU phân cấp xuất lệnh chiến lược mỗi `--macro-steps` bước (mặc định 3 = 15p).

Tương thích tự động:
- Gắn Input Notebook `SB2026 - Team Model Training` có `hierarchical_gnn.pt` (tự nhúng cả trọng số weather) -> chạy full v6.0.
- Nếu không có checkpoint (`CHECKPOINT_PATH is None`) -> tự fallback về `TeamV2ActuatorCore` với lệnh `0` (= khớp bit-exact 100% `TeamV2 v4.2`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any

import numpy as np
from scipy import ndimage
import torch
import torch.nn as nn


def _setup_paths() -> Path:
    candidates: list[Path] = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parent)
    candidates.extend(
        [
            Path.cwd(),
            Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
            Path("/kaggle/input/neurips-2026-smart-buildings"),
        ]
    )
    if Path("/kaggle/input").exists():
        for p in Path("/kaggle/input").rglob("smart_buildings_inference_server.py"):
            candidates.append(p.parent.parent)

    for root in candidates:
        if (root / "smart_buildings").is_dir() and (root / "kaggle_evaluation").is_dir():
            for path_to_add in (root, root / "kaggle_evaluation"):
                s = str(path_to_add)
                if s not in sys.path:
                    sys.path.insert(0, s)
            return root
    raise FileNotFoundError("Không tìm thấy smart_buildings và kaggle_evaluation!")


DATA_ROOT = _setup_paths()

from smart_buildings.smart_control.simulator import building_utils  # noqa: E402
from kaggle_evaluation.smart_buildings_inference_server import (  # noqa: E402
    SmartBuildingsInferenceServer,
)

CKPT_NAME = os.getenv("SB_V6_CKPT_NAME", "hierarchical_gnn.pt")
WEATHER_CKPT_NAME = os.getenv("SB_WEATHER_CKPT_NAME", "weather_forecaster.pt")
_UNSET = object()


def _find_checkpoint(name: str, extra_rel: Path | None = None) -> Path | None:
    if not name:
        return None
    direct = Path(name)
    if direct.is_file():
        return direct
    if extra_rel is not None and extra_rel.is_file():
        return extra_rel
    if Path("/kaggle/input").exists():
        matches = sorted(Path("/kaggle/input").rglob(name))
        if matches:
            return matches[0]
    for base in (Path.cwd(), DATA_ROOT, DATA_ROOT / "checkpoints", Path("/kaggle/working")):
        cand = base / name
        if cand.is_file():
            return cand
    return None


CHECKPOINT_PATH = _find_checkpoint(CKPT_NAME)
WEATHER_PATH = _find_checkpoint(
    WEATHER_CKPT_NAME,
    extra_rel=DATA_ROOT / "smart_buildings" / "ml" / "weights" / "weather_forecaster.pt",
)


# ============================================================================
# 1. TẦNG VẬT LÝ `TeamV2Core v4.2` & `TeamV2ActuatorCore v6.0`
# ============================================================================
_AIR_CP_RHO = 1.2 * 1006.0
_WATER_KV_FACTOR = 4184.0 * 1000.0 * 0.108 / 3600.0
_T_DIS_MAX = 308.15
_TANK_CAP_J_PER_K = 4184.0 * 1000.0 * 1.5
_COOLING_COP = 3.5
_FAN_EFF = 0.9
_AHU_MAX_FLOW_M3S = 20.0


def _extract_room_geometry(building_meta_data: dict[str, Any]) -> dict[str, tuple[float, float, float]]:
    room_geom: dict[str, tuple[float, float, float]] = {}
    fp = building_meta_data.get("floor_plan")
    if fp is None:
        return room_geom
    try:
        fp_arr = np.asarray(fp)
        zm = building_meta_data.get("zone_map")
        zm_arr = np.asarray(zm) if zm is not None else fp_arr
        room_dict, _, _, _, _ = building_utils.construct_building_data_types(fp_arr, zm_arr)
        h, w = fp_arr.shape
        near_ext = fp_arr == 2
        for _ in range(3):
            dil = near_ext.copy()
            dil[1:, :] |= near_ext[:-1, :]
            dil[:-1, :] |= near_ext[1:, :]
            dil[:, 1:] |= near_ext[:, :-1]
            dil[:, :-1] |= near_ext[:, 1:]
            near_ext = dil

        for rname, coords in room_dict.items():
            arr = np.asarray(coords, dtype=np.int32)
            area = float(len(arr)) * 0.04
            rmask = np.zeros((h, w), dtype=bool)
            rmask[arr[:, 0], arr[:, 1]] = True
            ext_faces = 0
            int_faces = 0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr = np.clip(arr[:, 0] + dr, 0, h - 1)
                nc = np.clip(arr[:, 1] + dc, 0, w - 1)
                is_edge = ~rmask[nr, nc]
                is_ext_edge = is_edge & near_ext[nr, nc]
                ext_faces += int(np.sum(is_ext_edge))
                int_faces += int(np.sum(is_edge & (~is_ext_edge)))
            room_geom[rname] = (area, ext_faces * 0.20, int_faces * 0.20)
    except Exception:
        return {}
    return room_geom


@dataclass
class TeamV2Params:
    default_room_area_m2: float = 80.0
    q_alpha: float = 0.40
    occ_int_gain_w_per_m2: float = 10.0
    unocc_int_gain_w_per_m2: float = 2.0
    wake_lo_k: float = 0.018
    wake_hi_k: float = 0.010
    buf_heat_k: float = 0.12
    buf_cool_k: float = 0.06
    pre_buf_heat_k: float = 0.12
    pre_buf_cool_k: float = 0.12
    evening_taper_mins: float = 60.0
    evening_cutoff_mins: float = 5.5
    hot_no_heat_oat_k: float = 294.5
    hot_ema_no_heat_k: float = 296.5
    hot_emerg_cold_k: float = 2.50
    free_heat_margin_k: float = 0.80
    winter_econ_min_oat_k: float = 275.15
    pre_press_cool_max_pa: float = 550.0
    pre_press_heat_early_pa: float = 1400.0
    cool_press_max_pa: float = 1000.0
    holiday_detect_steps: int = 3
    preheat_max_mins: float = 60.0
    arctic_preheat_extra_mins: float = 50.0
    precool_max_mins: float = 70.0
    boiler_prewarm_lead_mins: float = 50.0
    arctic_boiler_prewarm_extra_mins: float = 30.0
    arctic_oat_k: float = 263.15
    arctic_oat_span_k: float = 15.0
    water_temp_heat_k: float = 348.0
    arctic_water_temp_extra_k: float = 2.0
    water_dp_min_bar: float = 0.25
    water_valve_safety_mult: float = 1.05
    evening_harvest_max_sec: float = 14400.0
    evening_harvest_floor_max_k: float = 324.0
    passive_cool_margin_k: float = 0.30


class TeamV2Core:
    """Bản sao khớp bit-exact 100% với `TeamV2Policy v4.2`."""

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        params: TeamV2Params | None = None,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec
        self.params = params if params is not None else TeamV2Params()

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

        room_geom = _extract_room_geometry(building_meta_data)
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
        zone_vav_flow_list: list[int] = []
        zone_damp_act_list: list[int] = []
        zone_reh_act_list: list[int] = []
        zone_to_ahu_list: list[int] = []
        zone_area_list: list[float] = []
        zone_ext_p_list: list[float] = []
        zone_int_p_list: list[float] = []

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
                zone_vav_flow_list.append(
                    self.name_to_idx.get(f"{vav_id}_supply_air_flowrate_setpoint", -1)
                )
                zone_damp_act_list.append(act_dict.get("supply_air_damper_percentage_command", -1))
                zone_reh_act_list.append(act_dict.get("reheat_valve_percentage_command", -1))
                zone_to_ahu_list.append(k)
                if room in room_geom:
                    area_m2, ext_p, int_p = room_geom[room]
                else:
                    area_m2 = float(self.params.default_room_area_m2)
                    side = math.sqrt(area_m2)
                    ext_p, int_p = side, 3.0 * side
                zone_area_list.append(area_m2)
                zone_ext_p_list.append(ext_p)
                zone_int_p_list.append(int_p)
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
        self.zone_vav_flow_idx = np.array(zone_vav_flow_list, dtype=np.int32)
        self.zone_damper_act_idx = np.array(zone_damp_act_list, dtype=np.int32)
        self.zone_reheat_act_idx = np.array(zone_reh_act_list, dtype=np.int32)
        self.zone_to_ahu = np.array(zone_to_ahu_list, dtype=np.int32)
        self.zone_area = np.array(zone_area_list, dtype=np.float64)
        self.zone_ext_p = np.array(zone_ext_p_list, dtype=np.float64)
        self.zone_int_p = np.array(zone_int_p_list, dtype=np.float64)

        self.g_air = np.maximum(150.0, 12.07 * self.zone_area)
        self.u_mass = np.maximum(150.0, 5.0 * self.zone_area + 13.5 * self.zone_int_p + 9.0 * self.zone_ext_p)
        self.g_tot = self.g_air + self.u_mass
        self.c_mass = np.maximum(5000.0, 200.0 * self.zone_area + 350.0 * self.zone_int_p + 1000.0 * self.zone_ext_p)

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

    def _q_int(self, cmode: bool) -> np.ndarray:
        p = self.params
        return (p.occ_int_gain_w_per_m2 if cmode else p.unocc_int_gain_w_per_m2) * self.zone_area

    def reset(self) -> None:
        self._ahu_active = np.zeros(self.n_ahu, dtype=bool)
        self._pre_woke = np.zeros(self.n_ahu, dtype=bool)
        self._ahu_mode = ["off"] * self.n_ahu
        self._seen_occ_today = False
        self._cmode_no_occ_steps = 0
        self._was_cmode = False
        self._min_occ_seen = 0.0
        self._last_dow = -1
        self._oat_ema: float | None = None
        self._step_idx = 0
        self._prev_tz: np.ndarray | None = None
        self._t_mass_obs: np.ndarray | None = None
        self._q_ext = np.zeros(self.n_zones, dtype=np.float64)
        self._prev1_c_air = np.zeros(self.n_zones, dtype=np.float64)
        self._prev1_t_sup = np.full(self.n_zones, 295.0, dtype=np.float64)
        self._prev1_reh_w = np.zeros(self.n_zones, dtype=np.float64)
        self._prev1_cmode = False
        self._prev2_c_air = np.zeros(self.n_zones, dtype=np.float64)
        self._prev2_t_sup = np.full(self.n_zones, 295.0, dtype=np.float64)
        self._prev2_reh_w = np.zeros(self.n_zones, dtype=np.float64)
        self._prev2_cmode = False
        self._est_reheat_w = 50000.0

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

    def _read_zone_bands(self, obs: np.ndarray, is_pre: bool) -> tuple[np.ndarray, np.ndarray]:
        lo_def, hi_def = self.comfort_temp_window
        lo = np.full(self.n_zones, lo_def, dtype=np.float64)
        hi = np.full(self.n_zones, hi_def, dtype=np.float64)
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
        lo = np.maximum(lo, lo_def)
        hi = np.minimum(hi, hi_def)
        inv = hi <= lo + 0.2
        if np.any(inv):
            lo[inv] = lo_def
            hi[inv] = hi_def
        return lo, hi

    def _full_off_action(self) -> dict[str, np.ndarray]:
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        for idx in self.temp_indices:
            continuous[idx] = 1.0
        for idx in self.recirc_indices:
            continuous[idx] = 1.0
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}

    def _set_ahu_off(self, k: int, ctrl: dict[str, Any], continuous: np.ndarray, discrete: np.ndarray) -> None:
        self._ahu_active[k] = False
        self._ahu_mode[k] = "off"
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

    def _optimize_cool_ahu(
        self,
        tz_a: np.ndarray,
        tm_a: np.ndarray,
        lo_a: np.ndarray,
        hi_a: np.ndarray,
        vf_a: np.ndarray,
        ga_a: np.ndarray,
        um_a: np.ndarray,
        gt_a: np.ndarray,
        qt_a: np.ndarray,
        t_tgt_c_a: np.ndarray,
        want_cool: np.ndarray,
        oat_k: float,
        p_cap_cool: float,
    ) -> tuple[float, float, float, np.ndarray, np.ndarray, float] | None:
        q_req = ga_a * (tz_a - t_tgt_c_a) + um_a * (tm_a - t_tgt_c_a) + qt_a
        t_min_ok = lo_a + 0.12
        q_max_safe = np.maximum(0.0, ga_a * (tz_a - t_min_ok) + um_a * (tm_a - t_min_ok) + qt_a)
        q_req = np.where(want_cool, np.clip(q_req, 0.0, q_max_safe), 0.0)
        if not np.any(q_req > 20.0):
            return None

        c_min_200 = 0.1 * vf_a * math.sqrt(200.0 / 2000.0) * _AIR_CP_RHO
        t_floor = np.minimum(lo_a + 0.15, np.maximum(lo_a + 0.04, tz_a - 0.10))
        sat_safe_z = (t_floor * (gt_a + c_min_200) - ga_a * tz_a - um_a * tm_a - qt_a) / np.maximum(1.0, c_min_200)
        sat_floor = max(
            self.sat_bounds[0],
            float(np.max(sat_safe_z[~want_cool])) if np.any(~want_cool) else self.sat_bounds[0],
        )
        sat_hi_lim = min(self.sat_bounds[1], 296.0)
        sat_hi = min(float(np.min(t_tgt_c_a[want_cool])) - 0.8, float(np.min(hi_a)) - 0.8, sat_hi_lim)
        sat_floor = float(np.clip(sat_floor, self.sat_bounds[0], max(self.sat_bounds[0], sat_hi)))

        cands = list(np.linspace(sat_floor, max(sat_floor, sat_hi), 13))
        if sat_floor < oat_k < sat_hi:
            cands.append(float(oat_k))
        c_max_200 = vf_a * math.sqrt(200.0 / 2000.0) * _AIR_CP_RHO
        sat_200 = float(np.min(t_tgt_c_a[want_cool] - q_req[want_cool] / np.maximum(1.0, c_max_200[want_cool])))
        if sat_floor < sat_200 < sat_hi:
            cands.append(sat_200)

        best_score = math.inf
        best_res: tuple[float, float, float, np.ndarray, np.ndarray, float] | None = None
        for sat in cands:
            v_req = np.where(want_cool, q_req / (_AIR_CP_RHO * np.maximum(0.8, t_tgt_c_a - sat)), 0.0)
            req_ratio = float(np.max(v_req / vf_a))
            p_pa = float(np.clip(2000.0 * (req_ratio ** 2), 200.0, p_cap_cool))
            flow_scale = math.sqrt(p_pa / 2000.0)
            d_frac = np.clip(v_req / (vf_a * flow_scale), 0.1, 1.0)
            v_unr = d_frac * vf_a * flow_scale
            v_sum = float(np.sum(v_unr))
            cap_scale = min(1.0, _AHU_MAX_FLOW_M3S / max(1e-6, v_sum))
            v_tot = v_sum * cap_scale
            t_ret_act = float(np.sum(v_unr * tz_a) / max(1e-6, v_sum))

            r_cands = [0.7]
            if oat_k < t_ret_act - 0.3:
                r_cands.append(0.0)
                r_exact = 1.0 - float(np.clip((t_ret_act - sat) / max(0.2, t_ret_act - oat_k), 0.3, 1.0))
                r_cands.append(float(np.clip(r_exact, 0.0, 0.7)))

            best_r = 0.7
            best_elec = math.inf
            best_tsup = sat
            for r in r_cands:
                t_mix = r * t_ret_act + (1.0 - r) * oat_k
                t_sup = min(t_mix, sat)
                ac_w = v_tot * _AIR_CP_RHO * max(0.0, t_mix - t_sup) / _COOLING_COP
                fan_w = v_tot * (2.0 - r) * p_pa / _FAN_EFF
                elec = ac_w + fan_w
                if elec < best_elec:
                    best_elec = elec
                    best_r = r
                    best_tsup = t_sup

            c_air_act = v_unr * cap_scale * _AIR_CP_RHO
            t_next = (ga_a * tz_a + um_a * tm_a + qt_a + c_air_act * best_tsup) / (gt_a + c_air_act)
            shortfall = float(np.sum(np.maximum(0.0, t_next[want_cool] - t_tgt_c_a[want_cool])))
            overcool = float(np.sum(np.maximum(0.0, lo_a + 0.05 - t_next)))
            score = best_elec + 50000.0 * shortfall + 80000.0 * overcool
            if score < best_score:
                best_score = score
                best_res = (sat, p_pa, best_r, d_frac, c_air_act, best_tsup)

        return best_res

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        p = self.params
        hod_float, dow, cmode_now, cmode_soon, is_occ, oat_k, t_water_k = self._decode_time_and_env(obs)
        self._oat_ema = oat_k if self._oat_ema is None else (0.99 * self._oat_ema + 0.01 * oat_k)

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
            if self._step_idx >= 2 and self._prev_tz is not None:
                q_hvac_2 = self._prev2_c_air * (self._prev2_t_sup - tz_obs) + self._prev2_reh_w
                q_ext_obs = np.clip(
                    self.g_air * (tz_obs - self._prev_tz)
                    + self.u_mass * (tz_obs - self._t_mass_obs)
                    - q_hvac_2
                    - self._q_int(self._prev2_cmode),
                    -120000.0,
                    120000.0,
                )
                self._q_ext = (1.0 - p.q_alpha) * self._q_ext + p.q_alpha * q_ext_obs
                self._t_mass_obs = (self.c_mass * self._t_mass_obs + self.u_mass * tz_obs) / (
                    self.c_mass + self.u_mass
                )

            if self._step_idx >= 1:
                t_hat = (
                    self.g_air * tz_obs
                    + self.u_mass * self._t_mass_obs
                    + self._prev1_c_air * self._prev1_t_sup
                    + self._prev1_reh_w
                    + self._q_ext
                    + self._q_int(self._prev1_cmode)
                ) / (self.g_tot + self._prev1_c_air)
                t_mass_hat = (self.c_mass * self._t_mass_obs + self.u_mass * t_hat) / (
                    self.c_mass + self.u_mass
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
        max_pre_window = max(eff_preheat_max, p.precool_max_mins)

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
            return self._full_off_action()

        is_pre = op_mode == "PRE_CONDITION"
        lo_z, hi_z = self._read_zone_bands(obs, is_pre=is_pre)
        q_tot_now = self._q_ext + self._q_int(cmode_now)
        t_coast = (self.g_air * t_hat + self.u_mass * t_mass_hat + q_tot_now) / self.g_tot if self.n_zones > 0 else t_hat

        eve_taper = float(np.clip((rem_mins - 5.0) / max(1.0, p.evening_taper_mins), 0.0, 1.0)) if cmode_now else 1.0
        wake_lo = p.wake_lo_k * (0.25 + 0.75 * eve_taper)
        wake_hi = p.wake_hi_k * (0.25 + 0.75 * eve_taper)
        buf_h = p.buf_heat_k * (0.10 + 0.90 * eve_taper)
        buf_c = p.buf_cool_k * (0.10 + 0.90 * eve_taper)

        if is_pre:
            t_tgt_h = lo_z + p.pre_buf_heat_k + 0.08 * arctic_w
            t_tgt_c = hi_z - p.pre_buf_cool_k
        else:
            t_tgt_h = np.minimum(lo_z + buf_h, hi_z - 0.25)
            t_tgt_c = np.maximum(hi_z - buf_c, lo_z + 0.25)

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

        for k, ctrl in enumerate(self.ahus):
            z_idxs = ctrl["zone_indices"]
            if len(z_idxs) == 0:
                self._set_ahu_off(k, ctrl, continuous, discrete)
                continue

            tz_a = t_hat[z_idxs]
            tm_a = t_mass_hat[z_idxs]
            tc_a = t_coast[z_idxs]
            lo_a = lo_z[z_idxs]
            hi_a = hi_z[z_idxs]
            vf_a = vav_max_flow[z_idxs]
            ga_a = self.g_air[z_idxs]
            um_a = self.u_mass[z_idxs]
            gt_a = self.g_tot[z_idxs]
            cm_a = self.c_mass[z_idxs]
            qt_a = q_tot_now[z_idxs]

            t_ret = float(np.mean(tz_a))
            raw_cold_a = float(np.max(np.maximum(0.0, lo_a - tz_a)))
            need_h_wake = (not hot_no_heat or raw_cold_a >= p.hot_emerg_cold_k) and (
                float(np.max(np.maximum(0.0, lo_a + wake_lo - tc_a))) > 0.0
            )
            need_c_wake = float(np.max(np.maximum(0.0, tc_a - (hi_a - wake_hi)))) > 0.0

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
                    np.minimum(p.precool_max_mins, steps_c_z * 5.0 * 1.12 + 5.0),
                    0.0,
                )
                need_c_mins = float(np.max(need_c_mins_z)) if max_dc > 0.1 else 0.0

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
                ahu_on = bool(need_h_wake or need_c_wake)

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
                p_cap_cool = min(self.press_bounds[1], p.pre_press_cool_max_pa if is_pre else p.cool_press_max_pa)
                cool_plan = self._optimize_cool_ahu(
                    tz_a, tm_a, lo_a, hi_a, vf_a, ga_a, um_a, gt_a, qt_a,
                    t_tgt_c[z_idxs], want_cool, oat_k, p_cap_cool,
                )
                if cool_plan is None:
                    self._set_ahu_off(k, ctrl, continuous, discrete)
                    continue

                target_sat, p_pa, recirc_cmd, d_frac, c_air_act, t_sup_act = cool_plan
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
            if cmode_now:
                rem_sec = max(0.0, (float(self.evening_start_hour) - hod_float) * 3600.0)
                t_w_need = worst_tsup_reh + max_q_reh_zone / max(1.0, c_w_max) * 1.05
                harvest_floor = min(
                    p.evening_harvest_floor_max_k,
                    max(self.water_temp_bounds[0] + 3.0, t_w_need + 2.0),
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

        return {
            "continuous_action": np.clip(continuous, -1.0, 1.0).astype(np.float32),
            "discrete_action": np.clip(discrete, 0, 1).astype(np.int32),
        }


def decode_strategic_action(
    ahu_cmd: np.ndarray | None,
    global_cmd: np.ndarray | None,
    n_ahu: int,
) -> dict[str, np.ndarray | float]:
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


class TeamV2ActuatorCore(TeamV2Core):
    """Tầng chấp hành v6.0 khớp bit-exact với `TeamV2Actuator`."""

    def reset(self) -> None:
        super().reset()
        self._ahu_duty_ema = np.zeros(self.n_ahu, dtype=np.float64)
        self._dfloor_ema = np.zeros(self.n_ahu, dtype=np.float64)
        self._prev1_oat_k = 293.0
        self._prev2_oat_k = 293.0
        self._last_info: dict[str, Any] = {}

    def get_rls_inputs(self, obs: np.ndarray) -> dict[str, Any]:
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

    def _update_telemetry_emas(self, act: dict[str, np.ndarray], info: dict[str, Any], oat_k: float) -> None:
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


# ============================================================================
# 2. TẦNG ML: ONLINE THERMAL ID, WEATHER FORECASTER, GRAPH + HIERARCHICAL GNN
# ============================================================================
class OnlineThermalID:
    def __init__(
        self,
        zone_area: np.ndarray,
        zone_ext_p: np.ndarray,
        g_air: np.ndarray,
        u_mass_nom: np.ndarray,
        occ_int_w_per_m2: float = 10.0,
        unocc_int_w_per_m2: float = 2.0,
        forgetting_factor: float = 0.992,
        prior_leak: float = 0.002,
        res_alpha: float = 0.40,
    ) -> None:
        self.zone_area = np.asarray(zone_area, dtype=np.float64)
        self.zone_ext_p = np.asarray(zone_ext_p, dtype=np.float64)
        self.g_air = np.asarray(g_air, dtype=np.float64)
        self.u_mass_nom = np.asarray(u_mass_nom, dtype=np.float64)
        self.n_zones = int(len(self.zone_area))
        self.occ_int_w_per_m2 = float(occ_int_w_per_m2)
        self.unocc_int_w_per_m2 = float(unocc_int_w_per_m2)
        self.lam = float(forgetting_factor)
        self.prior_leak = float(prior_leak)
        self.res_alpha = float(res_alpha)

        self.power_scale = np.maximum(1000.0, 100.0 * self.zone_area)
        u_ext_0 = np.maximum(10.0, 9.0 * self.zone_ext_p)
        q_occ_delta_0 = (self.occ_int_w_per_m2 - self.unocc_int_w_per_m2) * self.zone_area
        q_base_0 = self.unocc_int_w_per_m2 * self.zone_area

        if self.n_zones > 0:
            self.theta_0 = np.stack(
                [
                    20.0 * u_ext_0 / self.power_scale,
                    2.0 * self.u_mass_nom / self.power_scale,
                    q_occ_delta_0 / self.power_scale,
                    q_base_0 / self.power_scale,
                ],
                axis=-1,
            ).astype(np.float64)
            p_diag = np.array([0.50, 0.25, 0.20, 0.20], dtype=np.float64)
            self.P_0 = np.broadcast_to(np.diag(p_diag), (self.n_zones, 4, 4)).copy()
        else:
            self.theta_0 = np.zeros((0, 4), dtype=np.float64)
            self.P_0 = np.zeros((0, 4, 4), dtype=np.float64)

        self.reset()

    def reset(self) -> None:
        self.theta = self.theta_0.copy()
        self.P = self.P_0.copy()
        self.q_res = np.zeros(self.n_zones, dtype=np.float64)
        self.n_updates = 0
        self.last_pred_err_k = np.zeros(self.n_zones, dtype=np.float64)
        self.ema_abs_err_k = np.zeros(self.n_zones, dtype=np.float64)

    def confidence(self) -> float:
        return float(np.clip((self.n_updates - 8) / 48.0, 0.0, 1.0))

    def _q_int_nom(self, cmode: bool) -> np.ndarray:
        return (self.occ_int_w_per_m2 if cmode else self.unocc_int_w_per_m2) * self.zone_area

    def _physical_params(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.n_zones == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty, empty
        u_ext = np.clip(self.theta[:, 0] * self.power_scale / 20.0, 0.0, 40.0 * self.zone_ext_p + 200.0)
        u_mass = np.clip(self.theta[:, 1] * self.power_scale / 2.0, 0.25 * self.u_mass_nom, 3.0 * self.u_mass_nom)
        q_delta_nom = (self.occ_int_w_per_m2 - self.unocc_int_w_per_m2) * self.zone_area
        q_occ_delta = np.clip(self.theta[:, 2] * self.power_scale, -0.5 * q_delta_nom, 3.0 * q_delta_nom + 500.0)
        q_base = np.clip(self.theta[:, 3] * self.power_scale, -80.0 * self.zone_area - 500.0, 80.0 * self.zone_area + 500.0)
        return u_ext, u_mass, q_occ_delta, q_base

    def predict_next_temp(
        self,
        prev_tz: np.ndarray,
        t_mass_prev: np.ndarray,
        oat_k: float,
        c_air: np.ndarray,
        t_sup: np.ndarray,
        reh_w: np.ndarray,
        cmode: bool,
    ) -> np.ndarray:
        if self.n_zones == 0:
            return np.empty(0, dtype=np.float64)
        u_ext, _, _, _ = self._physical_params()
        q_ext_dual_pre = np.clip(u_ext * (oat_k - prev_tz) + self.q_res, -120000.0, 120000.0)
        return (
            self.g_air * prev_tz
            + self.u_mass_nom * t_mass_prev
            + c_air * t_sup
            + reh_w
            + q_ext_dual_pre
            + self._q_int_nom(cmode)
        ) / (self.g_air + self.u_mass_nom + c_air)

    def update(self, rls_inputs: dict[str, Any]) -> float | None:
        step_idx = int(rls_inputs["step_idx"])
        prev_tz = rls_inputs["prev_tz"]
        t_mass_obs = rls_inputs["t_mass_obs"]
        if step_idx < 2 or prev_tz is None or t_mass_obs is None or self.n_zones == 0:
            return None

        tz_obs = np.asarray(rls_inputs["tz_obs"], dtype=np.float64)
        prev_tz_arr = np.asarray(prev_tz, dtype=np.float64)
        t_mass_arr = np.asarray(t_mass_obs, dtype=np.float64)
        oat_prev2 = float(rls_inputs["oat_k_prev2"])
        c_air_2 = np.asarray(rls_inputs["prev2_c_air"], dtype=np.float64)
        t_sup_2 = np.asarray(rls_inputs["prev2_t_sup"], dtype=np.float64)
        reh_w_2 = np.asarray(rls_inputs["prev2_reh_w"], dtype=np.float64)
        cmode_2 = bool(rls_inputs["prev2_cmode"])

        t_pred_pre = self.predict_next_temp(prev_tz_arr, t_mass_arr, oat_prev2, c_air_2, t_sup_2, reh_w_2, cmode_2)
        pred_err = tz_obs - t_pred_pre
        self.last_pred_err_k = pred_err
        self.ema_abs_err_k = 0.90 * self.ema_abs_err_k + 0.10 * np.abs(pred_err)
        mean_abs_err = float(np.mean(np.abs(pred_err)))

        q_hvac_2 = c_air_2 * (t_sup_2 - tz_obs) + reh_w_2
        y_raw = np.clip(self.g_air * (tz_obs - prev_tz_arr) - q_hvac_2, -120000.0, 120000.0)
        y_tilde = y_raw / self.power_scale

        x0 = np.clip((oat_prev2 - prev_tz_arr) / 20.0, -4.0, 4.0)
        x1 = np.clip((t_mass_arr - prev_tz_arr) / 2.0, -4.0, 4.0)
        x2 = np.full(self.n_zones, 1.0 if cmode_2 else 0.0, dtype=np.float64)
        x3 = np.ones(self.n_zones, dtype=np.float64)
        x = np.stack([x0, x1, x2, x3], axis=-1)

        y_hat = np.einsum("zi,zi->z", x, self.theta)
        err_w = np.clip(y_tilde - y_hat, -10.0, 10.0)

        px = np.einsum("zij,zj->zi", self.P, x)
        denom = self.lam + np.einsum("zi,zi->z", x, px)
        k_gain = px / np.maximum(1e-6, denom)[:, None]

        self.theta = self.theta + k_gain * err_w[:, None]
        self.P = (self.P - np.einsum("zi,zj->zij", k_gain, px)) / self.lam

        leak = self.prior_leak
        self.theta = (1.0 - 0.5 * leak) * self.theta + (0.5 * leak) * self.theta_0
        self.P = (1.0 - leak) * self.P + leak * self.P_0
        self.P = 0.5 * (self.P + self.P.swapaxes(-1, -2))

        self.theta[:, 0] = np.clip(self.theta[:, 0], 0.0, 20.0 * (40.0 * self.zone_ext_p + 200.0) / self.power_scale)
        self.theta[:, 1] = np.clip(
            self.theta[:, 1],
            2.0 * (0.25 * self.u_mass_nom) / self.power_scale,
            2.0 * (3.0 * self.u_mass_nom) / self.power_scale,
        )
        q_d_lim = np.maximum(500.0, 3.0 * (self.occ_int_w_per_m2 - self.unocc_int_w_per_m2) * self.zone_area)
        self.theta[:, 2] = np.clip(self.theta[:, 2], -0.5 * q_d_lim / self.power_scale, q_d_lim / self.power_scale)
        q_b_lim = 80.0 * self.zone_area + 500.0
        self.theta[:, 3] = np.clip(self.theta[:, 3], -q_b_lim / self.power_scale, q_b_lim / self.power_scale)

        u_ext_new, _, _, _ = self._physical_params()
        q_ext_obs = np.clip(
            self.g_air * (tz_obs - prev_tz_arr)
            + self.u_mass_nom * (tz_obs - t_mass_arr)
            - q_hvac_2
            - self._q_int_nom(cmode_2),
            -120000.0,
            120000.0,
        )
        q_res_obs = q_ext_obs - u_ext_new * (oat_prev2 - prev_tz_arr)
        if self.n_updates == 0:
            self.q_res = q_res_obs.copy()
        else:
            self.q_res = (1.0 - self.res_alpha) * self.q_res + self.res_alpha * q_res_obs

        self.n_updates += 1
        return mean_abs_err

    def estimate_q_ext_only(self, tz_obs: np.ndarray, oat_k: float, cmode_now: bool = False) -> np.ndarray:
        del cmode_now
        if self.n_zones == 0:
            return np.empty(0, dtype=np.float64)
        u_ext, _, _, _ = self._physical_params()
        return np.clip(u_ext * (float(oat_k) - tz_obs) + self.q_res, -120000.0, 120000.0)

    def get_thermal_override(
        self,
        tz_obs: np.ndarray,
        oat_k: float,
        static_q_ext: np.ndarray,
        cmode_now: bool = False,
        blend_max: float = 0.50,
    ) -> dict[str, np.ndarray]:
        w = float(blend_max) * self.confidence()
        if w <= 1e-6 or self.n_zones == 0:
            return {"q_ext": np.asarray(static_q_ext, dtype=np.float64), "u_mass": self.u_mass_nom.copy()}
        q_ext_dual = self.estimate_q_ext_only(np.asarray(tz_obs, dtype=np.float64), float(oat_k), bool(cmode_now))
        return {
            "q_ext": (1.0 - w) * np.asarray(static_q_ext, dtype=np.float64) + w * q_ext_dual,
            "u_mass": self.u_mass_nom.copy(),
        }

    def get_zone_features(self, tz_obs: np.ndarray, oat_k: float, cmode_now: bool = False) -> np.ndarray:
        if self.n_zones == 0:
            return np.zeros((0, 4), dtype=np.float32)
        u_ext, u_mass_rls, _, _ = self._physical_params()
        q_ext_dual = self.estimate_q_ext_only(np.asarray(tz_obs, dtype=np.float64), float(oat_k), bool(cmode_now))
        area = np.maximum(1.0, self.zone_area)
        conf = float(self.confidence())
        feats = np.stack(
            [
                np.clip((u_ext / area) / 5.0, -3.0, 3.0),
                np.clip((u_mass_rls / np.maximum(1.0, self.u_mass_nom)) - 1.0, -3.0, 3.0),
                np.clip((q_ext_dual / area) / 50.0, -3.0, 3.0),
                np.full(self.n_zones, conf, dtype=np.float64),
            ],
            axis=-1,
        ).astype(np.float32)
        return np.nan_to_num(feats, nan=0.0, posinf=3.0, neginf=-3.0)


class OATForecasterNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(16, 16, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.head = nn.Sequential(
            nn.Linear(72, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lags = x[:, :24].unsqueeze(1)
        c_feat = self.conv(lags).flatten(1)
        recent = torch.stack([-lags[:, 0, -3], -lags[:, 0, -6], -lags[:, 0, 0]], dim=-1)
        ctx = torch.cat([x[:, 24:29], recent], dim=-1)
        return self.head(torch.cat([c_feat, ctx], dim=-1))


class OnlineWeatherForecaster:
    def __init__(self, weights_path: Path | str | None = None, state_dict: dict[str, Any] | None = None) -> None:
        self.model: OATForecasterNet | None = None
        if state_dict is not None:
            net = OATForecasterNet()
            net.load_state_dict(state_dict, strict=True)
            net.eval()
            self.model = net
        elif weights_path is not None and Path(weights_path).is_file():
            payload = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
            sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
            net = OATForecasterNet()
            net.load_state_dict(sd, strict=True)
            net.eval()
            self.model = net
        self.reset()

    def reset(self) -> None:
        self._oat_ring: deque[float] = deque(maxlen=289)
        self._last_pred_k = np.zeros(4, dtype=np.float32)

    def update_and_predict(self, oat_k: float, hod_float: float) -> np.ndarray:
        self._oat_ring.append(float(oat_k))
        if self.model is None:
            self._last_pred_k[:] = 0.0
            return self._last_pred_k.copy()

        n_hist = len(self._oat_ring)
        lags = np.empty(24, dtype=np.float32)
        for i in range(24):
            idx = max(0, n_hist - 1 - 12 * (24 - i))
            lags[i] = (float(self._oat_ring[idx]) - float(oat_k)) / 10.0

        ang1 = 2.0 * np.pi * float(hod_float) / 24.0
        ang2 = 2.0 * ang1
        x_np = np.empty(29, dtype=np.float32)
        x_np[:24] = lags
        x_np[24] = (float(oat_k) - 290.0) / 20.0
        x_np[25] = np.sin(ang1)
        x_np[26] = np.cos(ang1)
        x_np[27] = np.sin(ang2)
        x_np[28] = np.cos(ang2)

        with torch.inference_mode():
            pred = self.model(torch.from_numpy(x_np).unsqueeze(0)).squeeze(0).numpy()
        self._last_pred_k = np.clip(pred * 10.0, -25.0, 25.0).astype(np.float32)
        return self._last_pred_k.copy()


GLOBAL_DIM = 64
AHU_DIM = 18
ZONE_DIM = 16
H_GLOBAL_DIM = GLOBAL_DIM + 14  # 78
H_AHU_DIM = AHU_DIM + 6         # 24
H_ZONE_DIM = ZONE_DIM + 4       # 20
H_CRITIC_RAW_DIM = H_GLOBAL_DIM + H_AHU_DIM * 2 + H_ZONE_DIM * 2  # 166

WEEKDAY_PRICE_BY_HOUR: tuple[float, ...] = (
    16.0, 16.0, 16.0, 16.0, 16.0, 16.0,
    18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
    20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
    16.0, 16.0, 16.0, 16.0, 16.0,
)
CARBON_EMISSION_BY_HOUR: tuple[float, ...] = (
    88.19666493, 87.79190866, 87.87607686, 87.83054163, 88.00279618, 88.19648183,
    89.70663283, 93.97947901, 98.85868291, 100.7853521, 101.3866866, 101.7795612,
    102.5919168, 103.4403736, 104.1380294, 104.7359292, 102.0714466, 97.04226176,
    93.57895651, 92.46355045, 91.72914657, 90.69209747, 89.76552213, 88.99950995,
)


def _tou_price_and_carbon(dow: int, hod_float: float, lead_hours: float = 0.0) -> tuple[float, float]:
    total_h = float(hod_float) + float(lead_hours)
    day_shift = int(total_h // 24.0)
    h_idx = int(total_h) % 24
    eff_dow = (int(dow) + day_shift) % 7
    price = WEEKDAY_PRICE_BY_HOUR[h_idx] if eff_dow < 5 else 16.0
    carbon = CARBON_EMISSION_BY_HOUR[h_idx]
    return float(price), float(carbon)


class BuildingGraphExtractorCore:
    """Bản sao khớp bit-exact 100% với `BuildingGraphExtractor`."""

    def __init__(self, building_meta_data: dict[str, Any]):
        self.meta = building_meta_data
        self.field_names: list[str] = list(building_meta_data["observation_field_names"])
        self.name_to_idx: dict[str, int] = {name: i for i, name in enumerate(self.field_names)}
        self.comfort_window = tuple(building_meta_data["comfort_temp_window"])
        self.eco_window = tuple(building_meta_data["eco_temp_window"])

        norm = building_meta_data["observation_normalization_metadata"]
        self.zone_t_mean = float(norm["zone_air_temperature_sensor"]["sample_mean"])
        self.zone_t_std = float(norm["zone_air_temperature_sensor"]["sample_std"])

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
        self.time_harmonic_idx = np.array([self.name_to_idx.get(fn, -1) for fn in time_fields], dtype=np.int32)

        raw_temp_idx = list(building_meta_data["temp_indices"])
        ahu_assignments = building_meta_data["ahu_zone_assignments"]
        ahu_ids = sorted(ahu_assignments.keys(), key=self._num_suffix)
        self.n_ahu = min(len(raw_temp_idx), len(ahu_ids))
        self.ahu_ids = ahu_ids[: self.n_ahu]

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

        zone_room_names: list[str] = []
        z_temp_idx: list[int] = []
        z_heat_sp_idx: list[int] = []
        z_cool_sp_idx: list[int] = []
        z_damper_obs: list[int] = []
        z_reheat_obs: list[int] = []
        z_flow_sp_obs: list[int] = []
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
                zone_room_names.append(room)
                z_temp_idx.append(self.name_to_idx[t_field])
                z_heat_sp_idx.append(self.name_to_idx.get(f"{vav_id}_zone_air_heating_temperature_setpoint_sensor", -1))
                z_cool_sp_idx.append(self.name_to_idx.get(f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor", -1))
                z_damper_obs.append(self.name_to_idx.get(f"{vav_id}_supply_air_damper_percentage_command", -1))
                z_reheat_obs.append(self.name_to_idx.get(f"{vav_id}_reheat_valve_percentage_command", -1))
                z_flow_sp_obs.append(self.name_to_idx.get(f"{vav_id}_supply_air_flowrate_setpoint", -1))
                z_to_ahu.append(k)

        self.n_zones = len(z_temp_idx)
        self.zone_temp_obs_idx = np.array(z_temp_idx, dtype=np.int32)
        self.zone_heat_sp_idx = np.array(z_heat_sp_idx, dtype=np.int32)
        self.zone_cool_sp_idx = np.array(z_cool_sp_idx, dtype=np.int32)
        self.zone_damper_obs_idx = np.array(z_damper_obs, dtype=np.int32)
        self.zone_reheat_obs_idx = np.array(z_reheat_obs, dtype=np.int32)
        self.zone_flow_sp_idx = np.array(z_flow_sp_obs, dtype=np.int32)
        self.zone_to_ahu = np.array(z_to_ahu, dtype=np.int64)
        self.ahu_zone_counts = np.maximum(1.0, np.bincount(self.zone_to_ahu, minlength=self.n_ahu).astype(np.float32))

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
        self.reset_state()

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
            room_dict, ext_walls, _, ext_space, _ = building_utils.construct_building_data_types(fp_arr, zm_arr)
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
            area_m2 = float(len(coords)) * 0.04
            area_norm[z_idx] = min(3.0, area_m2 / 50.0)
            ext_touch = float(ext_wall_dilated[rows, cols].sum())
            perim_ref = max(1.0, 4.0 * math.sqrt(float(len(coords))))
            ext_ratio[z_idx] = min(2.0, ext_touch / perim_ref)
            pos_norm[z_idx] = float(rows.mean()) / max(1.0, float(h_grid))

        edge_set: set[tuple[int, int]] = set()
        for shift in (1, 2, 3, 4):
            if shift < w_grid:
                u, v = zone_grid[:, :-shift], zone_grid[:, shift:]
                mid = ~ext_space_mask[:, shift // 2 : w_grid - (shift - shift // 2)]
                mask = (u >= 0) & (v >= 0) & (u != v) & mid
                if np.any(mask):
                    pairs = np.stack([u[mask], v[mask]], axis=-1)
                    for a, b in np.unique(pairs, axis=0):
                        edge_set.add((int(a), int(b)))
                        edge_set.add((int(b), int(a)))
            if shift < h_grid:
                u, v = zone_grid[:-shift, :], zone_grid[shift:, :]
                mid = ~ext_space_mask[shift // 2 : h_grid - (shift - shift // 2), :]
                mask = (u >= 0) & (v >= 0) & (u != v) & mid
                if np.any(mask):
                    pairs = np.stack([u[mask], v[mask]], axis=-1)
                    for a, b in np.unique(pairs, axis=0):
                        edge_set.add((int(a), int(b)))
                        edge_set.add((int(b), int(a)))
        if not edge_set:
            return area_norm, ext_ratio, pos_norm, empty_edges
        return area_norm, ext_ratio, pos_norm, np.array(sorted(edge_set), dtype=np.int64).T

    def _safe_read(self, obs: np.ndarray, idx: int, default: float = 0.0) -> float:
        return float(obs[idx]) if idx >= 0 else default

    def _safe_vec(self, obs: np.ndarray, idx_arr: np.ndarray, default: float = 0.0) -> np.ndarray:
        return np.where(idx_arr >= 0, obs[np.maximum(0, idx_arr)], default).astype(np.float32)

    def reset_state(self) -> None:
        self._prev_zone_temps: np.ndarray | None = None
        self._oat_history: deque[float] = deque(maxlen=13)

    def extract(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        cmode_now = self._safe_read(obs, self.cmode_now_idx, 0.0)
        cmode_soon = self._safe_read(obs, self.cmode_soon_idx, 0.0)
        low_k, high_k = self.comfort_window if (cmode_now > 0.5 or cmode_soon > 0.5) else self.eco_window

        oat_idx0 = int(self._ahu_field_idx[0, 7]) if self.n_ahu > 0 else -1
        oat_k = self._safe_read(obs, oat_idx0, 293.0)
        self._oat_history.append(oat_k)
        oat_delta_1h = oat_k - self._oat_history[0]

        z_temps_k = obs[self.zone_temp_obs_idx] * self.zone_t_std + self.zone_t_mean
        z_dt = np.zeros_like(z_temps_k) if self._prev_zone_temps is None else (z_temps_k - self._prev_zone_temps)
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

        ahu_raw = np.where(self._ahu_field_idx >= 0, obs[np.maximum(0, self._ahu_field_idx)], 0.0).astype(np.float32)
        ahu_mean_t = np.zeros(self.n_ahu, dtype=np.float32)
        ahu_max_cold = np.zeros(self.n_ahu, dtype=np.float32)
        ahu_max_hot = np.zeros(self.n_ahu, dtype=np.float32)
        np.add.at(ahu_mean_t, self.zone_to_ahu, (z_temps_k - 295.0) / 5.0)
        ahu_mean_t /= self.ahu_zone_counts
        np.maximum.at(ahu_max_cold, self.zone_to_ahu, cold_shortfall / 5.0)
        np.maximum.at(ahu_max_hot, self.zone_to_ahu, hot_excess / 5.0)

        ahu_feats = np.stack(
            [
                (ahu_raw[:, 0] - 295.0) / 10.0,
                (ahu_raw[:, 1] - 295.0) / 10.0,
                ahu_raw[:, 2] / 2000.0,
                ahu_raw[:, 3] / 2000.0,
                ahu_raw[:, 4] / 20.0,
                ahu_raw[:, 5] / 20.0,
                ahu_raw[:, 6] / 15.0,
                (ahu_raw[:, 7] - 295.0) / 15.0,
                ahu_raw[:, 8],
                ahu_raw[:, 9] / 20.0,
                ahu_raw[:, 10],
                ahu_raw[:, 11],
                ahu_raw[:, 12],
                ahu_raw[:, 13],
                ahu_raw[:, 14],
                ahu_mean_t,
                ahu_max_cold,
                ahu_max_hot,
            ],
            axis=-1,
        ).astype(np.float32)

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


class HierarchicalFeatureAugmenterCore:
    def __init__(
        self,
        building_meta_data: dict[str, Any],
        actuator: TeamV2ActuatorCore,
        weather_weights_path: Path | str | None = WEATHER_PATH,
        weather_state_dict: dict[str, Any] | None = None,
    ) -> None:
        self.base_extractor = BuildingGraphExtractorCore(building_meta_data)
        self.rls = OnlineThermalID(
            zone_area=actuator.zone_area,
            zone_ext_p=actuator.zone_ext_p,
            g_air=actuator.g_air,
            u_mass_nom=actuator.u_mass,
            occ_int_w_per_m2=actuator.params.occ_int_gain_w_per_m2,
            unocc_int_w_per_m2=actuator.params.unocc_int_gain_w_per_m2,
        )
        self.weather = OnlineWeatherForecaster(
            weights_path=weather_weights_path,
            state_dict=weather_state_dict,
        )
        self.n_ahu = self.base_extractor.n_ahu
        self.n_zones = self.base_extractor.n_zones
        self.lo_def, self.hi_def = actuator.comfort_temp_window

    def reset(self) -> None:
        self.base_extractor.reset_state()
        self.rls.reset()
        self.weather.reset()

    def extract(self, obs: np.ndarray, actuator: TeamV2ActuatorCore) -> dict[str, Any]:
        rls_in = actuator.get_rls_inputs(obs)
        self.rls.update(rls_in)
        ctx = actuator.get_feature_context(obs)
        oat_k = float(ctx["oat_k"])
        hod_float = float(ctx["hod_float"])
        dow = int(ctx["dow"])
        cmode_now = bool(ctx["cmode_now"])
        d_oat_forecast = self.weather.update_and_predict(oat_k, hod_float)

        base_g = self.base_extractor.extract(obs)
        tz_obs = rls_in["tz_obs"]
        z_rls = self.rls.get_zone_features(tz_obs, oat_k, cmode_now=cmode_now)
        zone_feats = np.concatenate([base_g["zone_feats"], z_rls], axis=-1).astype(np.float32)

        ahu_duty = np.asarray(ctx["ahu_duty_ema"], dtype=np.float32)
        dfloor = np.asarray(ctx["dfloor_ema"], dtype=np.float32)
        ahu_extra = np.zeros((self.n_ahu, 6), dtype=np.float32)
        if self.n_ahu > 0:
            ahu_extra[:, 0] = ahu_duty[: self.n_ahu]
            ahu_extra[:, 1] = dfloor[: self.n_ahu]
            z2a = self.base_extractor.zone_to_ahu
            damper_obs = base_g["zone_feats"][:, 7]
            can_free_z = (
                (tz_obs > oat_k + 1.5) & (tz_obs > self.lo_def + 0.50)
                if self.n_zones > 0
                else np.zeros(0, dtype=bool)
            )
            at_floor_z = damper_obs <= -0.75
            for k in range(self.n_ahu):
                m = z2a == k
                if np.any(m):
                    ahu_extra[k, 2] = float(np.mean(at_floor_z[m]))
                    ahu_extra[k, 3] = float(np.mean(can_free_z[m]))
                    ahu_extra[k, 4] = float(np.mean(z_rls[m, 0]))
                    ahu_extra[k, 5] = float(np.mean(z_rls[m, 2]))
        ahu_feats = np.concatenate([base_g["ahu_feats"], ahu_extra], axis=-1).astype(np.float32)

        p0, c0 = _tou_price_and_carbon(dow, hod_float, 0.0)
        p1, _ = _tou_price_and_carbon(dow, hod_float, 1.0)
        p3, c3 = _tou_price_and_carbon(dow, hod_float, 3.0)
        p6, _ = _tou_price_and_carbon(dow, hod_float, 6.0)

        global_extra = np.array(
            [
                float(np.clip(d_oat_forecast[0] / 10.0, -2.5, 2.5)),
                float(np.clip(d_oat_forecast[1] / 10.0, -2.5, 2.5)),
                float(np.clip(d_oat_forecast[2] / 10.0, -2.5, 2.5)),
                float(np.clip(d_oat_forecast[3] / 10.0, -2.5, 2.5)),
                (p0 - 18.0) / 4.0,
                (p1 - 18.0) / 4.0,
                (p3 - 18.0) / 4.0,
                (p6 - 18.0) / 4.0,
                (c0 - 95.0) / 10.0,
                (c3 - 95.0) / 10.0,
                float(np.mean(ahu_duty)) if len(ahu_duty) > 0 else 0.0,
                float(np.mean(dfloor)) if len(dfloor) > 0 else 0.0,
                float(np.clip((self.hi_def - 1.5 - oat_k) / 10.0, -2.0, 2.0)),
                self.rls.confidence(),
            ],
            dtype=np.float32,
        )
        global_feat = np.concatenate([base_g["global_feat"], global_extra], axis=0).astype(np.float32)

        thermal_override = self.rls.get_thermal_override(
            tz_obs=tz_obs,
            oat_k=oat_k,
            static_q_ext=actuator._q_ext,
            cmode_now=cmode_now,
            blend_max=0.50,
        )

        return {
            "global_feat": np.nan_to_num(global_feat, nan=0.0, posinf=3.0, neginf=-3.0),
            "ahu_feats": np.nan_to_num(ahu_feats, nan=0.0, posinf=3.0, neginf=-3.0),
            "zone_feats": np.nan_to_num(zone_feats, nan=0.0, posinf=3.0, neginf=-3.0),
            "zone_to_ahu": base_g["zone_to_ahu"],
            "zone_edge_index": base_g["zone_edge_index"],
            "thermal_override": thermal_override,
        }


def _mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class HierarchicalGNN(nn.Module):
    def __init__(self, hidden_dim: int = 96) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)

        self.global_enc = nn.Sequential(
            nn.Linear(H_GLOBAL_DIM, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.ahu_enc = nn.Sequential(
            nn.Linear(H_AHU_DIM, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.zone_enc = nn.Sequential(
            nn.Linear(H_ZONE_DIM, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )

        self.z2z_msg = _mlp(self.hidden_dim * 2, self.hidden_dim, self.hidden_dim)
        self.z2z_norm = nn.LayerNorm(self.hidden_dim)

        self.zone_to_ahu_msg = _mlp(self.hidden_dim, self.hidden_dim, self.hidden_dim)
        self.ahu_spatial_upd = _mlp(self.hidden_dim * 4, self.hidden_dim, self.hidden_dim)
        self.global_spatial_upd = _mlp(self.hidden_dim * 3, self.hidden_dim, self.hidden_dim)

        self.global_gru = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.ahu_gru = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.gru_gate_g = nn.Parameter(torch.zeros(1))
        self.gru_gate_a = nn.Parameter(torch.zeros(1))
        self.global_post_norm = nn.LayerNorm(self.hidden_dim)
        self.ahu_post_norm = nn.LayerNorm(self.hidden_dim)

        self.ahu_strat_head = _mlp(self.hidden_dim, self.hidden_dim, 3)
        self.global_strat_head = _mlp(self.hidden_dim, self.hidden_dim, 2)
        for head in (self.ahu_strat_head, self.global_strat_head):
            last_linear = head[-1]
            assert isinstance(last_linear, nn.Linear)
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)

        self.ahu_log_std = nn.Parameter(torch.full((3,), -1.2))
        self.global_log_std = nn.Parameter(torch.full((2,), -1.2))

        critic_in_dim = H_CRITIC_RAW_DIM + self.hidden_dim * 3
        self.value_head = nn.Sequential(
            nn.Linear(critic_in_dim, self.hidden_dim * 2),
            nn.LayerNorm(self.hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    @staticmethod
    def raw_to_cmd(raw: torch.Tensor) -> torch.Tensor:
        return torch.tanh(0.6 * raw)

    def init_hidden(
        self, n_ahu: int, device: torch.device | str = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros((1, self.hidden_dim), dtype=torch.float32, device=device),
            torch.zeros((n_ahu, self.hidden_dim), dtype=torch.float32, device=device),
        )

    def forward(
        self,
        global_feat: torch.Tensor,
        ahu_feats: torch.Tensor,
        zone_feats: torch.Tensor,
        zone_to_ahu: torch.Tensor,
        zone_edge_index: torch.Tensor,
        h_global_prev: torch.Tensor | None = None,
        h_ahu_prev: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        n_ahu = ahu_feats.size(0)
        n_zones = zone_feats.size(0)
        dev = global_feat.device

        if h_global_prev is None or h_ahu_prev is None:
            h_global_prev, h_ahu_prev = self.init_hidden(n_ahu, device=dev)

        h_g0 = self.global_enc(global_feat)
        h_a0 = self.ahu_enc(ahu_feats)
        h_z = self.zone_enc(zone_feats)

        if zone_edge_index.numel() > 0 and n_zones > 0:
            src, dst = zone_edge_index[0], zone_edge_index[1]
            pair_msg = self.z2z_msg(torch.cat([h_z[src], h_z[dst]], dim=-1))
            agg_z = torch.zeros_like(h_z)
            agg_z.index_add_(0, dst, pair_msg)
            deg = torch.bincount(dst, minlength=n_zones).clamp(min=1).unsqueeze(-1).to(h_z.dtype)
            h_z = self.z2z_norm(h_z + agg_z / deg)

        if n_zones > 0:
            z_msg = self.zone_to_ahu_msg(h_z)
            sum_pool = torch.zeros(n_ahu, self.hidden_dim, device=dev, dtype=h_z.dtype)
            sum_pool.index_add_(0, zone_to_ahu, z_msg)
            counts = torch.bincount(zone_to_ahu, minlength=n_ahu).clamp(min=1).unsqueeze(-1).to(h_z.dtype)
            mean_pool = sum_pool / counts
            max_pool = torch.zeros(n_ahu, self.hidden_dim, device=dev, dtype=h_z.dtype)
            idx_expand = zone_to_ahu.unsqueeze(-1).expand_as(z_msg)
            max_pool.scatter_reduce_(0, idx_expand, torch.relu(z_msg), reduce="amax", include_self=True)
        else:
            mean_pool = torch.zeros(n_ahu, self.hidden_dim, device=dev, dtype=h_a0.dtype)
            max_pool = torch.zeros(n_ahu, self.hidden_dim, device=dev, dtype=h_a0.dtype)

        g_for_a = h_g0.unsqueeze(0).expand(n_ahu, -1)
        a_spatial = h_a0 + self.ahu_spatial_upd(torch.cat([h_a0, mean_pool, max_pool, g_for_a], dim=-1))
        a_mean = a_spatial.mean(dim=0)
        a_max = torch.relu(a_spatial).max(dim=0).values
        g_spatial = h_g0 + self.global_spatial_upd(torch.cat([h_g0, a_mean, a_max], dim=-1))

        h_g_next = self.global_gru(g_spatial.unsqueeze(0), h_global_prev)
        h_a_next = self.ahu_gru(a_spatial, h_ahu_prev)

        h_g = self.global_post_norm(g_spatial + torch.tanh(self.gru_gate_g) * h_g_next.squeeze(0))
        h_a = self.ahu_post_norm(a_spatial + torch.tanh(self.gru_gate_a) * h_a_next)

        ahu_raw_mean = self.ahu_strat_head(h_a)
        global_raw_mean = self.global_strat_head(h_g)

        z_raw_mean = zone_feats.mean(dim=0) if n_zones > 0 else torch.zeros(H_ZONE_DIM, device=dev)
        z_raw_max = zone_feats.max(dim=0).values if n_zones > 0 else torch.zeros(H_ZONE_DIM, device=dev)
        critic_in = torch.cat(
            [
                global_feat,
                ahu_feats.mean(dim=0),
                ahu_feats.max(dim=0).values,
                z_raw_mean,
                z_raw_max,
                h_g.detach(),
                h_a.mean(dim=0).detach(),
                h_a.max(dim=0).values.detach(),
            ],
            dim=0,
        )
        value = self.value_head(critic_in).squeeze(-1)

        return {
            "ahu_raw_mean": ahu_raw_mean,
            "global_raw_mean": global_raw_mean,
            "ahu_cmd_mean": self.raw_to_cmd(ahu_raw_mean),
            "global_cmd_mean": self.raw_to_cmd(global_raw_mean),
            "ahu_log_std": self.ahu_log_std.clamp(-3.0, 0.2),
            "global_log_std": self.global_log_std.clamp(-3.0, 0.2),
            "value": value,
            "h_global_next": h_g_next,
            "h_ahu_next": h_a_next,
        }

    def act_deterministic(
        self,
        graph: dict[str, Any],
        h_g: torch.Tensor | None = None,
        h_a: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
        with torch.inference_mode():
            out = self.forward(
                global_feat=torch.from_numpy(graph["global_feat"]),
                ahu_feats=torch.from_numpy(graph["ahu_feats"]),
                zone_feats=torch.from_numpy(graph["zone_feats"]),
                zone_to_ahu=torch.from_numpy(graph["zone_to_ahu"]),
                zone_edge_index=torch.from_numpy(graph["zone_edge_index"]),
                h_global_prev=h_g,
                h_ahu_prev=h_a,
            )
        return (
            out["ahu_cmd_mean"].numpy().astype(np.float32),
            out["global_cmd_mean"].numpy().astype(np.float32),
            out["h_global_next"],
            out["h_ahu_next"],
        )


# ============================================================================
# 3. CHÍNH SÁCH NỘP BÀI CHÍNH THỨC (`SubmissionPolicy`)
# ============================================================================
class SubmissionPolicy:
    """Chính sách nộp bài Hybrid Physics + ML v6.0 cho Kaggle Inference Server."""

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        ckpt_path: Path | str | None | object = _UNSET,
        weather_path: Path | str | None | object = _UNSET,
    ) -> None:
        self.actuator = TeamV2ActuatorCore(building_meta_data, action_spec)
        resolved_ckpt = CHECKPOINT_PATH if ckpt_path is _UNSET else (Path(ckpt_path) if ckpt_path is not None else None)
        resolved_weather = WEATHER_PATH if weather_path is _UNSET else (Path(weather_path) if weather_path is not None else None)

        self.model: HierarchicalGNN | None = None
        self.macro_steps = 3
        self.use_rls_override = False
        weather_sd: dict[str, Any] | None = None

        if resolved_ckpt is not None and resolved_ckpt.is_file():
            payload = torch.load(resolved_ckpt, map_location="cpu", weights_only=True)
            sd = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
            hdim = int(payload.get("hidden_dim", 96)) if isinstance(payload, dict) else 96
            self.macro_steps = max(1, int(payload.get("macro_steps", 3))) if isinstance(payload, dict) else 3
            self.use_rls_override = bool(payload.get("use_rls_override", False)) if isinstance(payload, dict) else False
            if isinstance(payload, dict) and payload.get("weather_state_dict") is not None:
                weather_sd = payload["weather_state_dict"]

            model = HierarchicalGNN(hidden_dim=hdim)
            model.load_state_dict(sd, strict=True)
            model.eval()
            self.model = model

        self.augmenter = (
            HierarchicalFeatureAugmenterCore(
                building_meta_data,
                self.actuator,
                weather_weights_path=resolved_weather,
                weather_state_dict=weather_sd,
            )
            if self.model is not None
            else None
        )
        self.reset()

    def reset(self) -> None:
        self.actuator.reset()
        self._step_cnt = 0
        self._cached_ahu_cmd = np.zeros((self.actuator.n_ahu, 3), dtype=np.float32)
        self._cached_glob_cmd = np.zeros(2, dtype=np.float32)
        if self.model is not None:
            self.h_global, self.h_ahu = self.model.init_hidden(self.actuator.n_ahu, device="cpu")
        else:
            self.h_global = None
            self.h_ahu = None
        if self.augmenter is not None:
            self.augmenter.reset()

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        if self.model is None or self.augmenter is None:
            self._step_cnt += 1
            return self.actuator.get_action(obs, None, None, thermal_override=None)

        graph = self.augmenter.extract(obs, self.actuator)
        if self._step_cnt % self.macro_steps == 0:
            self._cached_ahu_cmd, self._cached_glob_cmd, self.h_global, self.h_ahu = self.model.act_deterministic(
                graph, self.h_global, self.h_ahu
            )
        th_ovr = graph["thermal_override"] if self.use_rls_override else None
        self._step_cnt += 1
        return self.actuator.get_action(
            obs,
            self._cached_ahu_cmd,
            self._cached_glob_cmd,
            thermal_override=th_ovr,
        )


def _prepare_smoke_mount(src_root: Path) -> Path:
    smoke_root = Path(tempfile.gettempdir()) / "sb_kaggle_smoke_v6"
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    sb_dst = smoke_root / "smart_buildings"
    sb_dst.mkdir(parents=True, exist_ok=True)
    for item in (src_root / "smart_buildings").iterdir():
        if item.name == "evaluation_scenarios":
            continue
        os.symlink(item, sb_dst / item.name, target_is_directory=item.is_dir())

    sample_scen = (
        src_root / "smart_buildings" / "training_scenarios" / "building_train_8" / "fairbanks_8"
    )
    eval_dst = sb_dst / "evaluation_scenarios" / "building_train_8"
    eval_dst.mkdir(parents=True, exist_ok=True)
    os.symlink(sample_scen, eval_dst / "fairbanks_8", target_is_directory=True)
    return smoke_root


if __name__ == "__main__":
    print(f"Checkpoint v6 detected: {CHECKPOINT_PATH} | Weather weights: {WEATHER_PATH}")
    server = SmartBuildingsInferenceServer(SubmissionPolicy)

    if os.getenv("KAGGLE_IS_COMPETITION_RERUN") is not None:
        server.run()
    elif Path("/kaggle").exists():
        os.environ["HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS"] = "12"
        smoke_dir = _prepare_smoke_mount(DATA_ROOT)
        server.run(competition_data_folder=str(smoke_dir))
        print("Kaggle v6.0 Commit Smoke Test OK -> Sẵn sàng bấm Submit!")
    else:
        from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

        scen = DATA_ROOT / "smart_buildings" / "training_scenarios" / "building_train_8" / "fairbanks_8"
        env = load_hybrid_environment(scen / "config.gin")
        env.metrics_path = None
        meta = create_building_meta_data(env, scen)
        pol = SubmissionPolicy(meta, env.action_spec())
        obs, _ = env.reset()
        for _ in range(10):
            obs, _, _, _, _ = env.step(pol.get_action(obs))
        print(
            f"Local v6.0 SubmissionPolicy check OK! AHUs={pol.actuator.n_ahu} | Zones={pol.actuator.n_zones} | "
            f"model={'loaded' if pol.model is not None else 'TeamV2-v4.2-fallback'}"
        )

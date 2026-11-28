from collections import deque
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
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


def _find_checkpoint() -> Path | None:
    if Path("/kaggle/input").exists():
        matches = sorted(Path("/kaggle/input").rglob("residual_gnn.pt"))
        if matches:
            return matches[0]
    local_candidates = [
        Path.cwd() / "checkpoints" / "residual_gnn.pt",
    ]
    if "__file__" in globals():
        local_candidates.insert(
            0, Path(__file__).resolve().parent / "checkpoints" / "residual_gnn.pt"
        )
    for p in local_candidates:
        if p.exists():
            return p
    return None


DATA_ROOT = _setup_paths()
CHECKPOINT_PATH = _find_checkpoint()

from kaggle_evaluation.smart_buildings_inference_server import (  # noqa: E402
    Policy,
    SmartBuildingsInferenceServer,
)
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy  # noqa: E402


GLOBAL_DIM = 12
AHU_DIM = 10
ZONE_DIM = 10


def _mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class ResidualHeteroGNN(nn.Module):
    def __init__(self, hidden_dim: int = 64, residual_scale: float = 0.30):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.residual_scale = residual_scale

        self.global_enc = nn.Sequential(
            nn.Linear(GLOBAL_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()
        )
        self.ahu_enc = nn.Sequential(
            nn.Linear(AHU_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()
        )
        self.zone_enc = nn.Sequential(
            nn.Linear(ZONE_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()
        )

        self.zone_to_ahu_msg = _mlp(hidden_dim, hidden_dim, hidden_dim)
        self.ahu_upd = _mlp(hidden_dim * 4, hidden_dim, hidden_dim)
        self.global_upd = _mlp(hidden_dim * 3, hidden_dim, hidden_dim)
        self.zone_upd = _mlp(hidden_dim * 3, hidden_dim, hidden_dim)

        self.ahu_head = _mlp(hidden_dim, hidden_dim, 3)
        self.water_head = _mlp(hidden_dim, hidden_dim, 2)
        self.zone_head = _mlp(hidden_dim, hidden_dim, 2)

        for head in (self.ahu_head, self.water_head, self.zone_head):
            last_linear = head[-1]
            assert isinstance(last_linear, nn.Linear)
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)

        self.ahu_log_std = nn.Parameter(torch.full((3,), -2.0))
        self.water_log_std = nn.Parameter(torch.full((2,), -2.0))
        self.zone_log_std = nn.Parameter(torch.full((2,), -2.0))
        self.value_head = _mlp(hidden_dim * 3, hidden_dim, 1)

    def forward(
        self,
        global_feat: torch.Tensor,
        ahu_feats: torch.Tensor,
        zone_feats: torch.Tensor,
        zone_to_ahu: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        n_ahu = ahu_feats.size(0)
        n_zones = zone_feats.size(0)

        h_g = self.global_enc(global_feat)
        h_a = self.ahu_enc(ahu_feats)
        h_z = self.zone_enc(zone_feats)

        z_msg = self.zone_to_ahu_msg(h_z)
        sum_pool = torch.zeros(n_ahu, self.hidden_dim, device=h_z.device, dtype=h_z.dtype)
        sum_pool.index_add_(0, zone_to_ahu, z_msg)
        counts = (
            torch.bincount(zone_to_ahu, minlength=n_ahu)
            .clamp(min=1)
            .unsqueeze(-1)
            .to(h_z.dtype)
        )
        mean_pool = sum_pool / counts

        max_pool = torch.zeros(n_ahu, self.hidden_dim, device=h_z.device, dtype=h_z.dtype)
        idx_expand = zone_to_ahu.unsqueeze(-1).expand_as(z_msg)
        max_pool.scatter_reduce_(
            0, idx_expand, torch.relu(z_msg), reduce="amax", include_self=True
        )

        g_for_a = h_g.unsqueeze(0).expand(n_ahu, -1)
        h_a = h_a + self.ahu_upd(torch.cat([h_a, mean_pool, max_pool, g_for_a], dim=-1))

        a_mean = h_a.mean(dim=0)
        a_max = torch.relu(h_a).max(dim=0).values
        h_g = h_g + self.global_upd(torch.cat([h_g, a_mean, a_max], dim=-1))

        parent_a = h_a[zone_to_ahu]
        g_for_z = h_g.unsqueeze(0).expand(n_zones, -1)
        h_z = h_z + self.zone_upd(torch.cat([h_z, parent_a, g_for_z], dim=-1))

        return {
            "delta_ahu": self.residual_scale * torch.tanh(self.ahu_head(h_a)),
            "delta_water": self.residual_scale * torch.tanh(self.water_head(h_g)),
            "delta_zone": self.residual_scale * torch.tanh(self.zone_head(h_z)),
        }


class BuildingGraphExtractor:
    def __init__(self, building_meta_data: dict[str, Any]):
        self.field_names = list(building_meta_data["observation_field_names"])
        self.name_to_idx = {name: i for i, name in enumerate(self.field_names)}
        self.comfort_window = tuple(building_meta_data["comfort_temp_window"])
        self.eco_window = tuple(building_meta_data["eco_temp_window"])

        norm = building_meta_data["observation_normalization_metadata"]
        self.zone_t_mean = float(norm["zone_air_temperature_sensor"]["sample_mean"])
        self.zone_t_std = float(norm["zone_air_temperature_sensor"]["sample_std"])

        self.cmode_now_idx = self.name_to_idx.get("comfort_mode_now", -1)
        self.cmode_soon_idx = self.name_to_idx.get("comfort_mode_soon", -1)
        self.occ_idx = self.name_to_idx.get("num_occupants", -1)
        self.hod_sin_idx = self.name_to_idx.get("hod_sin_000", -1)
        self.hod_cos_idx = self.name_to_idx.get("hod_cos_000", -1)
        self.dow_sin_idx = self.name_to_idx.get("dow_sin_000", -1)
        self.dow_cos_idx = self.name_to_idx.get("dow_cos_000", -1)
        self.hws_temp_idx = self.name_to_idx.get("hws_supply_water_temperature_sensor", -1)
        self.hws_run_idx = self.name_to_idx.get("hws_run_status", -1)

        temp_indices = list(building_meta_data["temp_indices"])
        zone_action_map = building_meta_data["zone_action_indices"]
        ahu_assignments = building_meta_data["ahu_zone_assignments"]
        ahu_ids = sorted(
            ahu_assignments.keys(),
            key=lambda s: int(re.search(r"(\d+)", s).group(1)) if re.search(r"(\d+)", s) else 0,
        )
        self.n_ahu = min(len(temp_indices), len(ahu_ids))
        self.ahu_ids = ahu_ids[: self.n_ahu]

        self._ahu_sat_idx = np.full(self.n_ahu, -1, dtype=np.int32)
        self._ahu_sp_idx = np.full(self.n_ahu, -1, dtype=np.int32)
        self._ahu_recirc_obs_idx = np.full(self.n_ahu, -1, dtype=np.int32)
        self._ahu_flow_idx = np.full(self.n_ahu, -1, dtype=np.int32)
        self._ahu_run_obs_idx = np.full(self.n_ahu, -1, dtype=np.int32)
        self._ahu_oat_idx = np.full(self.n_ahu, -1, dtype=np.int32)

        zt, zdo, zro, zda, zra, z2a = [], [], [], [], [], []
        for k, ahu_id in enumerate(self.ahu_ids):
            p = f"ahs_{ahu_id}_"
            self._ahu_sat_idx[k] = self.name_to_idx.get(p + "supply_air_temperature_sensor", -1)
            self._ahu_sp_idx[k] = self.name_to_idx.get(p + "supply_air_static_pressure_sensor", -1)
            self._ahu_recirc_obs_idx[k] = self.name_to_idx.get(p + "recirculation_percentage_command", -1)
            self._ahu_flow_idx[k] = self.name_to_idx.get(p + "supply_air_flowrate_sensor", -1)
            self._ahu_run_obs_idx[k] = self.name_to_idx.get(p + "supervisor_run_command", -1)
            self._ahu_oat_idx[k] = self.name_to_idx.get(p + "outside_air_temperature_sensor", -1)

            for room in ahu_assignments[ahu_id]:
                vav_id = room.replace("room_", "VAV_")
                t_field = f"{vav_id}_zone_air_temperature_sensor"
                if t_field not in self.name_to_idx:
                    continue
                act_dict = zone_action_map.get(vav_id, {})
                zt.append(self.name_to_idx[t_field])
                zdo.append(self.name_to_idx.get(f"{vav_id}_supply_air_damper_percentage_command", -1))
                zro.append(self.name_to_idx.get(f"{vav_id}_reheat_valve_percentage_command", -1))
                zda.append(act_dict.get("supply_air_damper_percentage_command", -1))
                zra.append(act_dict.get("reheat_valve_percentage_command", -1))
                z2a.append(k)

        self.n_zones = len(zt)
        self.zone_temp_obs_idx = np.array(zt, dtype=np.int32)
        self.zone_damper_obs_idx = np.array(zdo, dtype=np.int32)
        self.zone_reheat_obs_idx = np.array(zro, dtype=np.int32)
        self.zone_damper_act_idx = np.array(zda, dtype=np.int32)
        self.zone_reheat_act_idx = np.array(zra, dtype=np.int32)
        self.zone_to_ahu = np.array(z2a, dtype=np.int64)
        self.ahu_zone_counts = np.maximum(
            1.0, np.bincount(self.zone_to_ahu, minlength=self.n_ahu).astype(np.float32)
        )
        self._prev_zone_temps: np.ndarray | None = None
        self._oat_history: deque[float] = deque(maxlen=13)

    def _safe_read(self, obs: np.ndarray, idx: int, default: float = 0.0) -> float:
        return float(obs[idx]) if idx >= 0 else default

    def extract(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        cmode_now = self._safe_read(obs, self.cmode_now_idx, 0.0)
        cmode_soon = self._safe_read(obs, self.cmode_soon_idx, 0.0)
        low_k, high_k = (
            self.comfort_window if (cmode_now > 0.5 or cmode_soon > 0.5) else self.eco_window
        )
        oat_idx0 = int(self._ahu_oat_idx[0]) if self.n_ahu > 0 else -1
        oat_k = self._safe_read(obs, oat_idx0, 293.0)
        self._oat_history.append(oat_k)
        oat_delta_1h = oat_k - self._oat_history[0]

        z_temps_k = obs[self.zone_temp_obs_idx] * self.zone_t_std + self.zone_t_mean
        z_dt = np.zeros_like(z_temps_k) if self._prev_zone_temps is None else (z_temps_k - self._prev_zone_temps)
        self._prev_zone_temps = z_temps_k.copy()

        cold_shortfall = np.maximum(0.0, low_k - z_temps_k)
        hot_excess = np.maximum(0.0, z_temps_k - high_k)
        band_center = 0.5 * (low_k + high_k)

        z_damper = np.where(self.zone_damper_obs_idx >= 0, obs[np.maximum(0, self.zone_damper_obs_idx)], -0.8)
        z_reheat = np.where(self.zone_reheat_obs_idx >= 0, obs[np.maximum(0, self.zone_reheat_obs_idx)], -1.0)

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

        ahu_mean_t = np.zeros(self.n_ahu, dtype=np.float32)
        ahu_max_cold = np.zeros(self.n_ahu, dtype=np.float32)
        ahu_max_hot = np.zeros(self.n_ahu, dtype=np.float32)
        np.add.at(ahu_mean_t, self.zone_to_ahu, (z_temps_k - 295.0) / 5.0)
        ahu_mean_t /= self.ahu_zone_counts
        np.maximum.at(ahu_max_cold, self.zone_to_ahu, cold_shortfall / 5.0)
        np.maximum.at(ahu_max_hot, self.zone_to_ahu, hot_excess / 5.0)

        ahu_feats = np.stack(
            [
                np.where(self._ahu_sat_idx >= 0, (obs[np.maximum(0, self._ahu_sat_idx)] - 295.0) / 10.0, 0.0),
                np.where(self._ahu_sp_idx >= 0, obs[np.maximum(0, self._ahu_sp_idx)] / 2000.0, 0.0),
                np.where(self._ahu_recirc_obs_idx >= 0, obs[np.maximum(0, self._ahu_recirc_obs_idx)], 0.5),
                np.where(self._ahu_flow_idx >= 0, obs[np.maximum(0, self._ahu_flow_idx)] / 20.0, 0.0),
                np.where(self._ahu_run_obs_idx >= 0, obs[np.maximum(0, self._ahu_run_obs_idx)], 0.0),
                np.full(self.n_ahu, (oat_k - 295.0) / 15.0, dtype=np.float32),
                ahu_mean_t,
                ahu_max_cold,
                ahu_max_hot,
                self.ahu_zone_counts / 15.0,
            ],
            axis=-1,
        ).astype(np.float32)

        occ = float(np.clip(self._safe_read(obs, self.occ_idx, 0.0), -1.0, 150.0)) / 100.0
        global_feat = np.array(
            [
                (oat_k - 295.0) / 15.0,
                oat_delta_1h / 5.0,
                (self._safe_read(obs, self.hws_temp_idx, 310.0) - 330.0) / 20.0,
                self._safe_read(obs, self.hws_run_idx, 0.0),
                cmode_now,
                cmode_soon,
                occ,
                self._safe_read(obs, self.hod_sin_idx, 0.0),
                self._safe_read(obs, self.hod_cos_idx, 1.0),
                self._safe_read(obs, self.dow_sin_idx, 0.0),
                self._safe_read(obs, self.dow_cos_idx, 1.0),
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


class TeamV1Core(PIDWaterResetPolicy):
    USE_SENSOR_BAND = False
    USE_WORST_ZONE = False

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        names = list(self.field_names)
        self.cmode_now_idx = names.index("comfort_mode_now") if "comfort_mode_now" in names else None
        self.cmode_soon_idx = names.index("comfort_mode_soon") if "comfort_mode_soon" in names else None
        self.oat_indices = [i for i, n in enumerate(names) if "outside_air_temperature_sensor" in n]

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

            temps = [self._denormalize_zone_temp(obs[j]) for j in ctrl["zone_obs_indices"]]
            avg_temp = float(np.mean(temps))
            max_temp = float(np.max(temps))

            hot_err = min(0.0, high_temp - max_temp)
            cold_err = max(0.0, low_temp - avg_temp)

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
                error = cold_err
                state["integral"] = float(np.clip(state["integral"] + error, -self.integral_limit, self.integral_limit))
                derivative = error - state["prev_error"]
                state["prev_error"] = error
                u = float(np.clip(self.kp * error + self.ki * state["integral"] + self.kd * derivative, 0.0, 1.0))
                continuous[ctrl["temp_idx"]] = 1.0
                self._last_efforts.append(u)
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = float(np.clip(2.0 * abs(u) - 1.0, -1.0, 1.0))
                discrete[ctrl["run_discrete_idx"]] = 1
                if ctrl.get("recirc_idx") is not None:
                    continuous[ctrl["recirc_idx"]] = 1.0
                any_active = True
                any_heating = True
            elif hot_err < 0.0:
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

        if not any_heating and not any_zone_cold and oat > 289.0:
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


class SubmissionPolicy(Policy):
    """Kết hợp TeamV1 làm mát + ResidualHeteroGNN tối ưu sưởi & phân phối nhiệt."""

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any):
        super().__init__(building_meta_data, action_spec)
        self.base_policy = TeamV1Core(building_meta_data, action_spec)
        self.extractor = BuildingGraphExtractor(building_meta_data)
        self.model = ResidualHeteroGNN(hidden_dim=64, residual_scale=0.30)
        self.model.eval()
        self.has_weights = False

        if CHECKPOINT_PATH is not None and CHECKPOINT_PATH.exists():
            state = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
            sd = state["model_state_dict"] if "model_state_dict" in state else state
            self.model.load_state_dict(sd)
            self.has_weights = True

        self.temp_indices = list(building_meta_data["temp_indices"])[: self.extractor.n_ahu]
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.recirc_indices = list(building_meta_data["recirculation_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.water_discrete_idx = self.n_discrete - 1

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        base_act = self.base_policy.get_action(obs)
        cont = base_act["continuous_action"].copy()
        disc = base_act["discrete_action"]
        graph = self.extractor.extract(obs)

        hws_on = (
            0 <= self.water_discrete_idx < self.n_discrete
            and disc[self.water_discrete_idx] == 1
        )
        if not self.has_weights or not hws_on:
            return base_act

        with torch.no_grad():
            out = self.model(
                torch.from_numpy(graph["global_feat"]),
                torch.from_numpy(graph["ahu_feats"]),
                torch.from_numpy(graph["zone_feats"]),
                torch.from_numpy(graph["zone_to_ahu"]),
            )
            d_ahu = out["delta_ahu"].numpy()
            d_water = out["delta_water"].numpy()
            d_zone = out["delta_zone"].numpy()

        for k in range(self.extractor.n_ahu):
            if disc[k] == 0:
                continue
            cont[self.temp_indices[k]] += d_ahu[k, 0]
            if k < len(self.pressure_indices):
                cont[self.pressure_indices[k]] += d_ahu[k, 1]
            if k < len(self.recirc_indices):
                cont[self.recirc_indices[k]] += d_ahu[k, 2]

        if self.water_indices:
            cont[self.water_indices[0]] += d_water[0]
        if len(self.pressure_indices) > self.extractor.n_ahu:
            cont[self.pressure_indices[-1]] += d_water[1]

        valid_d = self.extractor.zone_damper_act_idx >= 0
        cont[self.extractor.zone_damper_act_idx[valid_d]] += d_zone[valid_d, 0]
        valid_r = self.extractor.zone_reheat_act_idx >= 0
        cont[self.extractor.zone_reheat_act_idx[valid_r]] += d_zone[valid_r, 1]

        return {
            "continuous_action": np.clip(cont, -1.0, 1.0).astype(np.float32),
            "discrete_action": disc.astype(np.int32),
        }


def _prepare_smoke_mount(src_root: Path) -> Path:
    smoke_root = Path(tempfile.gettempdir()) / "sb_kaggle_smoke"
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
    print(f"Checkpoint path detected: {CHECKPOINT_PATH}")
    server = SmartBuildingsInferenceServer(SubmissionPolicy)

    if os.getenv("KAGGLE_IS_COMPETITION_RERUN") is not None:
        server.run()
    elif Path("/kaggle").exists():
        os.environ["HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS"] = "12"
        smoke_dir = _prepare_smoke_mount(DATA_ROOT)
        server.run(competition_data_folder=str(smoke_dir))
        print("Kaggle Commit Smoke Test OK -> Bấm Submit được ngay!")
    else:
        from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

        scen = DATA_ROOT / "smart_buildings" / "training_scenarios" / "building_train_8" / "fairbanks_8"
        env = load_hybrid_environment(scen / "config.gin")
        env.metrics_path = None
        meta = create_building_meta_data(env, scen)
        pol = SubmissionPolicy(meta, env.action_spec())
        obs, _ = env.reset()
        for _ in range(5):
            obs, _, _, _, _ = env.step(pol.get_action(obs))
        print("Local GNN SubmissionPolicy check OK! has_weights =", pol.has_weights)
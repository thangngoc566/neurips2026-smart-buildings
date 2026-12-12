"""File nộp bài chuẩn Kaggle v5.3 / v4.4 (TeamV2 v4.2 2-Node Smith + Calibrated Rollout MPC / TeamV1 Base + Dual-Regime + Rào vật lý + Bộ định tuyến vùng rét)."""

from collections import deque
from dataclasses import asdict, dataclass
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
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


# ============================================================================
# CHỌN CHECKPOINT ĐỂ NỘP (chỉ cần sửa vài dòng cấu hình này)
#   Cách 1 — 1 model v4.4 (tự tách Đầu Sưởi/Mát + Rào vật lý):
#     CKPT_NAME = "residual_gnn.pt"
#     COLD_CKPT_NAME = ""
#   Cách 2 — Ghép 2 checkpoint từ phiên v4.3b hôm nay (khuyên dùng nếu nộp ngay):
#     CKPT_NAME = "residual_gnn_it0210.pt"        # thắng 0.70x-0.99x từ ôn hòa tới nóng
#     COLD_CKPT_NAME = "residual_gnn_it0060.pt"   # hoặc "TEAMV1" khi OAT trượt 24h < 2°C
#     COLD_OAT_THRESHOLD_C = 2.0
#     THERMO_GUARD = True                         # bật thêm rào vật lý khi nạp checkpoint cũ
#   SAFETY_GUARD / THERMO_GUARD: None = đọc theo metadata checkpoint | True/False = ép bật/tắt
# ============================================================================
CKPT_NAME = os.getenv("SB_CKPT_NAME", "residual_gnn.pt")
COLD_CKPT_NAME = os.getenv("SB_COLD_CKPT_NAME", "")
COLD_OAT_THRESHOLD_C = float(os.getenv("SB_COLD_OAT_C", "2.0"))
DEFAULT_BASE_POLICY = os.getenv("SB_BASE_POLICY", "team_v2").strip().lower()
SAFETY_GUARD: bool | None = None
THERMO_GUARD: bool | None = None


def _opt_env_bool(env_key: str, default: bool | None) -> bool | None:
    raw = os.getenv(env_key, "").strip().lower()
    if raw in ("1", "true", "on", "yes"):
        return True
    if raw in ("0", "false", "off", "no"):
        return False
    return default


def _find_checkpoint(name: str = CKPT_NAME) -> Path | None:
    if not name:
        return None
    direct = Path(name)
    if direct.is_file():
        return direct
    if Path("/kaggle/input").exists():
        matches = sorted(Path("/kaggle/input").rglob(name))
        if len(matches) > 1:
            print(
                f"[CANH BAO] Tim thay nhieu hon 1 file {name} trong /kaggle/input! "
                "Dang dung file dau tien; hay go Dataset/Notebook cu neu khong dung:",
                [str(m) for m in matches],
            )
        if matches:
            return matches[0]
    local_candidates = [Path.cwd() / "checkpoints" / name]
    if "__file__" in globals():
        local_candidates.insert(0, Path(__file__).resolve().parent / "checkpoints" / name)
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
from smart_buildings.smart_control.simulator import building_utils  # noqa: E402


GLOBAL_DIM = 64
AHU_DIM = 18
ZONE_DIM = 16
PRIOR_LOGIT_STRENGTH = 3.8
MAX_LOGIT_SHIFT = 6.5
CRITIC_RAW_DIM = GLOBAL_DIM + AHU_DIM * 2 + ZONE_DIM * 2
GUARD_LOGIT = 12.0
GUARD_OAT_K = 278.0
THERMO_OAT_COLD_K = 285.15
_GLOBAL_OAT_IDX = 7
_GLOBAL_HIGH_SP_IDX = 13
_AHU_MAX_COLD_IDX = 16
_AHU_MAX_HOT_IDX = 17
_ZONE_COLD_IDX = 2
_ZONE_HOT_IDX = 3


def comfort_safety_masks(global_feat, ahu_feats, base_ahu_disc, base_hws_disc):
    """Bản sao y hệt smart_buildings/ml/residual_gnn.py::comfort_safety_masks."""
    cold_ahu = ahu_feats[..., 16] > 1e-6
    hot_ahu = ahu_feats[..., 17] > 1e-6
    any_cold = cold_ahu.any(dim=-1)
    oat_cold = global_feat[..., 7] < (GUARD_OAT_K - 295.0) / 15.0
    guard_ahu = (base_ahu_disc > 0.5) & (cold_ahu | hot_ahu)
    guard_hws = (base_hws_disc > 0.5) & (any_cold | oat_cold)
    return guard_ahu, guard_hws


cold_safety_masks = comfort_safety_masks


def heating_regime_masks(
    ahu_feats: torch.Tensor,
    zone_feats: torch.Tensor,
    zone_to_ahu: torch.Tensor,
    base_ahu_cont: torch.Tensor,
    base_ahu_disc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bản sao y hệt smart_buildings/ml/residual_gnn.py::heating_regime_masks."""
    is_heat_ahu = ((base_ahu_disc > 0.5) & (base_ahu_cont[..., 0] > 0.85)) | (
        (base_ahu_disc <= 0.5)
        & (ahu_feats[..., _AHU_MAX_COLD_IDX] > ahu_feats[..., _AHU_MAX_HOT_IDX] + 1e-6)
    )
    parent_heat = is_heat_ahu[zone_to_ahu] if is_heat_ahu.ndim == 1 else is_heat_ahu[:, zone_to_ahu]
    is_heat_zone = (zone_feats[..., _ZONE_COLD_IDX] > 1e-6) | (
        parent_heat & (zone_feats[..., _ZONE_HOT_IDX] <= 1e-6)
    )
    return is_heat_ahu, is_heat_zone


def thermo_continuous_masks(
    global_feat: torch.Tensor,
    ahu_feats: torch.Tensor,
    base_ahu_cont: torch.Tensor,
    base_ahu_disc: torch.Tensor,
    is_heat_ahu: torch.Tensor,
) -> torch.Tensor:
    """Bản sao y hệt smart_buildings/ml/residual_gnn.py::thermo_continuous_masks."""
    oat_k = global_feat[..., _GLOBAL_OAT_IDX] * 15.0 + 295.0
    high_k = global_feat[..., _GLOBAL_HIGH_SP_IDX] * 5.0 + 295.0
    oat_bad_oa = ((oat_k < THERMO_OAT_COLD_K) | (oat_k > high_k - 0.5)).unsqueeze(-1).expand_as(
        base_ahu_disc
    )
    lock_temp = (
        is_heat_ahu
        & (base_ahu_disc > 0.5)
        & (base_ahu_cont[..., 0] > 0.9)
        & (ahu_feats[..., _AHU_MAX_HOT_IDX] <= 1e-6)
    )
    lock_press = torch.zeros_like(lock_temp)
    lock_recirc = (base_ahu_disc > 0.5) & (base_ahu_cont[..., 2] > 0.9) & (is_heat_ahu | oat_bad_oa)
    return torch.stack([lock_temp, lock_press, lock_recirc], dim=-1)


def _mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, out_dim),
    )


def apply_full_range_residual(
    base: torch.Tensor, raw_delta: torch.Tensor, residual_scale: float = 1.0
) -> torch.Tensor:
    u = float(residual_scale) * torch.tanh(0.35 * raw_delta)
    return base + torch.where(u >= 0.0, u * (1.0 - base), u * (1.0 + base))


class ResidualHeteroGNN(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 96,
        safety_guard: bool = False,
        residual_scale: float = 1.0,
        dual_regime: bool = False,
        thermo_guard: bool = False,
    ):
        super().__init__()
        self.safety_guard = bool(safety_guard)
        self.residual_scale = float(residual_scale)
        self.dual_regime = bool(dual_regime)
        self.thermo_guard = bool(thermo_guard)
        self.hidden_dim = hidden_dim

        self.global_enc = nn.Sequential(
            nn.Linear(GLOBAL_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()
        )
        self.ahu_enc = nn.Sequential(
            nn.Linear(AHU_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()
        )
        self.zone_enc = nn.Sequential(
            nn.Linear(ZONE_DIM, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()
        )

        self.z2z_msg = _mlp(hidden_dim * 2, hidden_dim, hidden_dim)
        self.z2z_norm = nn.LayerNorm(hidden_dim)

        self.zone_to_ahu_msg = _mlp(hidden_dim, hidden_dim, hidden_dim)
        self.ahu_spatial_upd = _mlp(hidden_dim * 4, hidden_dim, hidden_dim)
        self.global_spatial_upd = _mlp(hidden_dim * 3, hidden_dim, hidden_dim)

        self.global_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.ahu_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.gru_gate_g = nn.Parameter(torch.zeros(1))
        self.gru_gate_a = nn.Parameter(torch.zeros(1))
        self.global_post_norm = nn.LayerNorm(hidden_dim)
        self.ahu_post_norm = nn.LayerNorm(hidden_dim)

        self.zone_upd = _mlp(hidden_dim * 3, hidden_dim, hidden_dim)

        self.ahu_cont_head = _mlp(hidden_dim, hidden_dim, 3)
        self.water_cont_head = _mlp(hidden_dim, hidden_dim, 2)
        self.zone_cont_head = _mlp(hidden_dim, hidden_dim, 2)
        if self.dual_regime:
            self.ahu_heat_head = _mlp(hidden_dim, hidden_dim, 3)
            self.zone_heat_head = _mlp(hidden_dim, hidden_dim, 2)
        self.ahu_disc_head = _mlp(hidden_dim, hidden_dim, 1)
        self.water_disc_head = _mlp(hidden_dim, hidden_dim, 1)

        actor_heads = [
            self.ahu_cont_head,
            self.water_cont_head,
            self.zone_cont_head,
            self.ahu_disc_head,
            self.water_disc_head,
        ]
        if self.dual_regime:
            actor_heads.extend([self.ahu_heat_head, self.zone_heat_head])
        for head in actor_heads:
            last_linear = head[-1]
            assert isinstance(last_linear, nn.Linear)
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)

        self.ahu_log_std = nn.Parameter(torch.full((3,), -2.3))
        self.water_log_std = nn.Parameter(torch.full((2,), -2.3))
        self.zone_log_std = nn.Parameter(torch.full((2,), -2.3))
        if self.dual_regime:
            self.ahu_heat_log_std = nn.Parameter(torch.full((3,), -2.3))
            self.zone_heat_log_std = nn.Parameter(torch.full((2,), -2.3))

        critic_in_dim = CRITIC_RAW_DIM + hidden_dim * 3
        self.value_head = nn.Sequential(
            nn.Linear(critic_in_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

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
        base_ahu_cont: torch.Tensor,
        base_water_cont: torch.Tensor,
        base_zone_cont: torch.Tensor,
        base_ahu_disc: torch.Tensor,
        base_hws_disc: torch.Tensor,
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

        if zone_edge_index.numel() > 0:
            src, dst = zone_edge_index[0], zone_edge_index[1]
            pair_msg = self.z2z_msg(torch.cat([h_z[src], h_z[dst]], dim=-1))
            agg_z = torch.zeros_like(h_z)
            agg_z.index_add_(0, dst, pair_msg)
            deg = (
                torch.bincount(dst, minlength=n_zones)
                .clamp(min=1)
                .unsqueeze(-1)
                .to(h_z.dtype)
            )
            h_z = self.z2z_norm(h_z + agg_z / deg)

        z_msg = self.zone_to_ahu_msg(h_z)
        sum_pool = torch.zeros(n_ahu, self.hidden_dim, device=dev, dtype=h_z.dtype)
        sum_pool.index_add_(0, zone_to_ahu, z_msg)
        counts = (
            torch.bincount(zone_to_ahu, minlength=n_ahu)
            .clamp(min=1)
            .unsqueeze(-1)
            .to(h_z.dtype)
        )
        mean_pool = sum_pool / counts

        max_pool = torch.zeros(n_ahu, self.hidden_dim, device=dev, dtype=h_z.dtype)
        idx_expand = zone_to_ahu.unsqueeze(-1).expand_as(z_msg)
        max_pool.scatter_reduce_(
            0, idx_expand, torch.relu(z_msg), reduce="amax", include_self=True
        )

        g_for_a = h_g0.unsqueeze(0).expand(n_ahu, -1)
        a_spatial = h_a0 + self.ahu_spatial_upd(
            torch.cat([h_a0, mean_pool, max_pool, g_for_a], dim=-1)
        )

        a_mean = a_spatial.mean(dim=0)
        a_max = torch.relu(a_spatial).max(dim=0).values
        g_spatial = h_g0 + self.global_spatial_upd(
            torch.cat([h_g0, a_mean, a_max], dim=-1)
        )

        h_g_next = self.global_gru(g_spatial.unsqueeze(0), h_global_prev)
        h_a_next = self.ahu_gru(a_spatial, h_ahu_prev)

        h_g = self.global_post_norm(g_spatial + torch.tanh(self.gru_gate_g) * h_g_next.squeeze(0))
        h_a = self.ahu_post_norm(a_spatial + torch.tanh(self.gru_gate_a) * h_a_next)

        parent_a = h_a[zone_to_ahu]
        g_for_z = h_g.unsqueeze(0).expand(n_zones, -1)
        h_z = h_z + self.zone_upd(torch.cat([h_z, parent_a, g_for_z], dim=-1))

        is_heat_ahu, is_heat_zone = heating_regime_masks(
            ahu_feats, zone_feats, zone_to_ahu, base_ahu_cont, base_ahu_disc
        )
        if self.dual_regime:
            ahu_raw_mean = torch.where(
                is_heat_ahu.unsqueeze(-1), self.ahu_heat_head(h_a), self.ahu_cont_head(h_a)
            )
            zone_raw_mean = torch.where(
                is_heat_zone.unsqueeze(-1), self.zone_heat_head(h_z), self.zone_cont_head(h_z)
            )
        else:
            ahu_raw_mean = self.ahu_cont_head(h_a)
            zone_raw_mean = self.zone_cont_head(h_z)
        water_raw_mean = self.water_cont_head(h_g)

        if self.thermo_guard:
            guard_ahu_cont = thermo_continuous_masks(
                global_feat, ahu_feats, base_ahu_cont, base_ahu_disc, is_heat_ahu
            )
            ahu_raw_mean = torch.where(guard_ahu_cont, torch.zeros_like(ahu_raw_mean), ahu_raw_mean)
        else:
            guard_ahu_cont = torch.zeros_like(ahu_raw_mean, dtype=torch.bool)

        ahu_cont_mean = apply_full_range_residual(
            base_ahu_cont, ahu_raw_mean, residual_scale=self.residual_scale
        )
        water_cont_mean = apply_full_range_residual(
            base_water_cont, water_raw_mean, residual_scale=self.residual_scale
        )
        zone_cont_mean = apply_full_range_residual(
            base_zone_cont, zone_raw_mean, residual_scale=self.residual_scale
        )

        prior_ahu_logits = (2.0 * base_ahu_disc - 1.0) * PRIOR_LOGIT_STRENGTH
        prior_hws_logit = (2.0 * base_hws_disc - 1.0) * PRIOR_LOGIT_STRENGTH

        ahu_disc_logits = prior_ahu_logits + MAX_LOGIT_SHIFT * torch.tanh(
            self.ahu_disc_head(h_a).squeeze(-1)
        )
        hws_disc_logit = prior_hws_logit + MAX_LOGIT_SHIFT * torch.tanh(
            self.water_disc_head(h_g).squeeze(-1)
        )
        if self.safety_guard:
            g_ahu, g_hws = comfort_safety_masks(global_feat, ahu_feats, base_ahu_disc, base_hws_disc)
            ahu_disc_logits = torch.where(g_ahu, ahu_disc_logits.clamp(min=GUARD_LOGIT), ahu_disc_logits)
            hws_disc_logit = torch.where(g_hws, hws_disc_logit.clamp(min=GUARD_LOGIT), hws_disc_logit)

        return {
            "ahu_cont_mean": ahu_cont_mean,
            "water_cont_mean": water_cont_mean,
            "zone_cont_mean": zone_cont_mean,
            "ahu_raw_mean": ahu_raw_mean,
            "water_raw_mean": water_raw_mean,
            "zone_raw_mean": zone_raw_mean,
            "ahu_disc_logits": ahu_disc_logits,
            "hws_disc_logit": hws_disc_logit,
            "h_global_next": h_g_next,
            "h_ahu_next": h_a_next,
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

        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.water_discrete_idx = self.n_discrete - 1

        raw_temp_idx = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.recirc_indices = list(building_meta_data["recirculation_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        zone_action_map = building_meta_data["zone_action_indices"]

        ahu_assignments = building_meta_data["ahu_zone_assignments"]
        ahu_ids = sorted(
            ahu_assignments.keys(),
            key=lambda s: int(re.search(r"(\d+)", s).group(1)) if re.search(r"(\d+)", s) else 0,
        )
        self.n_ahu = min(len(raw_temp_idx), len(ahu_ids))
        self.ahu_ids = ahu_ids[: self.n_ahu]
        self.temp_indices = raw_temp_idx[: self.n_ahu]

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
        zt, zhs, zcs, zdo, zro, zfs, zda, zra, z2a = [], [], [], [], [], [], [], [], []

        for k, ahu_id in enumerate(self.ahu_ids):
            p = f"ahs_{ahu_id}_"
            for f_i, suf in enumerate(ahu_suffixes):
                self._ahu_field_idx[k, f_i] = self.name_to_idx.get(p + suf, -1)

            for room in ahu_assignments[ahu_id]:
                vav_id = room.replace("room_", "VAV_")
                t_field = f"{vav_id}_zone_air_temperature_sensor"
                if t_field not in self.name_to_idx:
                    continue
                act_dict = zone_action_map.get(vav_id, {})
                zone_room_names.append(room)
                zt.append(self.name_to_idx[t_field])
                zhs.append(self.name_to_idx.get(f"{vav_id}_zone_air_heating_temperature_setpoint_sensor", -1))
                zcs.append(self.name_to_idx.get(f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor", -1))
                zdo.append(self.name_to_idx.get(f"{vav_id}_supply_air_damper_percentage_command", -1))
                zro.append(self.name_to_idx.get(f"{vav_id}_reheat_valve_percentage_command", -1))
                zfs.append(self.name_to_idx.get(f"{vav_id}_supply_air_flowrate_setpoint", -1))
                zda.append(act_dict.get("supply_air_damper_percentage_command", -1))
                zra.append(act_dict.get("reheat_valve_percentage_command", -1))
                z2a.append(k)

        self.n_zones = len(zt)
        self.zone_temp_obs_idx = np.array(zt, dtype=np.int32)
        self.zone_heat_sp_idx = np.array(zhs, dtype=np.int32)
        self.zone_cool_sp_idx = np.array(zcs, dtype=np.int32)
        self.zone_damper_obs_idx = np.array(zdo, dtype=np.int32)
        self.zone_reheat_obs_idx = np.array(zro, dtype=np.int32)
        self.zone_flow_sp_idx = np.array(zfs, dtype=np.int32)
        self.zone_damper_act_idx = np.array(zda, dtype=np.int32)
        self.zone_reheat_act_idx = np.array(zra, dtype=np.int32)
        self.zone_to_ahu = np.array(z2a, dtype=np.int64)
        self.ahu_zone_counts = np.maximum(
            1.0, np.bincount(self.zone_to_ahu, minlength=self.n_ahu).astype(np.float32)
        )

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
            area_norm[z_idx] = min(3.0, float(len(coords)) * 0.04 / 50.0)
            ext_touch = float(ext_wall_dilated[rows, cols].sum())
            perim_ref = max(1.0, 4.0 * math.sqrt(float(len(coords))))
            ext_ratio[z_idx] = min(2.0, ext_touch / perim_ref)
            pos_norm[z_idx] = float(rows.mean()) / max(1.0, float(h_grid))

        edge_set: set[tuple[int, int]] = set()
        for shift in (1, 2, 3, 4):
            if shift < w_grid:
                u = zone_grid[:, :-shift]
                v = zone_grid[:, shift:]
                mid = ~ext_space_mask[:, shift // 2 : w_grid - (shift - shift // 2)]
                mask = (u >= 0) & (v >= 0) & (u != v) & mid
                if np.any(mask):
                    for a, b in np.unique(np.stack([u[mask], v[mask]], axis=-1), axis=0):
                        edge_set.add((int(a), int(b)))
                        edge_set.add((int(b), int(a)))
            if shift < h_grid:
                u = zone_grid[:-shift, :]
                v = zone_grid[shift:, :]
                mid = ~ext_space_mask[shift // 2 : h_grid - (shift - shift // 2), :]
                mask = (u >= 0) & (v >= 0) & (u != v) & mid
                if np.any(mask):
                    for a, b in np.unique(np.stack([u[mask], v[mask]], axis=-1), axis=0):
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
        self._prev_zone_temps = None
        self._oat_history.clear()

    def decompose_base_action(self, base_act: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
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
                cont[self.pressure_indices[-1]] if len(self.pressure_indices) > self.n_ahu else -1.0,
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
            disc[self.water_discrete_idx] if 0 <= self.water_discrete_idx < self.n_discrete else 0.0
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
        cont = base_act["continuous_action"].copy()
        base_disc = base_act["discrete_action"]
        disc = base_disc.copy()

        for k in range(self.n_ahu):
            disc[k] = int(ahu_disc[k])
            if disc[k] == 0:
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
        cont[self.zone_reheat_act_idx[valid_r]] = zone_cont[valid_r, 1] if hws_on else -1.0

        return {
            "continuous_action": np.clip(cont, -1.0, 1.0).astype(np.float32),
            "discrete_action": np.clip(disc, 0, 1).astype(np.int32),
        }

    def extract(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        cmode_now = self._safe_read(obs, self.cmode_now_idx, 0.0)
        cmode_soon = self._safe_read(obs, self.cmode_soon_idx, 0.0)
        low_k, high_k = (
            self.comfort_window if (cmode_now > 0.5 or cmode_soon > 0.5) else self.eco_window
        )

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

        zone_feats = np.stack(
            [
                (z_temps_k - 295.0) / 5.0,
                (z_temps_k - band_center) / 3.0,
                cold_shortfall / 5.0,
                hot_excess / 5.0,
                np.clip(z_dt * 2.0, -3.0, 3.0),
                (self._safe_vec(obs, self.zone_heat_sp_idx, low_k) - 292.0) / 5.0,
                (self._safe_vec(obs, self.zone_cool_sp_idx, high_k) - 297.0) / 5.0,
                self._safe_vec(obs, self.zone_damper_obs_idx, -0.8),
                self._safe_vec(obs, self.zone_reheat_obs_idx, -1.0),
                self._safe_vec(obs, self.zone_flow_sp_idx, 2.0) / 2.5,
                self.zone_area_norm,
                self.zone_ext_ratio,
                self.zone_pos_norm,
                np.full(self.n_zones, (oat_k - 295.0) / 15.0, dtype=np.float32),
                np.full(self.n_zones, cmode_now, dtype=np.float32),
                np.full(self.n_zones, cmode_soon, dtype=np.float32),
            ],
            axis=-1,
        ).astype(np.float32)

        ahu_raw = np.where(
            self._ahu_field_idx >= 0, obs[np.maximum(0, self._ahu_field_idx)], 0.0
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


_AIR_CP_RHO = 1.2 * 1006.0  # 1207.2 J/(m^3*K) — khớp constants.AIR_DENSITY * AIR_HEAT_CAPACITY
_WATER_KV_FACTOR = 4184.0 * 1000.0 * 0.108 / 3600.0  # 125.52 W / (K * sqrt(bar))
_T_DIS_MAX = 308.15
_TANK_CAP_J_PER_K = 4184.0 * 1000.0 * 1.5
_COOLING_COP = 3.5
_FAN_EFF = 0.9
_AHU_MAX_FLOW_M3S = 20.0


def _extract_room_geometry(building_meta_data: dict[str, Any]) -> dict[str, tuple[float, float, float]]:
    """Trích xuất (diện tích m^2, chu vi tường ngoài m, chu vi vách ngăn m) từng phòng."""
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


def _extract_room_areas(building_meta_data: dict[str, Any]) -> dict[str, float]:
    """Tương thích ngược: trả về diện tích sàn thực tế (m^2) từng phòng."""
    return {k: v[0] for k, v in _extract_room_geometry(building_meta_data).items()}


@dataclass
class TeamV2Params:
    """Siêu tham số vật lý ổn định của TeamV2Core (đồng bộ 100% với team_v2.py v4.2 2-Node Smith + Calibrated Rollout MPC)."""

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

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "TeamV2Params":
        if not data:
            return cls()
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TeamV2Core:
    """Bộ điều khiển nền TeamV2 v4.2 2-Node Smith + Calibrated Rollout MPC thuần NumPy nhúng trực tiếp cho v5.3 standalone."""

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

    def get_state(self) -> dict[str, Any]:
        return {
            "ahu_active": self._ahu_active.copy(),
            "pre_woke": self._pre_woke.copy(),
            "ahu_mode": list(self._ahu_mode),
            "seen_occ_today": bool(self._seen_occ_today),
            "cmode_no_occ_steps": int(self._cmode_no_occ_steps),
            "was_cmode": bool(self._was_cmode),
            "min_occ_seen": float(self._min_occ_seen),
            "last_dow": int(self._last_dow),
            "oat_ema": None if self._oat_ema is None else float(self._oat_ema),
            "step_idx": int(self._step_idx),
            "prev_tz": None if self._prev_tz is None else self._prev_tz.copy(),
            "t_mass_obs": None if self._t_mass_obs is None else self._t_mass_obs.copy(),
            "q_ext": self._q_ext.copy(),
            "prev1_c_air": self._prev1_c_air.copy(),
            "prev1_t_sup": self._prev1_t_sup.copy(),
            "prev1_reh_w": self._prev1_reh_w.copy(),
            "prev1_cmode": bool(self._prev1_cmode),
            "prev2_c_air": self._prev2_c_air.copy(),
            "prev2_t_sup": self._prev2_t_sup.copy(),
            "prev2_reh_w": self._prev2_reh_w.copy(),
            "prev2_cmode": bool(self._prev2_cmode),
            "est_reheat_w": float(self._est_reheat_w),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        self._ahu_active = np.array(state["ahu_active"], dtype=bool).copy()
        self._pre_woke = np.array(state["pre_woke"], dtype=bool).copy()
        self._ahu_mode = list(state["ahu_mode"])
        self._seen_occ_today = bool(state["seen_occ_today"])
        self._cmode_no_occ_steps = int(state["cmode_no_occ_steps"])
        self._was_cmode = bool(state["was_cmode"])
        self._min_occ_seen = float(state["min_occ_seen"])
        self._last_dow = int(state["last_dow"])
        self._oat_ema = None if state.get("oat_ema") is None else float(state["oat_ema"])
        self._step_idx = int(state.get("step_idx", 0))
        prev_tz = state.get("prev_tz")
        self._prev_tz = None if prev_tz is None else np.array(prev_tz, dtype=np.float64).copy()
        t_mass_obs = state.get("t_mass_obs")
        self._t_mass_obs = None if t_mass_obs is None else np.array(t_mass_obs, dtype=np.float64).copy()
        self._q_ext = np.array(state["q_ext"], dtype=np.float64).copy()
        self._prev1_c_air = np.array(state["prev1_c_air"], dtype=np.float64).copy()
        self._prev1_t_sup = np.array(state["prev1_t_sup"], dtype=np.float64).copy()
        self._prev1_reh_w = np.array(state["prev1_reh_w"], dtype=np.float64).copy()
        self._prev1_cmode = bool(state.get("prev1_cmode", False))
        self._prev2_c_air = np.array(state["prev2_c_air"], dtype=np.float64).copy()
        self._prev2_t_sup = np.array(state["prev2_t_sup"], dtype=np.float64).copy()
        self._prev2_reh_w = np.array(state["prev2_reh_w"], dtype=np.float64).copy()
        self._prev2_cmode = bool(state.get("prev2_cmode", False))
        self._est_reheat_w = float(state["est_reheat_w"])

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
        """Tìm bộ (SAT*, P*, recirc*, damper*) cực tiểu hóa tổng điện năng Chiller + Quạt."""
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
                    need_h_mins_z = np.where(
                        act_m,
                        np.minimum(eff_preheat_max, n_st * 5.0 + 5.0),
                        0.0,
                    )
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


def _load_v4_sub_model(
    ckpt_path: Path | None,
    safety_override: bool | None,
    thermo_override: bool | None,
) -> tuple[ResidualHeteroGNN, bool, bool, dict[str, Any]]:
    meta_info: dict[str, Any] = {
        "iter": "?",
        "val_mae": None,
        "ver": "?",
        "dual_regime": False,
        "base_policy": "team_v1",
    }
    unlock_discrete = True
    ckpt_guard = False
    ckpt_thermo = False
    ckpt_rs = 1.0

    if ckpt_path is not None and ckpt_path.exists():
        try:
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "model_state_dict" in state:
                sd = state["model_state_dict"]
                unlock_discrete = bool(state.get("unlock_discrete", True))
                meta_info["iter"] = state.get("iter", "?")
                meta_info["val_mae"] = state.get("val_mae", None)
                meta_info["ver"] = state.get("version", "?")
                meta_info["base_policy"] = str(state.get("base_policy", "team_v1")).lower()
                ckpt_guard = bool(state.get("safety_guard", False))
                ckpt_thermo = bool(state.get("thermo_guard", False))
                ckpt_rs = float(state.get("residual_scale", 1.0))
            else:
                sd = state
                if isinstance(state, dict):
                    meta_info["base_policy"] = str(state.get("base_policy", "team_v1")).lower()
            is_dual = isinstance(sd, dict) and ("ahu_heat_head.0.weight" in sd)
            meta_info["dual_regime"] = is_dual
            model = ResidualHeteroGNN(
                hidden_dim=96,
                safety_guard=ckpt_guard if safety_override is None else bool(safety_override),
                residual_scale=ckpt_rs,
                dual_regime=is_dual,
                thermo_guard=ckpt_thermo if thermo_override is None else bool(thermo_override),
            )
            model.load_state_dict(sd, strict=True)
            model.eval()
            return model, unlock_discrete, True, meta_info
        except RuntimeError:
            print(f"[SubmissionPolicy] Bỏ qua checkpoint cũ khác kiến trúc ({ckpt_path.name}), fallback về base policy.")

    fallback = ResidualHeteroGNN(
        hidden_dim=96,
        safety_guard=bool(safety_override) if safety_override is not None else False,
        thermo_guard=bool(thermo_override) if thermo_override is not None else False,
    )
    fallback.eval()
    return fallback, unlock_discrete, False, meta_info


class SubmissionPolicy(Policy):
    """Phiên bản nộp bài v5.3 / v4.4: TeamV2 (v4.0 2-Node Smith MPC)/TeamV1 + Spatio-Temporal GNN + Dual-Regime + Thermo Guard."""

    _logged_ckpt = False

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any):
        super().__init__(building_meta_data, action_spec)
        self.extractor = BuildingGraphExtractor(building_meta_data)

        ckpt_name = os.getenv("SB_CKPT_NAME", CKPT_NAME)
        cold_name = os.getenv("SB_COLD_CKPT_NAME", COLD_CKPT_NAME).strip()
        self.cold_oat_threshold_c = float(os.getenv("SB_COLD_OAT_C", str(COLD_OAT_THRESHOLD_C)))
        eff_safety_ov = _opt_env_bool("SB_SAFETY_GUARD", SAFETY_GUARD)
        eff_thermo_ov = _opt_env_bool("SB_THERMO_GUARD", THERMO_GUARD)

        ckpt_path = _find_checkpoint(ckpt_name)
        self.model, self.unlock_discrete, self.has_weights, info = _load_v4_sub_model(
            ckpt_path, eff_safety_ov, eff_thermo_ov
        )
        default_bp = os.getenv("SB_BASE_POLICY", DEFAULT_BASE_POLICY).strip().lower() or "team_v2"
        self.base_policy_name = info["base_policy"] if self.has_weights else default_bp
        self.base_policy = (
            TeamV2Core(building_meta_data, action_spec)
            if self.base_policy_name == "team_v2"
            else TeamV1Core(building_meta_data, action_spec)
        )
        self.h_global, self.h_ahu = self.model.init_hidden(
            self.extractor.n_ahu, device="cpu"
        )

        self._oat_buf: deque[float] = deque(maxlen=288)
        self.cold_mode = "none"
        self.cold_model: ResidualHeteroGNN | None = None
        self.cold_unlock_discrete = False
        self.cold_h_global: torch.Tensor | None = None
        self.cold_h_ahu: torch.Tensor | None = None
        cold_route_desc = "none"

        if cold_name.upper() in ("TEAMV1", "TEAMV2", "BASE"):
            self.cold_mode = "base"
            cold_route_desc = f"{cold_name.upper()}(<{self.cold_oat_threshold_c:g}C)"
        elif cold_name:
            cold_path = _find_checkpoint(cold_name)
            c_m, c_u, c_ok, _ = _load_v4_sub_model(cold_path, eff_safety_ov, eff_thermo_ov)
            if c_ok:
                self.cold_mode = "model"
                self.cold_model = c_m
                self.cold_unlock_discrete = c_u
                self.cold_h_global, self.cold_h_ahu = c_m.init_hidden(
                    self.extractor.n_ahu, device="cpu"
                )
                cold_route_desc = f"{cold_path.name}(<{self.cold_oat_threshold_c:g}C)"
            else:
                self.cold_mode = "base"
                cold_route_desc = f"{self.base_policy_name.upper()}-fallback(missing:{cold_name},<{self.cold_oat_threshold_c:g}C)"

        if not SubmissionPolicy._logged_ckpt:
            SubmissionPolicy._logged_ckpt = True
            if self.has_weights:
                loaded_mae = info["val_mae"]
                mae_str = f"{float(loaded_mae):.5f}" if isinstance(loaded_mae, (int, float)) else "?"
                print(
                    f"[SubmissionPolicy v5.3] Loaded {ckpt_path} | base={self.base_policy_name} | ver={info['ver']} | iter={info['iter']} | "
                    f"val_mae={mae_str} | dual_regime={info['dual_regime']} | safety_guard={self.model.safety_guard} | "
                    f"thermo_guard={self.model.thermo_guard} | residual_scale={self.model.residual_scale:.2f} | "
                    f"unlock_discrete={self.unlock_discrete} | cold_route={cold_route_desc} | has_weights={self.has_weights}"
                )
                if isinstance(info["iter"], int) and info["iter"] == 0:
                    print(
                        f"  [CANH BAO] Checkpoint dang o Iter 0 (chua co cap nhat nao vuot qua {self.base_policy_name})!"
                    )
            else:
                print(
                    f"[SubmissionPolicy v5.3] Chua nap duoc trong so tuong thich (path={ckpt_path}) "
                    f"-> dang chay thuan {self.base_policy_name} (has_weights=False)!"
                )

    def reset(self) -> None:
        self.base_policy.reset()
        self.extractor.reset_state()
        self._oat_buf.clear()
        self.h_global, self.h_ahu = self.model.init_hidden(
            self.extractor.n_ahu, device="cpu"
        )
        if self.cold_model is not None:
            self.cold_h_global, self.cold_h_ahu = self.cold_model.init_hidden(
                self.extractor.n_ahu, device="cpu"
            )

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        base_act = self.base_policy.get_action(obs)
        if not self.has_weights:
            self.extractor.extract(obs)
            return base_act

        base_parts = self.extractor.decompose_base_action(base_act)
        graph = self.extractor.extract(obs)
        oat_c = float(graph["global_feat"][7]) * 15.0 + 295.0 - 273.15
        self._oat_buf.append(oat_c)
        use_cold = (
            self.cold_mode != "none"
            and (sum(self._oat_buf) / len(self._oat_buf)) < self.cold_oat_threshold_c
        )

        g_t = torch.from_numpy(graph["global_feat"])
        a_t = torch.from_numpy(graph["ahu_feats"])
        z_t = torch.from_numpy(graph["zone_feats"])
        z2a_t = torch.from_numpy(graph["zone_to_ahu"])
        ze_t = torch.from_numpy(graph["zone_edge_index"])
        b_ahu_c = torch.from_numpy(base_parts["base_ahu_cont"])
        b_wat_c = torch.from_numpy(base_parts["base_water_cont"])
        b_zon_c = torch.from_numpy(base_parts["base_zone_cont"])
        b_ahu_d = torch.from_numpy(base_parts["base_ahu_disc"])
        b_hws_d = torch.tensor(base_parts["base_hws_disc"], dtype=torch.float32)

        with torch.no_grad():
            out = self.model(
                global_feat=g_t,
                ahu_feats=a_t,
                zone_feats=z_t,
                zone_to_ahu=z2a_t,
                zone_edge_index=ze_t,
                base_ahu_cont=b_ahu_c,
                base_water_cont=b_wat_c,
                base_zone_cont=b_zon_c,
                base_ahu_disc=b_ahu_d,
                base_hws_disc=b_hws_d,
                h_global_prev=self.h_global,
                h_ahu_prev=self.h_ahu,
            )
            self.h_global = out["h_global_next"]
            self.h_ahu = out["h_ahu_next"]

            cold_out = None
            if self.cold_model is not None:
                cold_out = self.cold_model(
                    global_feat=g_t,
                    ahu_feats=a_t,
                    zone_feats=z_t,
                    zone_to_ahu=z2a_t,
                    zone_edge_index=ze_t,
                    base_ahu_cont=b_ahu_c,
                    base_water_cont=b_wat_c,
                    base_zone_cont=b_zon_c,
                    base_ahu_disc=b_ahu_d,
                    base_hws_disc=b_hws_d,
                    h_global_prev=self.cold_h_global,
                    h_ahu_prev=self.cold_h_ahu,
                )
                self.cold_h_global = cold_out["h_global_next"]
                self.cold_h_ahu = cold_out["h_ahu_next"]

            if use_cold and self.cold_mode == "base":
                return base_act

            active_out = cold_out if (use_cold and cold_out is not None) else out
            active_unlock = self.cold_unlock_discrete if (use_cold and cold_out is not None) else self.unlock_discrete

            ahu_cont = active_out["ahu_cont_mean"].clamp(-1.0, 1.0).numpy()
            water_cont = active_out["water_cont_mean"].clamp(-1.0, 1.0).numpy()
            zone_cont = active_out["zone_cont_mean"].clamp(-1.0, 1.0).numpy()

            if active_unlock:
                ahu_disc = (active_out["ahu_disc_logits"] > 0.0).to(torch.int32).numpy()
                hws_disc = int((active_out["hws_disc_logit"] > 0.0).item())
            else:
                ahu_disc = base_parts["base_ahu_disc"].astype(np.int32)
                hws_disc = int(base_parts["base_hws_disc"])

        return self.extractor.compose_env_action(
            base_act=base_act,
            ahu_cont=ahu_cont,
            water_cont=water_cont,
            zone_cont=zone_cont,
            ahu_disc=ahu_disc,
            hws_disc=hws_disc,
        )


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
        print("Kaggle v5.3 Commit Smoke Test OK -> Sẵn sàng bấm Submit!")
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
        pol.reset()
        obs, _ = env.reset()
        _ = pol.get_action(obs)
        print(
            "Local v5.3 SubmissionPolicy check OK! base_policy =",
            pol.base_policy_name,
            "| has_weights =",
            pol.has_weights,
            "| unlock_discrete =",
            pol.unlock_discrete,
            "| dual_regime =",
            pol.model.dual_regime,
            "| safety_guard =",
            pol.model.safety_guard,
            "| thermo_guard =",
            pol.model.thermo_guard,
            "| residual_scale =",
            pol.model.residual_scale,
            "| cold_mode =",
            pol.cold_mode,
        )

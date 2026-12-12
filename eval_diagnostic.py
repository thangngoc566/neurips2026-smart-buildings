"""Chẩn đoán Nhóm 1: "Ai thắng ở đâu" + Phân rã Reward (Comfort/Energy/Carbon) + Kiểm đếm lật công tắc thật.

So sánh đồng loạt trên cùng kịch bản (khuyên dùng `--preset heavy` 6 kịch bản nặng điểm 30 ngày trên Kaggle,
hoặc `--preset heavy4 --days 2` trên máy cá nhân):
  - `fixed_setpoint` (không lịch eco — thắng PID ở 12/30 kịch bản như Singapore)
  - `TeamV1` (`PIDWaterResetPolicy` — mốc tỷ lệ 1.00x)
  - Checkpoint v2 (kiến trúc GNN 64-dim commit `3d9c73e`, continuous-only ±0.30, e.g. `checkpoints/v2_05116.pt`)
  - Các checkpoint v4.1 / v4.2 / v4.3 / v4.3b (với `--guard ckpt|on|off`, `--unlock-discrete ckpt|on|off`,
    `--residual-scale`, và thử nghiệm chọn theo thời tiết lạnh `--cold-fallback-mode lock_disc|teamv1`)

Ví dụ:
    python eval_diagnostic.py --preset heavy4 --days 2 --workers 2 \
        --v2-ckpt checkpoints/v2_05116.pt --ckpts checkpoints/v4_iter220.pt checkpoints/v4_iter405.pt
    python eval_diagnostic.py --preset heavy --days 30 --workers 4 \
        --v2-ckpt checkpoints/v2_05116.pt --ckpts checkpoints/v4_iter220.pt checkpoints/residual_gnn.pt
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn


REPO_ROOT = Path(__file__).resolve().parent
SHIPPED_DIR = REPO_ROOT / "smart_buildings" / "training_scenarios"
GEN_SCEN_DIR = REPO_ROOT / "smart_buildings" / "generated_scenarios"

HEAVY_KEYS = [
    "building_train_1/fairbanks_1",
    "building_train_8/phoenix_4",
    "building_train_1/phoenix_5",
    "building_train_5/singapore_4",
    "building_train_8/fairbanks_8",
    "building_train_2/fairbanks_2",
]
HEAVY4_KEYS = [
    "building_train_1/fairbanks_1",
    "building_train_8/fairbanks_8",
    "building_train_8/phoenix_4",
    "building_train_5/singapore_4",
]


# ---------------------------------------------------------------------------
# Bản sao chính xác kiến trúc V2 (commit 3d9c73e) để chạy chẩn đoán v2_05116.pt
# mà không đụng tới mã nguồn v4.3 đang dùng.
# ---------------------------------------------------------------------------
_V2_GLOBAL_DIM = 12
_V2_AHU_DIM = 10
_V2_ZONE_DIM = 10


def _v2_mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class _V2ResidualHeteroGNN(nn.Module):
    """Bản sao y hệt ResidualHeteroGNN (commit 3d9c73e, 63 tensor)."""

    def __init__(self, hidden_dim: int = 64, residual_scale: float = 0.30):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.residual_scale = residual_scale

        self.global_enc = nn.Sequential(
            nn.Linear(_V2_GLOBAL_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.ahu_enc = nn.Sequential(
            nn.Linear(_V2_AHU_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.zone_enc = nn.Sequential(
            nn.Linear(_V2_ZONE_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        self.zone_to_ahu_msg = _v2_mlp(hidden_dim, hidden_dim, hidden_dim)
        self.ahu_upd = _v2_mlp(hidden_dim * 4, hidden_dim, hidden_dim)
        self.global_upd = _v2_mlp(hidden_dim * 3, hidden_dim, hidden_dim)
        self.zone_upd = _v2_mlp(hidden_dim * 3, hidden_dim, hidden_dim)

        self.ahu_head = _v2_mlp(hidden_dim, hidden_dim, 3)
        self.water_head = _v2_mlp(hidden_dim, hidden_dim, 2)
        self.zone_head = _v2_mlp(hidden_dim, hidden_dim, 2)

        self.ahu_log_std = nn.Parameter(torch.full((3,), -2.0))
        self.water_log_std = nn.Parameter(torch.full((2,), -2.0))
        self.zone_log_std = nn.Parameter(torch.full((2,), -2.0))

        self.value_head = _v2_mlp(hidden_dim * 3, hidden_dim, 1)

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
        counts = torch.bincount(zone_to_ahu, minlength=n_ahu).clamp(min=1).unsqueeze(-1).to(h_z.dtype)
        mean_pool = sum_pool / counts

        max_pool = torch.zeros(n_ahu, self.hidden_dim, device=h_z.device, dtype=h_z.dtype)
        idx_expand = zone_to_ahu.unsqueeze(-1).expand_as(z_msg)
        max_pool.scatter_reduce_(0, idx_expand, torch.relu(z_msg), reduce="amax", include_self=True)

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


class _V2GraphExtractor:
    """Bản sao y hệt BuildingGraphExtractor (commit 3d9c73e)."""

    def __init__(self, building_meta_data: dict[str, Any]):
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
        self.hod_sin_idx = self.name_to_idx.get("hod_sin_000", -1)
        self.hod_cos_idx = self.name_to_idx.get("hod_cos_000", -1)
        self.dow_sin_idx = self.name_to_idx.get("dow_sin_000", -1)
        self.dow_cos_idx = self.name_to_idx.get("dow_cos_000", -1)
        self.hws_temp_idx = self.name_to_idx.get("hws_supply_water_temperature_sensor", -1)
        self.hws_run_idx = self.name_to_idx.get("hws_run_status", -1)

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

        zt_l, zd_o, zr_o, zd_a, zr_a, z2a = [], [], [], [], [], []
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
                act_dict = self.zone_action_map.get(vav_id, {})
                zt_l.append(self.name_to_idx[t_field])
                zd_o.append(self.name_to_idx.get(f"{vav_id}_supply_air_damper_percentage_command", -1))
                zr_o.append(self.name_to_idx.get(f"{vav_id}_reheat_valve_percentage_command", -1))
                zd_a.append(act_dict.get("supply_air_damper_percentage_command", -1))
                zr_a.append(act_dict.get("reheat_valve_percentage_command", -1))
                z2a.append(k)

        self.n_zones = len(zt_l)
        self.zone_temp_obs_idx = np.array(zt_l, dtype=np.int32)
        self.zone_damper_obs_idx = np.array(zd_o, dtype=np.int32)
        self.zone_reheat_obs_idx = np.array(zr_o, dtype=np.int32)
        self.zone_damper_act_idx = np.array(zd_a, dtype=np.int32)
        self.zone_reheat_act_idx = np.array(zr_a, dtype=np.int32)
        self.zone_to_ahu = np.array(z2a, dtype=np.int64)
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

    def extract(self, obs: np.ndarray) -> dict[str, Any]:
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

        ahu_sat = np.where(self._ahu_sat_idx >= 0, (obs[np.maximum(0, self._ahu_sat_idx)] - 295.0) / 10.0, 0.0)
        ahu_sp = np.where(self._ahu_sp_idx >= 0, obs[np.maximum(0, self._ahu_sp_idx)] / 2000.0, 0.0)
        ahu_recirc = np.where(self._ahu_recirc_obs_idx >= 0, obs[np.maximum(0, self._ahu_recirc_obs_idx)], 0.5)
        ahu_flow = np.where(self._ahu_flow_idx >= 0, obs[np.maximum(0, self._ahu_flow_idx)] / 20.0, 0.0)
        ahu_run = np.where(self._ahu_run_obs_idx >= 0, obs[np.maximum(0, self._ahu_run_obs_idx)], 0.0)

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

        hws_t = (self._safe_read(obs, self.hws_temp_idx, 310.0) - 330.0) / 20.0
        hws_run = self._safe_read(obs, self.hws_run_idx, 0.0)
        occ = float(np.clip(self._safe_read(obs, self.occ_idx, 0.0), -1.0, 150.0)) / 100.0
        global_feat = np.array(
            [
                (oat_k - 295.0) / 15.0,
                oat_delta_1h / 5.0,
                hws_t,
                hws_run,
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
            "oat_c": float(oat_k - 273.15),
            "global_feat": np.nan_to_num(global_feat, nan=0.0, posinf=2.0, neginf=-2.0),
            "ahu_feats": np.nan_to_num(ahu_feats, nan=0.0, posinf=2.0, neginf=-2.0),
            "zone_feats": np.nan_to_num(zone_feats, nan=0.0, posinf=2.0, neginf=-2.0),
            "zone_to_ahu": self.zone_to_ahu,
        }


# ---------------------------------------------------------------------------
# Worker đánh giá từng (policy, scenario) với đầy đủ phân rã & thống kê hành động
# ---------------------------------------------------------------------------
def _load_v4_diag_model(
    ckpt_path: str,
    guard_mode: str,
    thermo_mode: str,
    rs_override: float | None,
) -> tuple[Any, bool, str, Any]:
    from smart_buildings.ml.residual_gnn import ResidualHeteroGNN

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "model_state_dict" in raw:
        sd = raw["model_state_dict"]
        ckpt_unlock = bool(raw.get("unlock_discrete", True))
        ckpt_guard = bool(raw.get("safety_guard", False))
        ckpt_thermo = bool(raw.get("thermo_guard", False))
        ckpt_rs = float(raw.get("residual_scale", 1.0))
        ckpt_base = str(raw.get("base_policy", "team_v1")).lower()
    else:
        sd = raw
        ckpt_unlock = True
        ckpt_guard = False
        ckpt_thermo = False
        ckpt_rs = 1.0
        ckpt_base = str(raw.get("base_policy", "team_v1")).lower() if isinstance(raw, dict) else "team_v1"
    is_dual = isinstance(sd, dict) and "ahu_heat_head.0.weight" in sd
    eff_guard = ckpt_guard if guard_mode == "ckpt" else (guard_mode == "on")
    eff_thermo = ckpt_thermo if thermo_mode == "ckpt" else (thermo_mode == "on")
    eff_rs = ckpt_rs if rs_override is None else float(rs_override)
    model = ResidualHeteroGNN(
        hidden_dim=96,
        safety_guard=eff_guard,
        residual_scale=eff_rs,
        dual_regime=is_dual,
        thermo_guard=eff_thermo,
    )
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, ckpt_unlock, ckpt_base, raw


def _run_diag_job(
    job: tuple[str, str, str, str, int, int, str, str, str, float | None, str, float, str],
) -> dict[str, Any]:
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    torch.set_num_threads(1)

    from smart_buildings.baselines.fixed_setpoint import FixedSetpointPolicy
    from smart_buildings.baselines.team_v1 import TeamV1Policy
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from smart_buildings.ml.feature_extractor import BuildingGraphExtractor
    from smart_buildings.ml.scenario_split import lb_correlation_lines, short_key

    (
        label,
        kind,
        ckpt_path,
        scen_str,
        warmup_steps,
        score_steps,
        guard_mode,
        thermo_mode,
        unlock_mode,
        rs_override,
        cold_fb_mode,
        cold_fb_c,
        cold_ckpt_path,
    ) = job

    t0 = time.time()
    scen_p = Path(scen_str)
    env = load_hybrid_environment(scen_p / "config.gin")
    env.metrics_path = None
    meta = create_building_meta_data(env, scen_p)
    action_spec = env.action_spec()

    base_policy: Any = None
    extractor: Any = None
    model: Any = None
    unlock_discrete = False
    h_global: torch.Tensor | None = None
    h_ahu: torch.Tensor | None = None
    cold_model: Any = None
    cold_unlock_discrete = False
    cold_h_global: torch.Tensor | None = None
    cold_h_ahu: torch.Tensor | None = None
    temp_indices: list[int] = []
    pressure_indices: list[int] = []
    recirc_indices: list[int] = []
    water_indices: list[int] = []
    water_disc_idx = -1
    n_disc = 0

    if kind == "teamv1":
        base_policy = TeamV1Policy(meta, action_spec)
    elif kind == "teamv2":
        from smart_buildings.baselines.team_v2 import TeamV2Params, TeamV2Policy
        p_obj = None
        if ckpt_path and Path(ckpt_path).is_file():
            import json
            p_obj = TeamV2Params.from_dict(json.loads(Path(ckpt_path).read_text(encoding="utf-8")))
        base_policy = TeamV2Policy(meta, action_spec, params=p_obj)
    elif kind == "fixed":
        base_policy = FixedSetpointPolicy(meta, action_spec)
    elif kind == "v2":
        base_policy = TeamV1Policy(meta, action_spec)
        extractor = _V2GraphExtractor(meta)
        rs = 0.30 if rs_override is None else float(rs_override)
        model = _V2ResidualHeteroGNN(hidden_dim=64, residual_scale=rs)
        model.eval()
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = raw["model_state_dict"] if isinstance(raw, dict) and "model_state_dict" in raw else raw
        model.load_state_dict(sd, strict=True)
        temp_indices = list(meta["temp_indices"])[: extractor.n_ahu]
        pressure_indices = list(meta["pressure_indices"])
        recirc_indices = list(meta["recirculation_indices"])
        water_indices = list(meta["water_indices"])
        n_disc = int(meta["n_discrete_action"])
        water_disc_idx = n_disc - 1
    elif kind == "v4":
        model, ckpt_unlock, ckpt_base, _ = _load_v4_diag_model(
            ckpt_path, guard_mode, thermo_mode, rs_override
        )
        if ckpt_base == "team_v2":
            from smart_buildings.baselines.team_v2 import TeamV2Policy
            base_policy = TeamV2Policy(meta, action_spec)
        else:
            base_policy = TeamV1Policy(meta, action_spec)
        extractor = BuildingGraphExtractor(meta)
        unlock_discrete = ckpt_unlock if unlock_mode == "ckpt" else (unlock_mode == "on")
        h_global, h_ahu = model.init_hidden(extractor.n_ahu, device="cpu")
        if cold_fb_mode == "ckpt" and cold_ckpt_path:
            cold_model, c_unlock, _, _ = _load_v4_diag_model(
                cold_ckpt_path, guard_mode, thermo_mode, rs_override
            )
            cold_unlock_discrete = c_unlock if unlock_mode == "ckpt" else (unlock_mode == "on")
            cold_h_global, cold_h_ahu = cold_model.init_hidden(extractor.n_ahu, device="cpu")
    else:
        raise ValueError(f"Unknown policy kind: {kind}")

    obs, _ = env.reset()
    tot_r = 0.0
    comfort_sum = 0.0
    energy_sum = 0.0
    carbon_sum = 0.0
    unocc_mae_sum = 0.0
    occ_comfort_sum = 0.0
    fan_w_sum = 0.0
    ac_w_sum = 0.0
    pump_w_sum = 0.0
    gas_w_sum = 0.0
    max_comp_err = 0.0
    scored = 0

    ahu_off_flips = 0
    ahu_on_flips = 0
    hws_off_flips = 0
    hws_on_flips = 0
    guard_ahu_hits = 0
    guard_hws_hits = 0
    max_ahu_logit_shift = 0.0
    max_hws_logit_shift = 0.0

    d_cont_sum = 0.0
    d_ahu_sum = 0.0
    d_ahu_cnt = 0
    d_wat_sum = 0.0
    d_wat_cnt = 0
    d_zon_sum = 0.0
    d_zon_cnt = 0
    cold_fb_steps = 0
    roll_oat_buf: deque[float] = deque(maxlen=288)

    for t in range(warmup_steps + score_steps):
        is_scored = t >= warmup_steps
        b_act = base_policy.get_action(obs)

        if kind in ("teamv1", "teamv2", "fixed"):
            env_act = b_act
        elif kind == "v2":
            graph = extractor.extract(obs)
            roll_oat_buf.append(float(graph["oat_c"]))
            roll_oat_c = sum(roll_oat_buf) / len(roll_oat_buf)
            cont = b_act["continuous_action"].copy()
            disc = b_act["discrete_action"]
            use_teamv1_fb = cold_fb_mode == "teamv1" and roll_oat_c < cold_fb_c
            if use_teamv1_fb:
                env_act = b_act
                if is_scored:
                    cold_fb_steps += 1
            else:
                with torch.no_grad():
                    out = model(
                        torch.from_numpy(graph["global_feat"]),
                        torch.from_numpy(graph["ahu_feats"]),
                        torch.from_numpy(graph["zone_feats"]),
                        torch.from_numpy(graph["zone_to_ahu"]),
                    )
                    d_ahu = out["delta_ahu"].numpy()
                    d_water = out["delta_water"].numpy()
                    d_zone = out["delta_zone"].numpy()

                for k in range(extractor.n_ahu):
                    if disc[k] == 0:
                        continue
                    cont[temp_indices[k]] += d_ahu[k, 0]
                    if k < len(pressure_indices):
                        cont[pressure_indices[k]] += d_ahu[k, 1]
                    if k < len(recirc_indices):
                        cont[recirc_indices[k]] += d_ahu[k, 2]
                hws_on = 0 <= water_disc_idx < n_disc and disc[water_disc_idx] == 1
                if hws_on:
                    if water_indices:
                        cont[water_indices[0]] += d_water[0]
                    if len(pressure_indices) > extractor.n_ahu:
                        cont[pressure_indices[-1]] += d_water[1]
                valid_d = extractor.zone_damper_act_idx >= 0
                cont[extractor.zone_damper_act_idx[valid_d]] += d_zone[valid_d, 0]
                if hws_on:
                    valid_r = extractor.zone_reheat_act_idx >= 0
                    cont[extractor.zone_reheat_act_idx[valid_r]] += d_zone[valid_r, 1]
                env_act = {
                    "continuous_action": np.clip(cont, -1.0, 1.0).astype(np.float32),
                    "discrete_action": disc.astype(np.int32),
                }
                if is_scored:
                    d_cont_sum += float(np.mean(np.abs(env_act["continuous_action"] - b_act["continuous_action"])))
                    on_ahus = disc[: extractor.n_ahu] > 0.5
                    if on_ahus.any():
                        d_ahu_vals = np.abs(d_ahu[on_ahus])
                        d_ahu_sum += float(d_ahu_vals.mean())
                        d_ahu_cnt += 1
                    if hws_on:
                        d_wat_sum += float(np.abs(d_water).mean())
                        d_wat_cnt += 1
                    if extractor.n_zones > 0:
                        d_zon_vals = np.abs(d_zone[:, : (2 if hws_on else 1)])
                        d_zon_sum += float(d_zon_vals.mean())
                        d_zon_cnt += 1
        else:
            b_parts = extractor.decompose_base_action(b_act)
            graph = extractor.extract(obs)
            oat_c = float(graph["global_feat"][7]) * 15.0 + 295.0 - 273.15
            roll_oat_buf.append(oat_c)
            roll_oat_c = sum(roll_oat_buf) / len(roll_oat_buf)
            g_t = torch.from_numpy(graph["global_feat"])
            a_t = torch.from_numpy(graph["ahu_feats"])
            z_t = torch.from_numpy(graph["zone_feats"])
            z2a_t = torch.from_numpy(graph["zone_to_ahu"])
            ze_t = torch.from_numpy(graph["zone_edge_index"])
            ba_c = torch.from_numpy(b_parts["base_ahu_cont"])
            bw_c = torch.from_numpy(b_parts["base_water_cont"])
            bz_c = torch.from_numpy(b_parts["base_zone_cont"])
            ba_d = torch.from_numpy(b_parts["base_ahu_disc"])
            bh_d = torch.tensor(b_parts["base_hws_disc"], dtype=torch.float32)

            with torch.no_grad():
                out = model(
                    global_feat=g_t, ahu_feats=a_t, zone_feats=z_t,
                    zone_to_ahu=z2a_t, zone_edge_index=ze_t,
                    base_ahu_cont=ba_c, base_water_cont=bw_c, base_zone_cont=bz_c,
                    base_ahu_disc=ba_d, base_hws_disc=bh_d,
                    h_global_prev=h_global, h_ahu_prev=h_ahu,
                )
                h_global = out["h_global_next"]
                h_ahu = out["h_ahu_next"]

                cold_out = None
                if cold_model is not None:
                    cold_out = cold_model(
                        global_feat=g_t, ahu_feats=a_t, zone_feats=z_t,
                        zone_to_ahu=z2a_t, zone_edge_index=ze_t,
                        base_ahu_cont=ba_c, base_water_cont=bw_c, base_zone_cont=bz_c,
                        base_ahu_disc=ba_d, base_hws_disc=bh_d,
                        h_global_prev=cold_h_global, h_ahu_prev=cold_h_ahu,
                    )
                    cold_h_global = cold_out["h_global_next"]
                    cold_h_ahu = cold_out["h_ahu_next"]

            cold_hit = cold_fb_mode != "none" and roll_oat_c < cold_fb_c
            if cold_fb_mode == "teamv1" and cold_hit:
                active_out = out
                env_act = b_act
                ahu_d = b_parts["base_ahu_disc"].astype(np.int32)
                hws_d = int(b_parts["base_hws_disc"])
                ahu_c = b_parts["base_ahu_cont"]
                wat_c = b_parts["base_water_cont"]
                zon_c = b_parts["base_zone_cont"]
            else:
                active_out = cold_out if (cold_fb_mode == "ckpt" and cold_hit and cold_out is not None) else out
                active_unlock = cold_unlock_discrete if (cold_fb_mode == "ckpt" and cold_hit and cold_out is not None) else unlock_discrete
                ahu_c = active_out["ahu_cont_mean"].clamp(-1.0, 1.0).numpy()
                wat_c = active_out["water_cont_mean"].clamp(-1.0, 1.0).numpy()
                zon_c = active_out["zone_cont_mean"].clamp(-1.0, 1.0).numpy()
                if active_unlock and not (cold_fb_mode == "lock_disc" and cold_hit):
                    ahu_d = (active_out["ahu_disc_logits"] > 0.0).to(torch.int32).numpy()
                    hws_d = int((active_out["hws_disc_logit"] > 0.0).item())
                else:
                    ahu_d = b_parts["base_ahu_disc"].astype(np.int32)
                    hws_d = int(b_parts["base_hws_disc"])
                env_act = extractor.compose_env_action(b_act, ahu_c, wat_c, zon_c, ahu_d, hws_d)

            if is_scored:
                if cold_hit:
                    cold_fb_steps += 1
                base_ahu_d = b_parts["base_ahu_disc"].astype(np.int32)
                base_hws_d = int(round(float(b_parts["base_hws_disc"])))
                ahu_off_flips += int(((base_ahu_d == 1) & (ahu_d == 0)).sum())
                ahu_on_flips += int(((base_ahu_d == 0) & (ahu_d == 1)).sum())
                if base_hws_d == 1 and hws_d == 0:
                    hws_off_flips += 1
                elif base_hws_d == 0 and hws_d == 1:
                    hws_on_flips += 1

                g_ahu = active_out["guard_ahu"]
                g_hws = active_out["guard_hws"]
                guard_ahu_hits += int(g_ahu.sum().item())
                guard_hws_hits += int(bool(g_hws.item()))
                ahu_shift = (active_out["ahu_disc_logits"] - active_out["prior_ahu_logits"]).abs()
                if (~g_ahu).any():
                    max_ahu_logit_shift = max(max_ahu_logit_shift, float(ahu_shift[~g_ahu].max().item()))
                if not bool(g_hws.item()):
                    hws_shift = float((active_out["hws_disc_logit"] - active_out["prior_hws_logit"]).abs().item())
                    max_hws_logit_shift = max(max_hws_logit_shift, hws_shift)

                d_cont_sum += float(np.mean(np.abs(env_act["continuous_action"] - b_act["continuous_action"])))
                on_ahus = ahu_d > 0
                if on_ahus.any():
                    d_ahu_sum += float(np.abs(ahu_c[on_ahus] - b_parts["base_ahu_cont"][on_ahus]).mean())
                    d_ahu_cnt += 1
                if hws_d == 1:
                    d_wat_sum += float(np.abs(wat_c - b_parts["base_water_cont"]).mean())
                    d_wat_cnt += 1
                if extractor.n_zones > 0:
                    z_cols = 2 if hws_d == 1 else 1
                    d_zon_sum += float(np.abs(zon_c[:, :z_cols] - b_parts["base_zone_cont"][:, :z_cols]).mean())
                    d_zon_cnt += 1

        next_obs, r, term, trunc, _ = env.step(env_act)
        if is_scored:
            tot_r += float(r)
            r_info, resp = env.get_reward_info_and_response()
            w_sum = resp.productivity_weight + resp.energy_cost_weight + resp.carbon_emission_weight
            if w_sum > 0.0:
                c_step = (-resp.normalized_productivity_regret * resp.productivity_weight) / w_sum
                e_step = (resp.normalized_energy_cost * resp.energy_cost_weight) / w_sum
                cb_step = (resp.normalized_carbon_emission * resp.carbon_emission_weight) / w_sum
            else:
                c_step = e_step = cb_step = 0.0
            comfort_sum += c_step
            energy_sum += e_step
            carbon_sum += cb_step
            if resp.total_occupancy <= 0.0:
                unocc_mae_sum += abs(float(r))
            else:
                occ_comfort_sum += c_step
            for ah in r_info.air_handler_reward_infos.values():
                fan_w_sum += float(ah.blower_electrical_energy_rate)
                ac_w_sum += abs(float(ah.air_conditioning_electrical_energy_rate))
            for b in r_info.boiler_reward_infos.values():
                pump_w_sum += float(b.pump_electrical_energy_rate)
                gas_w_sum += max(0.0, float(b.natural_gas_heating_energy_rate))
            for hp in r_info.heat_pump_reward_infos.values():
                pump_w_sum += abs(float(hp.pump_electrical_energy_rate))
                ac_w_sum += abs(float(hp.electricity_heating_energy_rate))
            max_comp_err = max(max_comp_err, abs((-float(r)) - (c_step + e_step + cb_step)))
            scored += 1

        obs = next_obs
        if term or trunc:
            break

    n = max(1, scored)
    mae = abs(tot_r / n)
    return {
        "scenario": short_key(scen_p),
        "policy": label,
        "kind": kind,
        "mae": mae,
        "comfort": comfort_sum / n,
        "energy": energy_sum / n,
        "carbon": carbon_sum / n,
        "unocc_mae": unocc_mae_sum / n,
        "occ_comfort": occ_comfort_sum / n,
        "fan_kw": fan_w_sum / (1000.0 * n),
        "ac_kw": ac_w_sum / (1000.0 * n),
        "pump_kw": pump_w_sum / (1000.0 * n),
        "gas_kw": gas_w_sum / (1000.0 * n),
        "max_comp_err": max_comp_err,
        "steps": scored,
        "ahu_off_flips": ahu_off_flips,
        "ahu_on_flips": ahu_on_flips,
        "hws_off_flips": hws_off_flips,
        "hws_on_flips": hws_on_flips,
        "guard_ahu_hits": guard_ahu_hits,
        "guard_hws_hits": guard_hws_hits,
        "max_ahu_logit_shift": max_ahu_logit_shift,
        "max_hws_logit_shift": max_hws_logit_shift,
        "mean_d_cont": d_cont_sum / n,
        "mean_d_ahu": d_ahu_sum / max(1, d_ahu_cnt) if d_ahu_cnt else 0.0,
        "mean_d_wat": d_wat_sum / max(1, d_wat_cnt) if d_wat_cnt else 0.0,
        "mean_d_zon": d_zon_sum / max(1, d_zon_cnt) if d_zon_cnt else 0.0,
        "cold_fb_steps": cold_fb_steps,
        "seconds": time.time() - t0,
    }


def _resolve_scenarios(preset: str, custom: list[str] | None) -> list[Path]:
    if custom:
        out: list[Path] = []
        for item in custom:
            cand = SHIPPED_DIR / item
            if (cand / "config.gin").exists():
                out.append(cand)
                continue
            cand2 = GEN_SCEN_DIR / item
            if (cand2 / "config.gin").exists():
                out.append(cand2)
                continue
            p_raw = Path(item)
            if (p_raw / "config.gin").exists():
                out.append(p_raw)
                continue
            if "/" in item:
                from smart_buildings.ml.scenario_split import scenario_dir
                b, w = item.split("/", 1)
                out.append(scenario_dir(b, w))
                continue
            raise FileNotFoundError(f"Không tìm thấy kịch bản: {item}")
        return out

    if preset == "heavy":
        return [SHIPPED_DIR / k for k in HEAVY_KEYS]
    if preset == "heavy4":
        return [SHIPPED_DIR / k for k in HEAVY4_KEYS]
    if preset in ("shipped30", "train30"):
        return sorted(
            d
            for b_dir in sorted(SHIPPED_DIR.glob("building_train_*"))
            if b_dir.is_dir()
            for d in sorted(b_dir.iterdir())
            if (d / "config.gin").exists()
        )
    from smart_buildings.ml.scenario_split import build_split, calib12_scenarios, scenario_dir

    if preset == "calib12":
        return calib12_scenarios()
    split = build_split(use_generated=True)
    if preset == "val":
        return split["val"]
    return [scenario_dir(b, w) for b, w in split["test_pairs"]]


def _ratio(v: float, base: float) -> float:
    return v / base if base > 1e-12 else (1.0 if v <= 1e-12 else float("inf"))


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--preset",
        choices=["heavy", "heavy4", "val", "test", "calib12", "shipped30", "train30"],
        default="heavy",
        help="Nhóm kịch bản cần chẩn đoán",
    )
    ap.add_argument("--scenarios", nargs="*", default=None, help="Danh sách building/weather cụ thể (ghi đè --preset)")
    ap.add_argument("--days", type=float, default=30.0, help="Số ngày chấm (288 bước/ngày)")
    ap.add_argument("--warmup-days", type=float, default=0.0, help="Số ngày khởi động GRU không chấm trước khi tính điểm")
    ap.add_argument("--steps", type=int, default=None, help="Ghi đè số bước chấm (thay cho --days)")
    ap.add_argument("--workers", type=int, default=4, help="Số tiến trình CPU song song (máy 8GB dùng 2)")
    ap.add_argument("--include-fixed", action=argparse.BooleanOptionalAction, default=True, help="Chấm kèm fixed_setpoint")
    ap.add_argument("--include-v2", action=argparse.BooleanOptionalAction, default=True, help="Chấm kèm TeamV2 vật lý")
    ap.add_argument("--v2-params-json", type=Path, default=None, help="File JSON siêu tham số cho TeamV2 (tùy chọn)")
    ap.add_argument("--v2-ckpt", type=Path, default=None, help="Đường dẫn checkpoint v2 (e.g. checkpoints/v2_05116.pt)")
    ap.add_argument("--ckpts", type=Path, nargs="*", default=[], help="Các checkpoint v4.1/v4.2/v4.3/v4.3b cần so sánh")
    ap.add_argument("--guard", choices=["ckpt", "on", "off"], default="ckpt", help="Rào an toàn 2 chiều Bật/Tắt")
    ap.add_argument("--thermo-guard", choices=["ckpt", "on", "off"], default="ckpt", help="Rào vật lý Continuous v4.4")
    ap.add_argument("--unlock-discrete", choices=["ckpt", "on", "off"], default="ckpt", help="Công tắc Bật/Tắt của v4")
    ap.add_argument("--residual-scale", type=float, default=None, help="Ghi đè biên residual_scale cho các checkpoint v4")
    ap.add_argument(
        "--cold-fallback-mode",
        choices=["none", "lock_disc", "teamv1", "ckpt"],
        default="none",
        help="Thử nghiệm rẽ nhánh theo OAT trung bình trượt 24h (< --cold-fallback-c): none | lock_disc | teamv1 | ckpt",
    )
    ap.add_argument("--cold-ckpt", type=Path, default=None, help="Checkpoint vùng rét dùng khi --cold-fallback-mode ckpt")
    ap.add_argument("--cold-fallback-c", type=float, default=2.0, help="Ngưỡng OAT trung bình trượt 24h (°C)")
    ap.add_argument("--out", type=Path, default=Path("checkpoints/diagnostic_results.csv"))
    args = ap.parse_args()

    scens = _resolve_scenarios(args.preset, args.scenarios)
    warmup_steps = int(round(args.warmup_days * 288))
    score_steps = args.steps if args.steps is not None else int(round(args.days * 288))

    policies: list[tuple[str, str, str]] = []
    if args.include_fixed:
        policies.append(("fixed_setpoint", "fixed", ""))
    policies.append(("TeamV1", "teamv1", ""))
    if args.include_v2:
        policies.append(("TeamV2", "teamv2", str(args.v2_params_json) if args.v2_params_json else ""))
    if args.v2_ckpt is not None:
        policies.append((args.v2_ckpt.name, "v2", str(args.v2_ckpt)))
    ckpt_names = [c.name for c in args.ckpts]
    use_parent = len(set(ckpt_names)) != len(ckpt_names) or any(
        c.name in ("TeamV1", "TeamV2", "fixed_setpoint") for c in args.ckpts
    )
    for c in args.ckpts:
        lab = f"{c.parent.name}/{c.name}" if use_parent else c.name
        policies.append((lab, "v4", str(c)))

    cold_ckpt_str = str(args.cold_ckpt) if args.cold_ckpt is not None else ""
    labels = [p[0] for p in policies]
    jobs = [
        (
            lab,
            kind,
            pth,
            s.as_posix(),
            warmup_steps,
            score_steps,
            args.guard,
            args.thermo_guard,
            args.unlock_discrete,
            args.residual_scale,
            args.cold_fallback_mode,
            args.cold_fallback_c,
            cold_ckpt_str,
        )
        for s in scens
        for lab, kind, pth in policies
    ]

    print(
        f"Chẩn đoán {len(scens)} kịch bản x {len(policies)} policy x {score_steps} bước "
        f"(warmup={warmup_steps}) = {len(jobs)} job trên {args.workers} CPU | "
        f"guard={args.guard}, thermo={args.thermo_guard}, disc={args.unlock_discrete}, rs={args.residual_scale}, "
        f"cold_fb={args.cold_fallback_mode}({cold_ckpt_str or '-'} <{args.cold_fallback_c:g}C)",
        flush=True,
    )

    records: dict[tuple[str, str], dict[str, Any]] = {}
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, maxtasksperchild=1) as pool:
        for idx, rec in enumerate(pool.imap_unordered(_run_diag_job, jobs), 1):
            records[(rec["policy"], rec["scenario"])] = rec
            err_flag = f" [CẢNH BÁO err={rec['max_comp_err']:.2e}]" if rec["max_comp_err"] > 1e-4 else ""
            print(
                f"  [{idx}/{len(jobs)} | {(time.time() - t0) / 60:.1f}m] {rec['policy']:<18} {rec['scenario']:<18} "
                f"MAE={rec['mae']:.5f} (C={rec['comfort']:.4f} E={rec['energy']:.4f} G={rec['carbon']:.4f}) "
                f"flips=({rec['ahu_off_flips']}/{rec['ahu_on_flips']}/{rec['hws_off_flips']}/{rec['hws_on_flips']}) "
                f"({rec['seconds'] / 60:.1f}m){err_flag}",
                flush=True,
            )

    from smart_buildings.ml.scenario_split import lb_correlation_lines, short_key

    scen_keys = [short_key(s) for s in scens]

    # Bảng 1: MAE & tỷ lệ so với TeamV1 + Winner từng kịch bản
    w0 = max(len(k) for k in scen_keys) + 2
    col_w = 21
    print("\n=== BẢNG 1: ĐIỂM MAE (thấp hơn = tốt hơn) & TỶ LỆ SO VỚI TeamV1 ===")
    print("Kịch bản".ljust(w0) + "".join(f"{lab[:col_w - 1]:>{col_w}}" for lab in labels) + "  | BEST")
    for k in scen_keys:
        base = records[("TeamV1", k)]["mae"]
        row = k.ljust(w0)
        for lab in labels:
            v = records[(lab, k)]["mae"]
            if lab == "TeamV1":
                row += f"{v:>{col_w}.5f}"
            else:
                row += f"{v:>12.5f} ({_ratio(v, base):4.2f}x)"
        best_lab = min(labels, key=lambda lb: records[(lb, k)]["mae"])
        print(row + f"  | {best_lab}")

    print("-" * (w0 + col_w * len(labels) + 22))
    base_mean = float(np.mean([records[("TeamV1", k)]["mae"] for k in scen_keys]))
    mean_row = "TRUNG BÌNH".ljust(w0)
    for lab in labels:
        m = float(np.mean([records[(lab, k)]["mae"] for k in scen_keys]))
        if lab == "TeamV1":
            mean_row += f"{m:>{col_w}.5f}"
        else:
            mean_row += f"{m:>12.5f} ({_ratio(m, base_mean):4.2f}x)"
    best_mean_lab = min(labels, key=lambda lb: float(np.mean([records[(lb, k)]["mae"] for k in scen_keys])))
    print(mean_row + f"  | {best_mean_lab}")

    mean_by_lab = {lab: float(np.mean([records[(lab, k)]["mae"] for k in scen_keys])) for lab in labels}
    for line in lb_correlation_lines(mean_by_lab):
        print(line)

    # Bảng 2: Phân rã 3 thành phần Comfort / Energy / Carbon
    print("\n=== BẢNG 2: PHÂN RÃ REWARD (Comfort + Energy + Carbon = MAE) ===")
    for k in scen_keys:
        print(f"  [{k}]")
        for lab in labels:
            r = records[(lab, k)]
            base = records[("TeamV1", k)]["mae"]
            print(
                f"    {lab:<18} MAE={r['mae']:.5f} ({_ratio(r['mae'], base):.2f}x) | "
                f"Comfort={r['comfort']:.5f}  Energy={r['energy']:.5f}  Carbon={r['carbon']:.5f}"
            )

    # Bảng 2B: Phân rã sâu lúc Không người vs Có người & Công suất thiết bị (kW)
    print("\n=== BẢNG 2B: CHI PHÍ KHÔNG NGƯỜI vs CÓ NGƯỜI & CÔNG SUẤT THIẾT BỊ (kW TB) ===")
    for k in scen_keys:
        print(f"  [{k}]")
        for lab in labels:
            r = records[(lab, k)]
            print(
                f"    {lab:<18} UnoccMAE={r['unocc_mae']:.5f}  OccComf={r['occ_comfort']:.5f} | "
                f"Fan={r['fan_kw']:5.2f}kW AC={r['ac_kw']:5.2f}kW Pump={r['pump_kw']:4.2f}kW Gas={r['gas_kw']:6.2f}kW"
            )
    print("  [TRUNG BÌNH TẤT CẢ KỊCH BẢN]")
    for lab in labels:
        recs = [records[(lab, k)] for k in scen_keys]
        print(
            f"    {lab:<18} UnoccMAE={np.mean([x['unocc_mae'] for x in recs]):.5f}  "
            f"OccComf={np.mean([x['occ_comfort'] for x in recs]):.5f} | "
            f"Fan={np.mean([x['fan_kw'] for x in recs]):5.2f}kW "
            f"AC={np.mean([x['ac_kw'] for x in recs]):5.2f}kW "
            f"Pump={np.mean([x['pump_kw'] for x in recs]):4.2f}kW "
            f"Gas={np.mean([x['gas_kw'] for x in recs]):6.2f}kW"
        )

    # Bảng 3: Kiểm đếm lật công tắc & biên độ hành động Continuous
    ai_labels = [lab for lab, kind, _ in policies if kind in ("v2", "v4")]
    if ai_labels:
        print("\n=== BẢNG 3: KIỂM ĐẾM LẬT CÔNG TẮC & HÀNH ĐỘNG AI (A-/A+/H-/H+ = tắt/bật AHU & HWS) ===")
        for lab in ai_labels:
            print(f"  [{lab}] (ngưỡng logit vượt ưu tiên TeamV1 = 3.80)")
            tot_flips = [0, 0, 0, 0]
            for k in scen_keys:
                r = records[(lab, k)]
                tot_flips[0] += r["ahu_off_flips"]
                tot_flips[1] += r["ahu_on_flips"]
                tot_flips[2] += r["hws_off_flips"]
                tot_flips[3] += r["hws_on_flips"]
                print(
                    f"    {k:<18} flips=({r['ahu_off_flips']:4d},{r['ahu_on_flips']:4d},"
                    f"{r['hws_off_flips']:4d},{r['hws_on_flips']:4d}) "
                    f"guard=({r['guard_ahu_hits']:4d},{r['guard_hws_hits']:4d}) "
                    f"max|dLogit|=({r['max_ahu_logit_shift']:.3f},{r['max_hws_logit_shift']:.3f}) "
                    f"| dCont={r['mean_d_cont']:.4f} (A={r['mean_d_ahu']:.3f} W={r['mean_d_wat']:.3f} Z={r['mean_d_zon']:.3f})"
                    + (f" coldFB={r['cold_fb_steps']}" if r["cold_fb_steps"] else "")
                )
            print(f"    --> TỔNG LẬT CÔNG TẮC ({lab}): AHU_off={tot_flips[0]}, AHU_on={tot_flips[1]}, HWS_off={tot_flips[2]}, HWS_on={tot_flips[3]}")

    # Lưu CSV đầy đủ
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "scenario",
        "policy",
        "kind",
        "mae",
        "ratio_vs_teamv1",
        "comfort",
        "energy",
        "carbon",
        "unocc_mae",
        "occ_comfort",
        "fan_kw",
        "ac_kw",
        "pump_kw",
        "gas_kw",
        "max_comp_err",
        "steps",
        "ahu_off_flips",
        "ahu_on_flips",
        "hws_off_flips",
        "hws_on_flips",
        "guard_ahu_hits",
        "guard_hws_hits",
        "max_ahu_logit_shift",
        "max_hws_logit_shift",
        "mean_d_cont",
        "mean_d_ahu",
        "mean_d_wat",
        "mean_d_zon",
        "cold_fb_steps",
        "seconds",
    ]
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for k in scen_keys:
            base = records[("TeamV1", k)]["mae"]
            for lab in labels:
                r = records[(lab, k)]
                row_d = dict(r)
                row_d["ratio_vs_teamv1"] = _ratio(r["mae"], base)
                w.writerow([
                    f"{row_d[c]:.6f}" if isinstance(row_d[c], float) else row_d[c]
                    for c in cols
                ])
    print(f"\nĐã lưu CSV chẩn đoán đầy đủ tại: {args.out}")


if __name__ == "__main__":
    main()

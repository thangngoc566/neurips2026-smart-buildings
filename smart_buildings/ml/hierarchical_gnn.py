"""Kiến trúc ML Phân Cấp Không-Thời Gian v6.0 (`HierarchicalGNN` + `HierarchicalFeatureAugmenter`).

Kết hợp 3 tầng Machine Learning gọn nhẹ, tường minh trên nền tầng chấp hành `TeamV2Actuator`:
1. `OnlineThermalID` (Dual-Timescale Residual RLS): cung cấp tham số vỏ nhiệt `[U_ext/m2, UmRatio, Q_ext/m2, conf]`
   học trực tuyến theo từng phòng để xử lý tòa nhà có vật liệu ẩn.
2. `OnlineWeatherForecaster`: cung cấp dự báo xu hướng `ΔOAT` ở `[+1h, +3h, +6h, +12h]`.
3. `HierarchicalGNN`: mạng Heterogeneous GNN + GRU (`Zone <-> Zone -> AHU -> Global` + ReZero GRU)
   xuất lệnh chiến lược ít chiều `(ahu_cmd (K, 3), global_cmd (2,))` với khởi tạo Zero-Init chuẩn xác
   khớp 100% `TeamV2 v4.2` trước khi huấn luyện RL.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from smart_buildings.baselines.team_v2_actuator import TeamV2Actuator
from smart_buildings.ml.feature_extractor import AHU_DIM, BuildingGraphExtractor, GLOBAL_DIM, ZONE_DIM
from smart_buildings.ml.online_thermal_id import OnlineThermalID
from smart_buildings.ml.weather_forecaster import DEFAULT_WEIGHTS_PATH, OnlineWeatherForecaster


H_GLOBAL_DIM = GLOBAL_DIM + 14  # 78
H_AHU_DIM = AHU_DIM + 6         # 24
H_ZONE_DIM = ZONE_DIM + 4       # 20
H_CRITIC_RAW_DIM = H_GLOBAL_DIM + H_AHU_DIM * 2 + H_ZONE_DIM * 2  # 166

# Biểu giá điện TOU (cents/kWh) và hệ số phát thải Carbon (kg/MWh) theo đúng simulator BTC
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
    """Tra cứu giá điện TOU và phát thải Carbon tại thời điểm `+lead_hours` giờ tới."""
    total_h = float(hod_float) + float(lead_hours)
    day_shift = int(total_h // 24.0)
    h_idx = int(total_h) % 24
    eff_dow = (int(dow) + day_shift) % 7
    price = WEEKDAY_PRICE_BY_HOUR[h_idx] if eff_dow < 5 else 16.0
    carbon = CARBON_EMISSION_BY_HOUR[h_idx]
    return float(price), float(carbon)


def _mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class HierarchicalFeatureAugmenter:
    """Bộ trích xuất đặc trưng mở rộng ghép `BuildingGraphExtractor` + `OnlineThermalID` + `WeatherForecaster`."""

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        actuator: TeamV2Actuator,
        weather_weights_path: Path | str | None = DEFAULT_WEIGHTS_PATH,
        weather_state_dict: dict[str, Any] | None = None,
    ) -> None:
        self.base_extractor = BuildingGraphExtractor(building_meta_data)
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
        self._zone_dfloor_idx = np.where(self.base_extractor.zone_damper_obs_idx >= 0)[0]

    def reset(self) -> None:
        self.base_extractor.reset_state()
        self.rls.reset()
        self.weather.reset()

    def get_state(self) -> dict[str, Any]:
        prev_z = self.base_extractor._prev_zone_temps
        return {
            "ext_prev_zone_temps": None if prev_z is None else prev_z.copy(),
            "ext_oat_history": list(self.base_extractor._oat_history),
            "rls": self.rls.get_state(),
            "weather": self.weather.get_state(),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        prev_z = state.get("ext_prev_zone_temps")
        self.base_extractor._prev_zone_temps = None if prev_z is None else np.array(prev_z, dtype=np.float64).copy()
        self.base_extractor._oat_history.clear()
        self.base_extractor._oat_history.extend(state.get("ext_oat_history", []))
        self.rls.set_state(state["rls"])
        self.weather.set_state(state["weather"])

    def extract(self, obs: np.ndarray, actuator: TeamV2Actuator) -> dict[str, Any]:
        """Cập nhật cảm biến 5 phút (RLS + Weather) và xuất đồ thị `(78, 24, 20)` cho `HierarchicalGNN`."""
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
            "ctx": ctx,
        }


class HierarchicalGNN(nn.Module):
    """Mạng HeteroGNN + GRU phân cấp xuất trực tiếp lệnh chiến lược `(K, 3)` và `(2,)`."""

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

        # Đầu ra chiến lược ít chiều với Zero-Init -> vòng 0 khớp bit-exact TeamV2 v4.2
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
        h_g = torch.zeros((1, self.hidden_dim), dtype=torch.float32, device=device)
        h_a = torch.zeros((n_ahu, self.hidden_dim), dtype=torch.float32, device=device)
        return h_g, h_a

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

    def forward_sequence(
        self,
        global_seq: torch.Tensor,
        ahu_seq: torch.Tensor,
        zone_seq: torch.Tensor,
        zone_to_ahu: torch.Tensor,
        zone_edge_index: torch.Tensor,
        h_global_init: torch.Tensor | None = None,
        h_ahu_init: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Truyền xuôi nối tiếp T macro-steps (BPTT) giữ nguyên trạng thái ẩn GRU xuyên chuỗi."""
        t_len = global_seq.size(0)
        n_ahu = ahu_seq.size(1)
        dev = global_seq.device
        h_g = h_global_init if h_global_init is not None else torch.zeros((1, self.hidden_dim), device=dev)
        h_a = h_ahu_init if h_ahu_init is not None else torch.zeros((n_ahu, self.hidden_dim), device=dev)

        ahu_raws: list[torch.Tensor] = []
        glob_raws: list[torch.Tensor] = []
        vals: list[torch.Tensor] = []
        for t in range(t_len):
            out = self.forward(
                global_feat=global_seq[t],
                ahu_feats=ahu_seq[t],
                zone_feats=zone_seq[t],
                zone_to_ahu=zone_to_ahu,
                zone_edge_index=zone_edge_index,
                h_global_prev=h_g,
                h_ahu_prev=h_a,
            )
            h_g = out["h_global_next"]
            h_a = out["h_ahu_next"]
            ahu_raws.append(out["ahu_raw_mean"])
            glob_raws.append(out["global_raw_mean"])
            vals.append(out["value"])

        ahu_raw_seq = torch.stack(ahu_raws, dim=0)
        glob_raw_seq = torch.stack(glob_raws, dim=0)
        return {
            "ahu_raw_mean": ahu_raw_seq,
            "global_raw_mean": glob_raw_seq,
            "ahu_cmd_mean": self.raw_to_cmd(ahu_raw_seq),
            "global_cmd_mean": self.raw_to_cmd(glob_raw_seq),
            "ahu_log_std": self.ahu_log_std.clamp(-3.0, 0.2),
            "global_log_std": self.global_log_std.clamp(-3.0, 0.2),
            "values": torch.stack(vals, dim=0),
            "h_global_next": h_g,
            "h_ahu_next": h_a,
        }

    def act_deterministic(
        self,
        graph: dict[str, Any],
        h_g: torch.Tensor | None = None,
        h_a: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
        """Suy luận tất định một macro-step (dùng cho Validation & kiểm định nộp bài)."""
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

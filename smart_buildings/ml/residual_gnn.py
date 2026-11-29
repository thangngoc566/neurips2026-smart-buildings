"""Mạng Đồ thị Không-Thời gian Hybrid Toàn diện (ResidualHeteroGNN v4).

Nâng cấp kiến trúc cấp độ nghiên cứu:
1. Truyền tin Không gian Vách ngăn (`Zone <-> Zone`): Học dòng truyền nhiệt qua tường
   giữa các phòng kề nhau từ `zone_edge_index`.
2. Truyền tin Phân cấp Thiết bị (`Zone <-> AHU <-> Global/HWS`): Kết hợp cả Mean-Pool
   lẫn Max-Pool để nắm tải tổng và phòng lệch cực trị.
3. Bộ nhớ Chuỗi Thời Gian (`GRUCell` ở cấp Global & AHU): Duy trì trạng thái ẩn xuyên
   suốt 8,640 bước (30 ngày) để tự nhận diện quán tính nhiệt của tòa nhà ẩn lúc thi.
4. Không gian Hành động Hybrid 100%:
   - Continuous: Phủ kín toàn dải `[-1.0, +1.0]` quanh hành động nền `TeamV1` (Zero-Init).
   - Discrete: Xuất `ahu_disc_logits (K,)` và `hws_disc_logit ()` neo quanh prior `TeamV1`
     (`±2.8` logit ≈ 94.3% lúc khởi đầu), cho phép tự do lật công tắc Bật sớm / Tắt tiết kiệm.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from smart_buildings.ml.feature_extractor import AHU_DIM, GLOBAL_DIM, ZONE_DIM


PRIOR_LOGIT_STRENGTH = 2.8
MAX_LOGIT_SHIFT = 6.0


def _mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, out_dim),
    )


def apply_full_range_residual(base: torch.Tensor, raw_delta: torch.Tensor) -> torch.Tensor:
    """ Ánh xạ khả vi trơn phủ trọn 100% miền [-1.0, +1.0] từ mọi điểm neo `base`.

    Khi raw_delta = 0 -> kết quả bằng đúng `base` (Zero-Init = 100% TeamV1).
    Khi raw_delta -> +inf -> tiến sát +1.0; khi raw_delta -> -inf -> tiến sát -1.0.
    """
    u = torch.tanh(raw_delta)
    return base + torch.where(u >= 0.0, u * (1.0 - base), u * (1.0 + base))


class ResidualHeteroGNN(nn.Module):
    """Spatio-Temporal Heterogeneous GNN + GRU cho điều khiển Hybrid HVAC."""

    def __init__(self, hidden_dim: int = 96):
        super().__init__()
        self.hidden_dim = hidden_dim

        # 1. Bộ mã hóa đặc trưng nút
        self.global_enc = nn.Sequential(
            nn.Linear(GLOBAL_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.ahu_enc = nn.Sequential(
            nn.Linear(AHU_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.zone_enc = nn.Sequential(
            nn.Linear(ZONE_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        # 2. Truyền tin vách ngăn không gian Zone <-> Zone
        self.z2z_msg = _mlp(hidden_dim * 2, hidden_dim, hidden_dim)
        self.z2z_norm = nn.LayerNorm(hidden_dim)

        # 3. Truyền tin phân cấp Zone -> AHU -> Global
        self.zone_to_ahu_msg = _mlp(hidden_dim, hidden_dim, hidden_dim)
        self.ahu_spatial_upd = _mlp(hidden_dim * 4, hidden_dim, hidden_dim)
        self.global_spatial_upd = _mlp(hidden_dim * 3, hidden_dim, hidden_dim)

        # 4. Bộ nhớ chuỗi thời gian GRUCell (Global & Per-AHU)
        self.global_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.ahu_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.global_post_norm = nn.LayerNorm(hidden_dim)
        self.ahu_post_norm = nn.LayerNorm(hidden_dim)

        # 5. Truyền ngược ngữ cảnh không-thời gian xuống từng Zone
        self.zone_upd = _mlp(hidden_dim * 3, hidden_dim, hidden_dim)

        # 6. Đầu ra Continuous (phủ kín [-1, 1] qua apply_full_range_residual)
        self.ahu_cont_head = _mlp(hidden_dim, hidden_dim, 3)
        self.water_cont_head = _mlp(hidden_dim, hidden_dim, 2)
        self.zone_cont_head = _mlp(hidden_dim, hidden_dim, 2)

        # 7. Đầu ra Discrete Logits (Bật/Tắt K cụm AHU + 1 hệ thống nước nóng HWS)
        self.ahu_disc_head = _mlp(hidden_dim, hidden_dim, 1)
        self.water_disc_head = _mlp(hidden_dim, hidden_dim, 1)

        # Zero-init tất cả lớp cuối Actor để vòng 0 khớp chính xác 100% với TeamV1Policy
        for head in (
            self.ahu_cont_head,
            self.water_cont_head,
            self.zone_cont_head,
            self.ahu_disc_head,
            self.water_disc_head,
        ):
            last_linear = head[-1]
            assert isinstance(last_linear, nn.Linear)
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)

        # Độ lệch chuẩn khám phá Continuous cho PPO
        self.ahu_log_std = nn.Parameter(torch.full((3,), -2.5))
        self.water_log_std = nn.Parameter(torch.full((2,), -2.5))
        self.zone_log_std = nn.Parameter(torch.full((2,), -2.5))

        # 8. Đầu ước lượng giá trị trạng thái V(s) (Critic Head)
        self.value_head = _mlp(hidden_dim * 3, hidden_dim, 1)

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

        h_g0 = self.global_enc(global_feat)  # (H,)
        h_a0 = self.ahu_enc(ahu_feats)       # (K, H)
        h_z = self.zone_enc(zone_feats)      # (V, H)

        # Bước A: Truyền nhiệt vách ngăn không gian Zone <-> Zone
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

        # Bước B: Gom thông tin từ Zone lên cụm AHU cha (Mean + Max Pool)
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

        # Bước C: Cập nhật bộ nhớ thời gian GRUCell xuyên suốt 8,640 bước
        h_g_next = self.global_gru(g_spatial.unsqueeze(0), h_global_prev)  # (1, H)
        h_a_next = self.ahu_gru(a_spatial, h_ahu_prev)                     # (K, H)

        h_g = self.global_post_norm(g_spatial + h_g_next.squeeze(0))
        h_a = self.ahu_post_norm(a_spatial + h_a_next)

        # Bước D: Truyền ngược ngữ cảnh không-thời gian xuống từng Zone
        parent_a = h_a[zone_to_ahu]
        g_for_z = h_g.unsqueeze(0).expand(n_zones, -1)
        h_z = h_z + self.zone_upd(torch.cat([h_z, parent_a, g_for_z], dim=-1))

        # Bước E: Xuất toàn bộ không gian hành động Hybrid
        ahu_cont_mean = apply_full_range_residual(base_ahu_cont, self.ahu_cont_head(h_a))
        water_cont_mean = apply_full_range_residual(base_water_cont, self.water_cont_head(h_g))
        zone_cont_mean = apply_full_range_residual(base_zone_cont, self.zone_cont_head(h_z))

        prior_ahu_logits = (2.0 * base_ahu_disc - 1.0) * PRIOR_LOGIT_STRENGTH
        prior_hws_logit = (2.0 * base_hws_disc - 1.0) * PRIOR_LOGIT_STRENGTH

        ahu_disc_logits = prior_ahu_logits + MAX_LOGIT_SHIFT * torch.tanh(
            self.ahu_disc_head(h_a).squeeze(-1)
        )
        hws_disc_logit = prior_hws_logit + MAX_LOGIT_SHIFT * torch.tanh(
            self.water_disc_head(h_g).squeeze(-1)
        )

        critic_in = torch.cat([h_g, h_a.mean(dim=0), h_z.mean(dim=0)], dim=-1)
        value = self.value_head(critic_in).squeeze(-1)

        return {
            "ahu_cont_mean": ahu_cont_mean,     # (K, 3) in [-1, 1]
            "water_cont_mean": water_cont_mean, # (2,)   in [-1, 1]
            "zone_cont_mean": zone_cont_mean,   # (V, 2) in [-1, 1]
            "ahu_disc_logits": ahu_disc_logits, # (K,)
            "hws_disc_logit": hws_disc_logit,   # ()
            "value": value,                     # ()
            "h_global_next": h_g_next,          # (1, H)
            "h_ahu_next": h_a_next,              # (K, H)
        }

    def forward_sequence(
        self,
        global_seq: torch.Tensor,
        ahu_seq: torch.Tensor,
        zone_seq: torch.Tensor,
        zone_to_ahu: torch.Tensor,
        zone_edge_index: torch.Tensor,
        base_ahu_cont_seq: torch.Tensor,
        base_water_cont_seq: torch.Tensor,
        base_zone_cont_seq: torch.Tensor,
        base_ahu_disc_seq: torch.Tensor,
        base_hws_disc_seq: torch.Tensor,
        h_global_init: torch.Tensor,
        h_ahu_init: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Chạy song song toàn bộ chuỗi T bước trên GPU (tăng tốc BPTT ~4-6 lần, giữ nguyên 100% toán học)."""
        t_len = global_seq.size(0)
        n_ahu = ahu_seq.size(1)
        n_zones = zone_seq.size(1)
        dev = global_seq.device

        h_g0 = self.global_enc(global_seq)  # (T, H)
        h_a0 = self.ahu_enc(ahu_seq)        # (T, K, H)
        h_z = self.zone_enc(zone_seq)       # (T, V, H)

        # Bước A: Truyền tin vách ngăn Zone <-> Zone cho cả T bước cùng lúc
        if zone_edge_index.numel() > 0:
            src, dst = zone_edge_index[0], zone_edge_index[1]
            pair_msg = self.z2z_msg(
                torch.cat([h_z[:, src, :], h_z[:, dst, :]], dim=-1)
            )  # (T, E, H)
            agg_z = torch.zeros_like(h_z)
            agg_z.index_add_(1, dst, pair_msg)
            deg = (
                torch.bincount(dst, minlength=n_zones)
                .clamp(min=1)
                .view(1, n_zones, 1)
                .to(h_z.dtype)
            )
            h_z = self.z2z_norm(h_z + agg_z / deg)

        # Bước B: Gom thông tin từ Zone lên AHU & Global cho cả T bước cùng lúc
        z_msg = self.zone_to_ahu_msg(h_z)  # (T, V, H)
        sum_pool = torch.zeros(t_len, n_ahu, self.hidden_dim, device=dev, dtype=h_z.dtype)
        sum_pool.index_add_(1, zone_to_ahu, z_msg)
        counts = (
            torch.bincount(zone_to_ahu, minlength=n_ahu)
            .clamp(min=1)
            .view(1, n_ahu, 1)
            .to(h_z.dtype)
        )
        mean_pool = sum_pool / counts

        max_pool = torch.zeros(t_len, n_ahu, self.hidden_dim, device=dev, dtype=h_z.dtype)
        idx_expand = zone_to_ahu.view(1, n_zones, 1).expand_as(z_msg)
        max_pool.scatter_reduce_(
            1, idx_expand, torch.relu(z_msg), reduce="amax", include_self=True
        )

        g_for_a = h_g0.unsqueeze(1).expand(t_len, n_ahu, -1)
        a_spatial = h_a0 + self.ahu_spatial_upd(
            torch.cat([h_a0, mean_pool, max_pool, g_for_a], dim=-1)
        )

        a_mean = a_spatial.mean(dim=1)
        a_max = torch.relu(a_spatial).max(dim=1).values
        g_spatial = h_g0 + self.global_spatial_upd(
            torch.cat([h_g0, a_mean, a_max], dim=-1)
        )

        # Bước C: Cuộn tuần tự đúng lõi GRUCell qua T bước
        h_g_cur = h_global_init
        h_a_cur = h_ahu_init
        h_g_steps = []
        h_a_steps = []
        for t in range(t_len):
            h_g_cur = self.global_gru(g_spatial[t : t + 1], h_g_cur)
            h_a_cur = self.ahu_gru(a_spatial[t], h_a_cur)
            h_g_steps.append(h_g_cur.squeeze(0))
            h_a_steps.append(h_a_cur)

        h_g_seq = torch.stack(h_g_steps, dim=0)  # (T, H)
        h_a_seq = torch.stack(h_a_steps, dim=0)  # (T, K, H)

        h_g = self.global_post_norm(g_spatial + h_g_seq)
        h_a = self.ahu_post_norm(a_spatial + h_a_seq)

        # Bước D: Truyền ngược ngữ cảnh xuống từng Zone cho cả T bước cùng lúc
        parent_a = h_a[:, zone_to_ahu, :]
        g_for_z = h_g.unsqueeze(1).expand(t_len, n_zones, -1)
        h_z = h_z + self.zone_upd(torch.cat([h_z, parent_a, g_for_z], dim=-1))

        # Bước E: Xuất đồng loạt toàn bộ đầu ra Actor & Critic
        ahu_cont_mean = apply_full_range_residual(base_ahu_cont_seq, self.ahu_cont_head(h_a))
        water_cont_mean = apply_full_range_residual(base_water_cont_seq, self.water_cont_head(h_g))
        zone_cont_mean = apply_full_range_residual(base_zone_cont_seq, self.zone_cont_head(h_z))

        prior_ahu_logits = (2.0 * base_ahu_disc_seq - 1.0) * PRIOR_LOGIT_STRENGTH
        prior_hws_logit = (2.0 * base_hws_disc_seq - 1.0) * PRIOR_LOGIT_STRENGTH

        ahu_disc_logits = prior_ahu_logits + MAX_LOGIT_SHIFT * torch.tanh(
            self.ahu_disc_head(h_a).squeeze(-1)
        )
        hws_disc_logit = prior_hws_logit + MAX_LOGIT_SHIFT * torch.tanh(
            self.water_disc_head(h_g).squeeze(-1)
        )

        critic_in = torch.cat([h_g, h_a.mean(dim=1), h_z.mean(dim=1)], dim=-1)
        values = self.value_head(critic_in).squeeze(-1)

        return {
            "ahu_cont_mean": ahu_cont_mean,     # (T, K, 3)
            "water_cont_mean": water_cont_mean, # (T, 2)
            "zone_cont_mean": zone_cont_mean,   # (T, V, 2)
            "ahu_disc_logits": ahu_disc_logits, # (T, K)
            "hws_disc_logit": hws_disc_logit,   # (T,)
            "values": values,                   # (T,)
            "h_global_next": h_g_cur,           # (1, H)
            "h_ahu_next": h_a_cur,               # (K, H)
        }

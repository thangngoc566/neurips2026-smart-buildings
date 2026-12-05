"""Mạng Đồ thị Không-Thời gian Hybrid Toàn diện (ResidualHeteroGNN v4.1).

Nâng cấp kiến trúc & ổn định hóa v4.1:
1. Truyền tin Không gian Vách ngăn (`Zone <-> Zone`): Học dòng truyền nhiệt qua tường
   giữa các phòng kề nhau từ `zone_edge_index`.
2. Truyền tin Phân cấp Thiết bị (`Zone <-> AHU <-> Global/HWS`): Kết hợp cả Mean-Pool
   lẫn Max-Pool để nắm tải tổng và phòng lệch cực trị.
3. Bộ nhớ Chuỗi Thời Gian (`GRUCell` ở cấp Global & AHU + Cổng ReZero): Cổng `gru_gate`
   khởi tạo bằng 0 giúp GNN hội tụ mượt từ vòng đầu rồi mở dần trí nhớ 30 ngày (8,640 bước).
4. Tách Độc lập Gradient Critic khỏi Actor Backbone: Critic đọc cảm biến thô + biểu diễn
   backbone đã `detach()` để Value Loss không bao giờ làm nhiễu trọng số Actor/GRU.
5. Không gian Hành động Hybrid 100%:
   - Continuous: Lấy mẫu đối xứng trong không gian `raw_mean` quanh 0 trước khi ánh xạ trơn
     phủ kín `[-1.0, +1.0]` quanh hành động nền `TeamV1` (Zero-Init).
   - Discrete: `PRIOR_LOGIT_STRENGTH = 3.8`, `MAX_LOGIT_SHIFT = 6.5` giảm lật nhầm vô cớ
     nhưng vẫn cho phép tự do lật công tắc khi thực sự có lợi.
6. Rào an toàn vùng lạnh (v4.2, `safety_guard=True`): khi TeamV1 đang BẬT một AHU mà cụm
   phòng của nó có phòng thiếu nhiệt, hoặc đang BẬT HWS mà có phòng thiếu nhiệt / trời
   ngoài < 5°C, logit "bật" bị ép >= GUARD_LOGIT -> mạng không thể tắt sưởi ở Fairbanks
   (nguyên nhân chính khiến Fairbanks vọt lên 0.07-0.09 sau khi mở khóa công tắc ở v4.1).
   Mặt nạ chỉ tính từ đặc trưng đầu vào nên rollout, PPO và nộp bài luôn khớp nhau.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from smart_buildings.ml.feature_extractor import AHU_DIM, GLOBAL_DIM, ZONE_DIM


PRIOR_LOGIT_STRENGTH = 3.8
MAX_LOGIT_SHIFT = 6.5
CRITIC_RAW_DIM = GLOBAL_DIM + AHU_DIM * 2 + ZONE_DIM * 2

# Rào an toàn vùng lạnh & vùng nóng (bảo vệ Comfort ở cả 2 chiều)
GUARD_LOGIT = 12.0           # p(bật) >= 0.99999
GUARD_OAT_K = 278.0          # trời ngoài < 5°C -> không tắt HWS khi TeamV1 đang bật
THERMO_OAT_COLD_K = 285.15   # trời ngoài < 12°C -> cấm mở gió tươi xả lạnh khi TeamV1 đóng recirc (>0.9)
_GLOBAL_OAT_IDX = 7          # global_feat[7] = (oat_k - 295) / 15
_GLOBAL_HIGH_SP_IDX = 13     # global_feat[13] = (high_k - 295) / 5
_AHU_MAX_COLD_IDX = 16       # ahu_feats[:, 16] = max cold_shortfall/5 của cụm phòng
_AHU_MAX_HOT_IDX = 17        # ahu_feats[:, 17] = max hot_excess/5 của cụm phòng
_ZONE_COLD_IDX = 2           # zone_feats[:, 2] = cold_shortfall/5
_ZONE_HOT_IDX = 3            # zone_feats[:, 3] = hot_excess/5


def comfort_safety_masks(
    global_feat: torch.Tensor,
    ahu_feats: torch.Tensor,
    base_ahu_disc: torch.Tensor,
    base_hws_disc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mặt nạ (bool) các công tắc bắt buộc giữ BẬT khi TeamV1 đang sưởi/làm mát bảo vệ Comfort."""
    cold_ahu = ahu_feats[..., _AHU_MAX_COLD_IDX] > 1e-6                  # (K,) | (T, K)
    hot_ahu = ahu_feats[..., _AHU_MAX_HOT_IDX] > 1e-6                    # (K,) | (T, K)
    any_cold = cold_ahu.any(dim=-1)                                       # ()   | (T,)
    oat_cold = global_feat[..., _GLOBAL_OAT_IDX] < (GUARD_OAT_K - 295.0) / 15.0
    guard_ahu = (base_ahu_disc > 0.5) & (cold_ahu | hot_ahu)
    guard_hws = (base_hws_disc > 0.5) & (any_cold | oat_cold)
    return guard_ahu, guard_hws


cold_safety_masks = comfort_safety_masks


def apply_cold_guard(
    ahu_disc_logits: torch.Tensor,
    hws_disc_logit: torch.Tensor,
    guard_ahu: torch.Tensor,
    guard_hws: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ahu_disc_logits = torch.where(guard_ahu, ahu_disc_logits.clamp(min=GUARD_LOGIT), ahu_disc_logits)
    hws_disc_logit = torch.where(guard_hws, hws_disc_logit.clamp(min=GUARD_LOGIT), hws_disc_logit)
    return ahu_disc_logits, hws_disc_logit


def heating_regime_masks(
    ahu_feats: torch.Tensor,
    zone_feats: torch.Tensor,
    zone_to_ahu: torch.Tensor,
    base_ahu_cont: torch.Tensor,
    base_ahu_disc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phân tách chế độ Sưởi (Heating) vs Làm mát (Cooling) cho cả single-step và sequence."""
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
    """Mặt nạ (bool) các kênh Continuous AHU [SAT, Press, Recirc] bị khóa bởi vật lý nhiệt động lực."""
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
    """Ánh xạ khả vi trơn trong biên `residual_scale` phủ tới [-1.0, +1.0] từ điểm neo `base`.

    Hệ số 0.35 giữ độ nhạy dịu quanh `TeamV1`, trong khi `residual_scale` (vd. 0.45 ở v4.3)
    hạn chế kéo vọt biên gây sập nhiệt độ hay tốn điện đột ngột ở tòa nhà chưa từng thấy.
    Khi `residual_scale = 1.0` giữ nguyên toán học v4.1/v4.2; khi `raw_delta = 0` -> đúng bằng `base`.
    """
    u = float(residual_scale) * torch.tanh(0.35 * raw_delta)
    return base + torch.where(u >= 0.0, u * (1.0 - base), u * (1.0 + base))


class ResidualHeteroGNN(nn.Module):
    """Spatio-Temporal Heterogeneous GNN + GRU v4.1/v4.3/v4.4 cho điều khiển Hybrid HVAC."""

    def __init__(
        self,
        hidden_dim: int = 96,
        safety_guard: bool = False,
        residual_scale: float = 1.0,
        dual_regime: bool = False,
        thermo_guard: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        # Không phải tham số học -> checkpoint cũ (dual_regime=False) vẫn nạp strict 101 tensor được
        self.safety_guard = bool(safety_guard)
        self.residual_scale = float(residual_scale)
        self.dual_regime = bool(dual_regime)
        self.thermo_guard = bool(thermo_guard)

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

        # 4. Bộ nhớ chuỗi thời gian GRUCell (Global & Per-AHU) + Cổng ReZero khởi tạo 0
        self.global_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.ahu_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.gru_gate_g = nn.Parameter(torch.zeros(1))
        self.gru_gate_a = nn.Parameter(torch.zeros(1))
        self.global_post_norm = nn.LayerNorm(hidden_dim)
        self.ahu_post_norm = nn.LayerNorm(hidden_dim)

        # 5. Truyền ngược ngữ cảnh không-thời gian xuống từng Zone
        self.zone_upd = _mlp(hidden_dim * 3, hidden_dim, hidden_dim)

        # 6. Đầu ra Continuous (phủ kín [-1, 1] qua apply_full_range_residual)
        self.ahu_cont_head = _mlp(hidden_dim, hidden_dim, 3)
        self.water_cont_head = _mlp(hidden_dim, hidden_dim, 2)
        self.zone_cont_head = _mlp(hidden_dim, hidden_dim, 2)
        if self.dual_regime:
            self.ahu_heat_head = _mlp(hidden_dim, hidden_dim, 3)
            self.zone_heat_head = _mlp(hidden_dim, hidden_dim, 2)

        # 7. Đầu ra Discrete Logits (Bật/Tắt K cụm AHU + 1 hệ thống nước nóng HWS)
        self.ahu_disc_head = _mlp(hidden_dim, hidden_dim, 1)
        self.water_disc_head = _mlp(hidden_dim, hidden_dim, 1)

        # Zero-init tất cả lớp cuối Actor để vòng 0 khớp chính xác 100% với TeamV1Policy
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

        # Độ lệch chuẩn khám phá trong không gian residual tự do quanh 0 (std ≈ 0.10)
        self.ahu_log_std = nn.Parameter(torch.full((3,), -2.3))
        self.water_log_std = nn.Parameter(torch.full((2,), -2.3))
        self.zone_log_std = nn.Parameter(torch.full((2,), -2.3))
        if self.dual_regime:
            self.ahu_heat_log_std = nn.Parameter(torch.full((3,), -2.3))
            self.zone_heat_log_std = nn.Parameter(torch.full((2,), -2.3))

        # 8. Đầu ước lượng giá trị trạng thái V(s) (Critic tách độc lập gradient)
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

        # Bước C: Cập nhật bộ nhớ thời gian GRUCell qua cổng ReZero (tránh bơm nhiễu vòng đầu)
        h_g_next = self.global_gru(g_spatial.unsqueeze(0), h_global_prev)  # (1, H)
        h_a_next = self.ahu_gru(a_spatial, h_ahu_prev)                     # (K, H)

        h_g = self.global_post_norm(g_spatial + torch.tanh(self.gru_gate_g) * h_g_next.squeeze(0))
        h_a = self.ahu_post_norm(a_spatial + torch.tanh(self.gru_gate_a) * h_a_next)

        # Bước D: Truyền ngược ngữ cảnh không-thời gian xuống từng Zone
        parent_a = h_a[zone_to_ahu]
        g_for_z = h_g.unsqueeze(0).expand(n_zones, -1)
        h_z = h_z + self.zone_upd(torch.cat([h_z, parent_a, g_for_z], dim=-1))

        # Bước E: Xuất không gian residual tự do & không gian hành động Hybrid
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
            guard_ahu, guard_hws = comfort_safety_masks(
                global_feat, ahu_feats, base_ahu_disc, base_hws_disc
            )
            ahu_disc_logits, hws_disc_logit = apply_cold_guard(
                ahu_disc_logits, hws_disc_logit, guard_ahu, guard_hws
            )
        else:
            guard_ahu = torch.zeros_like(base_ahu_disc, dtype=torch.bool)
            guard_hws = torch.zeros_like(base_hws_disc, dtype=torch.bool)

        # Tách hoàn toàn gradient của Critic khỏi Actor Backbone
        raw_critic = torch.cat(
            [
                global_feat,
                ahu_feats.mean(dim=0),
                ahu_feats.max(dim=0).values,
                zone_feats.mean(dim=0),
                zone_feats.max(dim=0).values,
            ],
            dim=-1,
        )
        critic_in = torch.cat(
            [raw_critic, h_g.detach(), h_a.detach().mean(dim=0), h_z.detach().mean(dim=0)],
            dim=-1,
        )
        value = self.value_head(critic_in).squeeze(-1)

        return {
            "ahu_cont_mean": ahu_cont_mean,         # (K, 3) in [-1, 1]
            "water_cont_mean": water_cont_mean,     # (2,)   in [-1, 1]
            "zone_cont_mean": zone_cont_mean,       # (V, 2) in [-1, 1]
            "ahu_raw_mean": ahu_raw_mean,           # (K, 3) không gian tự do quanh 0
            "water_raw_mean": water_raw_mean,       # (2,)
            "zone_raw_mean": zone_raw_mean,         # (V, 2)
            "ahu_disc_logits": ahu_disc_logits,     # (K,)
            "hws_disc_logit": hws_disc_logit,       # ()
            "prior_ahu_logits": prior_ahu_logits,   # (K,)
            "prior_hws_logit": prior_hws_logit,     # ()
            "guard_ahu": guard_ahu,                 # (K,) bool
            "guard_hws": guard_hws,                 # ()   bool
            "is_heat_ahu": is_heat_ahu,             # (K,) bool
            "is_heat_zone": is_heat_zone,           # (V,) bool
            "guard_ahu_cont": guard_ahu_cont,       # (K, 3) bool
            "value": value,                         # ()
            "h_global_next": h_g_next,              # (1, H)
            "h_ahu_next": h_a_next,                 # (K, H)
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

        h_g = self.global_post_norm(g_spatial + torch.tanh(self.gru_gate_g) * h_g_seq)
        h_a = self.ahu_post_norm(a_spatial + torch.tanh(self.gru_gate_a) * h_a_seq)

        # Bước D: Truyền ngược ngữ cảnh xuống từng Zone cho cả T bước cùng lúc
        parent_a = h_a[:, zone_to_ahu, :]
        g_for_z = h_g.unsqueeze(1).expand(t_len, n_zones, -1)
        h_z = h_z + self.zone_upd(torch.cat([h_z, parent_a, g_for_z], dim=-1))

        # Bước E: Xuất đồng loạt toàn bộ đầu ra Actor & Critic
        is_heat_ahu, is_heat_zone = heating_regime_masks(
            ahu_seq, zone_seq, zone_to_ahu, base_ahu_cont_seq, base_ahu_disc_seq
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
                global_seq, ahu_seq, base_ahu_cont_seq, base_ahu_disc_seq, is_heat_ahu
            )
            ahu_raw_mean = torch.where(guard_ahu_cont, torch.zeros_like(ahu_raw_mean), ahu_raw_mean)
        else:
            guard_ahu_cont = torch.zeros_like(ahu_raw_mean, dtype=torch.bool)

        ahu_cont_mean = apply_full_range_residual(
            base_ahu_cont_seq, ahu_raw_mean, residual_scale=self.residual_scale
        )
        water_cont_mean = apply_full_range_residual(
            base_water_cont_seq, water_raw_mean, residual_scale=self.residual_scale
        )
        zone_cont_mean = apply_full_range_residual(
            base_zone_cont_seq, zone_raw_mean, residual_scale=self.residual_scale
        )

        prior_ahu_logits = (2.0 * base_ahu_disc_seq - 1.0) * PRIOR_LOGIT_STRENGTH
        prior_hws_logit = (2.0 * base_hws_disc_seq - 1.0) * PRIOR_LOGIT_STRENGTH

        ahu_disc_logits = prior_ahu_logits + MAX_LOGIT_SHIFT * torch.tanh(
            self.ahu_disc_head(h_a).squeeze(-1)
        )
        hws_disc_logit = prior_hws_logit + MAX_LOGIT_SHIFT * torch.tanh(
            self.water_disc_head(h_g).squeeze(-1)
        )
        if self.safety_guard:
            guard_ahu, guard_hws = comfort_safety_masks(
                global_seq, ahu_seq, base_ahu_disc_seq, base_hws_disc_seq
            )
            ahu_disc_logits, hws_disc_logit = apply_cold_guard(
                ahu_disc_logits, hws_disc_logit, guard_ahu, guard_hws
            )
        else:
            guard_ahu = torch.zeros_like(base_ahu_disc_seq, dtype=torch.bool)
            guard_hws = torch.zeros_like(base_hws_disc_seq, dtype=torch.bool)

        raw_critic = torch.cat(
            [
                global_seq,
                ahu_seq.mean(dim=1),
                ahu_seq.max(dim=1).values,
                zone_seq.mean(dim=1),
                zone_seq.max(dim=1).values,
            ],
            dim=-1,
        )
        critic_in = torch.cat(
            [raw_critic, h_g.detach(), h_a.detach().mean(dim=1), h_z.detach().mean(dim=1)],
            dim=-1,
        )
        values = self.value_head(critic_in).squeeze(-1)

        return {
            "ahu_cont_mean": ahu_cont_mean,         # (T, K, 3)
            "water_cont_mean": water_cont_mean,     # (T, 2)
            "zone_cont_mean": zone_cont_mean,       # (T, V, 2)
            "ahu_raw_mean": ahu_raw_mean,           # (T, K, 3)
            "water_raw_mean": water_raw_mean,       # (T, 2)
            "zone_raw_mean": zone_raw_mean,         # (T, V, 2)
            "ahu_disc_logits": ahu_disc_logits,     # (T, K)
            "hws_disc_logit": hws_disc_logit,       # (T,)
            "prior_ahu_logits": prior_ahu_logits,   # (T, K)
            "prior_hws_logit": prior_hws_logit,     # (T,)
            "guard_ahu": guard_ahu,                 # (T, K) bool
            "guard_hws": guard_hws,                 # (T,)   bool
            "is_heat_ahu": is_heat_ahu,             # (T, K) bool
            "is_heat_zone": is_heat_zone,           # (T, V) bool
            "guard_ahu_cont": guard_ahu_cont,       # (T, K, 3) bool
            "values": values,                       # (T,)
            "h_global_next": h_g_cur,               # (1, H)
            "h_ahu_next": h_a_cur,                  # (K, H)
        }

from __future__ import annotations

import torch
import torch.nn as nn

from smart_buildings.ml.feature_extractor import AHU_DIM, GLOBAL_DIM, ZONE_DIM


def _mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class ResidualHeteroGNN(nn.Module):
    """Foundation Model điều khiển HVAC dựa trên đồ thị phân cấp Global-AHU-Zone."""

    def __init__(self, hidden_dim: int = 64, residual_scale: float = 0.30):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.residual_scale = residual_scale

        # 1. Bộ mã hóa đầu vào cho 3 loại thực thể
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

        # 2. Các khối truyền thông điệp trên đồ thị (Message Passing)
        self.zone_to_ahu_msg = _mlp(hidden_dim, hidden_dim, hidden_dim)
        self.ahu_upd = _mlp(hidden_dim * 4, hidden_dim, hidden_dim)
        self.global_upd = _mlp(hidden_dim * 3, hidden_dim, hidden_dim)
        self.zone_upd = _mlp(hidden_dim * 3, hidden_dim, hidden_dim)

        # 3. Các đầu ra Hành động phần dư (Actor Heads)
        self.ahu_head = _mlp(hidden_dim, hidden_dim, 3)    # (temp, pressure, recirc)
        self.water_head = _mlp(hidden_dim, hidden_dim, 2)  # (water_temp, water_pressure)
        self.zone_head = _mlp(hidden_dim, hidden_dim, 2)   # (damper, reheat)

        # Khởi tạo lớp cuối bằng 0 để hành động ban đầu trùng khớp 100% với TeamV1Policy
        for head in (self.ahu_head, self.water_head, self.zone_head):
            last_linear = head[-1]
            assert isinstance(last_linear, nn.Linear)
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)

        # Độ lệch chuẩn khám phá (Exploration std) khi train RL (PPO)
        self.ahu_log_std = nn.Parameter(torch.full((3,), -2.0))
        self.water_log_std = nn.Parameter(torch.full((2,), -2.0))
        self.zone_log_std = nn.Parameter(torch.full((2,), -2.0))

        # 4. Đầu ước lượng giá trị trạng thái V(s) (Critic Head dùng khi train PPO)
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

        h_g = self.global_enc(global_feat)  # (H,)
        h_a = self.ahu_enc(ahu_feats)       # (K, H)
        h_z = self.zone_enc(zone_feats)     # (V, H)

        # Bước A: Gom thông tin từ các Zone lên cụm AHU quản lý chúng (Mean + Max Pool)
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

        # Bước B: Cập nhật AHU với thông tin từ các Zone con và nút Global
        g_for_a = h_g.unsqueeze(0).expand(n_ahu, -1)
        h_a = h_a + self.ahu_upd(torch.cat([h_a, mean_pool, max_pool, g_for_a], dim=-1))

        # Bước C: Cập nhật nút Global/HWS từ toàn bộ các cụm AHU
        a_mean = h_a.mean(dim=0)
        a_max = torch.relu(h_a).max(dim=0).values
        h_g = h_g + self.global_upd(torch.cat([h_g, a_mean, a_max], dim=-1))

        # Bước D: Truyền ngược ngữ cảnh từ AHU cha & Global xuống từng Zone
        parent_a = h_a[zone_to_ahu]
        g_for_z = h_g.unsqueeze(0).expand(n_zones, -1)
        h_z = h_z + self.zone_upd(torch.cat([h_z, parent_a, g_for_z], dim=-1))

        # Xuất giá trị tinh chỉnh phần dư [-residual_scale, +residual_scale]
        delta_ahu = self.residual_scale * torch.tanh(self.ahu_head(h_a))
        delta_water = self.residual_scale * torch.tanh(self.water_head(h_g))
        delta_zone = self.residual_scale * torch.tanh(self.zone_head(h_z))

        # Ước lượng giá trị Critic V(s)
        critic_in = torch.cat([h_g, h_a.mean(dim=0), h_z.mean(dim=0)], dim=-1)
        value = self.value_head(critic_in).squeeze(-1)

        return {
            "delta_ahu": delta_ahu,       # (K, 3)
            "delta_water": delta_water,   # (2,)
            "delta_zone": delta_zone,     # (V, 2)
            "value": value,               # ()
        }
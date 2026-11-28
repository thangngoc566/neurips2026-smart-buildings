from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from smart_buildings.baselines.team_v1 import TeamV1Policy
from smart_buildings.ml.feature_extractor import BuildingGraphExtractor
from smart_buildings.ml.residual_gnn import ResidualHeteroGNN


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[2] / "checkpoints" / "residual_gnn.pt"
)


class TeamGNNPolicy:
    """Bộ điều khiển AI phần dư trên đồ thị đa tòa nhà."""

    name = "team_gnn"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        checkpoint_path: str | Path | None = None,
    ):
        self.base_policy = TeamV1Policy(building_meta_data, action_spec)
        self.extractor = BuildingGraphExtractor(building_meta_data)
        self.model = ResidualHeteroGNN(hidden_dim=64, residual_scale=0.30)
        self.model.eval()

        ckpt = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT
        if ckpt.exists():
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            state_dict = state["model_state_dict"] if "model_state_dict" in state else state
            self.model.load_state_dict(state_dict)

        # Lưu chỉ mục ánh xạ hành động để cộng phần dư O(1)
        self.temp_indices = list(building_meta_data["temp_indices"])[: self.extractor.n_ahu]
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.recirc_indices = list(building_meta_data["recirculation_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.water_discrete_idx = self.n_discrete - 1

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        # 1. Hành động nền an toàn từ bộ điều khiển vật lý TeamV1Policy
        base_act = self.base_policy.get_action(obs)
        cont = base_act["continuous_action"].copy()
        disc = base_act["discrete_action"]

        # 2. Trích xuất đồ thị tòa nhà & suy luận mạng Neural phần dư
        graph = self.extractor.extract(obs)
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

        # 3. Cộng phần dư vào các AHU đang bật
        for k in range(self.extractor.n_ahu):
            if disc[k] == 0:
                continue
            cont[self.temp_indices[k]] += d_ahu[k, 0]
            if k < len(self.pressure_indices):
                cont[self.pressure_indices[k]] += d_ahu[k, 1]
            if k < len(self.recirc_indices):
                cont[self.recirc_indices[k]] += d_ahu[k, 2]

        # 4. Cộng phần dư vào hệ thống nước nóng HWS (chỉ khi HWS đang bật)
        hws_on = (
            0 <= self.water_discrete_idx < self.n_discrete
            and disc[self.water_discrete_idx] == 1
        )
        if hws_on:
            if self.water_indices:
                cont[self.water_indices[0]] += d_water[0]
            if len(self.pressure_indices) > self.extractor.n_ahu:
                cont[self.pressure_indices[-1]] += d_water[1]

        # 5. Cộng phần dư vào từng hộp VAV của các phòng
        valid_d = self.extractor.zone_damper_act_idx >= 0
        d_act_idx = self.extractor.zone_damper_act_idx[valid_d]
        cont[d_act_idx] += d_zone[valid_d, 0]

        if hws_on:
            valid_r = self.extractor.zone_reheat_act_idx >= 0
            r_act_idx = self.extractor.zone_reheat_act_idx[valid_r]
            cont[r_act_idx] += d_zone[valid_r, 1]

        return {
            "continuous_action": np.clip(cont, -1.0, 1.0).astype(np.float32),
            "discrete_action": disc.astype(np.int32),
        }
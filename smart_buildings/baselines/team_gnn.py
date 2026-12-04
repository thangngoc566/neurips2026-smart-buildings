"""Policy AI Hybrid Không-Thời gian (TeamGNNPolicy v4.1: TeamV1 + Spatio-Temporal GNN-GRU)."""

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
    """Bộ điều khiển AI Hybrid toàn diện (Cạnh vách ngăn + GRU 30 ngày + Bật/Tắt & Liên tục)."""

    name = "team_gnn"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        checkpoint_path: str | Path | None = None,
        safety_guard: bool | None = None,
        residual_scale: float | None = None,
    ):
        """`safety_guard=None` / `residual_scale=None` -> tự đọc theo metadata checkpoint."""
        self.base_policy = TeamV1Policy(building_meta_data, action_spec)
        self.extractor = BuildingGraphExtractor(building_meta_data)
        self.model = ResidualHeteroGNN(hidden_dim=96)
        self.model.eval()
        self.unlock_discrete = True
        self.has_weights = False
        ckpt_guard = False
        ckpt_residual_scale = 1.0

        ckpt = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT
        if ckpt.exists():
            try:
                state = torch.load(ckpt, map_location="cpu", weights_only=True)
                if isinstance(state, dict) and "model_state_dict" in state:
                    self.model.load_state_dict(state["model_state_dict"])
                    self.unlock_discrete = bool(state.get("unlock_discrete", True))
                    ckpt_guard = bool(state.get("safety_guard", False))
                    ckpt_residual_scale = float(state.get("residual_scale", 1.0))
                else:
                    self.model.load_state_dict(state)
                self.has_weights = True
            except RuntimeError:
                print(f"[TeamGNNPolicy] Bỏ qua checkpoint cũ khác kiến trúc ({ckpt.name}), dùng khởi tạo v4.3.")

        self.model.safety_guard = ckpt_guard if safety_guard is None else bool(safety_guard)
        self.model.residual_scale = ckpt_residual_scale if residual_scale is None else float(residual_scale)
        self.h_global, self.h_ahu = self.model.init_hidden(
            self.extractor.n_ahu, device="cpu"
        )

    def reset(self) -> None:
        self.base_policy.reset()
        self.extractor.reset_state()
        self.h_global, self.h_ahu = self.model.init_hidden(
            self.extractor.n_ahu, device="cpu"
        )

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        base_act = self.base_policy.get_action(obs)
        base_parts = self.extractor.decompose_base_action(base_act)
        graph = self.extractor.extract(obs)

        with torch.no_grad():
            out = self.model(
                global_feat=torch.from_numpy(graph["global_feat"]),
                ahu_feats=torch.from_numpy(graph["ahu_feats"]),
                zone_feats=torch.from_numpy(graph["zone_feats"]),
                zone_to_ahu=torch.from_numpy(graph["zone_to_ahu"]),
                zone_edge_index=torch.from_numpy(graph["zone_edge_index"]),
                base_ahu_cont=torch.from_numpy(base_parts["base_ahu_cont"]),
                base_water_cont=torch.from_numpy(base_parts["base_water_cont"]),
                base_zone_cont=torch.from_numpy(base_parts["base_zone_cont"]),
                base_ahu_disc=torch.from_numpy(base_parts["base_ahu_disc"]),
                base_hws_disc=torch.tensor(base_parts["base_hws_disc"], dtype=torch.float32),
                h_global_prev=self.h_global,
                h_ahu_prev=self.h_ahu,
            )
            self.h_global = out["h_global_next"]
            self.h_ahu = out["h_ahu_next"]

            ahu_cont = out["ahu_cont_mean"].clamp(-1.0, 1.0).numpy()
            water_cont = out["water_cont_mean"].clamp(-1.0, 1.0).numpy()
            zone_cont = out["zone_cont_mean"].clamp(-1.0, 1.0).numpy()

            if self.unlock_discrete:
                ahu_disc = (out["ahu_disc_logits"] > 0.0).to(torch.int32).numpy()
                hws_disc = int((out["hws_disc_logit"] > 0.0).item())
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

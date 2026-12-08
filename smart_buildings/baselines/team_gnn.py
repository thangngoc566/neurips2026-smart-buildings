"""Policy AI Hybrid Không-Thời gian (TeamGNNPolicy v4.5: nền TeamV1/TeamV2 + Dual-Regime + Thermo Guard + Climate Router)."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from smart_buildings.baselines.base_policies import LEGACY_BASE, make_base_policy, normalize_base_name
from smart_buildings.ml.feature_extractor import BuildingGraphExtractor
from smart_buildings.ml.residual_gnn import ResidualHeteroGNN


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[2] / "checkpoints" / "residual_gnn.pt"
)


def _load_v4_model(
    ckpt_path: Path,
    safety_guard: bool | None,
    residual_scale: float | None,
    thermo_guard: bool | None,
) -> tuple[ResidualHeteroGNN, bool, bool, dict[str, Any]]:
    """Tự nhận diện kiến trúc v4.1-v4.5 (dual_regime, guards, residual_scale, nền) từ checkpoint."""
    base_info: dict[str, Any] = {"base_policy": LEGACY_BASE, "v2_params": None}
    unlock_discrete = True
    ckpt_guard = False
    ckpt_thermo = False
    ckpt_rs = 1.0

    if ckpt_path.exists():
        try:
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "model_state_dict" in state:
                sd = state["model_state_dict"]
                unlock_discrete = bool(state.get("unlock_discrete", True))
                ckpt_guard = bool(state.get("safety_guard", False))
                ckpt_thermo = bool(state.get("thermo_guard", False))
                ckpt_rs = float(state.get("residual_scale", 1.0))
                base_info["base_policy"] = normalize_base_name(state.get("base_policy"))
                base_info["v2_params"] = state.get("v2_params")
            else:
                sd = state
            is_dual = isinstance(sd, dict) and ("ahu_heat_head.0.weight" in sd)
            model = ResidualHeteroGNN(
                hidden_dim=96,
                safety_guard=ckpt_guard if safety_guard is None else bool(safety_guard),
                residual_scale=ckpt_rs if residual_scale is None else float(residual_scale),
                dual_regime=is_dual,
                thermo_guard=ckpt_thermo if thermo_guard is None else bool(thermo_guard),
            )
            model.load_state_dict(sd, strict=True)
            model.eval()
            return model, unlock_discrete, True, base_info
        except RuntimeError:
            print(f"[TeamGNNPolicy] Bỏ qua checkpoint cũ khác kiến trúc ({ckpt_path.name}), dùng khởi tạo v4.4.")

    fallback = ResidualHeteroGNN(
        hidden_dim=96,
        safety_guard=bool(safety_guard) if safety_guard is not None else False,
        residual_scale=float(residual_scale) if residual_scale is not None else 1.0,
        dual_regime=False,
        thermo_guard=bool(thermo_guard) if thermo_guard is not None else False,
    )
    fallback.eval()
    return fallback, unlock_discrete, False, base_info


class TeamGNNPolicy:
    """Bộ điều khiển AI Hybrid v4.4 (Dual-Regime Sưởi/Mát + Rào vật lý + Bộ định tuyến vùng rét)."""

    name = "team_gnn"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        checkpoint_path: str | Path | None = None,
        safety_guard: bool | None = None,
        residual_scale: float | None = None,
        thermo_guard: bool | None = None,
        cold_checkpoint_path: str | Path | None = None,
        cold_oat_threshold_c: float = 2.0,
        base_policy: str | None = None,
    ):
        """`None` ở các cờ bảo vệ / `base_policy` -> tự đọc theo metadata checkpoint.

        `cold_checkpoint_path` nhận .pt hoặc 'BASE' (alias cũ 'TEAMV1'): trả về hành động của nền khi trời rét.
        """
        self.extractor = BuildingGraphExtractor(building_meta_data)

        ckpt = Path(checkpoint_path) if checkpoint_path else DEFAULT_CHECKPOINT
        self.model, self.unlock_discrete, self.has_weights, base_info = _load_v4_model(
            ckpt, safety_guard, residual_scale, thermo_guard
        )
        self.base_name = normalize_base_name(base_policy or base_info["base_policy"])
        self.base_policy = make_base_policy(
            self.base_name, building_meta_data, action_spec, base_info.get("v2_params")
        )
        self.h_global, self.h_ahu = self.model.init_hidden(
            self.extractor.n_ahu, device="cpu"
        )

        self.cold_oat_threshold_c = float(cold_oat_threshold_c)
        self._oat_buf: deque[float] = deque(maxlen=288)
        self.cold_mode = "none"
        self.cold_model: ResidualHeteroGNN | None = None
        self.cold_unlock_discrete = False
        self.cold_h_global: torch.Tensor | None = None
        self.cold_h_ahu: torch.Tensor | None = None

        cold_str = str(cold_checkpoint_path).strip() if cold_checkpoint_path is not None else ""
        if cold_str.upper() in ("TEAMV1", "BASE"):
            self.cold_mode = "teamv1"
        elif cold_str:
            c_m, c_u, c_ok, c_info = _load_v4_model(
                Path(cold_str), safety_guard, residual_scale, thermo_guard
            )
            if c_ok and normalize_base_name(c_info["base_policy"]) != self.base_name:
                print(
                    f"[TeamGNNPolicy] cold_checkpoint {cold_str} train trên nền {c_info['base_policy']} "
                    f"khác nền {self.base_name} -> vùng rét dùng nền."
                )
                self.cold_mode = "teamv1"
            elif c_ok:
                self.cold_mode = "model"
                self.cold_model = c_m
                self.cold_unlock_discrete = c_u
                self.cold_h_global, self.cold_h_ahu = c_m.init_hidden(
                    self.extractor.n_ahu, device="cpu"
                )
            else:
                print(f"[TeamGNNPolicy] Không nạp được cold_checkpoint {cold_str} -> fallback vùng rét về TEAMV1.")
                self.cold_mode = "teamv1"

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

            if use_cold and self.cold_mode == "teamv1":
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

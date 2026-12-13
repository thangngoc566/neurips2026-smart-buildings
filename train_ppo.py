"""Hệ thống Huấn luyện PPO Đa Tiến Trình Chuẩn Thi Đấu (Version 4.2 — 60 kịch bản Train x 30 ngày).

Nâng cấp v4.2 so với v4.1 (rút ra từ log train 405 vòng của v4.1):
- Dữ liệu: Train = 5 tòa nhà có sẵn + 6 tòa nhà sinh mới (60 kịch bản); Validation = building_train_8
  (6 TP) + 2 tòa nhà sinh mới; Test (eval_test.py) = 2 tòa nhà sinh mới x 12 dải thời tiết chưa thấy.
- Rào an toàn vùng lạnh trong model (`--safety-guard`, mặc định bật).
- Worker lệch pha 2 ngày/worker + rollout 576 bước (2 ngày) -> mỗi lần cập nhật trộn ngày thường/cuối tuần.
- Validation: 1 ngày khởi động (Chủ nhật, không chấm) + 2 ngày chấm từ Thứ Hai; chia việc động cho worker rảnh.
- Cổng chọn checkpoint an toàn: so với TeamV1 đo lại mỗi phiên, loại bản nào tệ hơn TeamV1 > 5% ở BẤT KỲ
  kịch bản Validation nào; lưu MỌI checkpoint Validation (`*_itNNNN.pt`) + `val_history.csv`.
- LR cosine + mở khóa công tắc theo TIẾN ĐỘ THỜI GIAN (dùng trọn `--max-hours`, không dừng sớm ở 6h).

--- Mô tả gốc v4.1 ---

Thiết kế tối ưu cho máy chủ `GPU T4 x2` của Kaggle (4 nhân CPU, 30 GB RAM, phiên 12h):
1. Chạy song song 4 Worker độc lập (`multiprocessing` spawn-safe trên cả Linux & Windows):
   - Mỗi Worker giữ đúng 1 kịch bản trong RAM (~1.5 GB tổng cộng cho cả 4 Worker -> không bao giờ tràn RAM).
   - Mỗi kịch bản đi LIỀN MẠCH từ Bước 0 đến hết Bước 8,640 (đủ 30/30 ngày, giữ nguyên trạng thái
     ẩn `GRU` xuyên suốt cả tháng) rồi mới chuyển sang kịch bản kế tiếp!
2. Huấn luyện chuỗi thời gian Vectorized Truncated BPTT (`seq_len = 16`) trên GPU cho `GRUCell`.
3. Bản vá ổn định hóa PPO v4.1:
   - Tách độc lập gradient Critic khỏi Actor Backbone + Clipped Huber Value Loss (`reward_scale = 1.0`).
   - Lấy mẫu Gaussian đối xứng trong không gian residual tự do quanh 0 trước `apply_full_range_residual`.
   - Thuần hóa nhánh Discrete: bỏ Entropy Bonus khỏi Bernoulli, neo KL nhẹ về prior, warmup 35% đầu.
   - Chốt phanh KL early stopping (`target_kl = 0.03`).
4. Cổng kiểm duyệt Best Validation 6 thành phố song song trên 4 Worker (`>= 576` bước/thành phố)
   + Hẹn giờ dừng an toàn trước mốc 12h (`--max-hours 11.0`) và nạp nối tiếp (`--resume-from`).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import multiprocessing as mp
from multiprocessing.connection import Connection, wait as mp_wait
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Normal, kl_divergence

from smart_buildings.baselines.team_v1 import TeamV1Policy
from smart_buildings.baselines.team_v2 import TeamV2Policy
from smart_buildings.evaluate import (
    create_building_meta_data,
    load_hybrid_environment,
)
from smart_buildings.ml.feature_extractor import BuildingGraphExtractor
from smart_buildings.ml.residual_gnn import ResidualHeteroGNN, apply_full_range_residual
from smart_buildings.ml.scenario_split import (
    build_split,
    calib12_scenarios,
    climate_bucket,
    short_key,
    weather_mean_temp_c,
)


def _interleave_temp_bucket(dirs: list[Path], rng: random.Random) -> list[str]:
    """Xếp xen kẽ các dải nhiệt độ (cực trị & ôn hòa) và các tòa nhà trong cùng nhóm khí hậu."""
    if len(dirs) <= 1:
        return [d.as_posix() for d in dirs]

    ranked = sorted(dirs, key=lambda d: (weather_mean_temp_c(d.name), rng.random()))
    n_q = min(4, len(ranked))
    quartiles: list[list[Path]] = [[] for _ in range(n_q)]
    q_size = math.ceil(len(ranked) / n_q)
    for idx, d in enumerate(ranked):
        quartiles[min(n_q - 1, idx // q_size)].append(d)
    for q in quartiles:
        rng.shuffle(q)

    # Đan xen từ hai cực vào giữa (VD: 0, 3, 1, 2) để các kịch bản cực đoan phân tán đều
    q_order = list(range(n_q))
    if n_q == 4:
        q_order = [0, 3, 1, 2]
    elif n_q == 3:
        q_order = [0, 2, 1]

    ordered: list[str] = []
    max_len = max(len(q) for q in quartiles)
    for col in range(max_len):
        for qi in q_order:
            if col < len(quartiles[qi]):
                ordered.append(quartiles[qi][col].as_posix())
    return ordered


def partition_scenarios_balanced(
    all_dirs: list[Path], num_workers: int, seed: int = 42
) -> list[list[str]]:
    """Chia kịch bản phân tầng 5 miền khí hậu cho Worker song song (chống quên Rét sâu & Cực nóng ở v5.3).

    Với >= 4 Worker và đủ dữ liệu 5 miền:
    - Worker 0: quay vòng 2 Rét sâu (<-5C) : 1 Lạnh (-5..8C) -> giữ tải rét sâu liên tục mỗi lượt.
    - Worker 1: quay vòng 1 Cực nóng (>=32C) : 1 Nóng (25..32C) -> giữ tải Phoenix cực nóng liên tục.
    - Worker 2: xen kẽ phần Lạnh (-5..8C) & Nóng (25..32C) còn lại để bao phủ đủ 60 kịch bản.
    - Worker 3+: đảm nhận nhóm Ôn hòa (8..25C).
    """
    rng = random.Random(seed)
    arctic: list[Path] = []
    cold: list[Path] = []
    mild: list[Path] = []
    warm: list[Path] = []
    ext_hot: list[Path] = []

    for d in all_dirs:
        t_c = weather_mean_temp_c(d.name)
        if t_c < -5.0:
            arctic.append(d)
        elif t_c < 8.0:
            cold.append(d)
        elif t_c < 25.0:
            mild.append(d)
        elif t_c < 32.0:
            warm.append(d)
        else:
            ext_hot.append(d)

    arc_s = _interleave_temp_bucket(arctic, rng)
    cld_s = _interleave_temp_bucket(cold, rng)
    mld_s = _interleave_temp_bucket(mild, rng)
    wrm_s = _interleave_temp_bucket(warm, rng)
    hot_s = _interleave_temp_bucket(ext_hot, rng)

    queues: list[list[str]] = [[] for _ in range(max(1, num_workers))]
    if num_workers >= 4 and arc_s and hot_s:
        # Worker 0: 2 Arctic : 1 Cold (luôn phủ rét sâu ở 2/3 số kịch bản)
        w0_len = max(18, len(arc_s) * 2)
        ia = ic = 0
        for s in range(w0_len):
            if s % 3 != 2 or not cld_s:
                queues[0].append(arc_s[ia % len(arc_s)])
                ia += 1
            else:
                queues[0].append(cld_s[ic % len(cld_s)])
                ic += 1

        # Worker 1: 1 Extreme-Hot : 1 Warm (luôn phủ cực nóng >= 32C ở 1/2 số kịch bản)
        w1_len = max(18, len(hot_s) * 3)
        ie = iw = 0
        for s in range(w1_len):
            if s % 2 == 0 or not wrm_s:
                queues[1].append(hot_s[ie % len(hot_s)])
                ie += 1
            else:
                queues[1].append(wrm_s[iw % len(wrm_s)])
                iw += 1

        # Worker 2: xen kẽ Cold & Warm (ưu tiên phần tử chưa xuất hiện ở đầu W0/W1)
        cw_pool: list[str] = []
        max_cw = max(len(cld_s), len(wrm_s))
        for i in range(max_cw):
            if i < len(cld_s):
                cw_pool.append(cld_s[(ic + i) % len(cld_s)])
            if i < len(wrm_s):
                cw_pool.append(wrm_s[(iw + i) % len(wrm_s)])
        if not cw_pool:
            cw_pool = list(mld_s) if mld_s else [d.as_posix() for d in all_dirs]
        queues[2] = cw_pool

        # Worker 3+: Ôn hòa (fallback nếu trống)
        rem_pool = list(mld_s) if mld_s else [d.as_posix() for d in all_dirs]
        for i, p_str in enumerate(rem_pool):
            queues[3 + (i % (num_workers - 3))].append(p_str)
        return queues

    # Fallback cho < 4 Worker (hoặc --no-generated thiếu dải): rải tròn xen kẽ đều 5 miền
    tiers = [lst for lst in (arc_s, hot_s, cld_s, wrm_s, mld_s) if lst]
    merged: list[str] = []
    if tiers:
        max_t = max(len(lst) for lst in tiers)
        for col in range(max_t):
            for lst in tiers:
                if col < len(lst):
                    merged.append(lst[col])
    for i, p_str in enumerate(merged):
        queues[i % len(queues)].append(p_str)
    return queues


def _active_cont_stds(
    model: ResidualHeteroGNN,
    is_heat_ahu: torch.Tensor,
    is_heat_zone: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lấy exploration std tương ứng chế độ Sưởi/Làm mát với sàn -2.8 tránh sụt khám phá về cuối phiên."""
    std_water = torch.exp(model.water_log_std.clamp(-2.8, -1.0))
    std_ahu_cool = torch.exp(model.ahu_log_std.clamp(-2.8, -1.0))
    std_zone_cool = torch.exp(model.zone_log_std.clamp(-2.8, -1.0))
    if model.dual_regime:
        std_ahu_heat = torch.exp(model.ahu_heat_log_std.clamp(-2.8, -1.0))
        std_zone_heat = torch.exp(model.zone_heat_log_std.clamp(-2.8, -1.0))
        std_ahu = torch.where(is_heat_ahu.unsqueeze(-1), std_ahu_heat, std_ahu_cool)
        std_zone = torch.where(is_heat_zone.unsqueeze(-1), std_zone_heat, std_zone_cool)
    else:
        std_ahu = std_ahu_cool.expand(*is_heat_ahu.shape, 3)
        std_zone = std_zone_cool.expand(*is_heat_zone.shape, 2)
    return std_ahu, std_water, std_zone


def evaluate_hybrid_log_prob(
    model: ResidualHeteroGNN,
    out: dict[str, torch.Tensor],
    act_ahu_raw: torch.Tensor,
    act_water_raw: torch.Tensor,
    act_zone_raw: torch.Tensor,
    act_ahu_disc: torch.Tensor,
    act_hws_disc: torch.Tensor,
    zone_to_ahu: torch.Tensor,
    unlock_discrete: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tính log_prob & entropy chuẩn hóa trong không gian residual (mask AHU tắt & rào vật lý/công tắc)."""
    std_ahu, std_water, std_zone = _active_cont_stds(
        model, out["is_heat_ahu"], out["is_heat_zone"]
    )

    dist_ahu = Normal(out["ahu_raw_mean"], std_ahu)
    dist_water = Normal(out["water_raw_mean"], std_water)
    dist_zone = Normal(out["zone_raw_mean"], std_zone)

    ahu_on_mask = act_ahu_disc > 0.5
    zone_ahu_on = ahu_on_mask[zone_to_ahu]
    free_ahu_cont = ahu_on_mask.unsqueeze(-1) & (~out["guard_ahu_cont"])
    hws_on = bool(act_hws_disc.item() > 0.5)

    lp_parts: list[torch.Tensor] = []
    ent_parts: list[torch.Tensor] = []

    if zone_ahu_on.any():
        lp_parts.append(dist_zone.log_prob(act_zone_raw)[zone_ahu_on, 0].mean())
        ent_parts.append(dist_zone.entropy()[zone_ahu_on, 0].mean())

    if free_ahu_cont.any():
        lp_parts.append(dist_ahu.log_prob(act_ahu_raw)[free_ahu_cont].mean())
        ent_parts.append(dist_ahu.entropy()[free_ahu_cont].mean())

    if hws_on:
        lp_parts.append(dist_water.log_prob(act_water_raw).mean())
        lp_parts.append(dist_zone.log_prob(act_zone_raw)[:, 1].mean())
        ent_parts.append(dist_water.entropy().mean())
        ent_parts.append(dist_zone.entropy()[:, 1].mean())

    if lp_parts:
        cont_lp = torch.stack(lp_parts).mean()
        cont_ent = torch.stack(ent_parts).mean()
    else:
        cont_lp = out["zone_raw_mean"].new_zeros(())
        cont_ent = out["zone_raw_mean"].new_zeros(())

    if unlock_discrete:
        dist_ahu_d = Bernoulli(logits=out["ahu_disc_logits"])
        dist_hws_d = Bernoulli(logits=out["hws_disc_logit"])
        dtype = act_ahu_raw.dtype
        free_ahu = (~out["guard_ahu"]).to(dtype)
        free_hws = (~out["guard_hws"]).to(dtype)
        free_ahu_cnt = free_ahu.sum()
        has_free_ahu = (free_ahu_cnt > 0.5).to(dtype)
        ahu_disc_lp = (dist_ahu_d.log_prob(act_ahu_disc) * free_ahu).sum() / free_ahu_cnt.clamp(min=1.0)
        hws_disc_lp = dist_hws_d.log_prob(act_hws_disc)
        d_cnt = has_free_ahu + free_hws
        disc_lp = torch.where(
            d_cnt > 0.0,
            (has_free_ahu * ahu_disc_lp + free_hws * hws_disc_lp) / d_cnt.clamp(min=1.0),
            torch.zeros_like(cont_lp),
        )
        return cont_lp + 0.50 * disc_lp, cont_ent

    return cont_lp, cont_ent


def _make_base_policy(
    base_policy_name: str,
    meta: dict[str, Any],
    action_spec: Any,
) -> TeamV1Policy | TeamV2Policy:
    if str(base_policy_name).lower() == "team_v2":
        return TeamV2Policy(meta, action_spec)
    return TeamV1Policy(meta, action_spec)


def _peek_base_action(
    base_policy: TeamV1Policy | TeamV2Policy,
    obs: np.ndarray,
) -> dict[str, np.ndarray]:
    """Lấy hành động nền tại bước bootstrap mà không làm thay đổi trạng thái nội bộ."""
    if isinstance(base_policy, TeamV2Policy):
        saved = base_policy.get_state()
        try:
            return base_policy.get_action(obs)
        finally:
            base_policy.set_state(saved)
    _ = base_policy._active_window(obs)  # no state mutation
    pid_copy = {k: dict(v) for k, v in base_policy.pid_state.items()}
    w_int_copy = base_policy._water_integral
    try:
        return base_policy.get_action(obs)
    finally:
        base_policy.pid_state = pid_copy
        base_policy._water_integral = w_int_copy


class EpisodeState:
    """Giữ nguyên môi trường + trạng thái GRU xuyên suốt 8,640 bước (đủ 30/30 ngày)."""

    def __init__(self, scenario_dir: Path, hidden_dim: int = 96, base_policy_name: str = "team_v2"):
        self.scenario_dir = scenario_dir
        self.name = f"{scenario_dir.parent.name}/{scenario_dir.name}"
        self.env = load_hybrid_environment(scenario_dir / "config.gin")
        self.env.metrics_path = None
        self.meta = create_building_meta_data(self.env, scenario_dir)
        self.action_spec = self.env.action_spec()

        self.base_policy_name = str(base_policy_name).lower()
        self.base_policy = _make_base_policy(self.base_policy_name, self.meta, self.action_spec)
        self.extractor = BuildingGraphExtractor(self.meta)
        self.hidden_dim = hidden_dim

        obs, _ = self.env.reset()
        self.obs: np.ndarray = obs
        self.step_count = 0
        self.h_global = torch.zeros((1, hidden_dim), dtype=torch.float32)
        self.h_ahu = torch.zeros((self.extractor.n_ahu, hidden_dim), dtype=torch.float32)

    def preroll(self, n_steps: int) -> None:
        """Chạy trước `n_steps` bước bằng base_policy (không học) để các worker lệch pha ngày trong tuần."""
        for _ in range(max(0, min(n_steps, 8640 - 288))):
            act = self.base_policy.get_action(self.obs)
            self.extractor.extract(self.obs)  # giữ bộ đệm cảm biến (dT, OAT 1h) liên tục
            obs, _, term, trunc, _ = self.env.step(act)
            self.step_count += 1
            self.obs = obs
            if term or trunc:
                break


def _worker_process_loop(
    worker_id: int,
    conn: Connection,
    scenario_queue: list[str],
    hidden_dim: int,
    gamma: float,
    gae_lambda: float,
    seed: int,
    safety_guard: bool = True,
    residual_scale: float = 1.0,
    preroll_steps: int = 0,
    dual_regime: bool = False,
    thermo_guard: bool = False,
    base_policy_name: str = "team_v2",
) -> None:
    """Tiến trình Worker độc lập trên 1 nhân CPU: chạy nối tiếp trọn 8,640 bước mỗi kịch bản."""
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    torch.set_num_threads(1)
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)
    torch.manual_seed(seed + worker_id)

    model = ResidualHeteroGNN(
        hidden_dim=hidden_dim,
        safety_guard=safety_guard,
        residual_scale=residual_scale,
        dual_regime=dual_regime,
        thermo_guard=thermo_guard,
    )
    model.eval()

    q_idx = 0
    active_ep: EpisodeState | None = None
    pending_preroll = preroll_steps

    def get_or_advance_episode(force_next: bool = False) -> EpisodeState:
        nonlocal active_ep, q_idx, pending_preroll
        if active_ep is None or force_next:
            active_ep = None
            gc.collect()
            scen_path = Path(scenario_queue[q_idx % len(scenario_queue)])
            q_idx += 1
            active_ep = EpisodeState(scen_path, hidden_dim=hidden_dim, base_policy_name=base_policy_name)
            if pending_preroll > 0:
                # Chỉ kịch bản ĐẦU TIÊN được chạy trước -> độ lệch pha giữ nguyên cho cả phiên
                active_ep.preroll(pending_preroll)
                pending_preroll = 0
        return active_ep

    try:
        while True:
            cmd = conn.recv()
            op = cmd[0]

            if op == "close":
                break

            if op == "rollout":
                _, state_dict, num_steps, unlock_discrete = cmd
                model.load_state_dict(state_dict)
                model.eval()

                ep = get_or_advance_episode(force_next=False)
                traj: list[dict[str, Any]] = []
                raw_reward_sum = 0.0
                last_scen_name = ep.name
                start_day = ep.step_count // 288 + 1

                for _ in range(num_steps):
                    obs = ep.obs
                    base_act = ep.base_policy.get_action(obs)
                    base_parts = ep.extractor.decompose_base_action(base_act)
                    graph = ep.extractor.extract(obs)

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

                    h_g_in = ep.h_global.clone()
                    h_a_in = ep.h_ahu.clone()

                    with torch.no_grad():
                        out = model(
                            g_t, a_t, z_t, z2a_t, ze_t,
                            b_ahu_c, b_wat_c, b_zon_c, b_ahu_d, b_hws_d,
                            h_g_in, h_a_in,
                        )
                        ep.h_global = out["h_global_next"]
                        ep.h_ahu = out["h_ahu_next"]

                        std_ahu, std_water, std_zone = _active_cont_stds(
                            model, out["is_heat_ahu"], out["is_heat_zone"]
                        )
                        # Lấy mẫu Gaussian đối xứng trong không gian residual tự do quanh 0
                        act_ahu_raw = out["ahu_raw_mean"] + std_ahu * torch.randn_like(out["ahu_raw_mean"])
                        act_ahu_raw = torch.where(
                            out["guard_ahu_cont"], torch.zeros_like(act_ahu_raw), act_ahu_raw
                        )
                        act_wat_raw = out["water_raw_mean"] + std_water * torch.randn_like(out["water_raw_mean"])
                        act_zon_raw = out["zone_raw_mean"] + std_zone * torch.randn_like(out["zone_raw_mean"])

                        if unlock_discrete:
                            act_ahu_d = Bernoulli(logits=out["ahu_disc_logits"]).sample()
                            act_hws_d = Bernoulli(logits=out["hws_disc_logit"]).sample()
                        else:
                            act_ahu_d = b_ahu_d.clone()
                            act_hws_d = b_hws_d.clone()

                        old_lp, _ = evaluate_hybrid_log_prob(
                            model, out,
                            act_ahu_raw, act_wat_raw, act_zon_raw,
                            act_ahu_d, act_hws_d,
                            zone_to_ahu=z2a_t,
                            unlock_discrete=unlock_discrete,
                        )

                        env_ahu_c = apply_full_range_residual(
                            b_ahu_c, act_ahu_raw, residual_scale=model.residual_scale
                        ).clamp(-1.0, 1.0).numpy()
                        env_wat_c = apply_full_range_residual(
                            b_wat_c, act_wat_raw, residual_scale=model.residual_scale
                        ).clamp(-1.0, 1.0).numpy()
                        env_zon_c = apply_full_range_residual(
                            b_zon_c, act_zon_raw, residual_scale=model.residual_scale
                        ).clamp(-1.0, 1.0).numpy()

                    env_act = ep.extractor.compose_env_action(
                        base_act=base_act,
                        ahu_cont=env_ahu_c,
                        water_cont=env_wat_c,
                        zone_cont=env_zon_c,
                        ahu_disc=act_ahu_d.to(torch.int32).numpy(),
                        hws_disc=int(act_hws_d.item() > 0.5),
                    )

                    next_obs, reward, terminated, truncated, _ = ep.env.step(env_act)
                    ep.step_count += 1
                    done = bool(terminated or truncated or ep.step_count >= 8640)
                    raw_reward_sum += float(reward)

                    traj.append(
                        {
                            "global_feat": graph["global_feat"],
                            "ahu_feats": graph["ahu_feats"],
                            "zone_feats": graph["zone_feats"],
                            "zone_to_ahu": graph["zone_to_ahu"],
                            "zone_edge_index": graph["zone_edge_index"],
                            "base_ahu_cont": base_parts["base_ahu_cont"],
                            "base_water_cont": base_parts["base_water_cont"],
                            "base_zone_cont": base_parts["base_zone_cont"],
                            "base_ahu_disc": base_parts["base_ahu_disc"],
                            "base_hws_disc": float(base_parts["base_hws_disc"]),
                            "h_g_in": h_g_in.numpy(),
                            "h_a_in": h_a_in.numpy(),
                            "act_ahu_raw": act_ahu_raw.numpy(),
                            "act_water_raw": act_wat_raw.numpy(),
                            "act_zone_raw": act_zon_raw.numpy(),
                            "act_ahu_disc": act_ahu_d.numpy(),
                            "act_hws_disc": float(act_hws_d.item()),
                            "old_lp": float(old_lp.item()),
                            "value": float(out["value"].item()),
                            "reward": float(reward),
                            "done": done,
                        }
                    )

                    if done:
                        last_scen_name = ep.name
                        ep = get_or_advance_episode(force_next=True)
                    else:
                        ep.obs = next_obs

                # Ước lượng bootstrap next_val cuối chuỗi mà không làm hỏng bộ đệm cảm biến của ep
                if traj[-1]["done"]:
                    next_val = 0.0
                else:
                    saved_prev = (
                        None
                        if ep.extractor._prev_zone_temps is None
                        else ep.extractor._prev_zone_temps.copy()
                    )
                    saved_oat = list(ep.extractor._oat_history)
                    b_act_peek = _peek_base_action(ep.base_policy, ep.obs)

                    b_parts_peek = ep.extractor.decompose_base_action(b_act_peek)
                    g_peek = ep.extractor.extract(ep.obs)
                    ep.extractor._prev_zone_temps = saved_prev
                    ep.extractor._oat_history.clear()
                    ep.extractor._oat_history.extend(saved_oat)

                    with torch.no_grad():
                        out_peek = model(
                            torch.from_numpy(g_peek["global_feat"]),
                            torch.from_numpy(g_peek["ahu_feats"]),
                            torch.from_numpy(g_peek["zone_feats"]),
                            torch.from_numpy(g_peek["zone_to_ahu"]),
                            torch.from_numpy(g_peek["zone_edge_index"]),
                            torch.from_numpy(b_parts_peek["base_ahu_cont"]),
                            torch.from_numpy(b_parts_peek["base_water_cont"]),
                            torch.from_numpy(b_parts_peek["base_zone_cont"]),
                            torch.from_numpy(b_parts_peek["base_ahu_disc"]),
                            torch.tensor(b_parts_peek["base_hws_disc"], dtype=torch.float32),
                            ep.h_global,
                            ep.h_ahu,
                        )
                        next_val = float(out_peek["value"].item())

                gae = 0.0
                for step_d in reversed(traj):
                    non_term = 0.0 if step_d["done"] else 1.0
                    delta = step_d["reward"] + gamma * next_val * non_term - step_d["value"]
                    gae = delta + gamma * gae_lambda * non_term * gae
                    step_d["adv"] = float(gae)
                    step_d["ret"] = float(gae + step_d["value"])
                    next_val = step_d["value"]

                end_day = 30 if traj[-1]["done"] else (ep.step_count // 288)
                info_tag = f"{last_scen_name}(d{start_day}->d{max(start_day, end_day)})"
                conn.send((traj, raw_reward_sum, info_tag))

            elif op == "eval_scen":
                # Chấm 1 kịch bản: `warmup_steps` không chấm (Chủ nhật, làm nóng GRU) + `score_steps` chấm.
                # mode="base" -> TeamV1 thuần (mốc so sánh), mode="model" -> policy tất định.
                _, state_dict, scen_dir_str, warmup_steps, score_steps, unlock_discrete, mode = cmd
                if mode == "model":
                    model.load_state_dict(state_dict)
                    model.eval()

                val_ep = EpisodeState(Path(scen_dir_str), hidden_dim=hidden_dim, base_policy_name=base_policy_name)
                tot_r = 0.0
                scored = 0
                for t in range(warmup_steps + score_steps):
                    obs = val_ep.obs
                    b_act = val_ep.base_policy.get_action(obs)
                    if mode == "base":
                        env_act = b_act
                    else:
                        b_parts = val_ep.extractor.decompose_base_action(b_act)
                        g = val_ep.extractor.extract(obs)
                        with torch.no_grad():
                            out = model(
                                torch.from_numpy(g["global_feat"]),
                                torch.from_numpy(g["ahu_feats"]),
                                torch.from_numpy(g["zone_feats"]),
                                torch.from_numpy(g["zone_to_ahu"]),
                                torch.from_numpy(g["zone_edge_index"]),
                                torch.from_numpy(b_parts["base_ahu_cont"]),
                                torch.from_numpy(b_parts["base_water_cont"]),
                                torch.from_numpy(b_parts["base_zone_cont"]),
                                torch.from_numpy(b_parts["base_ahu_disc"]),
                                torch.tensor(b_parts["base_hws_disc"], dtype=torch.float32),
                                val_ep.h_global,
                                val_ep.h_ahu,
                            )
                            val_ep.h_global = out["h_global_next"]
                            val_ep.h_ahu = out["h_ahu_next"]
                            ahu_c = out["ahu_cont_mean"].clamp(-1.0, 1.0).numpy()
                            wat_c = out["water_cont_mean"].clamp(-1.0, 1.0).numpy()
                            zon_c = out["zone_cont_mean"].clamp(-1.0, 1.0).numpy()
                            if unlock_discrete:
                                ahu_d = (out["ahu_disc_logits"] > 0.0).to(torch.int32).numpy()
                                hws_d = int((out["hws_disc_logit"] > 0.0).item())
                            else:
                                ahu_d = b_parts["base_ahu_disc"].astype(np.int32)
                                hws_d = int(b_parts["base_hws_disc"])
                        env_act = val_ep.extractor.compose_env_action(
                            b_act, ahu_c, wat_c, zon_c, ahu_d, hws_d
                        )
                    next_obs, r, term, trunc, _ = val_ep.env.step(env_act)
                    if t >= warmup_steps:
                        tot_r += float(r)
                        scored += 1
                    val_ep.obs = next_obs
                    if term or trunc:
                        break

                del val_ep
                gc.collect()
                # Điểm thi = |trung bình reward mỗi bước| -> càng thấp càng tốt
                conn.send((short_key(scen_dir_str), abs(tot_r / max(1, scored))))
    finally:
        conn.close()


class ParallelEnvPool:
    """Điều phối 4 tiến trình Worker song song cho cả Rollout và Validation."""

    def __init__(
        self,
        worker_queues: list[list[str]],
        hidden_dim: int = 96,
        gamma: float = 0.98,
        gae_lambda: float = 0.95,
        seed: int = 42,
        safety_guard: bool = True,
        residual_scale: float = 1.0,
        stagger_steps: int = 0,
        dual_regime: bool = False,
        thermo_guard: bool = False,
        base_policy_name: str = "team_v2",
    ):
        ctx = mp.get_context("spawn")
        self.num_workers = len(worker_queues)
        self.conns: list[Connection] = []
        self.procs: list[mp.Process] = []

        for w_id, w_queue in enumerate(worker_queues):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(
                target=_worker_process_loop,
                args=(
                    w_id, child_conn, w_queue, hidden_dim, gamma, gae_lambda, seed,
                    safety_guard, residual_scale, w_id * stagger_steps,
                    dual_regime, thermo_guard, base_policy_name,
                ),
                daemon=True,
            )
            p.start()
            child_conn.close()
            self.conns.append(parent_conn)
            self.procs.append(p)

    def collect_parallel_rollouts(
        self,
        cpu_state_dict: dict[str, torch.Tensor],
        num_steps: int,
        unlock_discrete: bool,
    ) -> tuple[list[list[dict[str, Any]]], float, list[str]]:
        for conn in self.conns:
            conn.send(("rollout", cpu_state_dict, num_steps, unlock_discrete))
        trajs: list[list[dict[str, Any]]] = []
        total_raw_r = 0.0
        tags: list[str] = []
        for conn in self.conns:
            tr, raw_r, tag = conn.recv()
            trajs.append(tr)
            total_raw_r += raw_r
            tags.append(tag)
        return trajs, total_raw_r, tags

    def evaluate_validation_parallel(
        self,
        cpu_state_dict: dict[str, torch.Tensor] | None,
        val_scen_dirs: list[str],
        warmup_steps: int,
        score_steps: int,
        unlock_discrete: bool,
        mode: str = "model",
    ) -> tuple[float, dict[str, float]]:
        """Chia động từng kịch bản Validation cho worker rảnh (tòa nhà to/nhỏ không bắt nhau chờ)."""
        per_scen: dict[str, float] = {}
        pending = list(val_scen_dirs)
        idle = list(range(self.num_workers))
        busy: dict[Connection, int] = {}
        while pending or busy:
            while pending and idle:
                w_i = idle.pop(0)
                self.conns[w_i].send(
                    ("eval_scen", cpu_state_dict, pending.pop(0), warmup_steps, score_steps,
                     unlock_discrete, mode)
                )
                busy[self.conns[w_i]] = w_i
            for c in mp_wait(list(busy.keys())):
                key, mae = c.recv()
                per_scen[key] = mae
                idle.append(busy.pop(c))
        ordered = {short_key(d): per_scen[short_key(d)] for d in val_scen_dirs}
        return float(np.mean(list(ordered.values()))), ordered

    def close(self) -> None:
        for conn in self.conns:
            try:
                conn.send(("close",))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


def evaluate_hybrid_log_prob_sequence(
    model: ResidualHeteroGNN,
    out: dict[str, torch.Tensor],
    act_ahu_raw_seq: torch.Tensor,
    act_water_raw_seq: torch.Tensor,
    act_zone_raw_seq: torch.Tensor,
    act_ahu_disc_seq: torch.Tensor,
    act_hws_disc_seq: torch.Tensor,
    zone_to_ahu: torch.Tensor,
    unlock_discrete: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tính đồng loạt vector log_prob (T,) & entropy (T,) trong không gian residual (mask AHU tắt & rào vật lý/công tắc)."""
    std_ahu, std_water, std_zone = _active_cont_stds(
        model, out["is_heat_ahu"], out["is_heat_zone"]
    )

    dist_ahu = Normal(out["ahu_raw_mean"], std_ahu)
    dist_water = Normal(out["water_raw_mean"], std_water)
    dist_zone = Normal(out["zone_raw_mean"], std_zone)

    z_lp = dist_zone.log_prob(act_zone_raw_seq)
    z_ent = dist_zone.entropy()
    dtype = act_ahu_raw_seq.dtype

    ahu_on_mask = act_ahu_disc_seq > 0.5
    zone_ahu_on = ahu_on_mask[:, zone_to_ahu]  # (T, V)
    za_f = zone_ahu_on.to(dtype)
    za_cnt = za_f.sum(dim=-1)
    has_za = (za_cnt > 0.5).to(dtype)

    za_lp = (z_lp[:, :, 0] * za_f).sum(dim=-1) / za_cnt.clamp(min=1.0)
    za_ent = (z_ent[:, :, 0] * za_f).sum(dim=-1) / za_cnt.clamp(min=1.0)
    lp_sum = has_za * za_lp
    ent_sum = has_za * za_ent
    num_parts = has_za.clone()

    free_ahu_cont = ahu_on_mask.unsqueeze(-1) & (~out["guard_ahu_cont"])  # (T, K, 3)
    fa_f = free_ahu_cont.to(dtype)
    fa_cnt = fa_f.sum(dim=(-2, -1))
    has_fa = (fa_cnt > 0.5).to(dtype)

    ahu_lp_sum = (dist_ahu.log_prob(act_ahu_raw_seq) * fa_f).sum(dim=(-2, -1))
    ahu_ent_sum = (dist_ahu.entropy() * fa_f).sum(dim=(-2, -1))
    lp_sum = lp_sum + has_fa * ahu_lp_sum / fa_cnt.clamp(min=1.0)
    ent_sum = ent_sum + has_fa * ahu_ent_sum / fa_cnt.clamp(min=1.0)
    num_parts = num_parts + has_fa

    hws_on_f = (act_hws_disc_seq > 0.5).to(dtype)
    w_lp = dist_water.log_prob(act_water_raw_seq).mean(dim=-1)
    w_ent = dist_water.entropy().mean(dim=-1)
    z_r1_lp = z_lp[:, :, 1].mean(dim=-1)
    z_r1_ent = z_ent[:, :, 1].mean(dim=-1)

    lp_sum = lp_sum + hws_on_f * (w_lp + z_r1_lp)
    ent_sum = ent_sum + hws_on_f * (w_ent + z_r1_ent)
    num_parts = num_parts + 2.0 * hws_on_f

    cont_lp = torch.where(
        num_parts > 0.0, lp_sum / num_parts.clamp(min=1.0), torch.zeros_like(lp_sum)
    )
    cont_ent = torch.where(
        num_parts > 0.0, ent_sum / num_parts.clamp(min=1.0), torch.zeros_like(ent_sum)
    )

    if unlock_discrete:
        dist_ahu_d = Bernoulli(logits=out["ahu_disc_logits"])
        dist_hws_d = Bernoulli(logits=out["hws_disc_logit"])
        free_ahu = (~out["guard_ahu"]).to(dtype)
        free_hws = (~out["guard_hws"]).to(dtype)
        free_ahu_cnt = free_ahu.sum(dim=-1)
        has_free_ahu = (free_ahu_cnt > 0.5).to(dtype)
        ahu_disc_lp = (dist_ahu_d.log_prob(act_ahu_disc_seq) * free_ahu).sum(dim=-1) / free_ahu_cnt.clamp(min=1.0)
        hws_disc_lp = dist_hws_d.log_prob(act_hws_disc_seq)
        d_cnt = has_free_ahu + free_hws
        disc_lp = torch.where(
            d_cnt > 0.0,
            (has_free_ahu * ahu_disc_lp + free_hws * hws_disc_lp) / d_cnt.clamp(min=1.0),
            torch.zeros_like(cont_lp),
        )
        return cont_lp + 0.50 * disc_lp, cont_ent

    return cont_lp, cont_ent


def split_into_bptt_sequences(
    worker_trajs: list[list[dict[str, Any]]], seq_len: int = 16
) -> list[list[dict[str, Any]]]:
    """Cắt quỹ đạo thành các chuỗi liên tiếp độ dài `seq_len` (ngắt tại ranh giới `done`)."""
    sequences: list[list[dict[str, Any]]] = []
    for tr in worker_trajs:
        cur: list[dict[str, Any]] = []
        for step_d in tr:
            cur.append(step_d)
            if len(cur) >= seq_len or step_d["done"]:
                sequences.append(cur)
                cur = []
        if cur:
            sequences.append(cur)
    return sequences


def pack_bptt_sequence(seq: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    """Đóng gói cả chuỗi T bước thành 1 bộ tensor trên GPU một lần duy nhất (tránh hàng vạn lần copy lẻ)."""
    return {
        "len": len(seq),
        "global_seq": torch.from_numpy(np.stack([s["global_feat"] for s in seq])).to(device),
        "ahu_seq": torch.from_numpy(np.stack([s["ahu_feats"] for s in seq])).to(device),
        "zone_seq": torch.from_numpy(np.stack([s["zone_feats"] for s in seq])).to(device),
        "zone_to_ahu": torch.from_numpy(seq[0]["zone_to_ahu"]).to(device),
        "zone_edge_index": torch.from_numpy(seq[0]["zone_edge_index"]).to(device),
        "base_ahu_cont_seq": torch.from_numpy(np.stack([s["base_ahu_cont"] for s in seq])).to(device),
        "base_water_cont_seq": torch.from_numpy(np.stack([s["base_water_cont"] for s in seq])).to(device),
        "base_zone_cont_seq": torch.from_numpy(np.stack([s["base_zone_cont"] for s in seq])).to(device),
        "base_ahu_disc_seq": torch.from_numpy(np.stack([s["base_ahu_disc"] for s in seq])).to(device),
        "base_hws_disc_seq": torch.tensor([s["base_hws_disc"] for s in seq], dtype=torch.float32, device=device),
        "h_g_init": torch.from_numpy(seq[0]["h_g_in"]).to(device),
        "h_a_init": torch.from_numpy(seq[0]["h_a_in"]).to(device),
        "act_ahu_raw_seq": torch.from_numpy(np.stack([s["act_ahu_raw"] for s in seq])).to(device),
        "act_water_raw_seq": torch.from_numpy(np.stack([s["act_water_raw"] for s in seq])).to(device),
        "act_zone_raw_seq": torch.from_numpy(np.stack([s["act_zone_raw"] for s in seq])).to(device),
        "act_ahu_disc_seq": torch.from_numpy(np.stack([s["act_ahu_disc"] for s in seq])).to(device),
        "act_hws_disc_seq": torch.tensor([s["act_hws_disc"] for s in seq], dtype=torch.float32, device=device),
        "old_lp_seq": torch.tensor([s["old_lp"] for s in seq], dtype=torch.float32, device=device),
        "old_val_seq": torch.tensor([s["value"] for s in seq], dtype=torch.float32, device=device),
        "adv_seq": torch.tensor([s["norm_adv"] for s in seq], dtype=torch.float32, device=device),
        "ret_seq": torch.tensor([s["ret"] for s in seq], dtype=torch.float32, device=device),
    }


def ppo_bptt_update(
    model: ResidualHeteroGNN,
    optimizer: torch.optim.Optimizer,
    worker_trajs: list[list[dict[str, Any]]],
    device: torch.device,
    unlock_discrete: bool,
    ppo_epochs: int = 3,
    seq_len: int = 32,
    seqs_per_minibatch: int = 8,
    clip_eps: float = 0.12,
    target_kl: float = 0.015,
    v_clip: float = 0.5,
    v_beta: float = 0.5,
    adv_std_floor: float = 0.05,
    raw_l2_coef: float = 1e-3,
    mask_raw_l2: bool = False,
    normalize_active_policy: bool = False,
) -> tuple[float, float, float]:
    """Cập nhật Clipped PPO ổn định v5.2/v4.4 (Active-step Per-worker Adv norm + masked L2 + batch-consistent active denom)."""
    model.train()
    for tr in worker_trajs:
        if not tr:
            continue
        if normalize_active_policy:
            active_flags = [
                bool(np.any(s["act_ahu_disc"] > 0.5) or (s["act_hws_disc"] > 0.5))
                for s in tr
            ]
            active_advs = np.array(
                [s["adv"] for s, act in zip(tr, active_flags) if act], dtype=np.float32
            )
            if active_advs.size > 0:
                tr_mean = float(active_advs.mean())
                tr_std = max(float(active_advs.std()), float(adv_std_floor))
                for s, act in zip(tr, active_flags):
                    s["norm_adv"] = (
                        float(np.clip((s["adv"] - tr_mean) / tr_std, -5.0, 5.0))
                        if act
                        else 0.0
                    )
            else:
                for s in tr:
                    s["norm_adv"] = 0.0
        else:
            tr_advs = np.array([s["adv"] for s in tr], dtype=np.float32)
            tr_mean = float(tr_advs.mean())
            tr_std = max(float(tr_advs.std()), float(adv_std_floor))
            for s in tr:
                s["norm_adv"] = float(np.clip((s["adv"] - tr_mean) / tr_std, -5.0, 5.0))

    raw_sequences = split_into_bptt_sequences(worker_trajs, seq_len=seq_len)
    packed_sequences = [pack_bptt_sequence(seq, device) for seq in raw_sequences]
    seq_indices = list(range(len(packed_sequences)))

    if normalize_active_policy:
        total_batch_steps = sum(int(pseq["len"]) for pseq in packed_sequences)
        total_batch_active = sum(
            int(
                ((pseq["act_ahu_disc_seq"] > 0.5).any(dim=-1) | (pseq["act_hws_disc_seq"] > 0.5))
                .sum()
                .item()
            )
            for pseq in packed_sequences
        )
        batch_active_frac = max(0.10, float(total_batch_active) / float(max(1, total_batch_steps)))
    else:
        batch_active_frac = 1.0

    policy_losses: list[float] = []
    value_losses: list[float] = []
    kl_list: list[float] = []
    stop_early = False

    for _ in range(ppo_epochs):
        random.shuffle(seq_indices)
        epoch_kls: list[float] = []
        ep_kl_sum = 0.0
        ep_kl_cnt = 0
        for mb_idx, start in enumerate(range(0, len(seq_indices), seqs_per_minibatch)):
            mb_seq_ids = seq_indices[start : start + seqs_per_minibatch]
            p_loss_acc = torch.zeros((), device=device)
            v_loss_acc = torch.zeros((), device=device)
            ent_acc = torch.zeros((), device=device)
            disc_kl_acc = torch.zeros((), device=device)
            raw_l2_acc = torch.zeros((), device=device)
            ahu_l2_num = torch.zeros((), device=device)
            ahu_l2_den = torch.zeros((), device=device)
            wat_l2_num = torch.zeros((), device=device)
            wat_l2_den = torch.zeros((), device=device)
            zd_l2_num = torch.zeros((), device=device)
            zd_l2_den = torch.zeros((), device=device)
            zr_l2_num = torch.zeros((), device=device)
            zr_l2_den = torch.zeros((), device=device)
            mb_kls: list[float] = []
            mb_kl_sum = 0.0
            mb_kl_cnt = 0
            step_count = 0
            active_step_count = 0

            for sid in mb_seq_ids:
                pseq = packed_sequences[sid]
                out = model.forward_sequence(
                    global_seq=pseq["global_seq"],
                    ahu_seq=pseq["ahu_seq"],
                    zone_seq=pseq["zone_seq"],
                    zone_to_ahu=pseq["zone_to_ahu"],
                    zone_edge_index=pseq["zone_edge_index"],
                    base_ahu_cont_seq=pseq["base_ahu_cont_seq"],
                    base_water_cont_seq=pseq["base_water_cont_seq"],
                    base_zone_cont_seq=pseq["base_zone_cont_seq"],
                    base_ahu_disc_seq=pseq["base_ahu_disc_seq"],
                    base_hws_disc_seq=pseq["base_hws_disc_seq"],
                    h_global_init=pseq["h_g_init"],
                    h_ahu_init=pseq["h_a_init"],
                )

                new_lp_seq, ent_seq = evaluate_hybrid_log_prob_sequence(
                    model=model,
                    out=out,
                    act_ahu_raw_seq=pseq["act_ahu_raw_seq"],
                    act_water_raw_seq=pseq["act_water_raw_seq"],
                    act_zone_raw_seq=pseq["act_zone_raw_seq"],
                    act_ahu_disc_seq=pseq["act_ahu_disc_seq"],
                    act_hws_disc_seq=pseq["act_hws_disc_seq"],
                    zone_to_ahu=pseq["zone_to_ahu"],
                    unlock_discrete=unlock_discrete,
                )

                log_ratio = new_lp_seq - pseq["old_lp_seq"]
                ratio = torch.exp(log_ratio.clamp(-5.0, 5.0))
                surr1 = ratio * pseq["adv_seq"]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * pseq["adv_seq"]

                v_pred = out["values"]
                v_clipped = pseq["old_val_seq"] + (v_pred - pseq["old_val_seq"]).clamp(-v_clip, v_clip)
                v_loss_step = torch.max(
                    F.smooth_l1_loss(v_pred, pseq["ret_seq"], beta=v_beta, reduction="none"),
                    F.smooth_l1_loss(v_clipped, pseq["ret_seq"], beta=v_beta, reduction="none"),
                )

                ahu_on_mask = pseq["act_ahu_disc_seq"] > 0.5
                hws_on_mask = pseq["act_hws_disc_seq"] > 0.5
                active_steps_mask = ahu_on_mask.any(dim=-1) | hws_on_mask

                if normalize_active_policy:
                    act_f = active_steps_mask.to(pseq["adv_seq"].dtype)
                    p_loss_acc = p_loss_acc - (torch.min(surr1, surr2) * act_f).sum()
                    ent_acc = ent_acc + (ent_seq * act_f).sum()
                    active_step_count += int(active_steps_mask.sum().item())
                else:
                    p_loss_acc = p_loss_acc - torch.min(surr1, surr2).sum()
                    ent_acc = ent_acc + ent_seq.sum()
                    active_step_count += int(pseq["len"])

                v_loss_acc = v_loss_acc + v_loss_step.sum()

                if mask_raw_l2:
                    dtype_r = out["ahu_raw_mean"].dtype
                    free_ahu_f = (ahu_on_mask.unsqueeze(-1) & (~out["guard_ahu_cont"])).to(dtype_r)
                    ahu_l2_num = ahu_l2_num + (out["ahu_raw_mean"].pow(2) * free_ahu_f).sum()
                    ahu_l2_den = ahu_l2_den + free_ahu_f.sum()
                    hws_f = hws_on_mask.to(dtype_r)
                    wat_l2_num = wat_l2_num + (out["water_raw_mean"].pow(2).mean(dim=-1) * hws_f).sum()
                    wat_l2_den = wat_l2_den + hws_f.sum()
                    za_f = ahu_on_mask[:, pseq["zone_to_ahu"]].to(dtype_r)
                    zd_l2_num = zd_l2_num + (out["zone_raw_mean"][:, :, 0].pow(2) * za_f).sum()
                    zd_l2_den = zd_l2_den + za_f.sum()
                    if out["zone_raw_mean"].size(1) > 0:
                        zr_l2_num = zr_l2_num + (out["zone_raw_mean"][:, :, 1].pow(2).mean(dim=-1) * hws_f).sum()
                        zr_l2_den = zr_l2_den + hws_f.sum()
                else:
                    raw_l2 = (
                        out["ahu_raw_mean"].pow(2).mean()
                        + out["water_raw_mean"].pow(2).mean()
                        + out["zone_raw_mean"].pow(2).mean()
                    ) / 3.0
                    raw_l2_acc = raw_l2_acc + raw_l2

                if unlock_discrete:
                    dtype = pseq["act_ahu_raw_seq"].dtype
                    free_ahu = (~out["guard_ahu"]).to(dtype)
                    free_hws = (~out["guard_hws"]).to(dtype)
                    kl_ahu_raw = kl_divergence(
                        Bernoulli(logits=out["ahu_disc_logits"]),
                        Bernoulli(logits=out["prior_ahu_logits"]),
                    )
                    kl_hws_raw = kl_divergence(
                        Bernoulli(logits=out["hws_disc_logit"]),
                        Bernoulli(logits=out["prior_hws_logit"]),
                    )
                    free_ahu_cnt = free_ahu.sum(dim=-1)
                    has_free_ahu = (free_ahu_cnt > 0.5).to(dtype)
                    kl_ahu_step = (kl_ahu_raw * free_ahu).sum(dim=-1) / free_ahu_cnt.clamp(min=1.0)
                    d_kl_cnt = has_free_ahu + free_hws
                    step_disc_kl = torch.where(
                        d_kl_cnt > 0.0,
                        (has_free_ahu * kl_ahu_step + free_hws * kl_hws_raw) / d_kl_cnt.clamp(min=1.0),
                        torch.zeros_like(kl_hws_raw),
                    )
                    disc_kl_acc = disc_kl_acc + step_disc_kl.sum()

                with torch.no_grad():
                    kl_per_step = (ratio - 1.0) - log_ratio
                    if normalize_active_policy:
                        n_act_seq = int(active_steps_mask.sum().item())
                        if n_act_seq > 0:
                            seq_kl_sum = float(kl_per_step[active_steps_mask].sum().item())
                            mb_kl_sum += seq_kl_sum
                            mb_kl_cnt += n_act_seq
                            ep_kl_sum += seq_kl_sum
                            ep_kl_cnt += n_act_seq
                    else:
                        approx_kl = float(kl_per_step.mean().item())
                        mb_kls.append(approx_kl)
                        epoch_kls.append(approx_kl)

                step_count += int(pseq["len"])

            if normalize_active_policy:
                p_denom = max(1.0, float(step_count) * batch_active_frac)
            else:
                p_denom = float(max(1, step_count))
            v_denom = float(max(1, step_count))
            mb_count = float(max(1, len(mb_seq_ids)))
            if mask_raw_l2:
                raw_l2_term = (
                    ahu_l2_num / ahu_l2_den.clamp(min=1.0)
                    + wat_l2_num / wat_l2_den.clamp(min=1.0)
                    + 0.5
                    * (
                        zd_l2_num / zd_l2_den.clamp(min=1.0)
                        + zr_l2_num / zr_l2_den.clamp(min=1.0)
                    )
                ) / 3.0
            else:
                raw_l2_term = raw_l2_acc / mb_count

            loss = (
                (p_loss_acc - 0.002 * ent_acc + 0.02 * disc_kl_acc) / p_denom
                + 0.5 * v_loss_acc / v_denom
                + float(raw_l2_coef) * raw_l2_term
            )

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            if not normalize_active_policy:
                policy_losses.append(float((p_loss_acc / p_denom).item()))
            elif active_step_count > 0:
                policy_losses.append(float((p_loss_acc / float(active_step_count)).item()))
            value_losses.append(float((v_loss_acc / v_denom).item()))

            if normalize_active_policy:
                mb_kl = (mb_kl_sum / mb_kl_cnt) if mb_kl_cnt >= 8 else 0.0
                running_ep_kl = (ep_kl_sum / ep_kl_cnt) if ep_kl_cnt >= 16 else 0.0
            else:
                mb_kl = float(np.mean(mb_kls)) if mb_kls else 0.0
                running_ep_kl = float(np.mean(epoch_kls)) if epoch_kls else 0.0
            if target_kl > 0.0 and (mb_kl > 1.5 * target_kl or (mb_idx >= 3 and running_ep_kl > target_kl)):
                stop_early = True
                break

        if normalize_active_policy:
            mean_ep_kl = (ep_kl_sum / ep_kl_cnt) if ep_kl_cnt > 0 else 0.0
        else:
            mean_ep_kl = float(np.mean(epoch_kls)) if epoch_kls else 0.0
        kl_list.append(mean_ep_kl)
        if stop_early or (target_kl > 0.0 and mean_ep_kl > target_kl):
            break

    return (
        float(np.mean(policy_losses)) if policy_losses else 0.0,
        float(np.mean(value_losses)) if value_losses else 0.0,
        float(np.mean(kl_list)) if kl_list else 0.0,
    )


def build_optimizer(
    model: nn.Module, lr: float, weight_decay: float = 1e-4
) -> torch.optim.AdamW:
    """Tạo AdamW tách 2 nhóm: không weight_decay lên `gru_gate`, `log_std`, bias và LayerNorm."""
    decay_params: list[torch.Tensor] = []
    no_decay_params: list[torch.Tensor] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if (
            param.ndim < 2
            or "bias" in lname
            or "norm" in lname
            or "gru_gate" in lname
            or "log_std" in lname
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def _resolve_resume_files(resume_arg: Path | None, save_path: Path) -> tuple[Path | None, Path | None]:
    """Trả về (train_ckpt_file, best_ckpt_file) từ đường dẫn file hoặc thư mục phiên trước."""
    if resume_arg is not None and resume_arg.exists():
        if resume_arg.is_dir():
            latest_pref = resume_arg / (save_path.stem + "_latest.pt")
            best_pref = resume_arg / save_path.name
            if latest_pref.exists() or best_pref.exists():
                train_f = latest_pref if latest_pref.exists() else best_pref
                best_f = best_pref if best_pref.exists() else None
                return train_f, best_f
            latest_f = resume_arg / "residual_gnn_latest.pt"
            best_f = resume_arg / "residual_gnn.pt"
            train_f = latest_f if latest_f.exists() else (best_f if best_f.exists() else None)
            return train_f, (best_f if best_f.exists() else None)
        if resume_arg.name.endswith("_latest.pt"):
            sibling_best = resume_arg.with_name(resume_arg.name[: -len("_latest.pt")] + ".pt")
            return resume_arg, (sibling_best if sibling_best.exists() else None)
        if re.search(r"_it\d+\.pt$", resume_arg.name):
            sibling_best = resume_arg.parent / save_path.name
            return resume_arg, (sibling_best if sibling_best.exists() else None)
        sibling_best = resume_arg.parent / save_path.name
        return resume_arg, (sibling_best if sibling_best.exists() else resume_arg)

    latest_local = save_path.with_name(save_path.stem + "_latest.pt")
    if latest_local.exists():
        return latest_local, (save_path if save_path.exists() else None)
    if save_path.exists():
        return save_path, save_path
    return None, None


def _clone_cpu_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


def _update_ema_state_dict(
    ema_sd: dict[str, torch.Tensor],
    live_sd: dict[str, torch.Tensor],
    decay: float,
    step: int,
) -> None:
    """Cập nhật EMA trên CPU với khởi động ấm (tránh ghìm quá lâu ở trọng số iter 0)."""
    eff_decay = min(float(decay), float(1 + step) / float(10 + step))
    one_minus = 1.0 - eff_decay
    for k, v_ema in ema_sd.items():
        v_live = live_sd[k]
        if v_ema.is_floating_point():
            v_ema.mul_(eff_decay).add_(v_live, alpha=one_minus)
        else:
            v_ema.copy_(v_live)


def _save_ckpt(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main() -> None:
    wall_start = time.time()
    parser = argparse.ArgumentParser(
        description="Train Spatio-Temporal Hybrid GNN-GRU v5.3 / v4.4 with Parallel PPO"
    )
    parser.add_argument(
        "--base-policy",
        type=str,
        choices=["team_v1", "team_v2"],
        default="team_v2",
        help="Chính sách nền cho PPO Residual (mặc định team_v2 = v5.3; team_v1 = v4.4)",
    )
    parser.add_argument(
        "--val-preset",
        type=str,
        choices=["val", "calib12"],
        default="val",
        help="Bộ kịch bản Validation (val = mặc định không rò rỉ đề thi; calib12 = 12 kịch bản calibration)",
    )
    parser.add_argument(
        "--epochs",
        type=float,
        default=3.0,
        help="Trần số lượt quét 60 kịch bản x 30 ngày. Thực tế phiên dừng theo --max-hours (LR/warmup tính theo thời gian)",
    )
    parser.add_argument("--iters", type=int, default=None, help="Ghi đè số vòng lặp (chạy thử ngắn)")
    parser.add_argument("--num-workers", type=int, default=4, help="Số nhân CPU chạy song song")
    parser.add_argument("--rollout-steps", type=int, default=576, help="Số bước mỗi Worker mỗi vòng (576 = 2 ngày)")
    parser.add_argument(
        "--stagger-days", type=float, default=2.0,
        help="Worker w chạy trước w x N ngày bằng Base Policy -> các worker lệch pha ngày trong tuần",
    )
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--seq-len", type=int, default=32, help="Độ dài chuỗi BPTT cho GRU (32 = 160 phút)")
    parser.add_argument("--seqs-per-minibatch", type=int, default=8, help="Số chuỗi mỗi minibatch PPO")
    parser.add_argument(
        "--residual-scale",
        type=float,
        default=None,
        help="Biên độ tinh chỉnh tối đa quanh Base Policy (mặc định: 0.15 cho team_v2, 0.45 cho team_v1, hoặc giữ theo checkpoint khi resume)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate đỉnh của AdamW (mặc định: 5e-5 cho team_v2; 2e-4 cho team_v1)",
    )
    parser.add_argument("--lr-min-frac", type=float, default=0.15, help="LR cuối = lr x frac")
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument(
        "--target-kl",
        type=float,
        default=None,
        help="Ngưỡng phanh sớm approx_kl của PPO (mặc định: 0.010 cho team_v2; 0.015 cho team_v1)",
    )
    parser.add_argument(
        "--gamma", type=float, default=0.98,
        help="Hệ số chiết khấu GAE (0.98 ~ 4h; thử 0.99 ~ 8h trên phiên riêng)",
    )
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="Hệ số GAE lambda")
    parser.add_argument(
        "--v-clip", type=float, default=None,
        help="Biên clip Critic mỗi bước cập nhật (mặc định tự động: 0.5 khi gamma<=0.985, 3.0 khi gamma>0.985)",
    )
    parser.add_argument(
        "--ema-decay", type=float, default=0.95,
        help="Hệ số trung bình trượt trọng số EMA dùng chấm Val & lưu bản tốt nhất (0 = tắt EMA)",
    )
    parser.add_argument(
        "--discrete-warmup-frac", type=float, default=None,
        help="Tỷ lệ TIẾN ĐỘ đầu phiên giữ công tắc theo base policy (mặc định: 1.0 cho team_v2 = khóa Discrete; 0.45 cho team_v1)",
    )
    parser.add_argument(
        "--safety-guard", action=argparse.BooleanOptionalAction, default=True,
        help="Rào an toàn 2 chiều: giữ AHU/HWS khi TeamV1 đang bảo vệ Comfort vùng lạnh hoặc vùng nóng",
    )
    parser.add_argument(
        "--dual-regime", action=argparse.BooleanOptionalAction, default=True,
        help="Tách riêng đầu Continuous Sưởi (Heating) và Làm mát (Cooling) triệt tiêu bập bênh Lạnh/Nóng (v4.4)",
    )
    parser.add_argument(
        "--thermo-guard", action=argparse.BooleanOptionalAction, default=True,
        help="Rào vật lý Continuous: chặn hút gió âm độ/quá nóng và chặn làm lạnh ngược khi AHU đang sưởi (v4.4)",
    )
    parser.add_argument("--eval-every", type=int, default=20, help="Chu kỳ chấm Validation (vòng)")
    parser.add_argument("--val-warmup-steps", type=int, default=288, help="Bước khởi động không chấm (Chủ nhật)")
    parser.add_argument("--val-steps", type=int, default=864, help="Số bước CHẤM mỗi kịch bản (864 = Thứ Hai..Thứ Tư)")
    parser.add_argument(
        "--gate-tol", type=float, default=0.05,
        help="Loại checkpoint nếu BẤT KỲ kịch bản Validation nào tệ hơn base policy quá tỷ lệ này",
    )
    parser.add_argument(
        "--gate-abs-tol", type=float, default=None,
        help="Ngưỡng chênh tuyệt đối MAE tối thiểu mới kích hoạt từ chối ở cổng Validation (mặc định: 0.002 cho team_v2; 0.0 cho team_v1)",
    )
    parser.add_argument(
        "--adv-std-floor", type=float, default=None,
        help="Sàn std chuẩn hóa Advantage mỗi Worker (mặc định: 0.008 cho team_v2; 0.05 cho team_v1)",
    )
    parser.add_argument(
        "--raw-l2-coef", type=float, default=None,
        help="Hệ số phạt L2 trên raw residual đang bật (mặc định: 2e-4 cho team_v2; 1e-3 cho team_v1)",
    )
    parser.add_argument(
        "--no-generated", action="store_true",
        help="Không sinh tòa nhà mới (chỉ dùng tòa nhà có sẵn; Validation chỉ còn building_train_8)",
    )
    parser.add_argument(
        "--max-hours", type=float, default=11.0,
        help="Tự động chấm Validation, lưu file và thoát sạch trước mốc 12h của Kaggle (0 = tắt)",
    )
    parser.add_argument(
        "--lr-horizon-hours", type=float, default=None,
        help="Tổng số giờ cho lịch cosine LR xuyên suốt nhiều phiên tách (mặc định: max(10.5, max_hours) nếu max_hours>0)",
    )
    parser.add_argument(
        "--resume-from", type=Path, default=None,
        help="Đường dẫn file .pt hoặc thư mục Output của phiên trước để train nối tiếp",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", type=Path, default=Path("checkpoints/residual_gnn.pt"))
    args = parser.parse_args()

    v_clip = float(args.v_clip) if args.v_clip is not None else (3.0 if args.gamma > 0.985 else 0.5)
    v_beta = 1.0 if args.gamma > 0.985 else 0.5
    use_ema = args.ema_decay > 0.0

    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Chia dữ liệu Train / Validation (Test chạy riêng bằng eval_test.py sau khi train)
    t_data = time.time()
    try:
        split = build_split(use_generated=not args.no_generated)
    except Exception as exc:  # generator lỗi -> vẫn train được trên tòa nhà có sẵn
        print(f"[CẢNH BÁO] Không sinh được tòa nhà mới ({exc!r}) -> chỉ dùng tòa nhà có sẵn!")
        split = build_split(use_generated=False)
    train_dirs: list[Path] = split["train"]
    if args.val_preset == "calib12":
        val_dirs = [d.as_posix() for d in calib12_scenarios()]
        n_core = len(val_dirs)
    else:
        val_dirs = [d.as_posix() for d in split["val"]]
        n_core = int(split.get("val_core_n", len(val_dirs)))
    core_keys = [short_key(d) for d in val_dirs[:n_core]]
    print(
        f"Dữ liệu ({time.time() - t_data:.0f}s): Train {len(train_dirs)} kịch bản x 30 ngày "
        f"| Validation ({args.val_preset}) {len(val_dirs)} kịch bản: {', '.join(short_key(d) for d in val_dirs)}"
    )

    steps_per_iter = args.num_workers * args.rollout_steps
    iters_per_full_epoch = math.ceil((len(train_dirs) * 8640) / steps_per_iter)
    total_iters = args.iters if args.iters is not None else max(1, int(round(args.epochs * iters_per_full_epoch)))

    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path = args.save_path.with_name(args.save_path.stem + "_latest.pt")
    history_csv = args.save_path.with_name("val_history.csv")

    prev_completed_iters = 0
    prev_elapsed_hours = 0.0
    resumed_successfully = False
    resumed_unlocked = False
    ckpt_residual_scale: float | None = None
    loaded_ema_sd: dict[str, torch.Tensor] | None = None
    ema_step = 0
    best_score = math.inf
    dual_regime = bool(args.dual_regime)
    thermo_guard = bool(args.thermo_guard)
    base_policy_name = args.base_policy.lower()

    train_ckpt_f, best_ckpt_f = _resolve_resume_files(args.resume_from, args.save_path)
    preloaded_ckpt: Any = None
    if train_ckpt_f is not None:
        try:
            preloaded_ckpt = torch.load(train_ckpt_f, map_location=device, weights_only=True)
            ckpt_base = (
                str(preloaded_ckpt.get("base_policy", "team_v1")).lower()
                if isinstance(preloaded_ckpt, dict)
                else "team_v1"
            )
            if ckpt_base != base_policy_name:
                if args.resume_from is None:
                    print(
                        f"Lưu ý: phát hiện checkpoint cũ ({train_ckpt_f.name}) dùng base_policy={ckpt_base} "
                        f"khác --base-policy={base_policy_name} (không truyền --resume-from) -> bỏ qua tự động resume, train mới từ đầu!"
                    )
                    preloaded_ckpt = None
                    train_ckpt_f = None
                    best_ckpt_f = None
                else:
                    print(
                        f"Lưu ý: checkpoint --resume-from ({train_ckpt_f.name}) dùng base_policy={ckpt_base} "
                        f"khác --base-policy={base_policy_name} -> tự động chuyển base_policy={ckpt_base}!"
                    )
                    base_policy_name = ckpt_base
            if preloaded_ckpt is not None:
                sd_peek = (
                    preloaded_ckpt["model_state_dict"]
                    if isinstance(preloaded_ckpt, dict) and "model_state_dict" in preloaded_ckpt
                    else preloaded_ckpt
                )
                has_dual_heads = isinstance(sd_peek, dict) and "ahu_heat_head.0.weight" in sd_peek
                if has_dual_heads != dual_regime:
                    print(
                        f"Lưu ý: tự khớp kiến trúc checkpoint ({train_ckpt_f.name}) -> dual_regime={has_dual_heads}."
                    )
                dual_regime = has_dual_heads
        except Exception:
            preloaded_ckpt = None

    base_lr = float(args.lr) if args.lr is not None else (5e-5 if base_policy_name == "team_v2" else 2e-4)
    target_kl = (
        float(args.target_kl)
        if args.target_kl is not None
        else (0.010 if base_policy_name == "team_v2" else 0.015)
    )

    model = ResidualHeteroGNN(
        hidden_dim=args.hidden_dim,
        safety_guard=args.safety_guard,
        dual_regime=dual_regime,
        thermo_guard=thermo_guard,
    ).to(device)
    optimizer = build_optimizer(model, lr=base_lr, weight_decay=1e-4)

    if train_ckpt_f is not None and preloaded_ckpt is not None:
        try:
            ckpt = preloaded_ckpt
            sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model.load_state_dict(sd, strict=True)
            if isinstance(ckpt, dict):
                prev_completed_iters = int(ckpt.get("iter", 0))
                if "residual_scale" in ckpt:
                    ckpt_residual_scale = float(ckpt["residual_scale"])
                elif prev_completed_iters > 0 or str(ckpt.get("version", "")) in ("4.1", "4.2"):
                    ckpt_residual_scale = 1.0
                if "optimizer_state_dict" in ckpt and prev_completed_iters > 0:
                    try:
                        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                    except ValueError:
                        print(
                            "Lưu ý: cấu trúc optimizer khác phiên trước (v4.3 tách nhóm weight_decay) -> "
                            "khởi tạo mới trạng thái AdamW (giữ nguyên trọng số model)."
                        )
                if "ema_state_dict" in ckpt and use_ema:
                    cand_ema = ckpt["ema_state_dict"]
                    cur_sd = model.state_dict()
                    if (
                        isinstance(cand_ema, dict)
                        and set(cand_ema.keys()) == set(cur_sd.keys())
                        and all(cand_ema[k].shape == cur_sd[k].shape for k in cur_sd)
                    ):
                        loaded_ema_sd = {k: v.detach().cpu().clone() for k, v in cand_ema.items()}
                        ema_step = int(ckpt.get("ema_step", prev_completed_iters))
                        print(f"Đã khôi phục trọng số EMA (ema_step={ema_step}) từ {train_ckpt_f.name}.")
                resumed_unlocked = bool(ckpt.get("unlock_discrete", False))
                if prev_completed_iters > 0:
                    prev_elapsed_hours = float(ckpt.get("elapsed_hours", 0.0))
                    resumed_successfully = True
                    print(
                        f"Đã khôi phục nối tiếp từ {train_ckpt_f} (đã chạy {prev_completed_iters} vòng, "
                        f"elapsed={prev_elapsed_hours:.2f}h, unlock_discrete={resumed_unlocked}, ver={ckpt.get('version', '?')})!"
                    )
                else:
                    print(f"Đã nạp trọng số khởi tạo từ: {train_ckpt_f}")
        except RuntimeError:
            print("Checkpoint cũ khác kiến trúc -> Khởi tạo mới kiến trúc v4.4!")

    ema_sd: dict[str, torch.Tensor] | None = (
        loaded_ema_sd if loaded_ema_sd is not None else (_clone_cpu_state_dict(model.state_dict()) if use_ema else None)
    )

    if args.residual_scale is not None:
        residual_scale = float(args.residual_scale)
    elif ckpt_residual_scale is not None:
        residual_scale = ckpt_residual_scale
    else:
        residual_scale = 0.15 if base_policy_name == "team_v2" else 0.45
    model.residual_scale = residual_scale

    ver_str = "5.3" if base_policy_name == "team_v2" else "4.4"
    base_label = "TeamV2" if base_policy_name == "team_v2" else "TeamV1"
    adv_std_floor = (
        float(args.adv_std_floor)
        if args.adv_std_floor is not None
        else (0.008 if base_policy_name == "team_v2" else 0.05)
    )
    raw_l2_coef = (
        float(args.raw_l2_coef)
        if args.raw_l2_coef is not None
        else (2e-4 if base_policy_name == "team_v2" else 1e-3)
    )
    gate_abs_tol = (
        float(args.gate_abs_tol)
        if args.gate_abs_tol is not None
        else (0.002 if base_policy_name == "team_v2" else 0.0)
    )
    val_protocol = (
        f"v{ver_str}|bp={base_policy_name}|{args.val_preset}|{','.join(short_key(d) for d in val_dirs)}"
        f"|w{args.val_warmup_steps}|s{args.val_steps}"
        f"|rs{residual_scale:.2f}|g{int(args.safety_guard)}|dr{int(dual_regime)}|tg{int(thermo_guard)}"
        f"|at{gate_abs_tol:g}"
    )

    # Kỷ lục cũ chỉ được giữ nếu chấm theo CÙNG giao thức Validation (cùng kịch bản, cùng số bước, cùng residual_scale)
    if resumed_successfully and best_ckpt_f is not None and best_ckpt_f.exists():
        try:
            best_ckpt = torch.load(best_ckpt_f, map_location="cpu", weights_only=True)
            if isinstance(best_ckpt, dict) and best_ckpt.get("val_protocol") == val_protocol and best_ckpt.get("passes_gate", True):
                best_score = float(best_ckpt["val_mae"])
                if best_ckpt_f.resolve() != args.save_path.resolve():
                    _save_ckpt(args.save_path, best_ckpt)
                print(f"Giữ kỷ lục phiên trước: Val MAE = {best_score:.5f} (iter {best_ckpt.get('iter')})")
            elif isinstance(best_ckpt, dict) and "val_mae" in best_ckpt:
                print("Kỷ lục phiên trước dùng giao thức Validation khác -> chấm lại từ đầu (không ghi đè bằng bản cũ).")
        except Exception as exc:
            print(f"Lưu ý: không đọc được metadata best_ckpt ({exc}), sẽ đo lại từ đầu phiên.")

    for g in optimizer.param_groups:
        g["lr"] = base_lr
    lr_min = base_lr * args.lr_min_frac

    # Dịch hạt giống chia kịch bản theo số vòng đã học ở phiên trước để Worker học tiếp kịch bản mới
    iters_per_scen = max(1, 8640 // max(1, args.rollout_steps))
    effective_seed = args.seed + (prev_completed_iters // iters_per_scen) * 17
    worker_queues = partition_scenarios_balanced(train_dirs, args.num_workers, seed=effective_seed)
    stagger_steps = int(round(args.stagger_days * 288))

    discrete_warmup_frac = (
        float(args.discrete_warmup_frac)
        if args.discrete_warmup_frac is not None
        else (1.0 if base_policy_name == "team_v2" else 0.45)
    )
    force_cont_only = discrete_warmup_frac >= 1.0
    if resumed_unlocked and force_cont_only:
        print(
            f"Lưu ý: --discrete-warmup-frac >= 1.0 -> ép khóa công tắc Bật/Tắt theo {base_label} (chỉ tối ưu Continuous)."
        )

    lr_horizon_h = (
        float(args.lr_horizon_hours)
        if args.lr_horizon_hours is not None
        else (max(10.5, float(args.max_hours)) if args.max_hours > 0 else 0.0)
    )
    print(
        f"=== Huấn luyện v{ver_str} (base={base_policy_name}) | Device: {device} | Workers: {args.num_workers} | Safe-Stop: {args.max_hours:.1f}h "
        f"| LR-Horizon: {lr_horizon_h:.1f}h (prev={prev_elapsed_hours:.2f}h) | Guard: {args.safety_guard} | dual_regime={dual_regime} | thermo_guard={thermo_guard} "
        f"| rs={residual_scale:.2f} | seq_len={args.seq_len} "
        f"| lr={base_lr:.1e} gamma={args.gamma:g} v_clip={v_clip:g} kl={target_kl:g} ema={args.ema_decay:g} "
        f"| adv_flr={adv_std_floor:g} l2={raw_l2_coef:g} abs_tol={gate_abs_tol:g} ==="
    )
    print(
        f"Cấu hình: tối đa {total_iters} vòng x ({args.num_workers} workers x {args.rollout_steps} bước = "
        f"{steps_per_iter} bước/vòng, {iters_per_full_epoch} vòng/epoch) | lệch pha {args.stagger_days:g} ngày/worker "
        f"| mở khóa công tắc ở {discrete_warmup_frac:.0%} tiến độ"
        + (" (tắt theo cấu hình)" if force_cont_only else (" (đã mở từ phiên trước)" if resumed_unlocked else ""))
    )

    pool = ParallelEnvPool(
        worker_queues=worker_queues,
        hidden_dim=args.hidden_dim,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        seed=effective_seed,
        safety_guard=args.safety_guard,
        residual_scale=residual_scale,
        stagger_steps=stagger_steps,
        dual_regime=dual_regime,
        thermo_guard=thermo_guard,
        base_policy_name=base_policy_name,
    )

    lr_total_iters = total_iters if args.iters is None else (prev_completed_iters + total_iters)

    def progress_of(it_done: int) -> float:
        p_it = (prev_completed_iters + it_done) / max(1, lr_total_iters)
        if lr_horizon_h > 0.0:
            p_time = (prev_elapsed_hours + (time.time() - wall_start) / 3600.0) / lr_horizon_h
            return min(1.0, max(p_it, p_time))
        return min(1.0, p_it)

    try:
        # 2. Mốc Base thuần trên đúng các kịch bản Validation (đo lại mỗi phiên, tất định)
        base_per: dict[str, float] = {}
        if args.eval_every > 0:
            t_v0 = time.time()
            base_mean, base_per = pool.evaluate_validation_parallel(
                None, val_dirs, args.val_warmup_steps, args.val_steps, unlock_discrete=False, mode="base"
            )
            detail = " | ".join(f"{k}:{v:.4f}" for k, v in base_per.items())
            base_core = float(np.mean([base_per[k] for k in core_keys]))
            print(
                f"[Mốc {base_label}] Val MAE = {base_mean:.5f} ({len(val_dirs)} kịch bản) | {n_core} kịch bản lõi = "
                f"{base_core:.5f} ({time.time() - t_v0:.0f}s)\n  {detail}",
                flush=True,
            )

        unlock_disc = resumed_unlocked and not force_cont_only
        for it in range(1, total_iters + 1):
            t0 = time.time()
            global_it = prev_completed_iters + it
            prog = progress_of(it - 1)
            if not force_cont_only and not unlock_disc and prog >= discrete_warmup_frac:
                unlock_disc = True
                print(
                    f"\n>>> [PHA 2 @ Vòng {global_it}, tiến độ {prog:.0%}] Mở khóa Hybrid Action "
                    f"(Bật/Tắt + Liên tục, rào an toàn={args.safety_guard}, rs={residual_scale:.2f}) <<<\n",
                    flush=True,
                )
            lr_now = lr_min + 0.5 * (base_lr - lr_min) * (1.0 + math.cos(math.pi * prog))
            for g in optimizer.param_groups:
                g["lr"] = lr_now

            cpu_sd = _clone_cpu_state_dict(model.state_dict())
            worker_trajs, raw_ret_sum, tags = pool.collect_parallel_rollouts(
                cpu_state_dict=cpu_sd,
                num_steps=args.rollout_steps,
                unlock_discrete=unlock_disc,
            )

            p_loss, v_loss, mean_kl = ppo_bptt_update(
                model=model,
                optimizer=optimizer,
                worker_trajs=worker_trajs,
                device=device,
                unlock_discrete=unlock_disc,
                ppo_epochs=args.ppo_epochs,
                seq_len=args.seq_len,
                seqs_per_minibatch=args.seqs_per_minibatch,
                target_kl=target_kl,
                v_clip=v_clip,
                v_beta=v_beta,
                adv_std_floor=adv_std_floor,
                raw_l2_coef=raw_l2_coef,
                mask_raw_l2=(base_policy_name == "team_v2"),
                normalize_active_policy=(base_policy_name == "team_v2" and not unlock_disc),
            )

            dt = time.time() - t0
            total_steps_batch = sum(len(tr) for tr in worker_trajs)
            mean_step_r = raw_ret_sum / max(1, total_steps_batch)

            updated_cpu_sd = _clone_cpu_state_dict(model.state_dict())
            if use_ema and ema_sd is not None:
                ema_step += 1
                _update_ema_state_dict(ema_sd, updated_cpu_sd, args.ema_decay, ema_step)
            eval_sd = ema_sd if (use_ema and ema_sd is not None) else updated_cpu_sd
            elapsed_h = (time.time() - wall_start) / 3600.0
            hit_safe_stop = args.max_hours > 0 and elapsed_h >= args.max_hours and it < total_iters

            phase_str = "HYB" if unlock_disc else "WRM"
            short_tags = ", ".join(t.split("/")[-1] for t in tags)
            print(
                f"[Iter {it:03d}/{total_iters:03d} (all:{global_it}) | {phase_str} | {elapsed_h:.2f}h | lr={lr_now:.1e}] "
                f"r={mean_step_r:+.4f} | p={p_loss:+.4f} v={v_loss:.4f} kl={mean_kl:.4f} | {dt:.1f}s | [{short_tags}]",
                flush=True,
            )

            meta = {
                "iter": global_it,
                "elapsed_hours": float(prev_elapsed_hours + elapsed_h),
                "base_policy": base_policy_name,
                "unlock_discrete": unlock_disc,
                "safety_guard": bool(args.safety_guard),
                "dual_regime": bool(dual_regime),
                "thermo_guard": bool(thermo_guard),
                "residual_scale": float(residual_scale),
                "lr": float(base_lr),
                "target_kl": float(target_kl),
                "gamma": float(args.gamma),
                "ema_decay": float(args.ema_decay),
                "ema_step": int(ema_step),
                "adv_std_floor": float(adv_std_floor),
                "raw_l2_coef": float(raw_l2_coef),
                "gate_abs_tol": float(gate_abs_tol),
                "version": ver_str,
            }

            should_eval = args.eval_every > 0 and (
                it % args.eval_every == 0 or it == total_iters or hit_safe_stop
            )
            if should_eval:
                t_ev = time.time()
                score, per = pool.evaluate_validation_parallel(
                    eval_sd, val_dirs, args.val_warmup_steps, args.val_steps,
                    unlock_discrete=unlock_disc, mode="model",
                )
                # +1e-3 làm mượt kết hợp ngưỡng chênh tuyệt đối gate_abs_tol để tránh loại nhầm khi nền gần 0
                ratios = {k: (per[k] + 1e-3) / (base_per[k] + 1e-3) for k in per}
                abs_diffs = {k: per[k] - base_per[k] for k in per}
                violators = [k for k in per if ratios[k] > 1.0 + args.gate_tol and abs_diffs[k] > gate_abs_tol]
                worst_key = max(violators, key=ratios.get) if violators else max(ratios, key=ratios.get)
                worst = ratios[worst_key]
                mean_base = float(np.mean(list(base_per.values())))
                core_score = float(np.mean([per[k] for k in core_keys]))
                core_base = float(np.mean([base_per[k] for k in core_keys]))
                # Cổng an toàn: (1) thắng Base về trung bình, (2) không kịch bản nào vừa vượt > gate_tol vừa lệch > gate_abs_tol
                passes = score < mean_base and len(violators) == 0
                payload = {
                    "model_state_dict": eval_sd,
                    "is_ema": bool(use_ema),
                    **meta,
                    "val_mae": float(score),
                    "best_val": -float(score),
                    "val_per_scenario": per,
                    "val_ratio_vs_teamv1": ratios,
                    "val_worst_ratio": float(worst),
                    "passes_gate": bool(passes),
                    "val_protocol": val_protocol,
                }
                it_path = args.save_path.with_name(f"{args.save_path.stem}_it{global_it:04d}.pt")
                _save_ckpt(it_path, payload)

                new_header = not history_csv.exists()
                with history_csv.open("a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if new_header:
                        w.writerow(["iter", "unlock", "val_mae", "core_mae", "worst_ratio", "passes_gate", *per.keys()])
                    w.writerow([global_it, int(unlock_disc), f"{score:.6f}", f"{core_score:.6f}", f"{worst:.4f}", int(passes),
                                *(f"{v:.6f}" for v in per.values())])

                detail = " | ".join(f"{k}:{per[k]:.4f}({ratios[k]:.2f}x)" for k in per)
                if passes and score < best_score:
                    best_score = score
                    _save_ckpt(args.save_path, payload)
                    verdict = f"==> [NEW BEST] -> đã lưu {args.save_path.name}"
                elif score >= mean_base:
                    verdict = f"--> [LOẠI] chưa thắng {base_label} về trung bình"
                elif not passes:
                    verdict = (
                        f"--> [LOẠI] {worst_key} tệ hơn {base_label} {worst:.2f}x "
                        f"(+{abs_diffs[worst_key]:.4f}, > {1 + args.gate_tol:.2f}x & +{gate_abs_tol:.4f})"
                    )
                else:
                    verdict = f"--> [Không vượt kỷ lục {best_score:.5f}]"
                ema_tag = "[EMA] " if use_ema else ""
                print(
                    f"  [Val @ Iter {global_it}] {ema_tag}MAE = {score:.5f} ({base_label} {mean_base:.5f}, {score / max(1e-9, mean_base):.3f}x | {n_core} kịch bản lõi {core_score / max(1e-9, core_base):.3f}x) "
                    f"{verdict} ({time.time() - t_ev:.0f}s)\n      {detail}",
                    flush=True,
                )

            latest_payload: dict[str, Any] = {
                "model_state_dict": updated_cpu_sd,
                "optimizer_state_dict": optimizer.state_dict(),
                "is_ema": False,
                **meta,
            }
            if use_ema and ema_sd is not None:
                latest_payload["ema_state_dict"] = ema_sd
            _save_ckpt(latest_path, latest_payload)
            if args.eval_every <= 0:
                _save_ckpt(args.save_path, {"model_state_dict": eval_sd, "is_ema": bool(use_ema), **meta})

            if hit_safe_stop:
                print(
                    f"\n>>> [SAFE-STOP @ {elapsed_h:.2f}h >= {args.max_hours:.2f}h] Đã lưu trọn vẹn tại Vòng {global_it} "
                    f"và dừng sạch trước giới hạn 12h của Kaggle! <<<",
                    flush=True,
                )
                break

        print(f"\nHoàn tất phiên huấn luyện! Bản mới nhất: {latest_path}")
        if math.isfinite(best_score):
            print(f"Bản tốt nhất qua cổng an toàn: {args.save_path} | Val MAE = {best_score:.5f}")
        elif args.eval_every > 0:
            print(
                "[CHÚ Ý] Chưa checkpoint nào qua cổng an toàn -> KHÔNG có residual_gnn.pt mới. "
                "Xem val_history.csv và các file *_itNNNN.pt để chọn thủ công."
            )
        if args.eval_every > 0:
            summary = {
                "val_protocol": val_protocol,
                "base_policy": base_policy_name,
                "base_per_scenario": base_per,
                "best_val_mae": best_score,
            }
            args.save_path.with_name("val_summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
    finally:
        pool.close()


if __name__ == "__main__":
    main()

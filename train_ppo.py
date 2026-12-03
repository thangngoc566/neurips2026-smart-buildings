"""Hệ thống Huấn luyện PPO Đa Tiến Trình Chuẩn Thi Đấu (Version 4.1 — Full 36 Scenarios x 30 Days).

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
import gc
import math
import multiprocessing as mp
from multiprocessing.connection import Connection
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Normal, kl_divergence

from smart_buildings.baselines.team_v1 import TeamV1Policy
from smart_buildings.evaluate import (
    create_building_meta_data,
    discover_config_dirs,
    load_hybrid_environment,
)
from smart_buildings.ml.feature_extractor import BuildingGraphExtractor
from smart_buildings.ml.residual_gnn import ResidualHeteroGNN, apply_full_range_residual
from smart_buildings.smart_control.utils.scenario_generator import (
    generate_scenario_from_config,
    load_scenario_from_parts,
)


VAL_6_CITIES = [
    "smart_buildings/training_scenarios/building_train_8/atlanta_1",
    "smart_buildings/training_scenarios/building_train_8/denver_6",
    "smart_buildings/training_scenarios/building_train_8/fairbanks_8",
    "smart_buildings/generated_scenarios/building_train_8/minneapolis_6",
    "smart_buildings/training_scenarios/building_train_8/phoenix_4",
    "smart_buildings/training_scenarios/building_train_8/singapore_7",
]


def ensure_minneapolis_scenarios() -> list[Path]:
    """Đảm bảo đủ 6 kịch bản của thành phố thứ 6 (minneapolis) cho 6 tòa nhà có sẵn."""
    gen_scen_dir = Path("smart_buildings/generated_scenarios")
    weather_dir = Path("smart_buildings/weather")
    shipped_bldg_dir = Path("smart_buildings/buildings")
    gen_scen_dir.mkdir(parents=True, exist_ok=True)

    shipped_yamls = sorted(shipped_bldg_dir.glob("building_train_*.yaml"))
    created: list[Path] = []
    for idx, b_yaml in enumerate(shipped_yamls):
        w_name = f"minneapolis_{idx + 1}"  # building_train_8 (idx=5) -> minneapolis_6
        target_dir = gen_scen_dir / b_yaml.stem / w_name
        if not (target_dir / "config.gin").exists():
            w_yaml = weather_dir / f"{w_name}.yaml"
            cfg = load_scenario_from_parts(
                b_yaml.as_posix(),
                w_yaml.as_posix(),
                output_base_dir=gen_scen_dir.as_posix(),
            )
            generate_scenario_from_config(cfg)
            gin_f = target_dir / "config.gin"
            gin_f.write_text(
                gin_f.read_text(encoding="utf-8").replace("\\", "/"),
                encoding="utf-8",
            )
        created.append(target_dir)
    return created


def _interleave_climate_group(dirs: list[Path], rng: random.Random) -> list[str]:
    """Xếp xen kẽ các thành phố khác nhau (và tòa nhà khác nhau) trong cùng nhóm Lạnh hoặc Nóng."""
    by_city: dict[str, list[Path]] = {}
    for d in dirs:
        city = d.name.split("_")[0]
        by_city.setdefault(city, []).append(d)

    for c_list in by_city.values():
        rng.shuffle(c_list)

    city_keys = sorted(by_city.keys())
    rng.shuffle(city_keys)

    ordered: list[str] = []
    max_len = max((len(v) for v in by_city.values()), default=0)
    for col in range(max_len):
        for ck in city_keys:
            if col < len(by_city[ck]):
                ordered.append(by_city[ck][col].as_posix())
    return ordered


def partition_scenarios_balanced(
    all_dirs: list[Path], num_workers: int, seed: int = 42
) -> list[list[str]]:
    """Chia đều 36 kịch bản sao cho mọi lượt 4 Worker luôn chạy 2 Lạnh + 2 Nóng khác thành phố."""
    rng = random.Random(seed)
    cold_tokens = ("fairbanks", "minneapolis", "denver")

    cold_dirs = [d for d in all_dirs if any(tok in d.name for tok in cold_tokens)]
    hot_dirs = [d for d in all_dirs if d not in cold_dirs]

    cold_ordered = _interleave_climate_group(cold_dirs, rng)
    hot_ordered = _interleave_climate_group(hot_dirs, rng)

    queues: list[list[str]] = [[] for _ in range(num_workers)]
    c_idx = 0
    h_idx = 0
    slot = 0

    while c_idx < len(cold_ordered) or h_idx < len(hot_ordered):
        n_cold_slot = min(num_workers // 2 if num_workers >= 2 else 1, len(cold_ordered) - c_idx)
        n_hot_slot = min(num_workers - n_cold_slot, len(hot_ordered) - h_idx)
        # Bù thêm từ nhóm còn dư nếu 1 nhóm đã hết trước
        while (n_cold_slot + n_hot_slot) < num_workers and (
            c_idx + n_cold_slot < len(cold_ordered) or h_idx + n_hot_slot < len(hot_ordered)
        ):
            if c_idx + n_cold_slot < len(cold_ordered):
                n_cold_slot += 1
            elif h_idx + n_hot_slot < len(hot_ordered):
                n_hot_slot += 1

        slot_items = (
            cold_ordered[c_idx : c_idx + n_cold_slot]
            + hot_ordered[h_idx : h_idx + n_hot_slot]
        )
        c_idx += n_cold_slot
        h_idx += n_hot_slot

        if not slot_items:
            break

        # Xoay vị trí Worker qua từng slot để mọi Worker luân phiên học cả Lạnh lẫn Nóng
        rot = ((num_workers // 2) * slot) % num_workers
        for i, path_str in enumerate(slot_items):
            queues[(rot + i) % num_workers].append(path_str)
        slot += 1

    return queues


def evaluate_hybrid_log_prob(
    model: ResidualHeteroGNN,
    out: dict[str, torch.Tensor],
    act_ahu_raw: torch.Tensor,
    act_water_raw: torch.Tensor,
    act_zone_raw: torch.Tensor,
    act_ahu_disc: torch.Tensor,
    act_hws_disc: torch.Tensor,
    unlock_discrete: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tính log_prob & entropy chuẩn hóa trong không gian residual tự do (bỏ entropy khỏi Bernoulli)."""
    std_ahu = torch.exp(model.ahu_log_std.clamp(-3.5, -1.0))
    std_water = torch.exp(model.water_log_std.clamp(-3.5, -1.0))
    std_zone = torch.exp(model.zone_log_std.clamp(-3.5, -1.0))

    dist_ahu = Normal(out["ahu_raw_mean"], std_ahu)
    dist_water = Normal(out["water_raw_mean"], std_water)
    dist_zone = Normal(out["zone_raw_mean"], std_zone)

    ahu_on_mask = act_ahu_disc > 0.5
    hws_on = bool(act_hws_disc.item() > 0.5)

    lp_parts = [dist_zone.log_prob(act_zone_raw)[:, 0].mean()]
    ent_parts = [dist_zone.entropy()[:, 0].mean()]

    if ahu_on_mask.any():
        lp_parts.append(dist_ahu.log_prob(act_ahu_raw)[ahu_on_mask].mean())
        ent_parts.append(dist_ahu.entropy()[ahu_on_mask].mean())

    if hws_on:
        lp_parts.append(dist_water.log_prob(act_water_raw).mean())
        lp_parts.append(dist_zone.log_prob(act_zone_raw)[:, 1].mean())
        ent_parts.append(dist_water.entropy().mean())
        ent_parts.append(dist_zone.entropy()[:, 1].mean())

    cont_lp = torch.stack(lp_parts).mean()
    cont_ent = torch.stack(ent_parts).mean()

    if unlock_discrete:
        dist_ahu_d = Bernoulli(logits=out["ahu_disc_logits"])
        dist_hws_d = Bernoulli(logits=out["hws_disc_logit"])
        disc_lp = 0.5 * (
            dist_ahu_d.log_prob(act_ahu_disc).mean()
            + dist_hws_d.log_prob(act_hws_disc)
        )
        return cont_lp + 0.25 * disc_lp, cont_ent

    return cont_lp, cont_ent


class EpisodeState:
    """Giữ nguyên môi trường + trạng thái GRU xuyên suốt 8,640 bước (đủ 30/30 ngày)."""

    def __init__(self, scenario_dir: Path, hidden_dim: int = 96):
        self.scenario_dir = scenario_dir
        self.name = f"{scenario_dir.parent.name}/{scenario_dir.name}"
        self.env = load_hybrid_environment(scenario_dir / "config.gin")
        self.env.metrics_path = None
        self.meta = create_building_meta_data(self.env, scenario_dir)
        self.action_spec = self.env.action_spec()

        self.base_policy = TeamV1Policy(self.meta, self.action_spec)
        self.extractor = BuildingGraphExtractor(self.meta)
        self.hidden_dim = hidden_dim

        obs, _ = self.env.reset()
        self.obs: np.ndarray = obs
        self.step_count = 0
        self.h_global = torch.zeros((1, hidden_dim), dtype=torch.float32)
        self.h_ahu = torch.zeros((self.extractor.n_ahu, hidden_dim), dtype=torch.float32)


def _worker_process_loop(
    worker_id: int,
    conn: Connection,
    scenario_queue: list[str],
    hidden_dim: int,
    gamma: float,
    gae_lambda: float,
    seed: int,
) -> None:
    """Tiến trình Worker độc lập trên 1 nhân CPU: chạy nối tiếp trọn 8,640 bước mỗi kịch bản."""
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    torch.set_num_threads(1)
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)
    torch.manual_seed(seed + worker_id)

    model = ResidualHeteroGNN(hidden_dim=hidden_dim)
    model.eval()

    q_idx = 0
    active_ep: EpisodeState | None = None

    def get_or_advance_episode(force_next: bool = False) -> EpisodeState:
        nonlocal active_ep, q_idx
        if active_ep is None or force_next:
            active_ep = None
            gc.collect()
            scen_path = Path(scenario_queue[q_idx % len(scenario_queue)])
            q_idx += 1
            active_ep = EpisodeState(scen_path, hidden_dim=hidden_dim)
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

                std_ahu = torch.exp(model.ahu_log_std.detach().clamp(-3.5, -1.0))
                std_water = torch.exp(model.water_log_std.detach().clamp(-3.5, -1.0))
                std_zone = torch.exp(model.zone_log_std.detach().clamp(-3.5, -1.0))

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

                        # Lấy mẫu Gaussian đối xứng trong không gian residual tự do quanh 0
                        act_ahu_raw = out["ahu_raw_mean"] + std_ahu * torch.randn_like(out["ahu_raw_mean"])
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
                            unlock_discrete=unlock_discrete,
                        )

                        env_ahu_c = apply_full_range_residual(b_ahu_c, act_ahu_raw).clamp(-1.0, 1.0).numpy()
                        env_wat_c = apply_full_range_residual(b_wat_c, act_wat_raw).clamp(-1.0, 1.0).numpy()
                        env_zon_c = apply_full_range_residual(b_zon_c, act_zon_raw).clamp(-1.0, 1.0).numpy()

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
                    base_peek = ep.base_policy._active_window(ep.obs)  # no state mutation
                    _ = base_peek
                    # Peek bằng bản sao trạng thái PID để không cộng dồn sai integral của PID
                    pid_copy = {
                        k: dict(v) for k, v in ep.base_policy.pid_state.items()
                    }
                    w_int_copy = ep.base_policy._water_integral
                    b_act_peek = ep.base_policy.get_action(ep.obs)
                    ep.base_policy.pid_state = pid_copy
                    ep.base_policy._water_integral = w_int_copy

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
                _, state_dict, scen_dir_str, val_steps, unlock_discrete = cmd
                model.load_state_dict(state_dict)
                model.eval()

                val_ep = EpisodeState(Path(scen_dir_str), hidden_dim=hidden_dim)
                tot_r = 0.0
                steps_ran = 0
                for _ in range(val_steps):
                    obs = val_ep.obs
                    b_act = val_ep.base_policy.get_action(obs)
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
                    tot_r += float(r)
                    steps_ran += 1
                    val_ep.obs = next_obs
                    if term or trunc:
                        break

                city_key = Path(scen_dir_str).name
                del val_ep
                gc.collect()
                conn.send((city_key, tot_r / max(1, steps_ran)))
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
    ):
        ctx = mp.get_context("spawn")
        self.num_workers = len(worker_queues)
        self.conns: list[Connection] = []
        self.procs: list[mp.Process] = []

        for w_id, w_queue in enumerate(worker_queues):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(
                target=_worker_process_loop,
                args=(w_id, child_conn, w_queue, hidden_dim, gamma, gae_lambda, seed),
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
        cpu_state_dict: dict[str, torch.Tensor],
        val_scen_dirs: list[str],
        val_steps: int,
        unlock_discrete: bool,
    ) -> tuple[float, dict[str, float]]:
        per_city: dict[str, float] = {}
        # Phát các kịch bản Validation theo lô song song lên các Worker đang có
        for start in range(0, len(val_scen_dirs), self.num_workers):
            batch = val_scen_dirs[start : start + self.num_workers]
            for w_i, scen_str in enumerate(batch):
                self.conns[w_i].send(
                    ("eval_scen", cpu_state_dict, scen_str, val_steps, unlock_discrete)
                )
            for w_i in range(len(batch)):
                city_key, mean_r = self.conns[w_i].recv()
                per_city[city_key] = mean_r
        return float(np.mean(list(per_city.values()))), per_city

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
    unlock_discrete: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tính đồng loạt vector log_prob (T,) & entropy (T,) trong không gian residual tự do."""
    std_ahu = torch.exp(model.ahu_log_std.clamp(-3.5, -1.0))
    std_water = torch.exp(model.water_log_std.clamp(-3.5, -1.0))
    std_zone = torch.exp(model.zone_log_std.clamp(-3.5, -1.0))

    dist_ahu = Normal(out["ahu_raw_mean"], std_ahu)
    dist_water = Normal(out["water_raw_mean"], std_water)
    dist_zone = Normal(out["zone_raw_mean"], std_zone)

    z_lp = dist_zone.log_prob(act_zone_raw_seq)
    z_ent = dist_zone.entropy()

    lp_sum = z_lp[:, :, 0].mean(dim=-1)
    ent_sum = z_ent[:, :, 0].mean(dim=-1)
    num_parts = torch.ones_like(lp_sum)

    ahu_on_mask = act_ahu_disc_seq > 0.5
    ahu_on_f = ahu_on_mask.to(lp_sum.dtype)
    ahu_on_cnt = ahu_on_f.sum(dim=-1)
    has_ahu = (ahu_on_cnt > 0.0).to(lp_sum.dtype)

    ahu_lp_per_k = dist_ahu.log_prob(act_ahu_raw_seq).mean(dim=-1)
    ahu_ent_per_k = dist_ahu.entropy().mean(dim=-1)
    lp_sum = lp_sum + has_ahu * (ahu_lp_per_k * ahu_on_f).sum(dim=-1) / ahu_on_cnt.clamp(min=1.0)
    ent_sum = ent_sum + has_ahu * (ahu_ent_per_k * ahu_on_f).sum(dim=-1) / ahu_on_cnt.clamp(min=1.0)
    num_parts = num_parts + has_ahu

    hws_on_f = (act_hws_disc_seq > 0.5).to(lp_sum.dtype)
    w_lp = dist_water.log_prob(act_water_raw_seq).mean(dim=-1)
    w_ent = dist_water.entropy().mean(dim=-1)
    z_r1_lp = z_lp[:, :, 1].mean(dim=-1)
    z_r1_ent = z_ent[:, :, 1].mean(dim=-1)

    lp_sum = lp_sum + hws_on_f * (w_lp + z_r1_lp)
    ent_sum = ent_sum + hws_on_f * (w_ent + z_r1_ent)
    num_parts = num_parts + 2.0 * hws_on_f

    cont_lp = lp_sum / num_parts
    cont_ent = ent_sum / num_parts

    if unlock_discrete:
        dist_ahu_d = Bernoulli(logits=out["ahu_disc_logits"])
        dist_hws_d = Bernoulli(logits=out["hws_disc_logit"])
        disc_lp = 0.5 * (
            dist_ahu_d.log_prob(act_ahu_disc_seq).mean(dim=-1)
            + dist_hws_d.log_prob(act_hws_disc_seq)
        )
        return cont_lp + 0.25 * disc_lp, cont_ent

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
    seq_len: int = 16,
    seqs_per_minibatch: int = 4,
    clip_eps: float = 0.12,
    target_kl: float = 0.025,
) -> tuple[float, float, float]:
    """Cập nhật Clipped PPO ổn định v4.1 (Huber Value Clip + KL Early Stop + Prior KL Anchor)."""
    model.train()
    all_steps = [s for tr in worker_trajs for s in tr]
    advs = np.array([s["adv"] for s in all_steps], dtype=np.float32)
    adv_mean = float(advs.mean())
    adv_std = float(advs.std() + 1e-8)
    for s in all_steps:
        s["norm_adv"] = (s["adv"] - adv_mean) / adv_std

    raw_sequences = split_into_bptt_sequences(worker_trajs, seq_len=seq_len)
    packed_sequences = [pack_bptt_sequence(seq, device) for seq in raw_sequences]
    seq_indices = list(range(len(packed_sequences)))

    policy_losses: list[float] = []
    value_losses: list[float] = []
    kl_list: list[float] = []

    for _ in range(ppo_epochs):
        random.shuffle(seq_indices)
        epoch_kls: list[float] = []
        for start in range(0, len(seq_indices), seqs_per_minibatch):
            mb_seq_ids = seq_indices[start : start + seqs_per_minibatch]
            p_loss_acc = torch.zeros((), device=device)
            v_loss_acc = torch.zeros((), device=device)
            ent_acc = torch.zeros((), device=device)
            disc_kl_acc = torch.zeros((), device=device)
            raw_l2_acc = torch.zeros((), device=device)
            step_count = 0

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
                    unlock_discrete=unlock_discrete,
                )

                log_ratio = new_lp_seq - pseq["old_lp_seq"]
                ratio = torch.exp(log_ratio.clamp(-5.0, 5.0))
                surr1 = ratio * pseq["adv_seq"]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * pseq["adv_seq"]

                v_pred = out["values"]
                v_clipped = pseq["old_val_seq"] + (v_pred - pseq["old_val_seq"]).clamp(-0.5, 0.5)
                v_loss_step = torch.max(
                    F.smooth_l1_loss(v_pred, pseq["ret_seq"], beta=0.5, reduction="none"),
                    F.smooth_l1_loss(v_clipped, pseq["ret_seq"], beta=0.5, reduction="none"),
                )

                p_loss_acc = p_loss_acc - torch.min(surr1, surr2).sum()
                v_loss_acc = v_loss_acc + v_loss_step.sum()
                ent_acc = ent_acc + ent_seq.sum()

                raw_l2 = (
                    out["ahu_raw_mean"].pow(2).mean()
                    + out["water_raw_mean"].pow(2).mean()
                    + out["zone_raw_mean"].pow(2).mean()
                ) / 3.0
                raw_l2_acc = raw_l2_acc + raw_l2

                if unlock_discrete:
                    kl_ahu = kl_divergence(
                        Bernoulli(logits=out["ahu_disc_logits"]),
                        Bernoulli(logits=out["prior_ahu_logits"]),
                    ).mean(dim=-1)
                    kl_hws = kl_divergence(
                        Bernoulli(logits=out["hws_disc_logit"]),
                        Bernoulli(logits=out["prior_hws_logit"]),
                    )
                    disc_kl_acc = disc_kl_acc + (0.5 * (kl_ahu + kl_hws)).sum()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    epoch_kls.append(float(approx_kl.item()))

                step_count += int(pseq["len"])

            denom = float(max(1, step_count))
            mb_count = float(max(1, len(mb_seq_ids)))
            loss = (
                p_loss_acc + 0.5 * v_loss_acc - 0.002 * ent_acc + 0.02 * disc_kl_acc
            ) / denom + 3e-3 * raw_l2_acc / mb_count

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            policy_losses.append(float((p_loss_acc / denom).item()))
            value_losses.append(float((v_loss_acc / denom).item()))

        mean_ep_kl = float(np.mean(epoch_kls)) if epoch_kls else 0.0
        kl_list.append(mean_ep_kl)
        if target_kl > 0.0 and mean_ep_kl > target_kl:
            break

    return float(np.mean(policy_losses)), float(np.mean(value_losses)), float(np.mean(kl_list))


def _resolve_resume_files(resume_arg: Path | None, save_path: Path) -> tuple[Path | None, Path | None]:
    """Trả về (train_ckpt_file, best_ckpt_file) từ đường dẫn file hoặc thư mục phiên trước."""
    if resume_arg is not None and resume_arg.exists():
        if resume_arg.is_dir():
            latest_f = resume_arg / "residual_gnn_latest.pt"
            best_f = resume_arg / "residual_gnn.pt"
            train_f = latest_f if latest_f.exists() else (best_f if best_f.exists() else None)
            return train_f, (best_f if best_f.exists() else train_f)
        if resume_arg.name.endswith("_latest.pt"):
            sibling_best = resume_arg.with_name(resume_arg.name[: -len("_latest.pt")] + ".pt")
        else:
            sibling_best = resume_arg.parent / "residual_gnn.pt"
        return resume_arg, (sibling_best if sibling_best.exists() else resume_arg)

    latest_local = save_path.with_name(save_path.stem + "_latest.pt")
    if latest_local.exists():
        return latest_local, (save_path if save_path.exists() else latest_local)
    if save_path.exists():
        return save_path, save_path
    return None, None


def main() -> None:
    wall_start = time.time()
    parser = argparse.ArgumentParser(
        description="Train Full-Fidelity Spatio-Temporal Hybrid GNN-GRU with 4-Worker Parallel PPO"
    )
    parser.add_argument(
        "--epochs",
        type=float,
        default=1.0,
        help="Số lượt quét trọn vẹn cả 36 kịch bản x 30 ngày trong phiên này (1.0 = 1,080 ngày = 311,040 bước)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=None,
        help="Ghi đè số vòng lặp tường minh (dùng khi chạy kiểm thử ngắn trên máy cá nhân)",
    )
    parser.add_argument("--num-workers", type=int, default=4, help="Số nhân CPU chạy song song")
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=288,
        help="Số bước mỗi Worker chạy trong 1 vòng (288 = 1 ngày; 30 vòng = trọn 30 ngày/kịch bản)",
    )
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--seq-len", type=int, default=16, help="Độ dài chuỗi BPTT cho GRU")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--target-kl", type=float, default=0.025, help="Ngưỡng phanh sớm approx_kl của PPO")
    parser.add_argument(
        "--discrete-warmup-frac",
        type=float,
        default=0.35,
        help="Tỷ lệ chặng đầu giữ công tắc theo TeamV1 trước khi mở khóa 100% Hybrid Action",
    )
    parser.add_argument("--eval-every", type=int, default=20, help="Chu kỳ chấm Validation 6 thành phố")
    parser.add_argument("--val-steps", type=int, default=576, help="Số bước chấm mỗi thành phố (576 = 2 ngày)")
    parser.add_argument(
        "--max-hours",
        type=float,
        default=11.0,
        help="Tự động chấm Validation, lưu file và thoát sạch (Exit 0) trước mốc 12h của Kaggle (0 = tắt)",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Đường dẫn file .pt hoặc thư mục Output của phiên trước để train nối tiếp",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", type=Path, default=Path("checkpoints/residual_gnn.pt"))
    args = parser.parse_args()

    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"=== Huấn luyện Hybrid Spatio-Temporal GNN-GRU v4.1 | Device: {device} "
        f"| Workers: {args.num_workers} | Safe-Stop: {args.max_hours:.1f}h ==="
    )

    # 1. Nạp đủ 30 kịch bản gốc + 6 kịch bản Minneapolis = 36 kịch bản
    base_30 = discover_config_dirs(Path("smart_buildings/training_scenarios"))
    minn_6 = ensure_minneapolis_scenarios()
    all_36 = base_30 + minn_6
    print(f"Đã sẵn sàng {len(all_36)} kịch bản (30 gốc + {len(minn_6)} Minneapolis) -> Tổng 1,080 ngày (311,040 bước/epoch).")

    steps_per_iter = args.num_workers * args.rollout_steps
    iters_per_full_epoch = math.ceil((len(all_36) * 8640) / steps_per_iter)
    total_iters = args.iters if args.iters is not None else max(1, int(round(args.epochs * iters_per_full_epoch)))
    warmup_iters = int(round(total_iters * args.discrete_warmup_frac))

    model = ResidualHeteroGNN(hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path = args.save_path.with_name(args.save_path.stem + "_latest.pt")

    prev_completed_iters = 0
    resumed_successfully = False
    resumed_best_val = -math.inf

    train_ckpt_f, best_ckpt_f = _resolve_resume_files(args.resume_from, args.save_path)
    if train_ckpt_f is not None:
        try:
            ckpt = torch.load(train_ckpt_f, map_location=device, weights_only=True)
            sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model.load_state_dict(sd, strict=True)
            if isinstance(ckpt, dict):
                prev_completed_iters = int(ckpt.get("iter", 0))
                if "optimizer_state_dict" in ckpt and prev_completed_iters > 0:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                if bool(ckpt.get("unlock_discrete", False)) or prev_completed_iters > warmup_iters:
                    warmup_iters = 0
                if prev_completed_iters > 0:
                    resumed_successfully = True
                    print(
                        f"Đã khôi phục nối tiếp từ {train_ckpt_f} (đã chạy {prev_completed_iters} vòng trước đó, "
                        f"warmup_iters={warmup_iters})!"
                    )
                else:
                    print(f"Đã nạp trọng số khởi tạo v4.1 (Iter 0) từ: {train_ckpt_f}")
        except RuntimeError:
            print("Phát hiện file checkpoint phiên bản cũ khác kích thước -> Khởi tạo mới kiến trúc v4.1 (96-dim + ReZero GRU + Critic tách độc lập)!")

    # Khôi phục kỷ lục Best Validation từ phiên trước (nếu có) để không bao giờ ghi đè bằng bản kém hơn
    if resumed_successfully and best_ckpt_f is not None and best_ckpt_f.exists():
        try:
            best_ckpt = torch.load(best_ckpt_f, map_location="cpu", weights_only=True)
            if isinstance(best_ckpt, dict) and "model_state_dict" in best_ckpt:
                if "best_val" in best_ckpt:
                    resumed_best_val = float(best_ckpt["best_val"])
                elif "val_mae" in best_ckpt:
                    resumed_best_val = -abs(float(best_ckpt["val_mae"]))
                if math.isfinite(resumed_best_val):
                    if best_ckpt_f.resolve() != args.save_path.resolve():
                        torch.save(best_ckpt, args.save_path)
                    print(
                        f"Đã bảo toàn kỷ lục Best Checkpoint phiên trước tại {args.save_path} "
                        f"(6-City Val MAE = {abs(resumed_best_val):.5f})"
                    )
        except Exception as exc:
            print(f"Lưu ý: không đọc được metadata best_ckpt ({exc}), sẽ đo lại từ đầu phiên.")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_iters), eta_min=args.lr * 0.15
    )

    # Dịch hạt giống chia kịch bản theo số kịch bản đã học ở phiên trước để các Worker học tiếp kịch bản mới
    effective_seed = args.seed + (prev_completed_iters // 30) * 17
    worker_queues = partition_scenarios_balanced(all_36, args.num_workers, seed=effective_seed)

    print(
        f"Cấu hình phiên này: {total_iters} vòng x ({args.num_workers} workers x {args.rollout_steps} bước = {steps_per_iter} bước/vòng) "
        f"| Pha 1 (Warmup): {warmup_iters} vòng | Pha 2 (Full Hybrid): {total_iters - warmup_iters} vòng"
    )

    pool = ParallelEnvPool(
        worker_queues=worker_queues,
        hidden_dim=args.hidden_dim,
        seed=effective_seed,
    )

    try:
        best_val = resumed_best_val
        if args.eval_every > 0 and not math.isfinite(best_val):
            init_unlock = warmup_iters == 0 and resumed_successfully
            print(f"Đang đo mốc chuẩn ban đầu trên 6 thành phố ({args.val_steps} bước/TP)...")
            t_v0 = time.time()
            cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            best_val, breakdown = pool.evaluate_validation_parallel(
                cpu_sd, VAL_6_CITIES, args.val_steps, unlock_discrete=init_unlock
            )
            detail = " | ".join(f"{k}:{abs(v):.4f}" for k, v in sorted(breakdown.items()))
            print(
                f"[Baseline Iter {prev_completed_iters}] 6-City Val MAE = {abs(best_val):.5f} ({time.time() - t_v0:.1f}s)\n  {detail}",
                flush=True,
            )
            torch.save(
                {
                    "model_state_dict": cpu_sd,
                    "iter": prev_completed_iters,
                    "val_mae": abs(best_val),
                    "best_val": float(best_val),
                    "unlock_discrete": init_unlock,
                    "version": "4.1",
                },
                args.save_path,
            )

        for it in range(1, total_iters + 1):
            t0 = time.time()
            global_it = prev_completed_iters + it
            unlock_disc = it > warmup_iters
            if warmup_iters > 0 and it == warmup_iters + 1:
                print(
                    f"\n>>> [PHA 2 KÍCH HOẠT @ Vòng {global_it}] Đã mở khóa 100% Hybrid Action (Bật/Tắt + Liên tục [-1, 1])! <<<\n",
                    flush=True,
                )

            cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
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
                target_kl=args.target_kl,
            )
            scheduler.step()

            dt = time.time() - t0
            total_steps_batch = sum(len(tr) for tr in worker_trajs)
            mean_step_r = raw_ret_sum / max(1, total_steps_batch)

            updated_cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            elapsed_h = (time.time() - wall_start) / 3600.0
            hit_safe_stop = args.max_hours > 0 and elapsed_h >= args.max_hours and it < total_iters

            phase_str = "HYB" if unlock_disc else "WRM"
            short_tags = ", ".join(t.split("/")[-1] for t in tags)
            print(
                f"[Iter {it:03d}/{total_iters:03d} (all:{global_it}) | {phase_str} | {elapsed_h:.2f}h] "
                f"r={mean_step_r:+.4f} | p={p_loss:+.4f} v={v_loss:.4f} kl={mean_kl:.4f} | {dt:.1f}s | [{short_tags}]",
                flush=True,
            )

            should_eval = args.eval_every > 0 and (
                it % args.eval_every == 0 or it == total_iters or hit_safe_stop
            )
            if should_eval:
                t_ev = time.time()
                val_r, breakdown = pool.evaluate_validation_parallel(
                    updated_cpu_sd, VAL_6_CITIES, args.val_steps, unlock_discrete=unlock_disc
                )
                detail = " | ".join(f"{k}:{abs(v):.4f}" for k, v in sorted(breakdown.items()))
                if val_r >= best_val:
                    best_val = val_r
                    torch.save(
                        {
                            "model_state_dict": updated_cpu_sd,
                            "iter": global_it,
                            "val_mae": abs(best_val),
                            "best_val": float(best_val),
                            "unlock_discrete": unlock_disc,
                            "version": "4.1",
                        },
                        args.save_path,
                    )
                    print(
                        f"  ==> [NEW BEST @ Iter {global_it}] 6-City Val MAE = {abs(val_r):.5f} "
                        f"({time.time() - t_ev:.1f}s) -> Đã lưu {args.save_path}!\n      {detail}",
                        flush=True,
                    )
                else:
                    print(
                        f"  --> [Val @ Iter {global_it}] 6-City Val MAE = {abs(val_r):.5f} "
                        f"(kỷ lục hiện tại {abs(best_val):.5f} | {time.time() - t_ev:.1f}s)\n      {detail}",
                        flush=True,
                    )

            torch.save(
                {
                    "model_state_dict": updated_cpu_sd,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "iter": global_it,
                    "best_val": float(best_val),
                    "unlock_discrete": unlock_disc,
                    "version": "4.1",
                },
                latest_path,
            )
            if args.eval_every <= 0:
                torch.save(
                    {
                        "model_state_dict": updated_cpu_sd,
                        "iter": global_it,
                        "unlock_discrete": unlock_disc,
                        "version": "4.1",
                    },
                    args.save_path,
                )

            if hit_safe_stop:
                print(
                    f"\n>>> [SAFE-STOP KÍCH HOẠT @ {elapsed_h:.2f}h >= {args.max_hours:.2f}h] "
                    f"Đã chủ động lưu trọn vẹn kết quả tại Vòng {global_it} và dừng sạch trước giới hạn 12h của Kaggle! <<<",
                    flush=True,
                )
                break

        print(f"\nHoàn tất phiên huấn luyện! Bản tốt nhất lưu tại: {args.save_path} | Bản mới nhất: {latest_path}")
        if args.eval_every > 0:
            print(f"Kỷ lục 6-City Val MAE tốt nhất: {abs(best_val):.5f} (càng thấp càng tốt)")
    finally:
        pool.close()


if __name__ == "__main__":
    main()

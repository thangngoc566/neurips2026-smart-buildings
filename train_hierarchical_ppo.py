"""Hệ thống Huấn luyện PPO Phân Cấp Không-Thời Gian v6.0 (`train_hierarchical_ppo.py`).

Kiến trúc Hybrid Physics + ML v6.0:
- Tầng dưới (`TeamV2Actuator`): giải tối ưu cấp thấp (`SAT*, P*, recirc*, damper*, reheat*, dp*`)
  mỗi bước 5 phút với bảo toàn Hard Comfort Safety Shield + Zero-Init khớp 100% `TeamV2 v4.2`.
- Tầng dự báo & nhận dạng: `OnlineThermalID` (RLS hai thang thời gian) + `WeatherForecaster` (1D-CNN + MLP
  huấn luyện không rò rỉ dữ liệu).
- Tầng chiến lược RL (`HierarchicalGNN`): quyết định theo **Macro-Step (`--macro-steps 3` = 15 phút)**
  với `gamma = 0.985` (~16.7h tầm nhìn) và `seq_len = 32` (~8h BPTT) trên tập 11 chiều lệnh chiến lược.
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
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from smart_buildings.baselines.team_v2_actuator import TeamV2Actuator, strategic_heuristic
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
from smart_buildings.ml.hierarchical_gnn import HierarchicalFeatureAugmenter, HierarchicalGNN
from smart_buildings.ml.scenario_split import (
    CALIB12_PAIRS,
    build_split,
    scenario_dir,
    short_key,
)
from smart_buildings.ml.weather_forecaster import DEFAULT_WEIGHTS_PATH
from train_ppo import (
    _clone_cpu_state_dict,
    _resolve_resume_files,
    _save_ckpt,
    _update_ema_state_dict,
    partition_scenarios_balanced,
    split_into_bptt_sequences,
)


class HierarchicalWorkerEpisode:
    """Giữ 1 kịch bản 30 ngày trong RAM Worker cho vòng lặp Macro-Step liên tục."""

    def __init__(
        self,
        scenario_path: Path,
        hidden_dim: int = 96,
        weather_weights_path: Path | None = None,
        weather_state_dict: dict[str, Any] | None = None,
    ) -> None:
        self.scenario_path = scenario_path
        self.name = short_key(scenario_path)
        self.env = load_hybrid_environment(scenario_path / "config.gin")
        self.env.metrics_path = None
        self.meta = create_building_meta_data(self.env, scenario_path)
        self.action_spec = self.env.action_spec()

        self.actuator = TeamV2Actuator(self.meta, self.action_spec)
        self.augmenter = HierarchicalFeatureAugmenter(
            self.meta,
            self.actuator,
            weather_weights_path=weather_weights_path,
            weather_state_dict=weather_state_dict,
        )
        self.hidden_dim = int(hidden_dim)

        obs, _ = self.env.reset()
        self.obs: np.ndarray = obs
        self.step_count = 0
        self.h_global = torch.zeros((1, self.hidden_dim), dtype=torch.float32)
        self.h_ahu = torch.zeros((self.augmenter.n_ahu, self.hidden_dim), dtype=torch.float32)

    def preroll(self, n_inner_steps: int) -> None:
        """Chạy trước `n_inner_steps` bước bằng `TeamV2 v4.2` để lệch pha các Worker."""
        for _ in range(max(0, min(int(n_inner_steps), 8640 - 288))):
            _ = self.augmenter.extract(self.obs, self.actuator)
            act = self.actuator.get_action(self.obs, None, None)
            obs, _, term, trunc, _ = self.env.step(act)
            self.step_count += 1
            self.obs = obs
            if term or trunc:
                break


def _compute_gae(
    traj: list[dict[str, Any]],
    next_val: float,
    gamma: float,
    gae_lambda: float,
) -> None:
    gae = 0.0
    nv = float(next_val)
    for t in reversed(range(len(traj))):
        non_term = 0.0 if traj[t]["done"] else 1.0
        delta = traj[t]["reward"] + gamma * nv * non_term - traj[t]["value"]
        gae = delta + gamma * gae_lambda * non_term * gae
        traj[t]["adv"] = float(gae)
        traj[t]["ret"] = float(gae + traj[t]["value"])
        nv = float(traj[t]["value"])


def _worker_process_loop(
    worker_id: int,
    conn: Connection,
    scenario_queue: list[str],
    hidden_dim: int,
    gamma: float,
    gae_lambda: float,
    seed: int,
    macro_steps: int,
    preroll_steps: int,
    use_rls_override: bool,
    weather_weights_path_str: str | None,
    weather_state_dict: dict[str, Any] | None,
) -> None:
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    torch.set_num_threads(1)
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)
    torch.manual_seed(seed + worker_id)

    w_path = Path(weather_weights_path_str) if weather_weights_path_str else None
    model = HierarchicalGNN(hidden_dim=hidden_dim)
    queue = [Path(p) for p in scenario_queue]
    q_idx = 0
    ep: HierarchicalWorkerEpisode | None = None

    def get_or_advance_ep(force_next: bool = False) -> HierarchicalWorkerEpisode:
        nonlocal ep, q_idx
        if ep is None or force_next:
            # Record the first scenario before releasing the current episode.
            first_ep = ep is None
            if ep is not None:
                ep.env.close()
                ep = None
                gc.collect()
            scen = queue[q_idx % len(queue)]
            q_idx += 1
            ep = HierarchicalWorkerEpisode(
                scen,
                hidden_dim=hidden_dim,
                weather_weights_path=w_path,
                weather_state_dict=weather_state_dict,
            )
            if first_ep and preroll_steps > 0:
                ep.preroll(preroll_steps)
        return ep

    try:
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "close":
                break

            if cmd == "collect_bc":
                _, num_macro = msg
                cur = get_or_advance_ep(force_next=False)
                bc_samples: list[dict[str, Any]] = []
                for _ in range(int(num_macro)):
                    graph = cur.augmenter.extract(cur.obs, cur.actuator)
                    tgt_ahu, tgt_glob = strategic_heuristic(graph["ctx"])
                    is_active = False
                    for inner_i in range(int(macro_steps)):
                        if inner_i > 0:
                            graph = cur.augmenter.extract(cur.obs, cur.actuator)
                        th_ovr = graph["thermal_override"] if use_rls_override else None
                        env_act = cur.actuator.get_action(cur.obs, tgt_ahu, tgt_glob, thermal_override=th_ovr)
                        if cur.actuator._last_info.get("is_active_step", False):
                            is_active = True
                        next_obs, _, term, trunc, _ = cur.env.step(env_act)
                        cur.step_count += 1
                        cur.obs = next_obs
                        if term or trunc:
                            cur = get_or_advance_ep(force_next=True)
                            break
                    if is_active:
                        bc_samples.append(
                            {
                                "global_feat": graph["global_feat"],
                                "ahu_feats": graph["ahu_feats"],
                                "zone_feats": graph["zone_feats"],
                                "zone_to_ahu": graph["zone_to_ahu"],
                                "zone_edge_index": graph["zone_edge_index"],
                                "tgt_ahu_cmd": tgt_ahu,
                                "tgt_glob_cmd": tgt_glob,
                            }
                        )
                conn.send(bc_samples)
                continue

            if cmd == "rollout":
                _, cpu_sd, num_macro = msg
                model.load_state_dict(cpu_sd, strict=True)
                model.eval()
                cur = get_or_advance_ep(force_next=False)
                traj: list[dict[str, Any]] = []
                raw_ret_sum = 0.0
                last_scen = cur.name

                for _ in range(int(num_macro)):
                    h_g_in = cur.h_global.clone()
                    h_a_in = cur.h_ahu.clone()
                    graph = cur.augmenter.extract(cur.obs, cur.actuator)

                    with torch.inference_mode():
                        out = model(
                            global_feat=torch.from_numpy(graph["global_feat"]),
                            ahu_feats=torch.from_numpy(graph["ahu_feats"]),
                            zone_feats=torch.from_numpy(graph["zone_feats"]),
                            zone_to_ahu=torch.from_numpy(graph["zone_to_ahu"]),
                            zone_edge_index=torch.from_numpy(graph["zone_edge_index"]),
                            h_global_prev=h_g_in,
                            h_ahu_prev=h_a_in,
                        )
                        cur.h_global = out["h_global_next"]
                        cur.h_ahu = out["h_ahu_next"]

                        dist_a = Normal(out["ahu_raw_mean"], out["ahu_log_std"].exp())
                        dist_g = Normal(out["global_raw_mean"], out["global_log_std"].exp())
                        act_ahu_raw = dist_a.sample()
                        act_glob_raw = dist_g.sample()
                        old_lp = dist_a.log_prob(act_ahu_raw).mean() + dist_g.log_prob(act_glob_raw).mean()
                        ahu_cmd = HierarchicalGNN.raw_to_cmd(act_ahu_raw).numpy().astype(np.float32)
                        glob_cmd = HierarchicalGNN.raw_to_cmd(act_glob_raw).numpy().astype(np.float32)

                    macro_r = 0.0
                    macro_active = False
                    done = False
                    for inner_i in range(int(macro_steps)):
                        if inner_i > 0:
                            graph_step = cur.augmenter.extract(cur.obs, cur.actuator)
                        else:
                            graph_step = graph
                        th_ovr = graph_step["thermal_override"] if use_rls_override else None
                        env_act = cur.actuator.get_action(cur.obs, ahu_cmd, glob_cmd, thermal_override=th_ovr)
                        if cur.actuator._last_info.get("is_active_step", False):
                            macro_active = True
                        next_obs, r_inner, term, trunc, _ = cur.env.step(env_act)
                        macro_r += float(r_inner)
                        raw_ret_sum += float(r_inner)
                        cur.step_count += 1
                        done = bool(term or trunc)
                        cur.obs = next_obs
                        if done:
                            break

                    traj.append(
                        {
                            "global_feat": graph["global_feat"],
                            "ahu_feats": graph["ahu_feats"],
                            "zone_feats": graph["zone_feats"],
                            "zone_to_ahu": graph["zone_to_ahu"],
                            "zone_edge_index": graph["zone_edge_index"],
                            "h_g_in": h_g_in.numpy(),
                            "h_a_in": h_a_in.numpy(),
                            "act_ahu_raw": act_ahu_raw.numpy(),
                            "act_glob_raw": act_glob_raw.numpy(),
                            "old_lp": float(old_lp.item()),
                            "value": float(out["value"].item()),
                            "reward": float(macro_r),
                            "done": done,
                            "is_active": macro_active,
                        }
                    )

                    if done:
                        last_scen = cur.name
                        cur = get_or_advance_ep(force_next=True)

                if traj[-1]["done"]:
                    next_val = 0.0
                else:
                    saved_act = cur.actuator.get_state()
                    saved_aug = cur.augmenter.get_state()
                    g_peek = cur.augmenter.extract(cur.obs, cur.actuator)
                    with torch.inference_mode():
                        out_peek = model(
                            global_feat=torch.from_numpy(g_peek["global_feat"]),
                            ahu_feats=torch.from_numpy(g_peek["ahu_feats"]),
                            zone_feats=torch.from_numpy(g_peek["zone_feats"]),
                            zone_to_ahu=torch.from_numpy(g_peek["zone_to_ahu"]),
                            zone_edge_index=torch.from_numpy(g_peek["zone_edge_index"]),
                            h_global_prev=cur.h_global,
                            h_ahu_prev=cur.h_ahu,
                        )
                        next_val = float(out_peek["value"].item())
                    cur.augmenter.set_state(saved_aug)
                    cur.actuator.set_state(saved_act)

                _compute_gae(traj, next_val=next_val, gamma=gamma, gae_lambda=gae_lambda)
                tag = f"{cur.name if not traj[-1]['done'] else last_scen}(d{max(1, cur.step_count // 288)})"
                conn.send((traj, raw_ret_sum / max(1, len(traj) * macro_steps), tag))
                continue

            if cmd == "eval_scen":
                _, cpu_sd, scen_str, warmup_steps, score_steps, mode = msg
                if cpu_sd is not None:
                    model.load_state_dict(cpu_sd, strict=True)
                    model.eval()
                val_ep = HierarchicalWorkerEpisode(
                    Path(scen_str),
                    hidden_dim=hidden_dim,
                    weather_weights_path=w_path,
                    weather_state_dict=weather_state_dict,
                )
                tot_r = 0.0
                scored = 0
                ahu_cmd = np.zeros((val_ep.augmenter.n_ahu, 3), dtype=np.float32)
                glob_cmd = np.zeros(2, dtype=np.float32)
                for t in range(int(warmup_steps) + int(score_steps)):
                    if mode == "base":
                        env_act = val_ep.actuator.get_action(val_ep.obs, None, None)
                    else:
                        g_step = val_ep.augmenter.extract(val_ep.obs, val_ep.actuator)
                        if t % int(macro_steps) == 0:
                            ahu_cmd, glob_cmd, val_ep.h_global, val_ep.h_ahu = model.act_deterministic(
                                g_step, val_ep.h_global, val_ep.h_ahu
                            )
                        th_ovr = g_step["thermal_override"] if use_rls_override else None
                        env_act = val_ep.actuator.get_action(val_ep.obs, ahu_cmd, glob_cmd, thermal_override=th_ovr)
                    next_obs, r, term, trunc, _ = val_ep.env.step(env_act)
                    if t >= int(warmup_steps):
                        tot_r += float(r)
                        scored += 1
                    val_ep.obs = next_obs
                    if term or trunc:
                        break
                del val_ep
                gc.collect()
                conn.send((short_key(scen_str), abs(tot_r / max(1, scored))))
                continue
    finally:
        conn.close()


class ParallelHierarchicalPool:
    """Điều phối nhóm Worker song song cho Hierarchical Macro-Step PPO + Val10."""

    def __init__(
        self,
        worker_queues: list[list[str]],
        hidden_dim: int,
        gamma: float,
        gae_lambda: float,
        seed: int,
        macro_steps: int,
        stagger_inner_steps: int,
        use_rls_override: bool,
        weather_weights_path: Path | None,
        weather_state_dict: dict[str, Any] | None,
    ) -> None:
        ctx = mp.get_context("spawn")
        self.num_workers = len(worker_queues)
        self.conns: list[Connection] = []
        self.procs: list[mp.Process] = []
        w_str = str(weather_weights_path) if weather_weights_path is not None else None
        for w_id, q in enumerate(worker_queues):
            p_conn, c_conn = ctx.Pipe()
            p = ctx.Process(
                target=_worker_process_loop,
                args=(
                    w_id, c_conn, q, hidden_dim, gamma, gae_lambda, seed,
                    macro_steps, w_id * stagger_inner_steps, use_rls_override,
                    w_str, weather_state_dict,
                ),
                daemon=True,
            )
            p.start()
            c_conn.close()
            self.conns.append(p_conn)
            self.procs.append(p)

    def collect_bc_samples(self, num_macro_per_worker: int) -> list[dict[str, Any]]:
        for c in self.conns:
            c.send(("collect_bc", num_macro_per_worker))
        all_samples: list[dict[str, Any]] = []
        for c in self.conns:
            all_samples.extend(c.recv())
        return all_samples

    def collect_parallel_rollouts(
        self, cpu_state_dict: dict[str, torch.Tensor], num_macro_steps: int
    ) -> tuple[list[list[dict[str, Any]]], float, list[str]]:
        for c in self.conns:
            c.send(("rollout", cpu_state_dict, num_macro_steps))
        trajs: list[list[dict[str, Any]]] = []
        r_sum = 0.0
        tags: list[str] = []
        for c in self.conns:
            tr, r_avg, tag = c.recv()
            trajs.append(tr)
            r_sum += r_avg
            tags.append(tag)
        return trajs, r_sum / max(1, len(self.conns)), tags

    def evaluate_validation_parallel(
        self,
        cpu_state_dict: dict[str, torch.Tensor] | None,
        val_scen_dirs: list[str],
        warmup_steps: int,
        score_steps: int,
        mode: str = "model",
    ) -> tuple[float, dict[str, float]]:
        per_scen: dict[str, float] = {}
        pending = list(val_scen_dirs)
        idle = list(range(self.num_workers))
        busy: dict[Connection, int] = {}
        while pending or busy:
            while pending and idle:
                w_i = idle.pop(0)
                self.conns[w_i].send(("eval_scen", cpu_state_dict, pending.pop(0), warmup_steps, score_steps, mode))
                busy[self.conns[w_i]] = w_i
            for c in mp_wait(list(busy.keys())):
                key, mae = c.recv()
                per_scen[key] = mae
                idle.append(busy.pop(c))
        ordered = {short_key(s): per_scen[short_key(s)] for s in val_scen_dirs}
        return float(np.mean(list(ordered.values()))), ordered

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close",))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()


def _pack_macro_sequence(seq: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "len": len(seq),
        "global_seq": torch.from_numpy(np.stack([s["global_feat"] for s in seq])).to(device),
        "ahu_seq": torch.from_numpy(np.stack([s["ahu_feats"] for s in seq])).to(device),
        "zone_seq": torch.from_numpy(np.stack([s["zone_feats"] for s in seq])).to(device),
        "zone_to_ahu": torch.from_numpy(seq[0]["zone_to_ahu"]).to(device),
        "zone_edge_index": torch.from_numpy(seq[0]["zone_edge_index"]).to(device),
        "h_g_init": torch.from_numpy(seq[0]["h_g_in"]).to(device),
        "h_a_init": torch.from_numpy(seq[0]["h_a_in"]).to(device),
        "act_ahu_raw_seq": torch.from_numpy(np.stack([s["act_ahu_raw"] for s in seq])).to(device),
        "act_glob_raw_seq": torch.from_numpy(np.stack([s["act_glob_raw"] for s in seq])).to(device),
        "old_lp_seq": torch.tensor([s["old_lp"] for s in seq], dtype=torch.float32, device=device),
        "old_val_seq": torch.tensor([s["value"] for s in seq], dtype=torch.float32, device=device),
        "adv_seq": torch.tensor([s["norm_adv"] for s in seq], dtype=torch.float32, device=device),
        "ret_seq": torch.tensor([s["ret"] for s in seq], dtype=torch.float32, device=device),
        "active_seq": torch.tensor([1.0 if s["is_active"] else 0.0 for s in seq], dtype=torch.float32, device=device),
    }


def ppo_macro_update(
    model: HierarchicalGNN,
    optimizer: torch.optim.Optimizer,
    worker_trajs: list[list[dict[str, Any]]],
    device: torch.device,
    ppo_epochs: int = 4,
    seq_len: int = 32,
    seqs_per_minibatch: int = 8,
    clip_eps: float = 0.2,
    target_kl: float = 0.02,
    v_clip: float = 0.5,
    adv_std_floor: float = 0.01,
    raw_l2_coef: float = 2e-4,
    ent_coef: float = 0.002,
) -> tuple[float, float, float]:
    """Cập nhật Clipped PPO-BPTT cho hành động chiến lược Macro-Step với mặt nạ bước active."""
    model.train()
    for tr in worker_trajs:
        if not tr:
            continue
        act_advs = np.array([s["adv"] for s in tr if s["is_active"]], dtype=np.float32)
        if act_advs.size > 0:
            tr_mean = float(act_advs.mean())
            tr_std = max(float(act_advs.std()), float(adv_std_floor))
            for s in tr:
                s["norm_adv"] = (
                    float(np.clip((s["adv"] - tr_mean) / tr_std, -5.0, 5.0))
                    if s["is_active"]
                    else 0.0
                )
        else:
            for s in tr:
                s["norm_adv"] = 0.0

    raw_seqs = split_into_bptt_sequences(worker_trajs, seq_len=seq_len)
    packed = [_pack_macro_sequence(s, device) for s in raw_seqs]
    seq_ids = list(range(len(packed)))

    tot_steps = sum(int(p["len"]) for p in packed)
    tot_act = sum(float(p["active_seq"].sum().item()) for p in packed)
    batch_active_frac = max(0.10, tot_act / float(max(1, tot_steps)))

    p_losses: list[float] = []
    v_losses: list[float] = []
    kl_list: list[float] = []
    stop_early = False

    for _ in range(ppo_epochs):
        random.shuffle(seq_ids)
        ep_kl_sum = 0.0
        ep_kl_cnt = 0
        for mb_idx, start in enumerate(range(0, len(seq_ids), seqs_per_minibatch)):
            mb_ids = seq_ids[start : start + seqs_per_minibatch]
            p_acc = torch.zeros((), device=device)
            v_acc = torch.zeros((), device=device)
            ent_acc = torch.zeros((), device=device)
            l2_acc = torch.zeros((), device=device)
            step_cnt = 0
            act_cnt = 0
            mb_kl_sum = 0.0
            mb_kl_cnt = 0

            for sid in mb_ids:
                pseq = packed[sid]
                out = model.forward_sequence(
                    global_seq=pseq["global_seq"],
                    ahu_seq=pseq["ahu_seq"],
                    zone_seq=pseq["zone_seq"],
                    zone_to_ahu=pseq["zone_to_ahu"],
                    zone_edge_index=pseq["zone_edge_index"],
                    h_global_init=pseq["h_g_init"],
                    h_ahu_init=pseq["h_a_init"],
                )
                std_a = out["ahu_log_std"].exp()
                std_g = out["global_log_std"].exp()
                dist_a = Normal(out["ahu_raw_mean"], std_a)
                dist_g = Normal(out["global_raw_mean"], std_g)

                new_lp = dist_a.log_prob(pseq["act_ahu_raw_seq"]).mean(dim=(-2, -1)) + dist_g.log_prob(
                    pseq["act_glob_raw_seq"]
                ).mean(dim=-1)
                ent = dist_a.entropy().mean(dim=(-2, -1)) + dist_g.entropy().mean(dim=-1)

                log_ratio = new_lp - pseq["old_lp_seq"]
                ratio = torch.exp(log_ratio.clamp(-5.0, 5.0))
                s1 = ratio * pseq["adv_seq"]
                s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * pseq["adv_seq"]

                act_f = pseq["active_seq"]
                p_acc = p_acc - (torch.min(s1, s2) * act_f).sum()
                ent_acc = ent_acc + (ent * act_f).sum()
                act_cnt += int(act_f.sum().item())

                v_pred = out["values"]
                v_clip_t = pseq["old_val_seq"] + (v_pred - pseq["old_val_seq"]).clamp(-v_clip, v_clip)
                v_loss_step = torch.max(
                    F.smooth_l1_loss(v_pred, pseq["ret_seq"], beta=0.5, reduction="none"),
                    F.smooth_l1_loss(v_clip_t, pseq["ret_seq"], beta=0.5, reduction="none"),
                )
                v_acc = v_acc + v_loss_step.sum()

                l2_step = 0.5 * (
                    out["ahu_raw_mean"].pow(2).mean(dim=(-2, -1))
                    + out["global_raw_mean"].pow(2).mean(dim=-1)
                )
                l2_acc = l2_acc + (l2_step * act_f).sum()

                with torch.no_grad():
                    kl_step = (ratio - 1.0) - log_ratio
                    n_act_s = int((act_f > 0.5).sum().item())
                    if n_act_s > 0:
                        k_s = float((kl_step * act_f).sum().item())
                        mb_kl_sum += k_s
                        mb_kl_cnt += n_act_s
                        ep_kl_sum += k_s
                        ep_kl_cnt += n_act_s

                step_cnt += int(pseq["len"])

            p_denom = max(1.0, float(step_cnt) * batch_active_frac)
            v_denom = float(max(1, step_cnt))
            act_denom = max(1.0, float(act_cnt))
            loss = (
                (p_acc - ent_coef * ent_acc) / p_denom
                + 0.5 * v_acc / v_denom
                + float(raw_l2_coef) * (l2_acc / act_denom)
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            if act_cnt > 0:
                p_losses.append(float((p_acc / float(act_cnt)).item()))
            v_losses.append(float((v_acc / v_denom).item()))

            mb_kl = (mb_kl_sum / mb_kl_cnt) if mb_kl_cnt >= 4 else 0.0
            run_kl = (ep_kl_sum / ep_kl_cnt) if ep_kl_cnt >= 8 else 0.0
            if target_kl > 0.0 and (mb_kl > 1.5 * target_kl or (mb_idx >= 2 and run_kl > target_kl)):
                stop_early = True
                break

        mean_ep_kl = (ep_kl_sum / ep_kl_cnt) if ep_kl_cnt > 0 else 0.0
        kl_list.append(mean_ep_kl)
        if stop_early or (target_kl > 0.0 and mean_ep_kl > target_kl):
            break

    return (
        float(np.mean(p_losses)) if p_losses else 0.0,
        float(np.mean(v_losses)) if v_losses else 0.0,
        float(np.mean(kl_list)) if kl_list else 0.0,
    )


def build_optimizer(model: nn.Module, lr: float, weight_decay: float = 1e-4) -> torch.optim.AdamW:
    decay_p: list[torch.Tensor] = []
    no_decay_p: list[torch.Tensor] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        ln = name.lower()
        if p.ndim < 2 or "bias" in ln or "norm" in ln or "gru_gate" in ln or "log_std" in ln:
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    return torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": weight_decay}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=lr,
    )


def run_bc_warmstart(
    model: HierarchicalGNN,
    pool: ParallelHierarchicalPool,
    device: torch.device,
    bc_epochs: int,
    bc_macro_per_worker: int = 144,
    lr: float = 3e-4,
) -> None:
    if bc_epochs <= 0:
        return
    samples = pool.collect_bc_samples(bc_macro_per_worker)
    if not samples:
        return
    opt = build_optimizer(model, lr=lr)
    model.train()
    for ep in range(1, bc_epochs + 1):
        random.shuffle(samples)
        tot_loss = 0.0
        for i in range(0, len(samples), 16):
            batch = samples[i : i + 16]
            opt.zero_grad()
            loss_acc = torch.zeros((), device=device)
            for s in batch:
                out = model(
                    global_feat=torch.from_numpy(s["global_feat"]).to(device),
                    ahu_feats=torch.from_numpy(s["ahu_feats"]).to(device),
                    zone_feats=torch.from_numpy(s["zone_feats"]).to(device),
                    zone_to_ahu=torch.from_numpy(s["zone_to_ahu"]).to(device),
                    zone_edge_index=torch.from_numpy(s["zone_edge_index"]).to(device),
                )
                tgt_a = torch.from_numpy(s["tgt_ahu_cmd"]).to(device)
                tgt_g = torch.from_numpy(s["tgt_glob_cmd"]).to(device)
                loss_acc = loss_acc + F.mse_loss(out["ahu_cmd_mean"], tgt_a) + F.mse_loss(out["global_cmd_mean"], tgt_g)
            (loss_acc / len(batch)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss_acc.item()) / len(batch)
        print(f"  [BC Warm-Start {ep}/{bc_epochs}] loss={tot_loss / max(1, (len(samples) + 15) // 16):.5f}", flush=True)


def main() -> None:
    wall_start = time.time()
    parser = argparse.ArgumentParser(description="Train Hierarchical Physics + ML v6.0 with Macro-Step PPO")
    parser.add_argument("--val-preset", type=str, choices=["val", "calib12"], default="val")
    parser.add_argument("--macro-steps", type=int, default=3, help="Số bước 5 phút mỗi quyết định RL (3 = 15 phút)")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=288, help="Số macro-steps mỗi worker/vòng (288*3 = 3 ngày)")
    parser.add_argument("--stagger-days", type=float, default=2.0)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--seq-len", type=int, default=32, help="Chuỗi BPTT macro-steps (32*15m = 8 giờ)")
    parser.add_argument("--seqs-per-minibatch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lr-min-frac", type=float, default=0.15)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--target-kl", type=float, default=0.02)
    parser.add_argument("--gamma", type=float, default=0.985)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--v-clip", type=float, default=0.5)
    parser.add_argument("--ema-decay", type=float, default=0.92)
    parser.add_argument("--raw-l2-coef", type=float, default=2e-4)
    parser.add_argument("--adv-std-floor", type=float, default=0.01)
    parser.add_argument("--ent-coef", type=float, default=0.002)
    parser.add_argument("--bc-epochs", type=int, default=0)
    parser.add_argument("--use-rls-override", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--weather-weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--eval-every", type=int, default=15)
    parser.add_argument("--val-warmup-steps", type=int, default=288)
    parser.add_argument("--val-steps", type=int, default=864)
    parser.add_argument("--gate-tol", type=float, default=0.05)
    parser.add_argument("--gate-abs-tol", type=float, default=0.002)
    parser.add_argument("--core-tol", type=float, default=0.005)
    parser.add_argument("--no-generated", action="store_true")
    parser.add_argument("--max-hours", type=float, default=3.5)
    parser.add_argument("--lr-horizon-hours", type=float, default=10.5)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", type=Path, default=Path("checkpoints/hierarchical_gnn.pt"))
    args = parser.parse_args()

    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weather_payload: dict[str, Any] | None = None
    weather_sd: dict[str, Any] | None = None
    if args.weather_weights is not None and args.weather_weights.is_file():
        weather_payload = torch.load(args.weather_weights, map_location="cpu", weights_only=True)
        weather_sd = weather_payload["state_dict"] if isinstance(weather_payload, dict) and "state_dict" in weather_payload else weather_payload

    t_split = time.time()
    split = build_split(use_generated=not args.no_generated)
    train_dirs = split["train"]
    if args.val_preset == "calib12":
        val_dirs = [scenario_dir(b, w).as_posix() for b, w in CALIB12_PAIRS]
        n_core = len(val_dirs)
    else:
        val_dirs = [p.as_posix() for p in split["val"]]
        n_core = int(split["val_core_n"])
    core_keys = [short_key(s) for s in val_dirs[:n_core]]
    print(
        f"Dữ liệu v6.0 ({time.time() - t_split:.0f}s): Train {len(train_dirs)} kịch bản | "
        f"Validation ({args.val_preset}) {len(val_dirs)} kịch bản | Weather weights={'OK' if weather_sd else 'Fallback0'}",
        flush=True,
    )

    model = HierarchicalGNN(hidden_dim=args.hidden_dim).to(device)
    optimizer = build_optimizer(model, lr=args.lr)
    use_ema = args.ema_decay > 0.0
    ema_sd = _clone_cpu_state_dict(model.state_dict()) if use_ema else None
    ema_step = 0
    best_score = float("inf")
    prev_completed_iters = 0
    prev_elapsed_hours = 0.0

    val_protocol = f"v6_macro{args.macro_steps}_{args.val_preset}_w{args.val_warmup_steps}_s{args.val_steps}_gen{int(not args.no_generated)}"
    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path = args.save_path.with_name(args.save_path.stem + "_latest.pt")
    history_csv = args.save_path.with_name("val_history_v6.csv")

    train_ckpt_f, best_ckpt_f = _resolve_resume_files(args.resume_from, args.save_path)
    resumed = False
    if train_ckpt_f is not None and train_ckpt_f.exists():
        try:
            ckpt = torch.load(train_ckpt_f, map_location="cpu", weights_only=True)
            if isinstance(ckpt, dict) and ckpt.get("version") == "6.0" and "model_state_dict" in ckpt:
                model.load_state_dict(ckpt["model_state_dict"], strict=True)
                if "optimizer_state_dict" in ckpt:
                    try:
                        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                    except Exception:
                        pass
                if use_ema:
                    if "ema_state_dict" in ckpt:
                        ema_sd = _clone_cpu_state_dict(ckpt["ema_state_dict"])
                    else:
                        ema_sd = _clone_cpu_state_dict(model.state_dict())
                ema_step = int(ckpt.get("ema_step", 0))
                prev_completed_iters = int(ckpt.get("iter", 0))
                prev_elapsed_hours = float(ckpt.get("elapsed_hours", 0.0))
                resumed = True
                print(f"Resume v6.0 từ {train_ckpt_f} (iter={prev_completed_iters}, elapsed={prev_elapsed_hours:.2f}h)", flush=True)
        except Exception as exc:
            print(f"Cảnh báo resume thất bại ({exc}) -> khởi tạo mới Zero-Init.", flush=True)

    if resumed and best_ckpt_f is not None and best_ckpt_f.exists():
        try:
            b_ck = torch.load(best_ckpt_f, map_location="cpu", weights_only=True)
            if isinstance(b_ck, dict) and b_ck.get("val_protocol") == val_protocol and b_ck.get("passes_gate", True):
                best_score = float(b_ck["val_mae"])
                if best_ckpt_f.resolve() != args.save_path.resolve():
                    _save_ckpt(args.save_path, b_ck)
                print(f"Giữ kỷ lục phiên trước: Val MAE = {best_score:.5f} (iter {b_ck.get('iter')})", flush=True)
        except Exception:
            pass

    for g in optimizer.param_groups:
        g["lr"] = args.lr
    lr_min = args.lr * args.lr_min_frac

    inner_per_iter = args.rollout_steps * args.macro_steps
    iters_per_scen = max(1, 8640 // max(1, inner_per_iter))
    eff_seed = args.seed + (prev_completed_iters // iters_per_scen) * 17
    worker_queues = partition_scenarios_balanced(train_dirs, args.num_workers, seed=eff_seed)
    stagger_inner = int(round(args.stagger_days * 288))

    total_iters = int(args.iters) if args.iters is not None else max(1, int(round(args.epochs * len(train_dirs) / max(1, args.num_workers) * iters_per_scen)))
    lr_horizon_h = float(args.lr_horizon_hours) if args.lr_horizon_hours is not None else max(10.5, float(args.max_hours))

    print(
        f"=== Huấn luyện Hierarchical v6.0 | Device={device} Workers={args.num_workers} "
        f"Macro={args.macro_steps} ({args.macro_steps * 5}m) Rollout={args.rollout_steps}m_steps "
        f"Seq={args.seq_len} Gamma={args.gamma} LR={args.lr:.1e} SafeStop={args.max_hours:.1f}h "
        f"Horizon={lr_horizon_h:.1f}h (prev={prev_elapsed_hours:.2f}h) RLS_Ovr={args.use_rls_override} ===",
        flush=True,
    )

    pool = ParallelHierarchicalPool(
        worker_queues=worker_queues,
        hidden_dim=args.hidden_dim,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        seed=eff_seed,
        macro_steps=args.macro_steps,
        stagger_inner_steps=stagger_inner,
        use_rls_override=args.use_rls_override,
        weather_weights_path=args.weather_weights,
        weather_state_dict=weather_sd,
    )

    def progress_of(it_done: int) -> float:
        p_it = (prev_completed_iters + it_done) / max(1, total_iters if args.iters is None else prev_completed_iters + total_iters)
        if lr_horizon_h > 0.0:
            p_t = (prev_elapsed_hours + (time.time() - wall_start) / 3600.0) / lr_horizon_h
            return min(1.0, max(p_it, p_t))
        return min(1.0, p_it)

    try:
        base_per: dict[str, float] = {}
        if args.eval_every > 0:
            tv0 = time.time()
            base_mean, base_per = pool.evaluate_validation_parallel(
                None, val_dirs, args.val_warmup_steps, args.val_steps, mode="base"
            )
            base_core = float(np.mean([base_per[k] for k in core_keys]))
            detail = " | ".join(f"{k}:{v:.4f}" for k, v in base_per.items())
            print(
                f"[Mốc TeamV2 v4.2] Val MAE = {base_mean:.5f} ({len(val_dirs)} kịch bản) | "
                f"{n_core} lõi = {base_core:.5f} ({time.time() - tv0:.0f}s)\n  {detail}",
                flush=True,
            )

        if not resumed and args.bc_epochs > 0:
            run_bc_warmstart(model, pool, device, bc_epochs=args.bc_epochs)
            if use_ema:
                ema_sd = _clone_cpu_state_dict(model.state_dict())

        for it in range(1, total_iters + 1):
            t0 = time.time()
            global_it = prev_completed_iters + it
            prog = progress_of(it - 1)
            lr_now = lr_min + 0.5 * (args.lr - lr_min) * (1.0 + math.cos(math.pi * prog))
            for g in optimizer.param_groups:
                g["lr"] = lr_now

            cpu_sd = _clone_cpu_state_dict(model.state_dict())
            worker_trajs, mean_step_r, tags = pool.collect_parallel_rollouts(cpu_sd, args.rollout_steps)

            p_loss, v_loss, mean_kl = ppo_macro_update(
                model=model,
                optimizer=optimizer,
                worker_trajs=worker_trajs,
                device=device,
                ppo_epochs=args.ppo_epochs,
                seq_len=args.seq_len,
                seqs_per_minibatch=args.seqs_per_minibatch,
                clip_eps=args.clip_eps,
                target_kl=args.target_kl,
                v_clip=args.v_clip,
                adv_std_floor=args.adv_std_floor,
                raw_l2_coef=args.raw_l2_coef,
                ent_coef=args.ent_coef,
            )

            upd_cpu_sd = _clone_cpu_state_dict(model.state_dict())
            if use_ema and ema_sd is not None:
                ema_step += 1
                _update_ema_state_dict(ema_sd, upd_cpu_sd, args.ema_decay, ema_step)
            eval_sd = ema_sd if (use_ema and ema_sd is not None) else upd_cpu_sd

            dt = time.time() - t0
            elapsed_h = (time.time() - wall_start) / 3600.0
            hit_safe_stop = args.max_hours > 0.0 and elapsed_h >= args.max_hours
            print(
                f"[Iter {it:03d}/{total_iters:03d} (all:{global_it}) | {prev_elapsed_hours + elapsed_h:.2f}h | "
                f"lr={lr_now:.1e}] r={mean_step_r:+.4f} | p={p_loss:+.4f} v={v_loss:.4f} kl={mean_kl:.4f} | "
                f"{dt:.1f}s | [{', '.join(tags)}]",
                flush=True,
            )

            meta = {
                "version": "6.0",
                "iter": int(global_it),
                "elapsed_hours": float(prev_elapsed_hours + elapsed_h),
                "macro_steps": int(args.macro_steps),
                "hidden_dim": int(args.hidden_dim),
                "use_rls_override": bool(args.use_rls_override),
                "weather_state_dict": weather_sd,
                "ema_step": int(ema_step),
                "val_protocol": val_protocol,
            }

            should_eval = args.eval_every > 0 and (it % args.eval_every == 0 or it == total_iters or hit_safe_stop)
            if should_eval:
                tev = time.time()
                score, per = pool.evaluate_validation_parallel(
                    eval_sd, val_dirs, args.val_warmup_steps, args.val_steps, mode="model"
                )
                ratios = {k: (per[k] + 1e-3) / (base_per[k] + 1e-3) for k in per}
                abs_diffs = {k: per[k] - base_per[k] for k in per}
                violators = [k for k in per if ratios[k] > 1.0 + args.gate_tol and abs_diffs[k] > args.gate_abs_tol]
                worst_key = max(violators, key=ratios.get) if violators else max(ratios, key=ratios.get)
                worst = ratios[worst_key]
                mean_base = float(np.mean(list(base_per.values())))
                core_score = float(np.mean([per[k] for k in core_keys]))
                core_base = float(np.mean([base_per[k] for k in core_keys]))
                passes = (score < mean_base) and (core_score <= core_base * (1.0 + args.core_tol)) and (len(violators) == 0)

                payload = {
                    "model_state_dict": eval_sd,
                    "is_ema": bool(use_ema),
                    **meta,
                    "val_mae": float(score),
                    "val_core": float(core_score),
                    "val_per_scenario": per,
                    "val_worst_ratio": float(worst),
                    "passes_gate": bool(passes),
                }
                it_path = args.save_path.with_name(f"{args.save_path.stem}_it{global_it:04d}.pt")
                _save_ckpt(it_path, payload)

                new_header = not history_csv.exists()
                with history_csv.open("a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if new_header:
                        w.writerow(["iter", "val_mae", "core_mae", "worst_ratio", "passes_gate", *per.keys()])
                    w.writerow([global_it, f"{score:.6f}", f"{core_score:.6f}", f"{worst:.4f}", int(passes), *(f"{v:.6f}" for v in per.values())])

                detail = " | ".join(f"{k}:{per[k]:.4f}({ratios[k]:.2f}x)" for k in per)
                if passes and score < best_score:
                    best_score = score
                    _save_ckpt(args.save_path, payload)
                    verdict = f"==> [NEW BEST] -> đã lưu {args.save_path.name}"
                elif not passes:
                    verdict = f"--> [LOẠI] (score={score:.5f} vs {mean_base:.5f}, core={core_score:.5f} vs {core_base:.5f}, worst={worst_key}:{worst:.2f}x)"
                else:
                    verdict = f"--> [Không vượt kỷ lục {best_score:.5f}]"

                print(
                    f"  [Val @ Iter {global_it}] MAE = {score:.5f} ({score / max(1e-9, mean_base):.3f}x | "
                    f"lõi {core_score / max(1e-9, core_base):.3f}x) {verdict} ({time.time() - tev:.0f}s)\n      {detail}",
                    flush=True,
                )

            latest_payload: dict[str, Any] = {
                "model_state_dict": upd_cpu_sd,
                "optimizer_state_dict": optimizer.state_dict(),
                "is_ema": False,
                **meta,
            }
            if use_ema and ema_sd is not None:
                latest_payload["ema_state_dict"] = ema_sd
            _save_ckpt(latest_path, latest_payload)

            if hit_safe_stop:
                print(f"\n>>> [SAFE-STOP @ {elapsed_h:.2f}h >= {args.max_hours:.2f}h] Dừng sạch tại Iter {global_it}! <<<", flush=True)
                break

        if args.eval_every > 0:
            summary = {
                "version": "6.0",
                "val_protocol": val_protocol,
                "base_per_scenario": base_per,
                "best_val_mae": best_score,
            }
            args.save_path.with_name("val_summary_v6.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
    finally:
        pool.close()


if __name__ == "__main__":
    main()

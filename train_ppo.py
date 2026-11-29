"""Hệ thống Huấn luyện PPO Đa Tiến Trình Chuẩn Thi Đấu (Version 4 — Full 36 Scenarios x 30 Days).

Thiết kế tối ưu cho máy chủ `GPU T4 x2` của Kaggle (4 nhân CPU, 30 GB RAM, phiên 12h):
1. Chạy song song 4 Worker độc lập (`multiprocessing` spawn-safe trên cả Linux & Windows):
   - Mỗi Worker giữ đúng 1 kịch bản trong RAM (~1.5 GB tổng cộng cho cả 4 Worker -> không bao giờ tràn RAM).
   - Mỗi kịch bản đi LIỀN MẠCH từ Bước 0 đến hết Bước 8,640 (đủ 30/30 ngày, giữ nguyên trạng thái
     ẩn `GRU` xuyên suốt cả tháng) rồi mới chuyển sang kịch bản kế tiếp!
   - Với 36 kịch bản (6 tòa nhà gốc x 6 thành phố gồm cả `minneapolis`), 1 Epoch đầy đủ gồm:
     `36 x 8,640 = 311,040 bước` = `270 vòng lặp` (4 worker x 288 bước/vòng), hoàn thành trong ~2.5-3.3h!
2. Huấn luyện chuỗi thời gian Truncated BPTT (`seq_len = 16`) trên GPU cho `GRUCell`.
3. Tự động 2 Pha (Curriculum):
   - Pha 1 (~18% số vòng đầu): Khóa công tắc rời rạc theo `TeamV1` để ổn định Critic + GRU + nhánh liên tục.
   - Pha 2 (~82% số vòng sau): Mở khóa 100% Hybrid Action (cả Bật/Tắt rời rạc lẫn Liên tục `[-1, 1]`).
4. Cổng kiểm duyệt Best Validation 6 thành phố song song trên 4 Worker (`>= 576` bước/thành phố):
   Chỉ ghi đè `residual_gnn.pt` khi điểm trung bình 6 thành phố lập kỷ lục mới!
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
from torch.distributions import Bernoulli, Normal

from smart_buildings.baselines.team_v1 import TeamV1Policy
from smart_buildings.evaluate import (
    create_building_meta_data,
    discover_config_dirs,
    load_hybrid_environment,
)
from smart_buildings.ml.feature_extractor import BuildingGraphExtractor
from smart_buildings.ml.residual_gnn import ResidualHeteroGNN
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


def partition_scenarios_balanced(
    all_dirs: list[Path], num_workers: int, seed: int = 42
) -> list[list[str]]:
    """Chia đều 36 kịch bản cho 4 Worker cân bằng kích thước tòa nhà và đa dạng khí hậu."""
    rng = random.Random(seed)
    by_bldg: dict[str, list[Path]] = {}
    for d in all_dirs:
        by_bldg.setdefault(d.parent.name, []).append(d)

    for b_list in by_bldg.values():
        rng.shuffle(b_list)

    # Xếp xen kẽ các tòa nhà để mỗi Worker nhận đúng tỷ lệ tòa lớn / tòa nhỏ như nhau
    interleaved: list[str] = []
    bldg_keys = sorted(by_bldg.keys())
    max_len = max((len(v) for v in by_bldg.values()), default=0)
    for col in range(max_len):
        for bk in bldg_keys:
            if col < len(by_bldg[bk]):
                interleaved.append(by_bldg[bk][col].as_posix())

    queues: list[list[str]] = [[] for _ in range(num_workers)]
    for i, path_str in enumerate(interleaved):
        queues[i % num_workers].append(path_str)

    # Xáo trộn thứ tự trong từng Worker để 4 Worker chạy lệch pha tòa nhà & khí hậu ở mỗi vòng
    for w_idx, q in enumerate(queues):
        w_rng = random.Random(seed + 100 + w_idx)
        w_rng.shuffle(q)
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
    """Tính log_prob & entropy chuẩn hóa bất biến theo số lượng phòng/AHU cho cả Hybrid Action."""
    std_ahu = torch.exp(model.ahu_log_std.clamp(-3.5, -1.2))
    std_water = torch.exp(model.water_log_std.clamp(-3.5, -1.2))
    std_zone = torch.exp(model.zone_log_std.clamp(-3.5, -1.2))

    dist_ahu = Normal(out["ahu_cont_mean"], std_ahu)
    dist_water = Normal(out["water_cont_mean"], std_water)
    dist_zone = Normal(out["zone_cont_mean"], std_zone)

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

    if unlock_discrete:
        dist_ahu_d = Bernoulli(logits=out["ahu_disc_logits"])
        dist_hws_d = Bernoulli(logits=out["hws_disc_logit"])
        lp_parts.append(dist_ahu_d.log_prob(act_ahu_disc).mean())
        lp_parts.append(dist_hws_d.log_prob(act_hws_disc))
        ent_parts.append(dist_ahu_d.entropy().mean())
        ent_parts.append(dist_hws_d.entropy())

    return torch.stack(lp_parts).mean(), torch.stack(ent_parts).mean()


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

                std_ahu = torch.exp(model.ahu_log_std.detach().clamp(-3.5, -1.2))
                std_water = torch.exp(model.water_log_std.detach().clamp(-3.5, -1.2))
                std_zone = torch.exp(model.zone_log_std.detach().clamp(-3.5, -1.2))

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

                        act_ahu_raw = out["ahu_cont_mean"] + std_ahu * torch.randn_like(out["ahu_cont_mean"])
                        act_wat_raw = out["water_cont_mean"] + std_water * torch.randn_like(out["water_cont_mean"])
                        act_zon_raw = out["zone_cont_mean"] + std_zone * torch.randn_like(out["zone_cont_mean"])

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

                    env_act = ep.extractor.compose_env_action(
                        base_act=base_act,
                        ahu_cont=act_ahu_raw.clamp(-1.0, 1.0).numpy(),
                        water_cont=act_wat_raw.clamp(-1.0, 1.0).numpy(),
                        zone_cont=act_zon_raw.clamp(-1.0, 1.0).numpy(),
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
                            "reward": float(reward) * 10.0,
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
        gamma: float = 0.99,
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


def ppo_bptt_update(
    model: ResidualHeteroGNN,
    optimizer: torch.optim.Optimizer,
    worker_trajs: list[list[dict[str, Any]]],
    device: torch.device,
    unlock_discrete: bool,
    ppo_epochs: int = 4,
    seq_len: int = 16,
    seqs_per_minibatch: int = 4,
    clip_eps: float = 0.15,
) -> tuple[float, float]:
    """Cập nhật Clipped PPO kèm lan truyền ngược qua thời gian (Truncated BPTT) trên GPU."""
    model.train()
    all_steps = [s for tr in worker_trajs for s in tr]
    advs = np.array([s["adv"] for s in all_steps], dtype=np.float32)
    adv_mean = float(advs.mean())
    adv_std = float(advs.std() + 1e-8)
    for s in all_steps:
        s["norm_adv"] = (s["adv"] - adv_mean) / adv_std

    sequences = split_into_bptt_sequences(worker_trajs, seq_len=seq_len)
    seq_indices = list(range(len(sequences)))

    policy_losses: list[float] = []
    value_losses: list[float] = []

    for _ in range(ppo_epochs):
        random.shuffle(seq_indices)
        for start in range(0, len(seq_indices), seqs_per_minibatch):
            mb_seq_ids = seq_indices[start : start + seqs_per_minibatch]
            p_loss_acc = torch.zeros((), device=device)
            v_loss_acc = torch.zeros((), device=device)
            ent_acc = torch.zeros((), device=device)
            step_count = 0

            for sid in mb_seq_ids:
                seq = sequences[sid]
                h_g = torch.from_numpy(seq[0]["h_g_in"]).to(device)
                h_a = torch.from_numpy(seq[0]["h_a_in"]).to(device)

                # Các tensor tĩnh theo tòa nhà trong cùng 1 chuỗi
                z2a_t = torch.from_numpy(seq[0]["zone_to_ahu"]).to(device)
                ze_t = torch.from_numpy(seq[0]["zone_edge_index"]).to(device)

                for item in seq:
                    out = model(
                        global_feat=torch.from_numpy(item["global_feat"]).to(device),
                        ahu_feats=torch.from_numpy(item["ahu_feats"]).to(device),
                        zone_feats=torch.from_numpy(item["zone_feats"]).to(device),
                        zone_to_ahu=z2a_t,
                        zone_edge_index=ze_t,
                        base_ahu_cont=torch.from_numpy(item["base_ahu_cont"]).to(device),
                        base_water_cont=torch.from_numpy(item["base_water_cont"]).to(device),
                        base_zone_cont=torch.from_numpy(item["base_zone_cont"]).to(device),
                        base_ahu_disc=torch.from_numpy(item["base_ahu_disc"]).to(device),
                        base_hws_disc=torch.tensor(item["base_hws_disc"], dtype=torch.float32, device=device),
                        h_global_prev=h_g,
                        h_ahu_prev=h_a,
                    )
                    h_g = out["h_global_next"]
                    h_a = out["h_ahu_next"]

                    new_lp, entropy = evaluate_hybrid_log_prob(
                        model=model,
                        out=out,
                        act_ahu_raw=torch.from_numpy(item["act_ahu_raw"]).to(device),
                        act_water_raw=torch.from_numpy(item["act_water_raw"]).to(device),
                        act_zone_raw=torch.from_numpy(item["act_zone_raw"]).to(device),
                        act_ahu_disc=torch.from_numpy(item["act_ahu_disc"]).to(device),
                        act_hws_disc=torch.tensor(item["act_hws_disc"], dtype=torch.float32, device=device),
                        unlock_discrete=unlock_discrete,
                    )

                    old_lp_t = torch.tensor(item["old_lp"], dtype=torch.float32, device=device)
                    adv_t = torch.tensor(item["norm_adv"], dtype=torch.float32, device=device)
                    ret_t = torch.tensor(item["ret"], dtype=torch.float32, device=device)

                    ratio = torch.exp((new_lp - old_lp_t).clamp(-5.0, 5.0))
                    surr1 = ratio * adv_t
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t

                    p_loss_acc = p_loss_acc - torch.min(surr1, surr2)
                    v_loss_acc = v_loss_acc + 0.5 * (out["value"] - ret_t).pow(2)
                    ent_acc = ent_acc + entropy
                    step_count += 1

            denom = float(max(1, step_count))
            loss = (p_loss_acc + 0.5 * v_loss_acc - 0.003 * ent_acc) / denom

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            policy_losses.append(float((p_loss_acc / denom).item()))
            value_losses.append(float((v_loss_acc / denom).item()))

    return float(np.mean(policy_losses)), float(np.mean(value_losses))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Full-Fidelity Spatio-Temporal Hybrid GNN-GRU with 4-Worker Parallel PPO"
    )
    parser.add_argument(
        "--epochs",
        type=float,
        default=1.0,
        help="Số lượt quét trọn vẹn cả 36 kịch bản x 30 ngày (1.0 = 1,080 ngày = 311,040 bước)",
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
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument(
        "--discrete-warmup-frac",
        type=float,
        default=0.18,
        help="Tỷ lệ chặng đầu giữ công tắc theo TeamV1 trước khi mở khóa 100% Hybrid Action",
    )
    parser.add_argument("--eval-every", type=int, default=30, help="Chu kỳ chấm Validation 6 thành phố")
    parser.add_argument("--val-steps", type=int, default=576, help="Số bước chấm mỗi thành phố (576 = 2 ngày)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", type=Path, default=Path("checkpoints/residual_gnn.pt"))
    args = parser.parse_args()

    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Huấn luyện Hybrid Spatio-Temporal GNN-GRU v4 | Device: {device} | Workers: {args.num_workers} ===")

    # 1. Nạp đủ 30 kịch bản gốc + 6 kịch bản Minneapolis = 36 kịch bản
    base_30 = discover_config_dirs(Path("smart_buildings/training_scenarios"))
    minn_6 = ensure_minneapolis_scenarios()
    all_36 = base_30 + minn_6
    print(f"Đã sẵn sàng {len(all_36)} kịch bản (30 gốc + {len(minn_6)} Minneapolis) -> Tổng 1,080 ngày (311,040 bước/epoch).")

    worker_queues = partition_scenarios_balanced(all_36, args.num_workers, seed=args.seed)
    steps_per_iter = args.num_workers * args.rollout_steps
    iters_per_full_epoch = math.ceil((len(all_36) * 8640) / steps_per_iter)
    total_iters = args.iters if args.iters is not None else max(1, int(round(args.epochs * iters_per_full_epoch)))
    warmup_iters = int(round(total_iters * args.discrete_warmup_frac))

    print(
        f"Cấu hình chạy: {total_iters} vòng x ({args.num_workers} workers x {args.rollout_steps} bước = {steps_per_iter} bước/vòng) "
        f"| Pha 1 (Warmup): vòng 1..{warmup_iters} | Pha 2 (Full Hybrid): vòng {warmup_iters + 1}..{total_iters}"
    )

    model = ResidualHeteroGNN(hidden_dim=args.hidden_dim).to(device)
    if args.save_path.exists():
        try:
            ckpt = torch.load(args.save_path, map_location=device, weights_only=True)
            sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model.load_state_dict(sd, strict=True)
            print(f"Đã nạp tiếp trọng số tương thích v4 từ: {args.save_path}")
        except RuntimeError:
            print("Phát hiện file checkpoint phiên bản cũ khác kích thước -> Khởi tạo mới kiến trúc v4 (96-dim + GRU)!")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_iters), eta_min=args.lr * 0.15
    )

    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    latest_path = args.save_path.with_name(args.save_path.stem + "_latest.pt")

    pool = ParallelEnvPool(
        worker_queues=worker_queues,
        hidden_dim=args.hidden_dim,
        seed=args.seed,
    )

    try:
        best_val = -math.inf
        if args.eval_every > 0:
            print(f"Đang đo mốc chuẩn ban đầu (Iter 0 = 100% TeamV1) trên 6 thành phố ({args.val_steps} bước/TP)...")
            t_v0 = time.time()
            cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            best_val, breakdown = pool.evaluate_validation_parallel(
                cpu_sd, VAL_6_CITIES, args.val_steps, unlock_discrete=False
            )
            detail = " | ".join(f"{k}:{abs(v):.4f}" for k, v in sorted(breakdown.items()))
            print(
                f"[Baseline Iter 0] 6-City Val MAE = {abs(best_val):.5f} ({time.time() - t_v0:.1f}s)\n  {detail}",
                flush=True,
            )
            torch.save(
                {
                    "model_state_dict": cpu_sd,
                    "iter": 0,
                    "val_mae": abs(best_val),
                    "unlock_discrete": False,
                    "version": 4,
                },
                args.save_path,
            )

        for it in range(1, total_iters + 1):
            t0 = time.time()
            unlock_disc = it > warmup_iters
            if it == warmup_iters + 1:
                print(
                    f"\n>>> [PHA 2 KÍCH HOẠT @ Vòng {it}] Đã mở khóa 100% Hybrid Action (Bật/Tắt + Liên tục [-1, 1])! <<<\n",
                    flush=True,
                )

            cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            worker_trajs, raw_ret_sum, tags = pool.collect_parallel_rollouts(
                cpu_state_dict=cpu_sd,
                num_steps=args.rollout_steps,
                unlock_discrete=unlock_disc,
            )

            p_loss, v_loss = ppo_bptt_update(
                model=model,
                optimizer=optimizer,
                worker_trajs=worker_trajs,
                device=device,
                unlock_discrete=unlock_disc,
                ppo_epochs=args.ppo_epochs,
                seq_len=args.seq_len,
            )
            scheduler.step()

            dt = time.time() - t0
            total_steps_batch = sum(len(tr) for tr in worker_trajs)
            mean_step_r = raw_ret_sum / max(1, total_steps_batch)

            updated_cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "model_state_dict": updated_cpu_sd,
                    "iter": it,
                    "unlock_discrete": unlock_disc,
                    "version": 4,
                },
                latest_path,
            )
            if args.eval_every <= 0:
                torch.save(
                    {
                        "model_state_dict": updated_cpu_sd,
                        "iter": it,
                        "unlock_discrete": unlock_disc,
                        "version": 4,
                    },
                    args.save_path,
                )

            phase_str = "HYB" if unlock_disc else "WRM"
            short_tags = ", ".join(t.split("/")[-1] for t in tags)
            print(
                f"[Iter {it:03d}/{total_iters:03d} | {phase_str}] r={mean_step_r:+.4f} "
                f"| p={p_loss:+.4f} v={v_loss:.3f} | {dt:.1f}s | [{short_tags}]",
                flush=True,
            )

            if args.eval_every > 0 and (it % args.eval_every == 0 or it == total_iters):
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
                            "iter": it,
                            "val_mae": abs(best_val),
                            "unlock_discrete": unlock_disc,
                            "version": 4,
                        },
                        args.save_path,
                    )
                    print(
                        f"  ==> [NEW BEST @ Iter {it}] 6-City Val MAE = {abs(val_r):.5f} "
                        f"({time.time() - t_ev:.1f}s) -> Đã lưu {args.save_path}!\n      {detail}",
                        flush=True,
                    )
                else:
                    print(
                        f"  --> [Val @ Iter {it}] 6-City Val MAE = {abs(val_r):.5f} "
                        f"(kỷ lục hiện tại {abs(best_val):.5f} | {time.time() - t_ev:.1f}s)\n      {detail}",
                        flush=True,
                    )

        print(f"\nHoàn tất toàn bộ quá trình huấn luyện! Bản tốt nhất lưu tại: {args.save_path}")
        if args.eval_every > 0:
            print(f"Kỷ lục 6-City Val MAE tốt nhất: {abs(best_val):.5f} (càng thấp càng tốt)")
    finally:
        pool.close()


if __name__ == "__main__":
    main()

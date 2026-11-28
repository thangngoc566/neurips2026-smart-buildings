from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from smart_buildings.baselines.team_v1 import TeamV1Policy
from smart_buildings.evaluate import (
    create_building_meta_data,
    discover_config_dirs,
    load_hybrid_environment,
)
from smart_buildings.ml.feature_extractor import BuildingGraphExtractor
from smart_buildings.ml.residual_gnn import ResidualHeteroGNN


FAST_CLIMATE_SCENARIOS = [
    "building_train_8/atlanta_1",
    "building_train_8/denver_6",
    "building_train_8/fairbanks_8",
    "building_train_8/phoenix_4",
    "building_train_8/singapore_7",
]


class ScenarioRunner:
    """Giữ môi trường mở liên tục qua 8,640 bước để học trọn chu kỳ ngày/đêm/cuối tuần."""

    def __init__(self, scenario_dir: Path):
        self.scenario_dir = scenario_dir
        self.name = f"{scenario_dir.parent.name}/{scenario_dir.name}"
        self.env = load_hybrid_environment(scenario_dir / "config.gin")
        self.env.metrics_path = None
        self.meta = create_building_meta_data(self.env, scenario_dir)
        self.action_spec = self.env.action_spec()

        self.base_policy = TeamV1Policy(self.meta, self.action_spec)
        self.extractor = BuildingGraphExtractor(self.meta)

        self.temp_indices = list(self.meta["temp_indices"])[: self.extractor.n_ahu]
        self.pressure_indices = list(self.meta["pressure_indices"])
        self.recirc_indices = list(self.meta["recirculation_indices"])
        self.water_indices = list(self.meta["water_indices"])
        self.n_discrete = int(self.meta["n_discrete_action"])
        self.water_discrete_idx = self.n_discrete - 1

        self.obs: np.ndarray | None = None
        self.step_count = 0
        self.reset()

    def reset(self) -> np.ndarray:
        obs, _ = self.env.reset()
        self.base_policy.reset()
        self.extractor.reset_state()
        self.obs = obs
        self.step_count = 0
        return obs

    def apply_residual(
        self,
        base_act: dict[str, np.ndarray],
        d_ahu: np.ndarray,
        d_water: np.ndarray,
        d_zone: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], np.ndarray, bool]:
        cont = base_act["continuous_action"].copy()
        disc = base_act["discrete_action"]
        ahu_mask = np.zeros(self.extractor.n_ahu, dtype=bool)

        for k in range(self.extractor.n_ahu):
            if disc[k] == 0:
                continue
            ahu_mask[k] = True
            cont[self.temp_indices[k]] += d_ahu[k, 0]
            if k < len(self.pressure_indices):
                cont[self.pressure_indices[k]] += d_ahu[k, 1]
            if k < len(self.recirc_indices):
                cont[self.recirc_indices[k]] += d_ahu[k, 2]

        hws_on = bool(
            0 <= self.water_discrete_idx < self.n_discrete
            and disc[self.water_discrete_idx] == 1
        )
        if hws_on:
            if self.water_indices:
                cont[self.water_indices[0]] += d_water[0]
            if len(self.pressure_indices) > self.extractor.n_ahu:
                cont[self.pressure_indices[-1]] += d_water[1]

        valid_d = self.extractor.zone_damper_act_idx >= 0
        cont[self.extractor.zone_damper_act_idx[valid_d]] += d_zone[valid_d, 0]

        if hws_on:
            valid_r = self.extractor.zone_reheat_act_idx >= 0
            cont[self.extractor.zone_reheat_act_idx[valid_r]] += d_zone[valid_r, 1]

        action = {
            "continuous_action": np.clip(cont, -1.0, 1.0).astype(np.float32),
            "discrete_action": disc.astype(np.int32),
        }
        return action, ahu_mask, hws_on


def evaluate_log_prob(
    model: ResidualHeteroGNN,
    out: dict[str, torch.Tensor],
    act_ahu: torch.Tensor,
    act_water: torch.Tensor,
    act_zone: torch.Tensor,
    ahu_mask: torch.Tensor,
    hws_on: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tính log_prob và entropy chuẩn hóa theo số thiết bị đang bật (bất biến quy mô)."""
    std_ahu = torch.exp(model.ahu_log_std.clamp(-3.5, -1.0))
    std_water = torch.exp(model.water_log_std.clamp(-3.5, -1.0))
    std_zone = torch.exp(model.zone_log_std.clamp(-3.5, -1.0))

    dist_ahu = Normal(out["delta_ahu"], std_ahu)
    dist_water = Normal(out["delta_water"], std_water)
    dist_zone = Normal(out["delta_zone"], std_zone)

    # Nhánh Damper của Zone luôn hoạt động
    lp_parts = [dist_zone.log_prob(act_zone)[:, 0].mean()]
    ent_parts = [dist_zone.entropy()[:, 0].mean()]

    if ahu_mask.any():
        lp_parts.append(dist_ahu.log_prob(act_ahu)[ahu_mask].mean())
        ent_parts.append(dist_ahu.entropy()[ahu_mask].mean())

    if hws_on:
        lp_parts.append(dist_water.log_prob(act_water).mean())
        lp_parts.append(dist_zone.log_prob(act_zone)[:, 1].mean())
        ent_parts.append(dist_water.entropy().mean())
        ent_parts.append(dist_zone.entropy()[:, 1].mean())

    log_prob = torch.stack(lp_parts).mean()
    entropy = torch.stack(ent_parts).mean()
    return log_prob, entropy


def collect_rollout(
    runner: ScenarioRunner,
    model: ResidualHeteroGNN,
    num_steps: int,
    device: torch.device,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[list[dict[str, Any]], float]:
    """Thu thập 1 chuỗi tương tác trên 1 tòa nhà và tính GAE Advantage."""
    model.eval()
    buffer: list[dict[str, Any]] = []
    raw_reward_sum = 0.0
    scale = model.residual_scale

    std_ahu = torch.exp(model.ahu_log_std.detach().clamp(-3.5, -1.0)).to(device)
    std_water = torch.exp(model.water_log_std.detach().clamp(-3.5, -1.0)).to(device)
    std_zone = torch.exp(model.zone_log_std.detach().clamp(-3.5, -1.0)).to(device)

    assert runner.obs is not None
    obs = runner.obs

    for _ in range(num_steps):
        base_act = runner.base_policy.get_action(obs)
        graph = runner.extractor.extract(obs)

        g_t = torch.from_numpy(graph["global_feat"]).to(device)
        a_t = torch.from_numpy(graph["ahu_feats"]).to(device)
        z_t = torch.from_numpy(graph["zone_feats"]).to(device)
        z2a_t = torch.from_numpy(graph["zone_to_ahu"]).to(device)

        with torch.no_grad():
            out = model(g_t, a_t, z_t, z2a_t)
            act_ahu = (out["delta_ahu"] + std_ahu * torch.randn_like(out["delta_ahu"])).clamp(-scale, scale)
            act_water = (out["delta_water"] + std_water * torch.randn_like(out["delta_water"])).clamp(-scale, scale)
            act_zone = (out["delta_zone"] + std_zone * torch.randn_like(out["delta_zone"])).clamp(-scale, scale)

        env_act, ahu_mask_np, hws_on = runner.apply_residual(
            base_act,
            act_ahu.cpu().numpy(),
            act_water.cpu().numpy(),
            act_zone.cpu().numpy(),
        )
        ahu_mask_t = torch.from_numpy(ahu_mask_np).to(device)

        with torch.no_grad():
            old_lp, _ = evaluate_log_prob(
                model, out, act_ahu, act_water, act_zone, ahu_mask_t, hws_on
            )

        next_obs, reward, terminated, truncated, _ = runner.env.step(env_act)
        runner.step_count += 1
        done = bool(terminated or truncated or runner.step_count >= 8640)
        raw_reward_sum += float(reward)

        buffer.append(
            {
                "global_feat": g_t,
                "ahu_feats": a_t,
                "zone_feats": z_t,
                "zone_to_ahu": z2a_t,
                "act_ahu": act_ahu,
                "act_water": act_water,
                "act_zone": act_zone,
                "ahu_mask": ahu_mask_t,
                "hws_on": hws_on,
                "old_lp": old_lp.detach(),
                "value": float(out["value"].item()),
                "reward": float(reward) * 10.0,  # Nhân 10 để ổn định biên độ Critic
                "done": done,
            }
        )

        obs = runner.reset() if done else next_obs
        runner.obs = obs

    # Tính GAE (Generalized Advantage Estimation)
    with torch.no_grad():
        g_last = runner.extractor.extract(obs)
        # Khôi phục trạng thái bộ đệm sau bước xem trước (peek) cuối chuỗi
        next_val = (
            0.0
            if buffer[-1]["done"]
            else float(
                model(
                    torch.from_numpy(g_last["global_feat"]).to(device),
                    torch.from_numpy(g_last["ahu_feats"]).to(device),
                    torch.from_numpy(g_last["zone_feats"]).to(device),
                    torch.from_numpy(g_last["zone_to_ahu"]).to(device),
                )["value"].item()
            )
        )

    gae = 0.0
    for step_data in reversed(buffer):
        non_terminal = 0.0 if step_data["done"] else 1.0
        delta = (
            step_data["reward"]
            + gamma * next_val * non_terminal
            - step_data["value"]
        )
        gae = delta + gamma * gae_lambda * non_terminal * gae
        step_data["adv"] = gae
        step_data["ret"] = gae + step_data["value"]
        next_val = step_data["value"]

    return buffer, raw_reward_sum


def ppo_update(
    model: ResidualHeteroGNN,
    optimizer: torch.optim.Optimizer,
    buffer: list[dict[str, Any]],
    device: torch.device,
    ppo_epochs: int = 4,
    minibatch_size: int = 64,
    clip_eps: float = 0.2,
) -> tuple[float, float]:
    """Cập nhật trọng số mạng ResidualHeteroGNN bằng Clipped PPO."""
    model.train()
    advs = np.array([b["adv"] for b in buffer], dtype=np.float32)
    advs = (advs - advs.mean()) / (advs.std() + 1e-8)
    for i, b in enumerate(buffer):
        b["norm_adv"] = float(advs[i])

    indices = list(range(len(buffer)))
    policy_losses: list[float] = []
    value_losses: list[float] = []

    for _ in range(ppo_epochs):
        random.shuffle(indices)
        for start in range(0, len(indices), minibatch_size):
            batch_idx = indices[start : start + minibatch_size]
            p_loss_acc = torch.zeros((), device=device)
            v_loss_acc = torch.zeros((), device=device)
            ent_acc = torch.zeros((), device=device)

            for idx in batch_idx:
                item = buffer[idx]
                out = model(
                    item["global_feat"],
                    item["ahu_feats"],
                    item["zone_feats"],
                    item["zone_to_ahu"],
                )
                new_lp, entropy = evaluate_log_prob(
                    model,
                    out,
                    item["act_ahu"],
                    item["act_water"],
                    item["act_zone"],
                    item["ahu_mask"],
                    item["hws_on"],
                )
                ratio = torch.exp((new_lp - item["old_lp"]).clamp(-5.0, 5.0))
                adv_t = torch.tensor(item["norm_adv"], device=device, dtype=torch.float32)
                ret_t = torch.tensor(item["ret"], device=device, dtype=torch.float32)

                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                p_loss_acc = p_loss_acc - torch.min(surr1, surr2)
                v_loss_acc = v_loss_acc + 0.5 * (out["value"] - ret_t).pow(2)
                ent_acc = ent_acc + entropy

            bsz = float(len(batch_idx))
            loss = (p_loss_acc + 0.5 * v_loss_acc - 0.005 * ent_acc) / bsz

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            policy_losses.append(float((p_loss_acc / bsz).item()))
            value_losses.append(float((v_loss_acc / bsz).item()))

    return float(np.mean(policy_losses)), float(np.mean(value_losses))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResidualHeteroGNN with PPO")
    parser.add_argument("--iters", type=int, default=20, help="Số vòng lặp PPO")
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=288,
        help="Số bước mô phỏng mỗi vòng (288 = 1 ngày)",
    )
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument(
        "--all-scenarios",
        action="store_true",
        help="Train trên toàn bộ 30 kịch bản (khuyên dùng trên Kaggle GPU)",
    )
    parser.add_argument(
        "--save-path",
        type=Path,
        default=Path("checkpoints/residual_gnn.pt"),
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Bắt đầu huấn luyện ResidualHeteroGNN trên thiết bị: {device} ===")

    scenarios_root = Path("smart_buildings/training_scenarios")
    if args.all_scenarios:
        scen_dirs = discover_config_dirs(scenarios_root)
    else:
        scen_dirs = [scenarios_root / s for s in FAST_CLIMATE_SCENARIOS]

    print(f"Đang nạp {len(scen_dirs)} kịch bản huấn luyện đa khí hậu...")
    runners = [ScenarioRunner(d) for d in scen_dirs]

    model = ResidualHeteroGNN(hidden_dim=64, residual_scale=0.30).to(device)
    if args.save_path.exists():
        print(f"Tiếp tục huấn luyện từ checkpoint có sẵn: {args.save_path}")
        ckpt = torch.load(args.save_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    args.save_path.parent.mkdir(parents=True, exist_ok=True)

    for it in range(1, args.iters + 1):
        t0 = time.time()
        runner = runners[(it - 1) % len(runners)]
        buffer, raw_ret = collect_rollout(
            runner=runner,
            model=model,
            num_steps=args.rollout_steps,
            device=device,
        )
        p_loss, v_loss = ppo_update(
            model=model,
            optimizer=optimizer,
            buffer=buffer,
            device=device,
            ppo_epochs=args.ppo_epochs,
            minibatch_size=args.minibatch_size,
        )
        dt = time.time() - t0
        mean_step_r = raw_ret / len(buffer)

        torch.save({"model_state_dict": model.state_dict(), "iter": it}, args.save_path)
        print(
            f"[Iter {it:03d}/{args.iters:03d}] {runner.name:28s} | "
            f"mean_r={mean_step_r:+.4f} (sum={raw_ret:7.2f}) | "
            f"p_loss={p_loss:+.4f} v_loss={v_loss:.4f} | {dt:.1f}s -> Saved!"
        )

    print(f"\nHoàn tất! Trọng số đã lưu tại: {args.save_path}")
    print("Chạy đánh giá model bằng lệnh:")
    print(
        "  python -m smart_buildings.evaluate --policies team_gnn "
        "--buildings building_train_8 --weathers singapore_7 --steps 288"
    )


if __name__ == "__main__":
    main()
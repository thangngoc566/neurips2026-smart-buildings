"""Chấm policy/checkpoint trên tập TEST giữ riêng, tập Validation, hoặc trọn bộ 30 kịch bản train (chuẩn BTC).

TEST = 2 tòa nhà sinh mới (chưa từng train/validate) x 6 thành phố, dùng 12 dải thời tiết không xuất hiện
ở bất kỳ kịch bản Train/Validation nào.
TRAIN30 = 30 kịch bản chính thức trong smart_buildings/training_scenarios (tính đúng leaderboard metric).
Điểm mỗi kịch bản = |trung bình reward mỗi bước| trên `--days` ngày (30 ngày = 8640 bước), càng thấp càng tốt.

Ví dụ:
    python eval_test.py --split train30 --days 30 --workers 4             # So TeamV1 vs TeamV2 chuẩn 30 kịch bản BTC
    python eval_test.py --split test --days 30 --workers 4                # So TeamV1 vs TeamV2 trên 12 đề thi ẩn
    python eval_test.py --ckpts it0210.pt --cold-ckpt it0060.pt --workers 4
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np


def _run_job(
    job: tuple[str, str, str, str, int, str, str, str, float],
) -> tuple[str, str, float, int, float]:
    """job = (label, kind, ckpt_or_json, scenario_dir, n_steps, guard, thermo, cold_ckpt, cold_oat_c)."""
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    import torch

    torch.set_num_threads(1)
    from smart_buildings.baselines.team_gnn import TeamGNNPolicy
    from smart_buildings.baselines.team_v1 import TeamV1Policy
    from smart_buildings.baselines.team_v2 import TeamV2Params, TeamV2Policy
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from smart_buildings.ml.scenario_split import short_key

    label, kind, ckpt, scen, n_steps, guard, thermo, cold_ckpt, cold_oat_c = job
    t0 = time.time()
    scen_p = Path(scen)
    env = load_hybrid_environment(scen_p / "config.gin")
    env.metrics_path = None
    meta = create_building_meta_data(env, scen_p)
    if kind == "gnn":
        g = None if guard == "ckpt" else (guard == "on")
        tg = None if thermo == "ckpt" else (thermo == "on")
        cold_arg = cold_ckpt.strip() if cold_ckpt.strip() else None
        policy = TeamGNNPolicy(
            meta,
            env.action_spec(),
            checkpoint_path=ckpt,
            safety_guard=g,
            thermo_guard=tg,
            cold_checkpoint_path=cold_arg,
            cold_oat_threshold_c=cold_oat_c,
        )
        if not policy.has_weights:
            raise RuntimeError(f"Không nạp được checkpoint {ckpt}")
    elif kind == "teamv2":
        p_obj = None
        if ckpt and Path(ckpt).is_file():
            p_obj = TeamV2Params.from_dict(json.loads(Path(ckpt).read_text(encoding="utf-8")))
        policy = TeamV2Policy(meta, env.action_spec(), params=p_obj)
    else:
        policy = TeamV1Policy(meta, env.action_spec())

    obs, _ = env.reset()
    tot, k = 0.0, 0
    for _ in range(n_steps):
        obs, r, term, trunc, _ = env.step(policy.get_action(obs))
        tot += float(r)
        k += 1
        if term or trunc:
            break
    return label, short_key(scen_p), abs(tot / max(1, k)), k, time.time() - t0


def _ratio(v: float, base: float) -> float:
    return v / base if base > 1e-12 else (1.0 if v <= 1e-12 else float("inf"))


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", type=Path, nargs="*", default=[], help="Các file .pt cần chấm (TeamV1 luôn được chấm kèm)")
    ap.add_argument("--split", choices=["test", "val", "calib12", "train30"], default="test")
    ap.add_argument("--days", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=4, help="Số tiến trình CPU (máy 8 GB RAM: dùng 2)")
    ap.add_argument("--include-v2", action=argparse.BooleanOptionalAction, default=True, help="Chấm kèm TeamV2 vật lý")
    ap.add_argument("--v2-params-json", type=Path, default=None, help="File JSON siêu tham số cho TeamV2 (tùy chọn)")
    ap.add_argument("--guard", choices=["ckpt", "on", "off"], default="ckpt",
                    help="Rào an toàn 2 chiều Bật/Tắt: theo metadata checkpoint / ép bật / ép tắt")
    ap.add_argument("--thermo-guard", choices=["ckpt", "on", "off"], default="ckpt",
                    help="Rào vật lý Continuous (SAT sưởi & gió tươi): theo checkpoint / ép bật / ép tắt")
    ap.add_argument("--cold-ckpt", type=str, default="",
                    help="Checkpoint vùng rét (hoặc 'TEAMV1') dùng chung cho router thời tiết khi OAT < --cold-oat-c")
    ap.add_argument("--cold-oat-c", type=float, default=2.0,
                    help="Ngưỡng OAT trung bình trượt 24h (°C) để chuyển sang --cold-ckpt")
    ap.add_argument("--out", type=Path, default=Path("checkpoints/test_results.csv"))
    args = ap.parse_args()

    from smart_buildings.ml.scenario_split import (
        SHIPPED_DIR,
        build_split,
        calib12_scenarios,
        lb_correlation_lines,
        scenario_dir,
        short_key,
    )

    if args.split == "calib12":
        scens = calib12_scenarios()
    elif args.split == "train30":
        scens = sorted(
            d
            for b_dir in sorted(SHIPPED_DIR.glob("building_train_*"))
            if b_dir.is_dir()
            for d in sorted(b_dir.iterdir())
            if (d / "config.gin").exists()
        )
    elif args.split == "test":
        split = build_split(use_generated=True)
        scens = [scenario_dir(b, w) for b, w in split["test_pairs"]]
    else:
        split = build_split(use_generated=True)
        scens = split["val"]
    n_steps = int(round(args.days * 288))

    policies: list[tuple[str, str, str]] = [("TeamV1", "teamv1", "")]
    if args.include_v2:
        policies.append(("TeamV2", "teamv2", str(args.v2_params_json) if args.v2_params_json else ""))
    ckpt_names = [c.name for c in args.ckpts]
    use_parent = len(set(ckpt_names)) != len(ckpt_names) or any(c.name in ("TeamV1", "TeamV2") for c in args.ckpts)
    for c in args.ckpts:
        lab = f"{c.parent.name}/{c.name}" if use_parent else c.name
        policies.append((lab, "gnn", str(c)))
    labels = [p[0] for p in policies]

    jobs = [
        (lab, kind, pth, s.as_posix(), n_steps, args.guard, args.thermo_guard, args.cold_ckpt, args.cold_oat_c)
        for s in scens
        for lab, kind, pth in policies
    ]
    print(
        f"Chấm {args.split} ({len(scens)} kịch bản) x {len(labels)} policy x {args.days:g} ngày = {len(jobs)} job trên {args.workers} CPU "
        f"(guard={args.guard}, thermo={args.thermo_guard}, cold={args.cold_ckpt or 'none'}<{args.cold_oat_c:g}C)",
        flush=True,
    )

    res: dict[tuple[str, str], float] = {}
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, maxtasksperchild=1) as pool:
        for i, (lab, key, mae, k, sec) in enumerate(pool.imap_unordered(_run_job, jobs), 1):
            res[(lab, key)] = mae
            print(f"  [{i}/{len(jobs)} | {(time.time() - t0) / 60:.1f}m] {lab:<28} {key:<22} MAE={mae:.5f} "
                  f"({k} bước, {sec / 60:.1f}m)", flush=True)

    keys = sorted({k for _, k in res}, key=lambda k: (k.split("/")[1], k))
    w0 = max(len(k) for k in keys) + 2
    print("\n" + "Kịch bản".ljust(w0) + "".join(f"{lab[:22]:>24}" for lab in labels))
    for k in keys:
        base = res[("TeamV1", k)]
        row = k.ljust(w0) + f"{base:>24.5f}"
        for lab in labels[1:]:
            v = res[(lab, k)]
            row += f"{v:>15.5f} ({_ratio(v, base):4.2f}x)"
        print(row)
    print("-" * (w0 + 24 * len(labels)))
    base_mean = float(np.mean([res[("TeamV1", k)] for k in keys]))
    line = "TRUNG BÌNH".ljust(w0) + f"{base_mean:>24.5f}"
    for lab in labels[1:]:
        m = float(np.mean([res[(lab, k)] for k in keys]))
        line += f"{m:>15.5f} ({_ratio(m, base_mean):4.2f}x)"
    print(line)
    for lab in labels[1:]:
        worst = max(keys, key=lambda k: _ratio(res[(lab, k)], res[("TeamV1", k)]))
        print(f"  {lab}: kịch bản tệ nhất so với TeamV1 = {worst} ({_ratio(res[(lab, worst)], res[('TeamV1', worst)]):.2f}x)")
    if "TeamV2" in labels:
        # Model train trên nền TeamV2 (v4.5) phải được so với chính TeamV2
        v2_mean = float(np.mean([res[("TeamV2", k)] for k in keys]))
        for lab in labels:
            if lab in ("TeamV1", "TeamV2"):
                continue
            m = float(np.mean([res[(lab, k)] for k in keys]))
            worst = max(keys, key=lambda k: _ratio(res[(lab, k)], res[("TeamV2", k)]))
            print(
                f"  {lab}: so với TeamV2 = {_ratio(m, v2_mean):.3f}x | kịch bản tệ nhất {worst} "
                f"({_ratio(res[(lab, worst)], res[('TeamV2', worst)]):.2f}x)"
            )

    mean_by_lab = {lab: float(np.mean([res[(lab, k)] for k in keys])) for lab in labels}
    for ln in lb_correlation_lines(mean_by_lab):
        print(ln)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scenario", *labels])
        for k in keys:
            w.writerow([k, *(f"{res[(lab, k)]:.6f}" for lab in labels)])
        w.writerow(["MEAN", *(f"{np.mean([res[(lab, k)] for k in keys]):.6f}" for lab in labels)])
    print(f"\nĐã lưu {args.out}")


if __name__ == "__main__":
    main()

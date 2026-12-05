"""Chấm checkpoint trên tập TEST giữ riêng (mô phỏng đề thi ẩn) — chạy SAU khi train, trước khi nộp.

TEST = 2 tòa nhà sinh mới (chưa từng train/validate) x 6 thành phố, dùng 12 dải thời tiết không xuất hiện
ở bất kỳ kịch bản Train/Validation nào. Điểm mỗi kịch bản = |trung bình reward mỗi bước| trên `--days`
ngày (giống cách BTC chấm: 30 ngày), càng thấp càng tốt. Luôn chấm kèm TeamV1 để so sánh tỷ lệ.

Ví dụ:
    python eval_test.py --ckpts checkpoints/residual_gnn.pt checkpoints/residual_gnn_latest.pt
    python eval_test.py --ckpts a.pt --guard on --thermo-guard on --days 7 --workers 2
    python eval_test.py --ckpts it0210.pt --cold-ckpt it0060.pt --thermo-guard on --workers 4
    python eval_test.py --ckpts a.pt --split val                           # chấm 30 ngày trên tập Validation
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np


def _run_job(
    job: tuple[str, str, str, int, str, str, str, float],
) -> tuple[str, str, float, int, float]:
    """job = (label, ckpt_path|'', scenario_dir, n_steps, guard, thermo, cold_ckpt, cold_oat_c)."""
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    import torch

    torch.set_num_threads(1)
    from smart_buildings.baselines.team_gnn import TeamGNNPolicy
    from smart_buildings.baselines.team_v1 import TeamV1Policy
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from smart_buildings.ml.scenario_split import short_key

    label, ckpt, scen, n_steps, guard, thermo, cold_ckpt, cold_oat_c = job
    t0 = time.time()
    scen_p = Path(scen)
    env = load_hybrid_environment(scen_p / "config.gin")
    env.metrics_path = None
    meta = create_building_meta_data(env, scen_p)
    if ckpt:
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
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--days", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=4, help="Số tiến trình CPU (máy 8 GB RAM: dùng 2)")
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

    from smart_buildings.ml.scenario_split import build_split, scenario_dir

    split = build_split(use_generated=True)
    if args.split == "test":
        scens = [scenario_dir(b, w) for b, w in split["test_pairs"]]
    else:
        scens = split["val"]
    n_steps = int(round(args.days * 288))

    labels = ["TeamV1"] + [c.name for c in args.ckpts]
    if len(set(labels)) != len(labels):  # trùng tên file ở 2 thư mục khác nhau
        labels = ["TeamV1"] + [f"{c.parent.name}/{c.name}" for c in args.ckpts]
    paths = [""] + [str(c) for c in args.ckpts]
    # Kịch bản lạnh/tòa nhà lớn chạy trước để không bị dồn cuối
    jobs = [
        (lab, pth, s.as_posix(), n_steps, args.guard, args.thermo_guard, args.cold_ckpt, args.cold_oat_c)
        for s in scens
        for lab, pth in zip(labels, paths)
    ]
    print(
        f"Chấm {len(scens)} kịch bản x {len(labels)} policy x {args.days:g} ngày = {len(jobs)} job trên {args.workers} CPU "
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

"""Tối ưu tham số TeamV1 bằng CMA-ES (không cần GPU, không cần Critic).

Ý tưởng
-------
`TeamTunedPolicy` (smart_buildings/baselines/team_tuned.py) là TeamV1 có ~27 "núm chỉnh"
vật lý; với tham số mặc định nó giống hệt TeamV1. CMA-ES dò các núm này để giảm trực
tiếp điểm thi: trung bình |reward trung bình mỗi bước| trên từng kịch bản.

Thiết kế đánh giá (để kết quả khái quát được sang tòa nhà ẩn)
-----------------------------------------------------------
* TRAIN: 5 tòa nhà (1, 2, 4, 5, 7) x 48 khung thời tiết (6 thành phố x 8 thời điểm trong
  năm). Kịch bản chưa có sẽ được tự sinh (~0.6 s/kịch bản).
* VALIDATION: tòa nhà `building_train_8` KHÔNG BAO GIỜ được dùng để train, 12 khung thời
  tiết (2 mùa đối lập x 6 thành phố).
* "Cửa sổ" đánh giá: mỗi worker chạy TeamV1 tới một ngày ngẫu nhiên trong tháng, chụp
  bản sao (snapshot) của bộ mô phỏng, rồi mọi ứng viên đều chạy `--window-days` ngày
  từ đúng bản sao đó -> so sánh công bằng, phủ cả đầu / giữa / cuối tháng.
* Cuối phiên: chạy TRỌN 30 ngày từ đầu trên 12 kịch bản Validation cho TeamV1 gốc và
  bản tối ưu -> `final_report.json` trả lời "có tốt hơn TeamV1 không, bao nhiêu %".

Đầu ra (trong --out-dir)
------------------------
* tuned_params.json  : bộ tham số tốt nhất theo Validation (gắn vào notebook nộp bài).
* cmaes_state.json   : trạng thái CMA-ES để chạy nối tiếp (--resume).
* log.csv            : nhật ký từng thế hệ.
* final_report.json  : so sánh 30 ngày TeamV1 gốc vs bản tối ưu trên tòa nhà giữ lại.

Ví dụ
-----
    python train_cmaes.py --selftest                       # kiểm tra tính đúng (~3 phút)
    python train_cmaes.py --workers 4 --max-hours 11       # phiên Kaggle đầy đủ
    python train_cmaes.py --resume outputs/cmaes/cmaes_state.json --max-hours 11
    python train_cmaes.py --final-only outputs/cmaes/tuned_params.json
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
import warnings
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # console Windows không phải UTF-8
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # mọi đường dẫn trong config.gin là tương đối với gốc repo
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smart_buildings.baselines.team_tuned import (  # noqa: E402
    DEFAULT_PARAMS,
    PARAM_NAMES,
    PARAM_SPEC,
    TeamTunedPolicy,
    clip_params,
)

STEPS_PER_DAY = 288
EPISODE_DAYS = 30

CITIES = ["atlanta", "denver", "fairbanks", "minneapolis", "phoenix", "singapore"]
TRAIN_BUILDINGS = [
    "building_train_1",
    "building_train_2",
    "building_train_4",
    "building_train_5",
    "building_train_7",
]
VAL_BUILDING = "building_train_8"
# 2 khung thời tiết cách nhau 4 chỉ số (~24 tuần) = 2 mùa đối lập cho mỗi thành phố
VAL_WEATHERS = [
    "atlanta_1", "atlanta_5",
    "denver_6", "denver_2",
    "fairbanks_8", "fairbanks_4",
    "minneapolis_6", "minneapolis_2",
    "phoenix_4", "phoenix_8",
    "singapore_7", "singapore_3",
]

# Khi có tòa nhà sinh mới: Validation = building_train_8 x 6 thành phố + 3 tòa nhà sinh mới x 2 thời tiết
VAL_SHIPPED_MIXED = ["atlanta_1", "denver_2", "fairbanks_4", "minneapolis_6", "phoenix_8", "singapore_3"]
VAL_GEN_WEATHERS = [["atlanta_5", "fairbanks_8"], ["denver_6", "phoenix_4"], ["minneapolis_2", "singapore_7"]]

SHIPPED_DIR = Path("smart_buildings/training_scenarios")
GEN_DIR = Path("smart_buildings/generated_scenarios")
BUILDING_DIR = Path("smart_buildings/buildings")
GEN_BLDG_DIR = Path("smart_buildings/generated_buildings")
WEATHER_DIR = Path("smart_buildings/weather")


# ---------------------------------------------------------------------------
# Kịch bản
# ---------------------------------------------------------------------------
def scenario_dir(building: str, weather: str) -> Path:
    """Đường dẫn kịch bản (building x weather); tự sinh nếu chưa có."""
    shipped = SHIPPED_DIR / building / weather
    if (shipped / "config.gin").exists():
        return shipped
    target = GEN_DIR / building / weather
    if not (target / "config.gin").exists():
        from smart_buildings.smart_control.utils.scenario_generator import (
            generate_scenario_from_config,
            load_scenario_from_parts,
        )

        GEN_DIR.mkdir(parents=True, exist_ok=True)
        b_yaml = BUILDING_DIR / f"{building}.yaml"
        if not b_yaml.exists():
            b_yaml = GEN_BLDG_DIR / f"{building}.yaml"
        cfg = load_scenario_from_parts(
            b_yaml.as_posix(),
            (WEATHER_DIR / f"{weather}.yaml").as_posix(),
            output_base_dir=GEN_DIR.as_posix(),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            generate_scenario_from_config(cfg)
        gin_f = target / "config.gin"
        gin_f.write_text(gin_f.read_text(encoding="utf-8").replace("\\", "/"), encoding="utf-8")
    return target


def all_weathers() -> list[str]:
    return sorted(p.stem for p in WEATHER_DIR.glob("*.yaml"))


# Dải kích thước theo 6 tòa nhà có sẵn (rộng 318-430, cao 188-301, phòng nhỏ nhất 25-35 ft).
# Dải mặc định của generator (400-700 x 300-500) cho tòa nhà lớn gấp 3-4 lần, mô phỏng chậm 3-10 lần,
# trong khi README chính thức nói tòa nhà chấm thi dùng "cùng dải tham số như 6 tòa có sẵn".
SHIPPED_LIKE_RANGES = {"width": (300, 450), "height": (180, 310), "min_room_size": (25, 36)}


def ensure_generated_buildings(n_total: int, start_seed: int = 500) -> list[str]:
    """Sinh tòa nhà mới bằng ĐÚNG generator của BTC, kích thước giống 6 tòa nhà có sẵn."""
    if n_total <= 0:
        return []

    def existing() -> list[str]:
        out = []
        for f in sorted(GEN_BLDG_DIR.glob("building_*.yaml")):
            try:
                if int(f.stem.split("_")[-1]) >= start_seed:
                    out.append(f.stem)
            except ValueError:
                pass
        return out

    have = existing()
    if len(have) < n_total:
        import contextlib
        import hashlib
        import io

        from smart_buildings import run_floor_generator as rfg
        from smart_buildings.smart_control.utils.scenario_generator import (
            check_zone_floor_areas,
            scenario_config_from_dict,
        )

        GEN_BLDG_DIR.mkdir(parents=True, exist_ok=True)
        seeds = list(range(start_seed, start_seed + 3 * n_total + 6))  # một phần seed bị loại (phòng < 20 m2)
        digest = hashlib.sha256(repr(seeds).encode()).digest()
        mats = rfg.draw_materials(random.Random(int.from_bytes(digest[:8], "big")), len(seeds))
        ranges = dict(rfg.DEFAULT_RANGES, **SHIPPED_LIKE_RANGES)
        made = len(have)
        for seed, m in zip(seeds, mats):
            if made >= n_total:
                break
            name = f"building_{seed:04d}"
            if (GEN_BLDG_DIR / f"{name}.yaml").exists():
                continue
            cfg = rfg.generate_config(name=name, seed=seed, building_shape="composite", **ranges)
            cfg["materials"] = m
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    check_zone_floor_areas(scenario_config_from_dict(cfg))
            except ValueError:
                continue
            with contextlib.redirect_stdout(io.StringIO()):
                rfg.save_config(cfg, GEN_BLDG_DIR, save_pdf=False, show=False)
            made += 1
        have = existing()
    if len(have) < n_total:
        raise RuntimeError(f"Chỉ sinh được {len(have)}/{n_total} tòa nhà")
    return have[:n_total]


def build_val_pairs(gen_val_buildings: list[str]) -> list[tuple[str, str]]:
    if not gen_val_buildings:
        return [(VAL_BUILDING, w) for w in VAL_WEATHERS]
    pairs = [(VAL_BUILDING, w) for w in VAL_SHIPPED_MIXED]
    for i, b in enumerate(gen_val_buildings):
        pairs.extend((b, w) for w in VAL_GEN_WEATHERS[i % len(VAL_GEN_WEATHERS)])
    return pairs


# ---------------------------------------------------------------------------
# Tham số <-> vector chuẩn hóa của CMA-ES
# ---------------------------------------------------------------------------
_DEF = np.array([s[1] for s in PARAM_SPEC], dtype=np.float64)
_LO = np.array([s[2] for s in PARAM_SPEC], dtype=np.float64)
_HI = np.array([s[3] for s in PARAM_SPEC], dtype=np.float64)
_SCALE = np.array([s[4] for s in PARAM_SPEC], dtype=np.float64)


def vec_to_params(x: np.ndarray) -> tuple[dict[str, float], float]:
    """x (chuẩn hóa, 0 = TeamV1) -> (tham số đã kẹp biên, bình phương khoảng vượt biên)."""
    raw = _DEF + x * _SCALE
    clipped = np.clip(raw, _LO, _HI)
    excess = float(np.sum(((raw - clipped) / _SCALE) ** 2))
    return {n: float(v) for n, v in zip(PARAM_NAMES, clipped)}, excess


def params_to_vec(params: dict[str, float]) -> np.ndarray:
    p = clip_params(params)
    return (np.array([p[n] for n in PARAM_NAMES]) - _DEF) / _SCALE


# ---------------------------------------------------------------------------
# CMA-ES (Hansen, bản chuẩn (mu/mu_w, lambda)) — thuần numpy
# ---------------------------------------------------------------------------
class CMAES:
    def __init__(self, x0: np.ndarray, sigma0: float, popsize: int | None = None, seed: int = 0):
        n = len(x0)
        self.n = n
        self.lam = popsize or (4 + int(3 * math.log(n)))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w**2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chiN = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))

        self.mean = np.array(x0, dtype=np.float64)
        self.sigma = float(sigma0)
        self.C = np.eye(n)
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.gen = 0
        self.rng = np.random.default_rng(seed)

    def _eig(self) -> tuple[np.ndarray, np.ndarray]:
        self.C = np.triu(self.C) + np.triu(self.C, 1).T
        d2, B = np.linalg.eigh(self.C)
        return B, np.sqrt(np.maximum(d2, 1e-20))

    def ask(self) -> list[np.ndarray]:
        B, D = self._eig()
        z = self.rng.standard_normal((self.lam, self.n))
        y = (z * D) @ B.T
        return [self.mean + self.sigma * yi for yi in y]

    def tell(self, xs: list[np.ndarray], fits: list[float]) -> None:
        n = self.n
        B, D = self._eig()
        order = np.argsort(fits)
        xs_sel = np.array([xs[i] for i in order[: self.mu]])
        old = self.mean.copy()
        self.mean = self.w @ xs_sel
        y_w = (self.mean - old) / self.sigma

        inv_sqrt_C = B @ np.diag(1.0 / D) @ B.T
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (inv_sqrt_C @ y_w)
        ps_norm = np.linalg.norm(self.ps)
        hsig = ps_norm / math.sqrt(1 - (1 - self.cs) ** (2 * (self.gen + 1))) / self.chiN < 1.4 + 2 / (n + 1)
        self.pc = (1 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * y_w

        art = (xs_sel - old) / self.sigma
        rank_mu = (art.T * self.w) @ art
        self.C = (
            (1 - self.c1 - self.cmu) * self.C
            + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
            + self.cmu * rank_mu
        )
        self.sigma *= math.exp((self.cs / self.damps) * (ps_norm / self.chiN - 1))
        self.sigma = float(np.clip(self.sigma, 1e-3, 1.5))
        self.gen += 1

    def state(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "sigma": self.sigma,
            "C": self.C.tolist(),
            "pc": self.pc.tolist(),
            "ps": self.ps.tolist(),
            "gen": self.gen,
            "lam": self.lam,
        }

    def load(self, st: dict[str, Any]) -> None:
        self.mean = np.array(st["mean"])
        self.sigma = float(st["sigma"])
        self.C = np.array(st["C"])
        self.pc = np.array(st["pc"])
        self.ps = np.array(st["ps"])
        self.gen = int(st["gen"])


# ---------------------------------------------------------------------------
# Snapshot bộ mô phỏng (bỏ qua ma trận SuperLU không sao chép được; nó tự phân rã lại)
# ---------------------------------------------------------------------------
def snapshot_env(env):
    import scipy.sparse.linalg as sla

    memo: dict[int, Any] = {}
    seen: set[int] = set()
    stack = [env]
    while stack:
        o = stack.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, sla.SuperLU):
            memo[id(o)] = None
            continue
        d = getattr(o, "__dict__", None)
        if isinstance(d, dict):
            stack.extend(v for v in d.values() if not isinstance(v, (np.ndarray, str, bytes, int, float)))
        elif isinstance(o, (list, tuple, set)):
            stack.extend(v for v in o if not isinstance(v, (np.ndarray, str, bytes, int, float)))
        elif isinstance(o, dict):
            stack.extend(v for v in o.values() if not isinstance(v, (np.ndarray, str, bytes, int, float)))
    return copy.deepcopy(env, memo)


def _load_env(scen: Path):
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

    env = load_hybrid_environment(scen / "config.gin")
    env.metrics_path = None
    meta = create_building_meta_data(env, scen)
    return env, meta


def seed_sim(key: int) -> None:
    """StochasticConvectionSimulator dùng RNG toàn cục -> cố định để mọi ứng viên cùng nhiễu."""
    from smart_buildings.smart_control.simulator.stochastic_convection_simulator import _seed_kernel_rng

    key = key % (2**31 - 1)
    np.random.seed(key)
    random.seed(key)
    _seed_kernel_rng(key)  # RNG của numba tách riêng với numpy


def run_policy_steps(env, obs, policy, n_steps: int) -> tuple[float, int]:
    tot = 0.0
    k = 0
    for _ in range(n_steps):
        obs, r, term, trunc, _ = env.step(policy.get_action(obs))
        tot += float(r)
        k += 1
        if term or trunc:
            break
    return tot, k


# ---------------------------------------------------------------------------
# Worker: giữ ngân hàng cửa sổ (snapshot) trong RAM, chấm điểm hàng loạt ứng viên
# ---------------------------------------------------------------------------
def _worker(wid: int, conn: Connection) -> None:
    os.chdir(ROOT)
    warnings.filterwarnings("ignore")
    banks: dict[str, list[dict[str, Any]]] = {}
    try:
        while True:
            cmd = conn.recv()
            op = cmd[0]
            if op == "close":
                break

            if op == "build":
                # specs: list[(scenario_path, [offset_days...])]
                _, bank_name, specs = cmd
                t0 = time.time()
                banks.pop(bank_name, None)
                gc.collect()
                windows: list[dict[str, Any]] = []
                for scen_str, offsets in specs:
                    env, meta = _load_env(Path(scen_str))
                    spec = env.action_spec()
                    obs, _ = env.reset()
                    pol = TeamTunedPolicy(meta, spec)
                    step = 0
                    for off in sorted(offsets):
                        target = off * STEPS_PER_DAY
                        if target > step:
                            for _ in range(target - step):
                                obs, _, _, _, _ = env.step(pol.get_action(obs))
                            step = target
                        windows.append(
                            {
                                "scen": scen_str,
                                "offset": off,
                                "snap": snapshot_env(env),
                                "obs": np.array(obs, copy=True),
                                "meta": meta,
                                "spec": spec,
                            }
                        )
                    del env
                    gc.collect()
                banks[bank_name] = windows
                conn.send(("built", len(windows), time.time() - t0))

            elif op == "eval":
                # Chấm mọi ứng viên trên các cửa sổ được chọn: trả về ma trận mean reward
                _, bank_name, params_list, win_ids, n_steps = cmd
                t0 = time.time()
                bank = banks[bank_name]
                out = np.zeros((len(params_list), len(win_ids)))
                steps_done = 0
                for j, wi in enumerate(win_ids):
                    w = bank[wi]
                    for i, params in enumerate(params_list):
                        env = copy.deepcopy(w["snap"])
                        seed_sim(1_000_003 * (wi + 1) + 7919 * w["offset"] + len(w["scen"]))
                        pol = TeamTunedPolicy(w["meta"], w["spec"], params)
                        tot, k = run_policy_steps(env, w["obs"], pol, n_steps)
                        out[i, j] = tot / max(1, k)
                        steps_done += k
                        del env
                        gc.collect()
                tags = [f"{Path(bank[wi]['scen']).parent.name[-1]}/{Path(bank[wi]['scen']).name}@d{bank[wi]['offset']}" for wi in win_ids]
                conn.send(("evaled", out, tags, steps_done, time.time() - t0))

            elif op == "full":
                # Chạy trọn từ đầu kịch bản (dùng cho báo cáo cuối 30 ngày)
                _, scen_str, params_list, n_steps = cmd
                t0 = time.time()
                res = []
                for params in params_list:
                    env, meta = _load_env(Path(scen_str))
                    obs, _ = env.reset()
                    seed_sim(len(scen_str) * 104729 + sum(map(ord, scen_str)))
                    pol = TeamTunedPolicy(meta, env.action_spec(), params)
                    tot, k = run_policy_steps(env, obs, pol, n_steps)
                    res.append(tot / max(1, k))
                    del env
                    gc.collect()
                conn.send(("fulled", scen_str, res, time.time() - t0))
    finally:
        conn.close()


class WorkerPool:
    def __init__(self, n: int):
        ctx = mp.get_context("spawn")
        self.conns: list[Connection] = []
        self.procs: list[mp.Process] = []
        for wid in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(wid, b), daemon=True)
            p.start()
            b.close()
            self.conns.append(a)
            self.procs.append(p)
        self.n = n

    def build(self, bank_name: str, per_worker_specs: list[list[tuple[str, list[int]]]]) -> float:
        for c, specs in zip(self.conns, per_worker_specs):
            c.send(("build", bank_name, specs))
        return max(c.recv()[2] for c in self.conns)

    def eval(
        self, bank_name: str, params_list: list[dict[str, float]], per_worker_win_ids: list[list[int]], n_steps: int
    ) -> tuple[np.ndarray, list[str], int, float]:
        for c, ids in zip(self.conns, per_worker_win_ids):
            c.send(("eval", bank_name, params_list, ids, n_steps))
        mats, tags, steps, secs = [], [], 0, 0.0
        for c in self.conns:
            _, m, t, s, dt = c.recv()
            mats.append(m)
            tags.extend(t)
            steps += s
            secs = max(secs, dt)
        return np.concatenate(mats, axis=1), tags, steps, secs

    def full(self, jobs: list[str], params_list: list[dict[str, float]], n_steps: int) -> dict[str, list[float]]:
        """Chạy trọn kịch bản; phân phối động các kịch bản cho worker rảnh."""
        results: dict[str, list[float]] = {}
        pending = list(jobs)
        busy: dict[int, str] = {}
        for wi in range(self.n):
            if pending:
                s = pending.pop(0)
                self.conns[wi].send(("full", s, params_list, n_steps))
                busy[wi] = s
        from multiprocessing.connection import wait

        while busy:
            ready = wait([self.conns[w] for w in busy])
            for c in ready:
                wi = self.conns.index(c)
                _, s, res, dt = c.recv()
                results[s] = res
                print(f"    [full] {s} -> " + " | ".join(f"{abs(v):.5f}" for v in res) + f" ({dt/60:.1f} phút)", flush=True)
                del busy[wi]
                if pending:
                    s2 = pending.pop(0)
                    c.send(("full", s2, params_list, n_steps))
                    busy[wi] = s2
        return results

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close",))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()


# ---------------------------------------------------------------------------
# Ngân hàng cửa sổ
# ---------------------------------------------------------------------------
def make_train_specs(
    rng: random.Random,
    n_workers: int,
    scen_per_worker: int,
    offsets_per_scen: int,
    window_days: int,
    max_off: int,
    buildings: list[str],
):
    weathers = all_weathers()
    max_off = min(max_off, EPISODE_DAYS - window_days)
    per_worker = []
    used: set[tuple[str, str]] = set()
    for _ in range(n_workers):
        specs = []
        for _ in range(scen_per_worker):
            while True:
                b, w = rng.choice(buildings), rng.choice(weathers)
                if (b, w) not in used:
                    used.add((b, w))
                    break
            offs = sorted(rng.sample(range(0, max_off + 1), offsets_per_scen))
            specs.append((scenario_dir(b, w).as_posix(), offs))
        per_worker.append(specs)
    return per_worker


def make_val_specs(
    seed: int, n_workers: int, offsets_per_scen: int, window_days: int, max_off: int, pairs: list[tuple[str, str]]
):
    rng = random.Random(seed * 7919 + 13)
    max_off = min(max_off, EPISODE_DAYS - window_days)
    per_worker: list[list[tuple[str, list[int]]]] = [[] for _ in range(n_workers)]
    for i, (b, w) in enumerate(pairs):
        offs = sorted(rng.sample(range(0, max_off + 1), offsets_per_scen))
        per_worker[i % n_workers].append((scenario_dir(b, w).as_posix(), offs))
    return per_worker


def score_of(mean_rewards: np.ndarray) -> np.ndarray:
    """Điểm thi: trung bình |reward trung bình mỗi bước| (càng thấp càng tốt)."""
    return np.mean(np.abs(mean_rewards), axis=-1)


# ---------------------------------------------------------------------------
# Báo cáo cuối: trọn 30 ngày trên tòa nhà giữ lại
# ---------------------------------------------------------------------------
def final_report(
    pool: WorkerPool, tuned: dict[str, float], days: int, out_dir: Path, pairs: list[tuple[str, str]]
) -> dict[str, Any]:
    scens = [scenario_dir(b, w).as_posix() for b, w in pairs]
    print(f"\n=== BÁO CÁO CUỐI: {days} ngày x {len(scens)} kịch bản Validation (không dùng để train) ===", flush=True)
    t0 = time.time()
    res = pool.full(scens, [dict(DEFAULT_PARAMS), tuned], days * STEPS_PER_DAY)
    per_scen = {
        f"{Path(s).parent.name}/{Path(s).name}": {"teamv1": abs(res[s][0]), "tuned": abs(res[s][1])} for s in scens
    }
    base = float(np.mean([v["teamv1"] for v in per_scen.values()]))
    tun = float(np.mean([v["tuned"] for v in per_scen.values()]))
    rep = {
        "days": days,
        "val_scenarios": [f"{b}/{w}" for b, w in pairs],
        "score_teamv1": base,
        "score_tuned": tun,
        "improvement_pct": 100.0 * (base - tun) / base if base > 0 else 0.0,
        "n_scenarios_better": int(sum(v["tuned"] < v["teamv1"] for v in per_scen.values())),
        "n_scenarios": len(per_scen),
        "per_scenario": per_scen,
        "minutes": (time.time() - t0) / 60,
        "tuned_params": tuned,
    }
    (out_dir / "final_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(
        f"=== TeamV1 = {base:.5f} | Tuned = {tun:.5f} | Cải thiện = {rep['improvement_pct']:+.2f}% "
        f"| Tốt hơn ở {rep['n_scenarios_better']}/{rep['n_scenarios']} kịch bản ===",
        flush=True,
    )
    return rep


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------
def selftest() -> None:
    warnings.filterwarnings("ignore")
    from smart_buildings.baselines.team_v1 import TeamV1Policy

    def same(a, b) -> bool:
        return np.array_equal(a["continuous_action"], b["continuous_action"]) and np.array_equal(
            a["discrete_action"], b["discrete_action"]
        )

    # 1) Tham số mặc định == TeamV1 (bit-exact)
    for scen in [SHIPPED_DIR / "building_train_8" / "fairbanks_8", SHIPPED_DIR / "building_train_1" / "phoenix_5"]:
        env, meta = _load_env(scen)
        spec = env.action_spec()
        obs, _ = env.reset()
        ref, tun = TeamV1Policy(meta, spec), TeamTunedPolicy(meta, spec, dict(DEFAULT_PARAMS))
        for t in range(400):
            a, b = ref.get_action(obs), tun.get_action(obs)
            assert same(a, b), f"Lệch TeamV1 tại bước {t} ({scen})"
            obs, *_ = env.step(a)
        print(f"[OK] Mặc định == TeamV1 (400 bước, {scen.parent.name}/{scen.name})")

    # 2) Bản chép trong kaggle_submit_tuned.py phải TRÙNG NGUYÊN VĂN bản gốc
    mark = "# (tên, mặc định = TeamV1"
    src_t = (ROOT / "smart_buildings" / "baselines" / "team_tuned.py").read_text(encoding="utf-8")
    src_k = (ROOT / "kaggle_submit_tuned.py").read_text(encoding="utf-8")
    body_t = src_t[src_t.index(mark):].rstrip()
    body_k = src_k[src_k.index(mark): src_k.index("def _load_params")].rstrip()
    assert body_t == body_k, "TeamTunedPolicy trong kaggle_submit_tuned.py lệch team_tuned.py -> chép lại!"
    print("[OK] kaggle_submit_tuned.py chứa đúng nguyên văn TeamTunedPolicy + PARAM_SPEC")

    # 2b) Tham số ngẫu nhiên vẫn chạy ổn định (không NaN, không lỗi)
    rng = np.random.default_rng(0)
    env, meta = _load_env(SHIPPED_DIR / "building_train_2" / "denver_8")
    spec = env.action_spec()
    obs, _ = env.reset()
    p, _ = vec_to_params(3.0 * rng.standard_normal(len(PARAM_NAMES)))
    pol = TeamTunedPolicy(meta, spec, p)
    for _ in range(200):
        a = pol.get_action(obs)
        assert np.all(np.isfinite(a["continuous_action"]))
        obs, *_ = env.step(a)
    print("[OK] Tham số ngẫu nhiên lớn vẫn cho hành động hợp lệ")

    # 3) Snapshot cho kết quả lặp lại
    env, meta = _load_env(SHIPPED_DIR / "building_train_8" / "atlanta_1")
    spec = env.action_spec()
    obs, _ = env.reset()
    pol = TeamTunedPolicy(meta, spec)
    for _ in range(300):
        obs, *_ = env.step(pol.get_action(obs))
    snap = snapshot_env(env)
    seed_sim(123)
    r1 = run_policy_steps(copy.deepcopy(snap), obs, TeamTunedPolicy(meta, spec), 150)[0]
    seed_sim(123)
    r2 = run_policy_steps(copy.deepcopy(snap), obs, TeamTunedPolicy(meta, spec), 150)[0]
    assert abs(r1 - r2) < 1e-9, (r1, r2)
    print(f"[OK] Snapshot lặp lại chính xác (r = {r1:.6f})")

    # 4) Vector <-> tham số
    x0 = params_to_vec(DEFAULT_PARAMS)
    assert np.allclose(x0, 0.0)
    p, ex = vec_to_params(np.zeros(len(PARAM_NAMES)))
    assert p == {k: float(v) for k, v in DEFAULT_PARAMS.items()} and ex == 0.0
    print("[OK] Ánh xạ tham số chuẩn hóa")
    print("SELFTEST PASSED")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="CMA-ES tối ưu tham số TeamV1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--popsize", type=int, default=10)
    ap.add_argument("--sigma0", type=float, default=0.35, help="Bước dò ban đầu (đơn vị chuẩn hóa)")
    ap.add_argument("--window-days", type=int, default=2, help="Số ngày mỗi cửa sổ chấm điểm")
    ap.add_argument("--scen-per-worker", type=int, default=2, help="Số kịch bản train mỗi worker giữ trong RAM")
    ap.add_argument("--offsets-per-scen", type=int, default=2, help="Số ngày bắt đầu khác nhau mỗi kịch bản")
    ap.add_argument("--wins-per-gen", type=int, default=1, help="Số cửa sổ mỗi worker chấm mỗi thế hệ")
    ap.add_argument("--refresh-every", type=int, default=6, help="Đổi bộ kịch bản train sau mỗi N thế hệ")
    ap.add_argument("--val-every", type=int, default=4, help="Chấm Validation sau mỗi N thế hệ")
    ap.add_argument("--val-offsets", type=int, default=1, help="Số ngày bắt đầu mỗi kịch bản Validation")
    ap.add_argument("--max-offset-days", type=int, default=27, help="Ngày bắt đầu cửa sổ muộn nhất trong tháng")
    ap.add_argument("--gen-buildings", type=int, default=8, help="Số tòa nhà SINH MỚI thêm vào tập train")
    ap.add_argument("--gen-val-buildings", type=int, default=2, help="Số tòa nhà sinh mới giữ riêng cho Validation")
    ap.add_argument("--gens", type=int, default=1000)
    ap.add_argument("--max-hours", type=float, default=11.0, help="Tự dừng an toàn (gồm cả báo cáo cuối)")
    ap.add_argument("--final-days", type=int, default=30, help="Số ngày của báo cáo cuối (0 = bỏ qua)")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/cmaes"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resume", type=Path, default=None, help="cmaes_state.json của phiên trước")
    ap.add_argument("--final-only", type=Path, default=None, help="Chỉ chạy báo cáo cuối cho tuned_params.json")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    t_start = time.time()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_all = ensure_generated_buildings(args.gen_buildings + args.gen_val_buildings)
    gen_val = gen_all[: args.gen_val_buildings]
    gen_train = gen_all[args.gen_val_buildings :]
    train_buildings = TRAIN_BUILDINGS + gen_train
    val_pairs = build_val_pairs(gen_val)
    print(f"Train: {len(train_buildings)} tòa nhà ({len(gen_train)} sinh mới) x {len(all_weathers())} thời tiết")
    print("Validation (không train): " + ", ".join(f"{b}/{w}" for b, w in val_pairs))

    pool = WorkerPool(args.workers)
    try:
        if args.final_only is not None:
            tuned = clip_params(json.loads(Path(args.final_only).read_text(encoding="utf-8"))["params"])
            final_report(pool, tuned, args.final_days, out_dir, val_pairs)
            return

        n_dim = len(PARAM_NAMES)
        es = CMAES(np.zeros(n_dim), args.sigma0, args.popsize, seed=args.seed)
        best_val = math.inf
        best_params = dict(DEFAULT_PARAMS)
        best_gen = -1
        val_default = None

        if args.resume is not None and args.resume.exists():
            st = json.loads(args.resume.read_text(encoding="utf-8"))
            es.load(st["cma"])
            es.rng = np.random.default_rng(args.seed + es.gen)
            best_val = float(st.get("best_val", math.inf))
            best_params = st.get("best_params", best_params)
            best_gen = int(st.get("best_gen", -1))
            val_default = st.get("val_default")
            print(f"Đã nạp trạng thái CMA-ES: gen={es.gen}, sigma={es.sigma:.3f}, best_val={best_val:.5f}")
            if args.resume.parent.resolve() != out_dir:
                tp = args.resume.parent / "tuned_params.json"
                if tp.exists():
                    (out_dir / "tuned_params.json").write_text(tp.read_text(encoding="utf-8"), encoding="utf-8")

        n_steps = args.window_days * STEPS_PER_DAY
        print(
            f"=== CMA-ES TeamV1 | {n_dim} tham số | pop={es.lam} | workers={args.workers} | "
            f"cửa sổ {args.window_days} ngày | {args.workers * args.wins_per_gen} cửa sổ/thế hệ ===",
            flush=True,
        )

        print("Đang dựng ngân hàng Validation (tòa nhà giữ lại)...", flush=True)
        val_specs = make_val_specs(
            args.seed, args.workers, args.val_offsets, args.window_days, args.max_offset_days, val_pairs
        )
        dt = pool.build("val", val_specs)
        n_val_per_worker = [len(s) * args.val_offsets for s in val_specs]
        val_ids = [list(range(k)) for k in n_val_per_worker]
        print(f"  xong ({dt/60:.1f} phút)", flush=True)

        if val_default is None:
            m, _, _, _ = pool.eval("val", [dict(DEFAULT_PARAMS)], val_ids, n_steps)
            val_default = float(score_of(m)[0])
        print(f"Validation TeamV1 gốc = {val_default:.5f}", flush=True)
        if not math.isfinite(best_val):
            best_val = val_default

        log_path = out_dir / "log.csv"
        new_log = not log_path.exists()
        log_f = log_path.open("a", newline="", encoding="utf-8")
        log_w = csv.writer(log_f)
        if new_log:
            log_w.writerow(["gen", "hours", "f_default", "f_mean", "f_best_cand", "mean_vs_default_pct", "sigma", "val_mean", "val_default", "best_val"])

        rng = random.Random(args.seed + 1000 * es.gen)
        sec_per_step = 0.03
        gen_secs = 600.0
        bank_age = 10**9
        while es.gen < args.gens:
            elapsed_h = (time.time() - t_start) / 3600
            est_final_h = (
                (2 * len(val_pairs) * args.final_days * STEPS_PER_DAY * sec_per_step / args.workers) * 1.25 / 3600
                if args.final_days > 0
                else 0.0
            )
            if elapsed_h + est_final_h + gen_secs / 3600 > args.max_hours:
                print(f"[Safe-Stop] {elapsed_h:.2f}h đã dùng, chừa {est_final_h:.2f}h cho báo cáo cuối.", flush=True)
                break

            if bank_age >= args.refresh_every:
                specs = make_train_specs(
                    rng,
                    args.workers,
                    args.scen_per_worker,
                    args.offsets_per_scen,
                    args.window_days,
                    args.max_offset_days,
                    train_buildings,
                )
                dt = pool.build("train", specs)
                print(f"[Gen {es.gen}] Ngân hàng train mới: " + ", ".join(
                    f"{Path(s).parent.name[-1]}/{Path(s).name}" for ws in specs for s, _ in ws
                ) + f" ({dt/60:.1f} phút)", flush=True)
                bank_size = args.scen_per_worker * args.offsets_per_scen
                bank_age = 0

            t_gen = time.time()
            xs = es.ask()
            cands, excess = [], []
            for x in xs:
                p, ex = vec_to_params(x)
                cands.append(p)
                excess.append(ex)
            mean_params, _ = vec_to_params(es.mean)
            params_list = [dict(DEFAULT_PARAMS), mean_params] + cands
            win_ids = [sorted(rng.sample(range(bank_size), min(args.wins_per_gen, bank_size))) for _ in range(args.workers)]

            m, tags, steps, _ = pool.eval("train", params_list, win_ids, n_steps)
            scores = score_of(m)
            f_def, f_mean = float(scores[0]), float(scores[1])
            fits = [float(s) + 0.05 * f_def * ex for s, ex in zip(scores[2:], excess)]
            es.tell(xs, fits)
            bank_age += 1

            gen_secs = time.time() - t_gen
            sec_per_step = gen_secs * args.workers / max(1, steps)
            rel = 100.0 * (f_def - f_mean) / f_def if f_def > 0 else 0.0

            val_mean_s = ""
            if es.gen % args.val_every == 0:
                cur_mean, _ = vec_to_params(es.mean)
                mv, _, _, _ = pool.eval("val", [cur_mean], val_ids, n_steps)
                v = float(score_of(mv)[0])
                val_mean_s = f"{v:.5f}"
                if v < best_val:
                    best_val, best_params, best_gen = v, cur_mean, es.gen
                    (out_dir / "tuned_params.json").write_text(
                        json.dumps(
                            {
                                "params": best_params,
                                "gen": best_gen,
                                "val_score": best_val,
                                "val_default": val_default,
                                "val_improvement_pct": 100.0 * (val_default - best_val) / val_default,
                                "window_days": args.window_days,
                                "val_scenarios": [f"{b}/{w}" for b, w in val_pairs],
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    val_mean_s += " NEW BEST"

            hours = (time.time() - t_start) / 3600
            print(
                f"[Gen {es.gen:03d} | {hours:.2f}h | {gen_secs/60:.1f}m] f_def={f_def:.5f} f_mean={f_mean:.5f} "
                f"({rel:+.2f}%) best_cand={min(scores[2:]):.5f} sigma={es.sigma:.3f}"
                + (f" | VAL mean={val_mean_s} (TeamV1 {val_default:.5f}, best {best_val:.5f})" if val_mean_s else "")
                + f" | [{', '.join(tags)}]",
                flush=True,
            )
            log_w.writerow([es.gen, f"{hours:.3f}", f"{f_def:.6f}", f"{f_mean:.6f}", f"{min(scores[2:]):.6f}", f"{rel:.3f}", f"{es.sigma:.4f}", val_mean_s.split(" ")[0], f"{val_default:.6f}", f"{best_val:.6f}"])
            log_f.flush()

            (out_dir / "cmaes_state.json").write_text(
                json.dumps(
                    {
                        "cma": es.state(),
                        "best_val": best_val,
                        "best_params": best_params,
                        "best_gen": best_gen,
                        "val_default": val_default,
                        "args": {k: str(v) for k, v in vars(args).items()},
                    }
                ),
                encoding="utf-8",
            )
        log_f.close()

        print(
            f"\nKết thúc CMA-ES: gen={es.gen}, best Validation={best_val:.5f} (gen {best_gen}) "
            f"vs TeamV1 {val_default:.5f} -> {100.0 * (val_default - best_val) / val_default:+.2f}%",
            flush=True,
        )
        if best_gen < 0:
            print("Chưa có bộ tham số nào vượt TeamV1 trên Validation -> không ghi tuned_params.json.")
        elif args.final_days > 0:
            final_report(pool, clip_params(best_params), args.final_days, out_dir, val_pairs)
    finally:
        pool.close()
        print(f"Tổng thời gian: {(time.time() - t_start) / 3600:.2f}h")


if __name__ == "__main__":
    main()

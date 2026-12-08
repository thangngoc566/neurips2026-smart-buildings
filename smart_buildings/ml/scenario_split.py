"""Chia dữ liệu Train / Validation / Test cho PPO v4.2 (tòa nhà sinh mới + dải thời tiết chưa thấy).

Đề thi ẩn dùng tòa nhà sinh từ CHÍNH generator của BTC (`run_floor_generator.py`) cùng các dải
thời tiết chưa công bố. Vì vậy:

- TRAIN (60 kịch bản x 30 ngày):
    * 5 tòa nhà có sẵn (1, 2, 4, 5, 7) x 6 thành phố = 30 kịch bản (minneapolis tự sinh).
    * 6 tòa nhà sinh mới x 5 thành phố = 30 kịch bản.
- VALIDATION (10 kịch bản, chọn checkpoint):
    * building_train_8 x 6 thành phố (giữ nguyên bộ cũ để so sánh với log v4.1).
    * 2 tòa nhà sinh mới chưa từng train: 1 lạnh + 1 nóng thường, 1 rét cực đoan (fairbanks_1) + 1 nóng cực đoan (phoenix_5).
- TEST (chỉ chạy SAU khi train, `eval_test.py`): 2 tòa nhà sinh mới khác x 6 thành phố, dùng
  đúng 12 dải thời tiết (2/thành phố) KHÔNG xuất hiện ở bất kỳ kịch bản Train/Validation nào.

Mọi thứ cố định theo seed -> Kaggle và máy cá nhân sinh ra y hệt nhau.
"""

from __future__ import annotations

from collections.abc import Mapping
import contextlib
import csv
import hashlib
import io
import random
import warnings
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SHIPPED_DIR = REPO_ROOT / "smart_buildings" / "training_scenarios"
GEN_SCEN_DIR = REPO_ROOT / "smart_buildings" / "generated_scenarios"
BUILDING_DIR = REPO_ROOT / "smart_buildings" / "buildings"
GEN_BLDG_DIR = REPO_ROOT / "smart_buildings" / "generated_buildings"
WEATHER_DIR = REPO_ROOT / "smart_buildings" / "weather"

CITIES = ["atlanta", "denver", "fairbanks", "minneapolis", "phoenix", "singapore"]
COLD_TOKENS = ("fairbanks", "minneapolis", "denver")

SHIPPED_TRAIN_BUILDINGS = [
    "building_train_1", "building_train_2", "building_train_4",
    "building_train_5", "building_train_7",
]
VAL_SHIPPED_BUILDING = "building_train_8"

# Dải thời tiết KHÔNG dùng ở bất kỳ kịch bản có sẵn nào -> dành riêng cho TEST
TEST_STRIPS = {
    "atlanta": (4, 7), "denver": (1, 4), "fairbanks": (3, 6),
    "minneapolis": (7, 8), "phoenix": (2, 7), "singapore": (2, 5),
}
# Dải thời tiết được phép dùng cho Train/Validation sinh mới (= 6 dải còn lại mỗi thành phố)
TRAIN_STRIPS = {c: [k for k in range(1, 9) if k not in TEST_STRIPS[c]] for c in CITIES}

# Kích thước giống 6 tòa nhà có sẵn (rộng 318-430, cao 188-301, phòng nhỏ nhất 25-35 ft).
# Dải mặc định của generator (400-700 x 300-500) cho tòa nhà lớn gấp 3-4 lần và mô phỏng chậm 3-10 lần.
SHIPPED_LIKE_RANGES = {"width": (300, 450), "height": (180, 310), "min_room_size": (25, 36)}
GEN_START_SEED = 500
N_GEN_TRAIN, N_GEN_VAL, N_GEN_TEST = 6, 2, 2
VAL_GEN_WEATHERS = ["fairbanks_5", "phoenix_6"]  # 1 lạnh + 1 nóng cho 2 tòa nhà Validation sinh mới
# Kịch bản CỰC ĐOAN (v4.2b): điểm thi dồn vào vài kịch bản rét/nóng cực độ (fairbanks_1 tới -42°C,
# phoenix_5 tới 46°C) -> thêm vào Validation (cuối danh sách) để cổng an toàn bắt được checkpoint sập ở đó.
VAL_GEN_EXTREME = ["fairbanks_1", "phoenix_5"]

_WEATHER_CSV_CACHE: dict[Path, list[tuple[str, float]]] = {}
_WEATHER_TEMP_CACHE: dict[str, float] = {}


def weather_mean_temp_c(weather_name: str) -> float:
    """Tính nhiệt độ ngoài trời trung bình 30 ngày (°C) từ YAML + CSV thời tiết thật (có cache)."""
    w_stem = Path(weather_name).stem if weather_name.endswith(".yaml") else Path(weather_name).name
    if w_stem in _WEATHER_TEMP_CACHE:
        return _WEATHER_TEMP_CACHE[w_stem]

    y_path = WEATHER_DIR / f"{w_stem}.yaml"
    if not y_path.exists():
        fallback = 10.0 if any(tok in w_stem for tok in COLD_TOKENS) else 28.0
        _WEATHER_TEMP_CACHE[w_stem] = fallback
        return fallback

    cfg = yaml.safe_load(y_path.read_text(encoding="utf-8")) or {}
    csv_rel = cfg.get("weather_csv", "")
    csv_path = (WEATHER_DIR / csv_rel).resolve()
    if not csv_path.exists():
        fallback = 10.0 if any(tok in w_stem for tok in COLD_TOKENS) else 28.0
        _WEATHER_TEMP_CACHE[w_stem] = fallback
        return fallback

    if csv_path not in _WEATHER_CSV_CACHE:
        pts: list[tuple[str, float]] = []
        with csv_path.open(encoding="utf-8") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames or []
            t_col = next((c for c in cols if "temp" in c.lower()), cols[1])
            ts_col = next((c for c in cols if "time" in c.lower() or "date" in c.lower()), cols[0])
            for row in reader:
                pts.append((row[ts_col], float(row[t_col])))
        _WEATHER_CSV_CACHE[csv_path] = pts

    pts = _WEATHER_CSV_CACHE[csv_path]
    if not pts:
        fallback = 10.0 if any(tok in w_stem for tok in COLD_TOKENS) else 28.0
        _WEATHER_TEMP_CACHE[w_stem] = fallback
        return fallback

    sd = str(cfg.get("start_timestamp", ""))
    key = sd[:10].replace("-", "") + "-" + sd[11:16].replace(":", "")
    idx0 = 0
    if len(key) >= 11:
        for i, (ts_s, _) in enumerate(pts):
            if ts_s.startswith(key[:11]):
                idx0 = i
                break

    n_pts = len(pts)
    win = [pts[(idx0 + j) % n_pts][1] for j in range(min(720, n_pts))]
    mean_t = sum(win) / max(1, len(win))
    if mean_t > 150.0:
        mean_t -= 273.15
    _WEATHER_TEMP_CACHE[w_stem] = float(mean_t)
    return float(mean_t)


def climate_bucket(scen: Path | str) -> str:
    """Phân loại khí hậu thật theo OAT trung bình 30 ngày: 'cold' (<15C), 'hot' (>=25C), 'mild'."""
    mean_c = weather_mean_temp_c(Path(scen).name)
    if mean_c < 15.0:
        return "cold"
    if mean_c >= 25.0:
        return "hot"
    return "mild"


def scenario_dir(building: str, weather: str) -> Path:
    """Thư mục kịch bản (building x weather); tự sinh nếu chưa có (sửa '\\' của Windows trong gin)."""
    shipped = SHIPPED_DIR / building / weather
    if (shipped / "config.gin").exists():
        return shipped
    target = GEN_SCEN_DIR / building / weather
    if not (target / "config.gin").exists():
        from smart_buildings.smart_control.utils.scenario_generator import (
            generate_scenario_from_config,
            load_scenario_from_parts,
        )

        GEN_SCEN_DIR.mkdir(parents=True, exist_ok=True)
        b_yaml = BUILDING_DIR / f"{building}.yaml"
        if not b_yaml.exists():
            b_yaml = GEN_BLDG_DIR / f"{building}.yaml"
        cfg = load_scenario_from_parts(
            b_yaml.as_posix(),
            (WEATHER_DIR / f"{weather}.yaml").as_posix(),
            output_base_dir=GEN_SCEN_DIR.as_posix(),
        )
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            generate_scenario_from_config(cfg)
        gin_f = target / "config.gin"
        gin_f.write_text(gin_f.read_text(encoding="utf-8").replace("\\", "/"), encoding="utf-8")
    return target


def ensure_generated_buildings(n_total: int, start_seed: int = GEN_START_SEED) -> list[str]:
    """Sinh `n_total` tòa nhà bằng đúng generator của BTC (bỏ seed có phòng < 20 m2)."""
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
        from smart_buildings import run_floor_generator as rfg
        from smart_buildings.smart_control.utils.scenario_generator import (
            check_zone_floor_areas,
            scenario_config_from_dict,
        )

        GEN_BLDG_DIR.mkdir(parents=True, exist_ok=True)
        seeds = list(range(start_seed, start_seed + 3 * n_total + 6))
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


def _minneapolis_for(building: str) -> str:
    """building_train_{1,2,4,5,7,8} -> minneapolis_{1..6} (giữ đúng quy ước của v4.1)."""
    shipped = sorted(p.stem for p in BUILDING_DIR.glob("building_train_*.yaml"))
    return f"minneapolis_{shipped.index(building) + 1}"


def _shipped_pairs(building: str) -> list[tuple[str, str]]:
    pairs = [(building, d.name) for d in sorted((SHIPPED_DIR / building).iterdir()) if (d / "config.gin").exists()]
    pairs.append((building, _minneapolis_for(building)))
    return pairs


def _gen_train_weathers(i: int) -> list[str]:
    """Tòa nhà sinh mới thứ i: 5 thành phố (bỏ 1 thành phố luân phiên), dải thời tiết xoay vòng."""
    out = []
    for j, city in enumerate(CITIES):
        if j == i % len(CITIES):
            continue
        strips = TRAIN_STRIPS[city]
        out.append(f"{city}_{strips[(i + j) % len(strips)]}")  # mỗi thành phố: 6 tòa nhà dùng 6 dải khác nhau
    return out


def build_split(use_generated: bool = True) -> dict[str, list[Path]]:
    """Trả về {"train": [...], "val": [...], "test": [...]} (đường dẫn thư mục kịch bản)."""
    train_pairs: list[tuple[str, str]] = []
    for b in SHIPPED_TRAIN_BUILDINGS:
        train_pairs.extend(_shipped_pairs(b))
    val_pairs = _shipped_pairs(VAL_SHIPPED_BUILDING)
    val_pairs.sort(key=lambda p: CITIES.index(p[1].split("_")[0]))
    test_pairs: list[tuple[str, str]] = []

    if use_generated:
        gen = ensure_generated_buildings(N_GEN_TRAIN + N_GEN_VAL + N_GEN_TEST)
        g_train = gen[:N_GEN_TRAIN]
        g_val = gen[N_GEN_TRAIN : N_GEN_TRAIN + N_GEN_VAL]
        g_test = gen[N_GEN_TRAIN + N_GEN_VAL :]
        for i, b in enumerate(g_train):
            train_pairs.extend((b, w) for w in _gen_train_weathers(i))
        for b, w in zip(g_val, VAL_GEN_WEATHERS):
            val_pairs.append((b, w))
        n_core = len(val_pairs)  # 8 kịch bản như phiên 1 (so sánh được với log cũ)
        for b, w in zip(g_val, VAL_GEN_EXTREME):
            val_pairs.append((b, w))
        for k, b in enumerate(g_test):
            test_pairs.extend((b, f"{c}_{TEST_STRIPS[c][k % 2]}") for c in CITIES)
    else:
        n_core = len(val_pairs)

    return {
        "train": [scenario_dir(b, w) for b, w in train_pairs],
        "val": [scenario_dir(b, w) for b, w in val_pairs],
        "val_core_n": n_core,  # type: ignore[dict-item]
        # Test được sinh lười (eval_test.py gọi scenario_dir) để train không tốn thời gian
        "test_pairs": test_pairs,  # type: ignore[dict-item]
    }


def short_key(scen: Path | str) -> str:
    """'.../building_train_8/fairbanks_8' -> 'b8/fairbanks_8'; '.../building_0503/phoenix_6' -> 'g0503/phoenix_6'."""
    p = Path(scen)
    b = p.parent.name
    if b.startswith("building_train_"):
        tag = "b" + b.split("_")[-1]
    elif b.startswith("building_"):
        tag = "g" + b.split("_")[-1]
    else:
        tag = b
    return f"{tag}/{p.name}"


def is_cold(scen: Path | str) -> bool:
    return weather_mean_temp_c(Path(scen).name) < 15.0


CALIB12_PAIRS: list[tuple[str, str]] = [
    # Rét sâu (< -10C): 2/12
    ("building_0511", "fairbanks_1"),   # -21.4C (tường thoát nhiệt cao ext_k=0.37)
    ("building_0510", "fairbanks_8"),   # -10.6C (tòa 3 tầng lớn)
    # Lạnh vừa (-5..+10C): 2/12
    ("building_0511", "denver_1"),      # -0.9C (dải Test ẩn)
    ("building_0509", "denver_2"),      # +5.0C
    # Ôn hòa (+10..+24C): 3/12
    ("building_0513", "fairbanks_4"),   # +12.5C
    ("building_0509", "denver_4"),      # +18.6C (dải Test ẩn)
    ("building_0513", "phoenix_7"),     # +23.3C (dải Test ẩn)
    # Nóng / Nhiệt đới (+25..+30C): 3/12
    ("building_0510", "atlanta_5"),     # +27.0C (tòa 3 tầng lớn)
    ("building_0511", "singapore_4"),   # +28.7C
    ("building_0513", "singapore_5"),   # +28.4C (dải Test ẩn)
    # Nóng cực đoan (> +33C): 2/12
    ("building_0510", "phoenix_4"),     # +34.4C (tòa 3 tầng lớn)
    ("building_0511", "phoenix_5"),     # +36.8C
]

KNOWN_LB_SCORES: dict[str, float] = {
    "TeamV1": 0.05902,
    "residual_gnn.pt": 0.05735,
    "v4_iter405.pt": 0.05328,
    "v2_05116.pt": 0.05116,
}


def calib12_scenarios() -> list[Path]:
    """Bộ kiểm định 12 kịch bản held-out cân bằng 5 tầng khí hậu sát phân bố LB thật."""
    ensure_generated_buildings(N_GEN_TRAIN + N_GEN_VAL + N_GEN_TEST)
    return [scenario_dir(b, w) for b, w in CALIB12_PAIRS]


def _avg_ranks(vals) -> "np.ndarray":
    import numpy as np

    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(len(vals), dtype=np.float64)
    i = 0
    while i < len(vals):
        j = i + 1
        while j < len(vals) and vals[order[j]] == vals[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def lb_correlation_lines(mean_by_label: Mapping[str, float]) -> list[str]:
    """Tính Spearman/Pearson giữa CV trung bình và các mốc LB Kaggle thật (khi >= 3 mốc)."""
    import numpy as np

    matched: list[tuple[str, float, float]] = []
    for lab, cv_val in mean_by_label.items():
        key = lab if lab in KNOWN_LB_SCORES else Path(lab).name
        if key in KNOWN_LB_SCORES:
            matched.append((lab, float(cv_val), KNOWN_LB_SCORES[key]))
    if len(matched) < 3:
        return []
    cv_arr = np.array([m[1] for m in matched], dtype=np.float64)
    lb_arr = np.array([m[2] for m in matched], dtype=np.float64)
    if np.std(cv_arr) < 1e-12 or np.std(lb_arr) < 1e-12:
        return []
    pearson = float(np.corrcoef(cv_arr, lb_arr)[0, 1])
    spearman = float(np.corrcoef(_avg_ranks(cv_arr), _avg_ranks(lb_arr))[0, 1])
    pairs_str = ", ".join(f"{name}: CV={cv:.5f}/LB={lb:.5f}" for name, cv, lb in matched)
    return [
        f"\n=== ĐỐI CHIẾU THƯỚC ĐO VỚI KAGGLE LB THẬT ({len(matched)} mốc) ===",
        f"  {pairs_str}",
        f"  Tương quan CV vs LB: Spearman = {spearman:+.4f} | Pearson = {pearson:+.4f}",
    ]

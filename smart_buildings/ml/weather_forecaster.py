"""Bộ dự báo xu hướng nhiệt độ ngoài trời OAT (+1h, +3h, +6h, +12h) không rò rỉ dữ liệu.

Chỉ huấn luyện thuần túy trên **26 dải thời tiết tập Train** (`TRAIN_WEATHER_STRIPS`), tách biệt
tuyệt đối 100% với **10 dải Validation** (`VAL_WEATHER_STRIPS`) và **12 dải Test** (`TEST_WEATHER_STRIPS`)
trong `scenario_split.py`. Mạng `1D-CNN + MLP` gọn nhẹ (~30 KB) suy luận `< 1 ms/bước` trên CPU.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml

from smart_buildings.ml.scenario_split import CITIES, TEST_STRIPS, WEATHER_DIR

HORIZONS_H: tuple[int, ...] = (1, 3, 6, 12)
DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "weather_forecaster.pt"

VAL_WEATHER_STRIPS: frozenset[str] = frozenset(
    {
        "atlanta_1",
        "denver_6",
        "fairbanks_1",
        "fairbanks_5",
        "fairbanks_8",
        "minneapolis_6",
        "phoenix_4",
        "phoenix_5",
        "phoenix_6",
        "singapore_7",
    }
)
TEST_WEATHER_STRIPS: frozenset[str] = frozenset(
    f"{city}_{strip}" for city in CITIES for strip in TEST_STRIPS[city]
)


def get_weather_split() -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Trả về `(train_strips, val_strips, test_strips)` rời nhau hoàn toàn (26 / 10 / 12)."""
    all_strips = {p.stem for p in WEATHER_DIR.glob("*.yaml")}
    val = tuple(sorted(VAL_WEATHER_STRIPS))
    test = tuple(sorted(TEST_WEATHER_STRIPS))
    train = tuple(sorted(all_strips - VAL_WEATHER_STRIPS - TEST_WEATHER_STRIPS))
    assert VAL_WEATHER_STRIPS.isdisjoint(TEST_WEATHER_STRIPS), "Val & Test bị chồng lấn!"
    assert set(train).isdisjoint(VAL_WEATHER_STRIPS), "Train & Val bị rò rỉ!"
    assert set(train).isdisjoint(TEST_WEATHER_STRIPS), "Train & Test bị rò rỉ!"
    return train, val, test


def _load_strip_hourly_series(strip_name: str) -> tuple[np.ndarray, float]:
    """Đọc 720 điểm nhiệt độ theo giờ (K) và giờ bắt đầu của một dải thời tiết 30 ngày."""
    y_path = WEATHER_DIR / f"{strip_name}.yaml"
    cfg = yaml.safe_load(y_path.read_text(encoding="utf-8")) or {}
    csv_path = (WEATHER_DIR / str(cfg["weather_csv"])).resolve()

    pts: list[tuple[str, float]] = []
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        t_col = next((c for c in cols if "temp" in c.lower()), cols[1])
        ts_col = next((c for c in cols if "time" in c.lower() or "date" in c.lower()), cols[0])
        for row in reader:
            pts.append((row[ts_col], float(row[t_col])))

    sd = str(cfg.get("start_timestamp", ""))
    key = sd[:10].replace("-", "") + "-" + sd[11:16].replace(":", "")
    start_hour = float(int(sd[11:13])) if len(sd) >= 13 else 6.0
    idx0 = 0
    if len(key) >= 11:
        for i, (ts_s, _) in enumerate(pts):
            if ts_s.startswith(key[:11]):
                idx0 = i
                break

    n_pts = len(pts)
    arr = np.empty(720, dtype=np.float32)
    for j in range(720):
        t_val = pts[(idx0 + j) % n_pts][1]
        arr[j] = float(t_val + 273.15 if t_val < 150.0 else t_val)
    return arr, start_hour


def _build_weather_dataset(strips: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Tạo tập mẫu trượt `(X (N, 29), Y (N, 4))` từ danh sách dải thời tiết hợp lệ."""
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    max_h = max(HORIZONS_H)
    for strip in strips:
        temps_k, start_hour = _load_strip_hourly_series(strip)
        for t in range(24, len(temps_k) - max_h):
            oat_now = float(temps_k[t])
            # Lags theo thứ tự thời gian từ -24h .. -1h
            lags = (temps_k[t - 24 : t] - oat_now) / 10.0
            level = (oat_now - 290.0) / 20.0
            hod = (start_hour + t) % 24.0
            ang1 = 2.0 * np.pi * hod / 24.0
            ang2 = 2.0 * ang1
            harm = np.array([np.sin(ang1), np.cos(ang1), np.sin(ang2), np.cos(ang2)], dtype=np.float32)
            x = np.concatenate([lags, np.array([level], dtype=np.float32), harm], axis=0)
            y = np.array([(float(temps_k[t + h]) - oat_now) / 10.0 for h in HORIZONS_H], dtype=np.float32)
            xs.append(x)
            ys.append(y)
    return np.stack(xs, axis=0), np.stack(ys, axis=0)


class OATForecasterNet(nn.Module):
    """Mạng 1D-CNN + MLP dự báo biến thiên OAT tại các mốc [+1h, +3h, +6h, +12h]."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(16, 16, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.head = nn.Sequential(
            nn.Linear(72, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, len(HORIZONS_H)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lags = x[:, :24].unsqueeze(1)  # (B, 1, 24), thứ tự -24h .. -1h
        c_feat = self.conv(lags).flatten(1)  # (B, 64)
        recent = torch.stack([-lags[:, 0, -3], -lags[:, 0, -6], -lags[:, 0, 0]], dim=-1)
        ctx = torch.cat([x[:, 24:29], recent], dim=-1)  # (B, 8)
        return self.head(torch.cat([c_feat, ctx], dim=-1))


class OnlineWeatherForecaster:
    """Bộ đệm vòng 24 giờ (289 bước x 5 phút) chạy suy luận xu hướng OAT offline."""

    def __init__(self, weights_path: Path | str | None = None, state_dict: dict[str, Any] | None = None) -> None:
        self.model: OATForecasterNet | None = None
        if state_dict is not None:
            net = OATForecasterNet()
            net.load_state_dict(state_dict, strict=True)
            net.eval()
            self.model = net
        else:
            cand = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
            if cand.is_file():
                payload = torch.load(cand, map_location="cpu", weights_only=True)
                sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
                net = OATForecasterNet()
                net.load_state_dict(sd, strict=True)
                net.eval()
                self.model = net
        self.reset()

    def reset(self) -> None:
        self._oat_ring: deque[float] = deque(maxlen=289)
        self._last_pred_k = np.zeros(len(HORIZONS_H), dtype=np.float32)

    def get_state(self) -> dict[str, Any]:
        return {
            "oat_ring": list(self._oat_ring),
            "last_pred_k": self._last_pred_k.copy(),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        self._oat_ring = deque(state.get("oat_ring", []), maxlen=289)
        self._last_pred_k = np.array(
            state.get("last_pred_k", np.zeros(len(HORIZONS_H), dtype=np.float32)), dtype=np.float32
        ).copy()

    def _build_feature_vec(self, oat_k: float, hod_float: float) -> np.ndarray:
        n_hist = len(self._oat_ring)
        lags = np.empty(24, dtype=np.float32)
        for i in range(24):
            hours_back = 24 - i
            offset = 12 * hours_back
            idx = max(0, n_hist - 1 - offset)
            lags[i] = (float(self._oat_ring[idx]) - float(oat_k)) / 10.0

        level = (float(oat_k) - 290.0) / 20.0
        ang1 = 2.0 * np.pi * float(hod_float) / 24.0
        ang2 = 2.0 * ang1
        x = np.empty(29, dtype=np.float32)
        x[:24] = lags
        x[24] = level
        x[25] = np.sin(ang1)
        x[26] = np.cos(ang1)
        x[27] = np.sin(ang2)
        x[28] = np.cos(ang2)
        return x

    def update_and_predict(self, oat_k: float, hod_float: float) -> np.ndarray:
        """Cập nhật OAT hiện tại và trả về vector `(4,)` ΔOAT dự báo (K) tại [+1h, +3h, +6h, +12h]."""
        self._oat_ring.append(float(oat_k))
        if self.model is None:
            self._last_pred_k[:] = 0.0
            return self._last_pred_k.copy()

        x_np = self._build_feature_vec(oat_k, hod_float)
        with torch.inference_mode():
            pred = self.model(torch.from_numpy(x_np).unsqueeze(0)).squeeze(0).numpy()
        self._last_pred_k = np.clip(pred * 10.0, -25.0, 25.0).astype(np.float32)
        return self._last_pred_k.copy()


def train_weather_forecaster(
    save_path: Path = DEFAULT_WEIGHTS_PATH,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Huấn luyện `OATForecasterNet` thuần túy trên 26 dải thời tiết Train và kiểm định held-out trên 10 dải Val."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_strips, val_strips, test_strips = get_weather_split()
    x_tr, y_tr = _build_weather_dataset(train_strips)
    x_va, y_va = _build_weather_dataset(val_strips)

    net = OATForecasterNet()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    loss_fn = nn.L1Loss()

    x_tr_t = torch.from_numpy(x_tr)
    y_tr_t = torch.from_numpy(y_tr)
    x_va_t = torch.from_numpy(x_va)
    y_va_t = torch.from_numpy(y_va)

    n_tr = x_tr_t.size(0)
    best_val = float("inf")
    best_sd: dict[str, torch.Tensor] = {k: v.clone() for k, v in net.state_dict().items()}

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_tr)
        for st in range(0, n_tr, batch_size):
            idx = perm[st : st + batch_size]
            pred = net(x_tr_t[idx])
            loss = loss_fn(pred, y_tr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        net.eval()
        with torch.inference_mode():
            va_loss = float(loss_fn(net(x_va_t), y_va_t).item())
        if va_loss < best_val:
            best_val = va_loss
            best_sd = {k: v.clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_sd)
    net.eval()
    with torch.inference_mode():
        tr_err_c = np.abs((net(x_tr_t) - y_tr_t).numpy()) * 10.0
        va_err_c = np.abs((net(x_va_t) - y_va_t).numpy()) * 10.0
    persist_tr_c = np.abs(y_tr) * 10.0
    persist_va_c = np.abs(y_va) * 10.0

    tr_mae_per_h = [float(x) for x in tr_err_c.mean(axis=0)]
    va_mae_per_h = [float(x) for x in va_err_c.mean(axis=0)]
    per_tr_per_h = [float(x) for x in persist_tr_c.mean(axis=0)]
    per_va_per_h = [float(x) for x in persist_va_c.mean(axis=0)]

    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": best_sd,
        "horizons": list(HORIZONS_H),
        "train_strips": list(train_strips),
        "val_strips": list(val_strips),
        "test_strips_excluded": list(test_strips),
        "train_samples": int(n_tr),
        "val_samples": int(x_va_t.size(0)),
        "train_mae_c": tr_mae_per_h,
        "val_mae_c": va_mae_per_h,
        "persist_val_mae_c": per_va_per_h,
    }
    torch.save(payload, save_path)

    # Benchmark CPU latency
    forecaster = OnlineWeatherForecaster(weights_path=save_path)
    t0 = time.perf_counter()
    for s in range(500):
        forecaster.update_and_predict(290.0 + 3.0 * np.sin(s * 0.05), (s / 12.0) % 24.0)
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / 500.0

    print(
        f"WeatherForecaster Trained (no leakage): {len(train_strips)} train strips ({n_tr} wins) | "
        f"{len(val_strips)} held-out val strips ({x_va_t.size(0)} wins) | {len(test_strips)} test excluded"
    )
    for idx, h in enumerate(HORIZONS_H):
        print(
            f"  +{h:2d}h | Train MAE={tr_mae_per_h[idx]:.2f}C (Persist={per_tr_per_h[idx]:.2f}C) | "
            f"HeldOut-Val MAE={va_mae_per_h[idx]:.2f}C (Persist={per_va_per_h[idx]:.2f}C)"
        )
    print(f"Saved: {save_path} ({save_path.stat().st_size / 1024:.1f} KB) | CPU latency={ms_per_step:.3f} ms/step")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train leak-free OAT WeatherForecaster")
    parser.add_argument("--train", action="store_true", help="Train on 26 train strips and evaluate on 10 held-out val strips")
    parser.add_argument("--save-path", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()
    if args.train:
        train_weather_forecaster(save_path=args.save_path, epochs=args.epochs)
    else:
        tr, va, te = get_weather_split()
        print(f"Weather split OK: train={len(tr)}, val={len(va)}, test={len(te)}")

"""Bộ điều khiển NỀN cho model residual (TeamV1 hoặc TeamV2) + lưu/khôi phục trạng thái nội bộ.

Model GNN chỉ học phần chỉnh thêm quanh hành động của bộ điều khiển nền, nên nền phải giống hệt
nhau lúc train, lúc chấm và lúc nộp. Tên nền được lưu trong checkpoint (`base_policy`), kèm bộ
tham số TeamV2 đã dùng (`v2_params`), để các nơi nạp checkpoint tự dựng lại đúng nền.
Checkpoint cũ (trước v4.5) không có trường này -> mặc định là TeamV1.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from smart_buildings.baselines.team_v1 import TeamV1Policy
from smart_buildings.baselines.team_v2 import TeamV2Params, TeamV2Policy

BASE_CHOICES = ("team_v2", "team_v1")
LEGACY_BASE = "team_v1"  # checkpoint không ghi base_policy -> đã train trên TeamV1

_ALIASES = {
    "team_v1": "team_v1", "teamv1": "team_v1", "v1": "team_v1",
    "team_v2": "team_v2", "teamv2": "team_v2", "v2": "team_v2",
}

# Thuộc tính thay đổi theo từng bước của mỗi nền (để "nhìn trước" 1 bước mà không làm lệch trạng thái)
_STATE_ATTRS = {
    "team_v1": ("pid_state", "_water_integral", "_last_efforts"),
    "team_v2": (
        "_ahu_active", "_pre_woke", "_ahu_mode", "_seen_occ_today",
        "_cmode_no_occ_steps", "_was_cmode", "_min_occ_seen", "_last_dow",
    ),
}


def normalize_base_name(name: str | None) -> str:
    key = str(name if name else LEGACY_BASE).strip().lower().replace("-", "_")
    if key not in _ALIASES:
        raise ValueError(f"Bộ điều khiển nền không hợp lệ: {name!r} (chọn {', '.join(BASE_CHOICES)})")
    return _ALIASES[key]


def base_label(name: str) -> str:
    """'team_v2' -> 'TeamV2' (dùng trong log)."""
    return {"team_v1": "TeamV1", "team_v2": "TeamV2"}[normalize_base_name(name)]


def load_v2_params(path: str | Path | None) -> dict[str, Any] | None:
    """Đọc file JSON tham số TeamV2 (bỏ khóa lạ); None = tham số mặc định."""
    if not path:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return TeamV2Params.from_dict(data).to_dict()


def make_base_policy(
    name: str | None,
    building_meta_data: dict[str, Any],
    action_spec: Any,
    v2_params: dict[str, Any] | None = None,
) -> Any:
    base = normalize_base_name(name)
    if base == "team_v2":
        return TeamV2Policy(building_meta_data, action_spec, params=v2_params)
    return TeamV1Policy(building_meta_data, action_spec)


def snapshot_base_state(policy: Any) -> dict[str, Any]:
    keys = _STATE_ATTRS.get(getattr(policy, "name", ""), ())
    return {k: copy.deepcopy(getattr(policy, k)) for k in keys if hasattr(policy, k)}


def restore_base_state(policy: Any, snap: dict[str, Any]) -> None:
    for k, v in snap.items():
        setattr(policy, k, v)


def peek_base_action(policy: Any, obs: Any) -> dict[str, Any]:
    """Hành động của nền cho `obs` mà KHÔNG làm thay đổi trạng thái nội bộ của nền."""
    snap = snapshot_base_state(policy)
    try:
        return policy.get_action(obs)
    finally:
        restore_base_state(policy, snap)

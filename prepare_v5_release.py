"""Prepare holdout and offline inference notebooks without rebuilding the old ZIP."""

import hashlib
import json
from pathlib import Path

from package_kaggle import ROOT, DEST, build_holdout_notebook, cell


EXPECTED_ADAPTIVE = "661e853e096f886bad2644793f5381094d458f71ad3f204621a26e15e859d92b"


def build_offline_notebook(smoke_only=False):
    policy_path = ROOT / "training_runs/zone_v5_round/policies/adaptive/submission_policy.py"
    policy = policy_path.read_bytes()
    if hashlib.sha256(policy).hexdigest() != EXPECTED_ADAPTIVE:
        raise ValueError("Adaptive source differs from the candidate validated at 0.01687356223974362")
    title = "Kiểm tra gateway Adaptive — Internet OFF" if smoke_only else "Submission V5 Adaptive — Internet OFF"
    intro = f"""
        # {title}

        Đính kèm **Dataset chính thức của cuộc thi**, chọn CPU và **Internet OFF**.
        Không cần smartbuildingdata, checkpoint, uv hoặc pip. Source inference
        giữ nguyên SHA-256 {EXPECTED_ADAPTIVE} của bản đã đạt validation 0,016874.

        Save & Run All thường kiểm tra gateway trên dữ liệu công khai, 48 bước
        mỗi scenario để tránh chạy draft nhiều giờ. Điểm draft này không dùng
        so sánh chất lượng policy. Khi Kaggle chấm thật, bản submission dùng
        server.run() và gateway chính thức chạy toàn bộ các episode test ẩn.
        Dùng SUBMIT_V5_ADAPTIVE.ipynb để nộp bài sau khi kiểm tra holdout và gateway.
        Gateway release 2: cả hai file đều khởi động server khi chấm thật;
        không còn chốt smoke-only gây lỗi nếu người dùng chọn nhầm file.
        Notebook không tự gửi submission.
    """
    bootstrap = (ROOT / "adaptive_gateway_bootstrap.py").read_text(encoding="utf-8")
    bootstrap += "\nsdk, COMPETITION_ROOT = load_official_sdk()\nprint('Official competition SDK loaded; no online installation.')\n"
    entry = (ROOT / "adaptive_gateway_entry.py").read_text(encoding="utf-8")
    entry += ("\nclass MyPolicy(sdk.Policy):\n"
              "    def __init__(self, building_meta_data, action_spec):\n"
              "        super().__init__(building_meta_data, action_spec)\n"
              "        self.controller = TransferPolicy(building_meta_data, action_spec)\n\n"
              "    def get_action(self, obs):\n"
              "        return self.controller.get_action(obs)\n")
    entry += (f"\nrun_offline_gateway(TransferPolicy, sdk, COMPETITION_ROOT, {EXPECTED_ADAPTIVE!r}, "
              f"smoke_only={smoke_only!r}, local_steps=48, policy_class=MyPolicy)\n")
    controller = cell("code", policy.decode("utf-8"))
    controller["source"] = policy.decode("utf-8").splitlines(keepends=True)
    return {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         "gateway_release": 2,
                         "selected_policy_source_sha256": EXPECTED_ADAPTIVE},
            "cells": [cell("markdown", intro), cell("code", bootstrap), controller, cell("code", entry)]}


def build():
    DEST.mkdir(parents=True, exist_ok=True)
    archive = DEST / "smart_buildings_kaggle_bundle.zip"
    original_archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    outputs = {
        "HOLDOUT_V5_ADAPTIVE_KAGGLE.ipynb": build_holdout_notebook(),
        "GATEWAY_SMOKE_ADAPTIVE.ipynb": build_offline_notebook(True),
        "SUBMIT_V5_ADAPTIVE.ipynb": build_offline_notebook(False),
        "SUBMIT_V5_ADAPTIVE_FIXED.ipynb": build_offline_notebook(False),
    }
    for name, notebook in outputs.items():
        for index, item in enumerate(notebook["cells"]):
            if item["cell_type"] == "code":
                compile("".join(item["source"]), f"{name}:cell{index}", "exec")
        (DEST / name).write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (DEST / "HUONG_DAN_KAGGLE.md").write_bytes((ROOT / "README_kaggle_run.md").read_bytes())
    assert original_archive_sha == hashlib.sha256(archive.read_bytes()).hexdigest()
    record = {"policy_source_sha256": EXPECTED_ADAPTIVE, "data_bundle_unchanged": True,
              "gateway_release": 2, "smoke_alias_serves_competition_reruns": True,
              "holdout_workers": "auto", "max_workers": 4, "startup_reserve_gib_per_worker": 6,
              "data_bundle_sha256": original_archive_sha,
              "files": {name: hashlib.sha256((DEST / name).read_bytes()).hexdigest() for name in outputs},
              "full_holdout_executed": False, "real_gateway_smoke_executed": False, "kaggle_submitted": False}
    (DEST / "v5_release.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    build()

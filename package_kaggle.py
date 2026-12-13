"""Build a whitelisted, credential-free Kaggle evaluation bundle."""

import argparse
import hashlib
import json
from pathlib import Path
import textwrap
import tomllib
import zipfile


ROOT = Path(__file__).resolve().parent
DEST = ROOT / "dist/kaggle"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def cell(kind, source):
    value = {"cell_type": kind, "id": sha((kind + source).encode())[:12], "metadata": {},
             "source": textwrap.dedent(source).strip().splitlines(keepends=True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    return value


def build_notebook(phase="smoke", workers=1, min_validation_completed=0):
    bootstrap = (ROOT / "kaggle_bootstrap.py").read_text(encoding="utf-8")
    setup = bootstrap + "\n\n" + (ROOT / "kaggle_setup.py").read_text(encoding="utf-8")
    cells = [cell("markdown", """
        # Smart Buildings: Fast và V5 trên Kaggle

        Notebook đánh giá, không tự submit bài thi. CPU; bắt đầu với 1 worker.
        Bật Internet để cài các dependency đã ghim trong môi trường Python riêng.
        Đính kèm Dataset chứa `smart_buildings_kaggle_bundle.zip`.

        Lần đầu để `PHASE = "smoke"`. Sau đó đính kèm checkpoint từ output phiên
        đã lưu, đổi thành `"validation"` và chạy phiên tiếp theo.
        Xem `README_kaggle_run.md` trong gói để biết cách lưu và tiếp tục.
    """), cell("code", bootstrap + '\nWORKING = Path("/kaggle/working")\nINPUT = Path("/kaggle/input")\nROOT = prepare_project(WORKING, INPUT)\n'), cell("code", f'''
        # Chế độ chạy và kiểm tra checkpoint trước khi đánh giá.
        PHASE = {phase!r}               # smoke | validation | holdout_v4
        WORKERS = {workers!r}           # holdout hỗ trợ "auto"; dự phòng 6 GiB/worker
        MAX_MINUTES = 420               # tối đa 7 giờ đánh giá trong mỗi phiên
        WITH_PHYSICAL = False           # True: thêm V4 Physical vào smoke + validation
        AUTO_RESTORE = True
        CHECKPOINT_INPUT = None         # hoặc đường dẫn cụ thể trong /kaggle/input
        CHECKPOINT_OUTPUT = WORKING / "sb_v5_checkpoint.zip"
        MIN_VALIDATION_COMPLETED = {min_validation_completed}
    '''), cell("code", setup), cell("code", (ROOT / "kaggle_run_cell.py").read_text(encoding="utf-8")), cell("code", '''
        from IPython.display import display, FileLink

        status = json.loads((ROOT / "training_runs/kaggle_v5/status.json").read_text())
        print("Trạng thái:", status.get("state"), "| phase:", status.get("phase"))
        report_path = ROOT / "training_runs/kaggle_v5" / PHASE / "comparison.json"
        if report_path.exists():
            report = json.loads(report_path.read_text())
            for row in report["ranking"]:
                print(f"{row['policy']:<30} score={row['score']:.8f}  fallbacks={row['fallbacks']}")
            if report.get("smoke_test"):
                print("Smoke chỉ kiểm tra khả năng chạy; chưa dùng điểm này để chọn mô hình.")
        else:
            print("Chưa đủ episode để xếp hạng. Lưu checkpoint và tiếp tục ở phiên sau.")
        os.chdir(WORKING)
        display(FileLink(CHECKPOINT_OUTPUT.name))
        print("Lưu phiên notebook và tải sb_v5_checkpoint.zip trong Output trước khi kết thúc phiên.")
    ''')]
    if phase == "validation" and min_validation_completed:
        cells[0] = cell("markdown", f"""
            # Tiếp tục validation từ checkpoint

            Đã cấu hình validation, {workers} worker, tối đa 7 giờ mỗi phiên.
            Đính kèm `smartbuildingdata` đã dùng trước đây và phiên bản mới nhất
            của `sbv5checkpoint` chứa ít nhất {min_validation_completed}/45 episode validation.
            ZIP có tên `(1)` hoặc checkpoint đã được Dataset giải nén đều được hỗ trợ.

            Bật Internet, chọn CPU, rồi Save Version → Save & Run All.
            Notebook khôi phục kết quả đã hoàn tất và chạy các episode còn thiếu.
            Nếu checkpoint chưa đủ {min_validation_completed} episode, notebook dừng trước mô phỏng.
            Giữ nguyên Dataset gói mã cũ để checkpoint khớp; chỉ nhập notebook này.
        """)
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                        "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def write_notebooks():
    """Refresh importable notebooks without changing any frozen data ZIP."""
    DEST.mkdir(parents=True, exist_ok=True)
    for filename, notebook in (("RUN_ON_KAGGLE.ipynb", build_notebook()),
                               ("RESUME_VALIDATION_KAGGLE.ipynb", build_notebook("validation", 2, 17))):
        (DEST / filename).write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    setup = "".join(build_notebook()["cells"][3]["source"]) + "\n"
    (DEST / "KAGGLE_SETUP_PY312.py").write_text(setup, encoding="utf-8")
    (DEST / "KAGGLE_RUN_CELL4.py").write_bytes((ROOT / "kaggle_run_cell.py").read_bytes())
    (DEST / "HUONG_DAN_KAGGLE.md").write_bytes((ROOT / "README_kaggle_run.md").read_bytes())


def build_holdout_notebook():
    notebook = build_notebook("holdout_v5", "auto", 45)
    notebook["cells"][0] = cell("markdown", """
        # Holdout: Adaptive đã chọn so với Fast

        Đính kèm `smartbuildingdata` cũ và `sbv5checkpoint` bản **45/45 validation**
        (file đã tải về tên `sb_v5_checkpoint (2).zip`). Bật Internet, chọn CPU,
        Save Version → Save & Run All. Không cần sửa các cell.

        Chạy đúng 20 episode: hai policy × 10 scenario holdout × 8.640 bước.
        WORKERS="auto" dùng tối đa 4 worker, giới hạn theo CPU thực tế và RAM
        khả dụng (dự phòng 6 GiB/worker). Mỗi worker dùng một luồng BLAS.
        Dùng lại validation để xác nhận bản đã chọn, không chạy lại 45 episode đó.
        Adaptive được giữ nguyên; không tự tối ưu hay chọn biến thể theo holdout.
        Các cửa sổ thời tiết holdout này từng được dùng trước đây.

        Khi hết 7 giờ, lưu `sb_v5_holdout_checkpoint.zip` và tiếp tục từ bản mới nhất.
        Notebook này dùng đánh giá phát triển; submission offline là file riêng.
    """)
    config = "".join(notebook["cells"][2]["source"])
    config += '\nRUNNER_SCRIPT = "run_v5_holdout.py"\nCHECKPOINT_OUTPUT = WORKING / "sb_v5_holdout_checkpoint.zip"\n'
    notebook["cells"][2] = cell("code", config)
    source = (ROOT / "run_v5_holdout.py").read_bytes()
    overlay = ("\n# Add the sealed holdout driver without changing the existing data package.\n"
               f"_driver_bytes = {source!r}\n"
               f"assert hashlib.sha256(_driver_bytes).hexdigest() == {sha(source)!r}\n"
               "_driver_path = ROOT / 'run_v5_holdout.py'\n"
               "if _driver_path.exists() and _driver_path.read_bytes() != _driver_bytes:\n"
               "    raise RuntimeError('Existing holdout driver differs; preserve this experiment first')\n"
               "if not _driver_path.exists():\n"
               "    _driver_path.write_bytes(_driver_bytes)\n")
    notebook["cells"][3] = cell("code", "".join(notebook["cells"][3]["source"]) + overlay)
    return notebook


def build():
    from smart_buildings.policy_artifact import file_hash, read_policy_artifact
    from smart_buildings.run_experiment import verify_manifest
    from run_kaggle_experiments import POLICIES
    suite_path = ROOT / "training_runs/public30_round/manifest.json"
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    verify_manifest(suite)
    paths = set(suite["input_hashes"])
    paths.add(suite_path.relative_to(ROOT).as_posix())
    for p in (ROOT / "smart_buildings").rglob("*.py"):
        if not (p.name.startswith("test_") or p.name.endswith("_test.py") or p.name == "test_utils.py"):
            paths.add(p.relative_to(ROOT).as_posix())
    paths.update(("pyproject.toml", "uv.lock", "LICENSE", "run_mpc_v4.py", "run_zone_v5.py",
                  "run_kaggle_experiments.py", "kaggle_bootstrap.py", "kaggle_setup.py", "kaggle_run_cell.py", "README_kaggle_run.md"))
    for name in POLICIES.values():
        artifact = read_policy_artifact(name, ROOT)
        paths.update((name, artifact["source"], *artifact["assets"]))
        folder = (ROOT / name).parent
        for filename in ("submission_notebook.ipynb", "export.json"):
            if (folder / filename).is_file():
                paths.add((folder / filename).relative_to(ROOT).as_posix())
    contents = {}
    for name in sorted(paths):
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f"Cannot package input: {name}")
        contents[name] = path.read_bytes()
    dependencies = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    contents["kaggle_requirements.txt"] = ("# Exact simulator dependency pins from pyproject.toml\n" + "\n".join(dependencies) + "\n").encode()
    notebook = json.dumps(build_notebook(), ensure_ascii=False, indent=2).encode("utf-8")
    contents["RUN_ON_KAGGLE.ipynb"] = notebook
    record = {"schema_version": 1, "kind": "smart-buildings-kaggle-evaluation",
              "files": {name: sha(data) for name, data in contents.items()},
              "suite_sha256": file_hash(suite_path), "policies": {name: read_policy_artifact(path, ROOT)["sha256"] for name, path in POLICIES.items()},
              "windows_completed_results_included": False, "offline_training_rollouts_included": False,
              "scenarios": {split: len(suite[split]) for split in ("train", "validation", "holdout")}}
    contents["sb_kaggle_package.json"] = json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8")
    DEST.mkdir(parents=True, exist_ok=True)
    archive = DEST / "smart_buildings_kaggle_bundle.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, data in sorted(contents.items()):
            z.writestr("smart-buildings/" + name, data)
    (DEST / "RUN_ON_KAGGLE.ipynb").write_bytes(notebook)
    (DEST / "RESUME_VALIDATION_KAGGLE.ipynb").write_text(
        json.dumps(build_notebook("validation", 2, 17), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    setup = "".join(build_notebook()["cells"][3]["source"]) + "\n"
    (DEST / "KAGGLE_SETUP_PY312.py").write_text(setup, encoding="utf-8")
    (DEST / "KAGGLE_RUN_CELL4.py").write_bytes(contents["kaggle_run_cell.py"])
    (DEST / "HUONG_DAN_KAGGLE.md").write_bytes(contents["README_kaggle_run.md"])
    metadata = {"archive": archive.name, "archive_sha256": file_hash(archive), "files": len(contents),
                "compressed_bytes": archive.stat().st_size, "uncompressed_bytes": sum(map(len, contents.values())),
                "package_manifest_sha256": sha(contents["sb_kaggle_package.json"])}
    (DEST / "build.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebooks-only", action="store_true")
    if parser.parse_args().notebooks_only:
        write_notebooks()
        print("Updated importable notebooks; frozen data bundle unchanged.")
    else:
        build()

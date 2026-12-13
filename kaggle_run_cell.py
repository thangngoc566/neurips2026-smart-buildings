"""Paste this entire file into cell 4, after setup and configuration."""

from collections import deque
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import signal
import subprocess
import time
import zipfile


def checkpoint_record(path):
    path = Path(path)
    if path.is_dir():
        path = path / "checkpoint.json"
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            if "checkpoint.json" not in archive.namelist():
                return None
            record = json.loads(archive.read("checkpoint.json"))
    else:
        record = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or record.get("schema_version") != 1 or not isinstance(record.get("files"), dict)
            or not isinstance(record.get("package_sha256"), str)):
        return None
    return record


def find_checkpoint(inputs, selected=None):
    inputs = Path(inputs)
    candidates = [Path(selected)] if selected else [*inputs.rglob("*.zip"), *inputs.rglob("checkpoint.json")]
    found = []
    for candidate in candidates:
        try:
            record = checkpoint_record(candidate)
        except (OSError, ValueError, zipfile.BadZipFile):
            if selected:
                raise
            continue
        if record is not None:
            identity = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
            found.append((candidate, record, identity))
    if selected and not found:
        raise RuntimeError("CHECKPOINT_INPUT không trỏ tới checkpoint đánh giá.")
    if len({identity for _, _, identity in found}) > 1:
        raise RuntimeError("Có nhiều checkpoint khác nhau. Đặt CHECKPOINT_INPUT thành đường dẫn bản muốn tiếp tục.")
    return found[0][:2] if found else (None, None)


def checkpoint_zip(source, working):
    """Rebuild an auto-extracted Dataset checkpoint without modifying its data."""
    source, working = Path(source), Path(working).resolve()
    if source.suffix.lower() == ".zip":
        return source
    if source.is_dir():
        source = source / "checkpoint.json"
    record = checkpoint_record(source)
    if record is None:
        raise RuntimeError(f"Checkpoint không đúng định dạng: {source}")
    base = source.parent.resolve()
    contents = {}
    for name, expected in record["files"].items():
        rel = PurePosixPath(name)
        path = (base / name).resolve()
        if (rel.is_absolute() or ".." in rel.parts or "\\" in name or ":" in name
                or not name.startswith("training_runs/kaggle_v5/")
                or not path.is_relative_to(base / "training_runs/kaggle_v5")
                or path.suffix not in (".json", ".csv", ".log")):
            raise RuntimeError(f"Đường dẫn checkpoint không hợp lệ: {name}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"File checkpoint bị thiếu/hỏng: {name}")
        contents[name] = data
    destination = working / "sb_attached_checkpoint.zip"
    pending = destination.with_suffix(".zip.tmp")
    with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("checkpoint.json", source.read_bytes())
        for name, data in contents.items():
            archive.writestr(name, data)
    pending.replace(destination)
    return destination


def show_failure(root, phase):
    folder = Path(root) / "training_runs/kaggle_v5"
    status = folder / "status.json"
    if status.is_file():
        data = json.loads(status.read_text(encoding="utf-8"))
        print("\nSTATUS:", json.dumps({key: data.get(key) for key in ("phase", "state", "error", "completed")},
                                     ensure_ascii=False, indent=2), flush=True)
    logfile = folder / (phase + "_engine.log")
    if logfile.is_file():
        print("\nLAST ENGINE LOG:", logfile, flush=True)
        with logfile.open(encoding="utf-8", errors="replace") as handle:
            print("".join(deque(handle, maxlen=60)), flush=True)


def launch_evaluation(root, working, inputs, python, phase, workers, max_minutes,
                      checkpoint_output, with_physical=False, auto_restore=True,
                      checkpoint_input=None, environment=None, min_validation_completed=0,
                      runner_script="run_kaggle_experiments.py"):
    root, working = Path(root), Path(working)
    if Path(runner_script).name != runner_script:
        raise RuntimeError("Runner must be a filename within the prepared project")
    command = [str(python), "-u", str(root / runner_script),
               "--phase", phase, "--workers", str(workers), "--max-minutes", str(max_minutes),
               "--checkpoint", str(checkpoint_output)]
    if with_physical:
        command.append("--with-physical")
    existing = list((root / "training_runs/kaggle_v5").glob("*/run.json"))
    completed = len(list((root / "training_runs/kaggle_v5/validation").glob("*/*/*/summary.json")))
    restored = False
    if auto_restore and not existing:
        source, record = find_checkpoint(inputs, checkpoint_input)
        if source:
            identity = hashlib.sha256((root / "sb_kaggle_package.json").read_bytes()).hexdigest()
            if record["package_sha256"] != identity:
                raise RuntimeError("Checkpoint thuộc gói mã khác. Giữ Dataset gói mã đã dùng khi chạy smoke; "
                                   "chỉ thay cell 4 để áp dụng sửa này.")
            if phase in ("validation", "holdout_v5"):
                smoke_files = {"training_runs/kaggle_v5/smoke/run.json",
                               "training_runs/kaggle_v5/smoke/evaluation.json"}
                if not smoke_files.issubset(record["files"]):
                    raise RuntimeError("Checkpoint này chưa có smoke hoàn tất. Lấy sb_v5_checkpoint.zip "
                                       "từ Output của phiên smoke đã complete, rồi đính kèm bằng Add Input.")
                completed = sum(name.startswith("training_runs/kaggle_v5/validation/")
                                and name.endswith("/summary.json") for name in record["files"])
                if completed < min_validation_completed:
                    raise RuntimeError(f"Checkpoint chỉ có {completed} episode validation; cần ít nhất "
                                       f"{min_validation_completed}. Chọn phiên bản Dataset chứa checkpoint mới nhất.")
                print(f"Validation đã lưu trong checkpoint: {completed}/{60 if with_physical else 45}", flush=True)
            source = checkpoint_zip(source, working)
            stale = root / "training_runs/kaggle_v5/status.json"
            if stale.is_file() and json.loads(stale.read_text(encoding="utf-8")).get("state") == "failed":
                previous = root / "training_runs/kaggle_v5_previous_status" / (str(time.time_ns()) + ".json")
                if not stale.resolve().is_relative_to(root.resolve()) or not previous.resolve().is_relative_to(root.resolve()):
                    raise RuntimeError("Đường dẫn lưu trạng thái vượt workspace")
                previous.parent.mkdir(parents=True, exist_ok=True)
                stale.replace(previous)
                print("Đã lưu trạng thái lỗi trước:", previous, flush=True)
            command += ["--resume-from", str(source)]
            restored = True
            print("Tiếp tục từ:", source, flush=True)
    if phase == "validation" and not restored and not (root / "training_runs/kaggle_v5/smoke/evaluation.json").is_file():
        raise RuntimeError("Phiên này chưa có kết quả smoke đầy đủ. Đính kèm checkpoint từ lượt smoke đã lưu "
                           "bằng Add Input; checkpoint ZIP hoặc checkpoint.json đã giải nén đều được hỗ trợ.")
    if phase in ("validation", "holdout_v5") and completed < min_validation_completed:
        raise RuntimeError(f"Working chỉ có {completed} episode validation; cần ít nhất "
                           f"{min_validation_completed}. Hãy mở phiên mới với checkpoint validation đã lưu.")
    process = subprocess.Popen(command, cwd=root, env=environment, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
        code = process.wait()
        if code:
            show_failure(root, phase)
            raise RuntimeError(f"Đánh giá {phase} dừng với mã {code}. Xem STATUS và LAST ENGINE LOG phía trên.")
    except KeyboardInterrupt:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            process.wait(timeout=30)
        raise
    finally:
        process.stdout.close()


if __name__ == "__main__":
    launch_evaluation(ROOT, WORKING, INPUT, PYTHON, PHASE, WORKERS, MAX_MINUTES,
                      CHECKPOINT_OUTPUT, WITH_PHYSICAL, AUTO_RESTORE, CHECKPOINT_INPUT, env,
                      globals().get("MIN_VALIDATION_COMPLETED", 0),
                      globals().get("RUNNER_SCRIPT", "run_kaggle_experiments.py"))

"""Portable, budgeted evaluation of the frozen Fast/V5 controllers.

Run this entry point on Kaggle, not the Windows V4/V5 orchestration scripts.
Completed episodes resume only when source, inputs and environment still match.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import subprocess
import sys
import time
import zipfile


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "training_runs/kaggle_v5"
MANIFEST = ROOT / "training_runs/public30_round/manifest.json"
PACKAGE = ROOT / "sb_kaggle_package.json"
POLICIES = {
    "fast": "training_runs/mpc_public30_fast/policy.json",
    "demand": "training_runs/zone_v5_round/policies/demand/policy.json",
    "adaptive": "training_runs/zone_v5_round/policies/adaptive/policy.json",
    "physical": "training_runs/mpc_v4_round/policies/physical/policy.json",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    from smart_buildings.run_experiment import write_json
    write_json(path, value)


def verify_package(root=ROOT):
    root = Path(root).resolve()
    record = read(root / PACKAGE.name)
    if record.get("kind") != "smart-buildings-kaggle-evaluation" or record.get("schema_version") != 1:
        raise ValueError("Unrecognized Kaggle package")
    for name, expected in record["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha(path) != expected:
            raise ValueError(f"Package file missing or changed: {name}")
    return record


def checkpoint(destination, root=ROOT):
    """Small atomic archive of results only; no interpreter, source or caches."""
    root, destination = Path(root).resolve(), Path(destination).resolve()
    folder = root / "training_runs/kaggle_v5"
    paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix in (".json", ".csv", ".log"))
    contents = {p.relative_to(root).as_posix(): p.read_bytes() for p in paths}
    metadata = {"schema_version": 1, "package_sha256": sha(root / PACKAGE.name),
                "saved_utc": datetime.now(timezone.utc).isoformat(),
                "files": {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix(destination.suffix + ".tmp")
    with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
        archive.writestr("checkpoint.json", json.dumps(metadata, indent=2))
    pending.replace(destination)
    return len(paths)


def restore_checkpoint(source, root=ROOT):
    root = Path(root).resolve()
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Checkpoint contains duplicate paths")
        record = json.loads(archive.read("checkpoint.json"))
        if record.get("schema_version") != 1 or record.get("package_sha256") != sha(root / PACKAGE.name):
            raise ValueError("Checkpoint belongs to a different package; preserve it separately")
        if set(names) != {"checkpoint.json", *record["files"]}:
            raise ValueError("Checkpoint contains unexpected files")
        contents = {}
        for name, expected in record["files"].items():
            rel = PurePosixPath(name)
            path = (root / name).resolve()
            if (rel.is_absolute() or ".." in rel.parts or "\\" in name
                    or not name.startswith("training_runs/kaggle_v5/")
                    or not path.is_relative_to(root / "training_runs/kaggle_v5")
                    or path.suffix not in (".json", ".csv", ".log")):
                raise ValueError(f"Unsafe checkpoint path: {name}")
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Damaged checkpoint: {name}")
            if path.exists() and path.read_bytes() != data:
                raise ValueError(f"Checkpoint would replace existing results: {name}")
            contents[path] = data
        # Reject runtime drift before writing any restored result.
        from smart_buildings.run_experiment import verify_run_inputs
        for path, data in contents.items():
            if path.name == "run.json":
                verify_run_inputs(json.loads(data), root)
        for path, data in contents.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return len(contents)


def available_memory_gib():
    """Respect the Linux container limit as well as host available memory."""
    limits = []
    try:
        import psutil
        limits.append(psutil.virtual_memory().available / 2**30)
    except ImportError:
        if Path("/proc/meminfo").exists():
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    limits.append(int(line.split()[1]) / 2**20)
    for maximum, current in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                             ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            limit = int(Path(maximum).read_text().strip())
            used = int(Path(current).read_text().strip())
            limits.append(max(0, limit - used) / 2**30)
        except (OSError, ValueError):
            pass
    return min(limits) if limits else None


def phase_spec(phase, physical=False):
    keys = ["fast", "demand", "adaptive"] + (["physical"] if physical else [])
    if phase == "holdout_v4":
        return ["fast", "physical"], "holdout", 8640, None
    if phase == "smoke":
        return keys, "train", 864, 3
    return keys, "validation", 8640, None


def verified_results(phase, physical=False):
    from run_zone_v5 import completed_rows
    keys, split, steps, limit = phase_spec(phase, physical)
    return completed_rows(OUTPUT / phase, ROOT, MANIFEST,
                          [ROOT / POLICIES[k] for k in keys], split, steps, limit)


def current_progress(folder):
    done = list(folder.glob("*/*/*/summary.json"))
    active = []
    for p in folder.glob("*/*/*/progress.json"):
        if p.with_name("summary.json").exists():
            continue
        row = read(p)
        active.append(f"{row['policy']} {row['building']}/{row['weather']} "
                      f"{row['completed_steps']}/{row['target_steps']}")
    return len(done), active


def stop_owned(child, owned):
    if os.name == "nt":
        from run_mpc_v4 import stop_child
        stop_child(child, owned)
        return
    # The session was created solely for this evaluator. Also kill workers if
    # its parent has already exited; never target unrelated Python processes.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            break
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    child.wait(timeout=10)


def evaluate(args):
    from smart_buildings.policy_artifact import read_policy_artifact
    from smart_buildings.run_experiment import verify_manifest
    verify_manifest(read(MANIFEST))
    keys, split, steps, limit = phase_spec(args.phase, args.with_physical)
    for key in keys:
        read_policy_artifact(POLICIES[key])
    if args.phase == "validation":
        _, smoke = verified_results("smoke", args.with_physical)
        if any(row.get("policy_diagnostics", {}).get("fallbacks") != 0 for row in smoke):
            raise ValueError("Smoke must finish with zero controller fallbacks before validation")
    folder = OUTPUT / args.phase
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", "-X", "utf8", "-m", "smart_buildings.run_experiment",
               "--manifest", str(MANIFEST), "--policy", *[POLICIES[k] for k in keys],
               "--split", split, "--steps", str(steps), "--workers", str(args.workers),
               "--output", str(folder)]
    if limit is not None:
        command += ["--scenarios", str(limit)]
    print(f"{args.phase}: {len(keys)} policies; {steps} steps/episode; workers={args.workers}", flush=True)
    options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
               else {"start_new_session": True})
    child = owned = None
    deadline = time.monotonic() + args.max_minutes * 60
    with (OUTPUT / (args.phase + "_engine.log")).open("a", encoding="utf-8") as log:
        try:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, **options)
            if os.name == "nt":
                from run_mpc_v4 import WindowsChildJob
                owned = WindowsChildJob(child)
            last = None
            while child.poll() is None:
                done, active = current_progress(folder)
                progress = (done, tuple(active))
                write(OUTPUT / "status.json", {"phase": args.phase, "state": "running", "completed": done,
                      "active": active, "workers": args.workers, "child_pid": child.pid,
                      "updated_utc": datetime.now(timezone.utc).isoformat()})
                if progress != last:
                    print(f"Completed: {done}; " + (" | ".join(active) or "initializing"), flush=True)
                    checkpoint(args.checkpoint)
                    last = progress
                if time.monotonic() >= deadline:
                    stop_owned(child, owned)
                    write(OUTPUT / "status.json", {"phase": args.phase, "state": "budget_reached",
                          "completed": current_progress(folder)[0], "max_minutes": args.max_minutes,
                          "note": "Finished episodes are retained. Resume the checkpoint; unfinished episodes restart."})
                    print("Time budget reached. Checkpoint saved; full ranking is not available yet.", flush=True)
                    return
                time.sleep(5)
            if child.returncode:
                raise RuntimeError(f"Evaluator exited {child.returncode}; see {args.phase}_engine.log")
            run, rows = verified_results(args.phase, args.with_physical)
            evaluation = read(folder / "evaluation.json")
            from run_mpc_v4 import paired_diagnostics
            from run_zone_v5 import component_means
            baseline = [r for r in rows if r["policy"] == run["baseline"]]
            for ranking in evaluation["ranking"]:
                selected = [r for r in rows if r["policy"] == ranking["policy"]]
                counts = [r.get("policy_diagnostics", {}).get("fallbacks") for r in selected]
                ranking["fallbacks"] = sum(counts) if all(isinstance(x, int) for x in counts) else None
                ranking["eligible"] = ranking["fallbacks"] == 0
                ranking["weighted_mean_penalty_components"] = component_means(selected)
                ranking["paired_diagnostics"] = paired_diagnostics(selected, baseline)
            report = {**evaluation, "environment": run["environment_identity"],
                      "source_fingerprint": run["source_fingerprint"], "windows_results_reused": False,
                      "kaggle_submission": False, "gateway_runtime_verified": False}
            write(folder / "comparison.json", report)
            write(OUTPUT / "status.json", {"phase": args.phase, "state": "complete",
                  "completed": len(rows), "ranking": report["ranking"]})
            for item in report["ranking"]:
                print(f"{item['policy']:<30} {item['score']:.8f} fallbacks={item['fallbacks']}", flush=True)
            if run["smoke_test"]:
                print("Smoke checks execution only. Do not rank controller quality from these short episodes.")
        except BaseException:
            if child is not None:
                stop_owned(child, owned)
            raise
        finally:
            if owned is not None:
                owned.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "validation", "holdout_v4"), default="smoke")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--max-minutes", type=float, default=420)
    parser.add_argument("--checkpoint", type=Path, default=ROOT.parent / "sb_v5_checkpoint.zip")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--with-physical", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not 0 < args.max_minutes <= 480:
        parser.error("max-minutes must be greater than zero and at most 480")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    cache = ROOT / ".cache/kaggle"
    for name, part in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "mpl"), ("TMP", "tmp"), ("TEMP", "tmp")):
        path = cache / part
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ["TMPDIR"] = str(cache / "tmp")
    verify_package()
    from smart_buildings.run_experiment import verify_manifest
    from smart_buildings.policy_artifact import read_policy_artifact
    verify_manifest(read(MANIFEST))
    for path in POLICIES.values():
        read_policy_artifact(path)
    if args.check:
        from smart_buildings.evaluate import load_hybrid_environment  # import only; no simulation
        from smart_buildings.run_experiment import environment_identity
        print(json.dumps({"verified": True, "simulation_started": False,
                          "available_memory_gib": available_memory_gib(),
                          "environment": environment_identity()}, indent=2))
        return
    from run_zone_v5 import file_lock
    with file_lock(OUTPUT / "runner.lock"):
        if args.resume_from:
            print("Restored files:", restore_checkpoint(args.resume_from), flush=True)
        try:
            available = available_memory_gib()
            if available is None or available < 6 * args.workers:
                raise RuntimeError(f"Available RAM: {available} GiB; require 6 GiB per worker. Try --workers 1.")
            if shutil.disk_usage(ROOT).free < 5 * 2**30:
                raise RuntimeError("Require at least 5 GiB free workspace disk")
            evaluate(args)
        except BaseException as error:
            write(OUTPUT / "status.json", {"phase": args.phase, "state": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                                          "error": f"{type(error).__name__}: {error}"})
            raise
        finally:
            print("Checkpoint:", args.checkpoint, "files:", checkpoint(args.checkpoint), flush=True)


if __name__ == "__main__":
    if os.name != "nt":
        def interrupted(signum, frame):
            raise KeyboardInterrupt(f"Signal {signum}")
        signal.signal(signal.SIGTERM, interrupted)
    main()

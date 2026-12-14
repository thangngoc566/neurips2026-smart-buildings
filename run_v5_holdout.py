"""Evaluate the already-selected Adaptive policy against Fast on ten old holdouts.

This adapter uses the existing simulator/evaluator unchanged. Selection is sealed
from the verified 45-episode validation checkpoint, never from holdout scores.
"""

import argparse
import json
import math
from pathlib import Path
import signal
import os

import run_kaggle_experiments as engine


ORIGINAL_PHASE_SPEC = engine.phase_spec
COMPATIBLE_DRIVER_SHA256 = {"2ccdd95850e70d1681fb3f2902a43a6c880dea80012120099862fb9c5a8948cf"}
SELECTION = {
    "candidate": "zone_v5_adaptive",
    "candidate_source_sha256": "661e853e096f886bad2644793f5381094d458f71ad3f204621a26e15e859d92b",
    "fast_source_sha256": "707f74e5b8c78297b51dab7c0f5d1a3731ee107c21c3a283ee91f0b698a2d623",
    "package_sha256": "af7a80fa5ce8ea7ef8a2fc339c792f8dd3ba9e73ba97439707c1d460b19f9db6",
    "validation_run_sha256": "28ee89687630007f859213c4a76ba17e672ab209d30c66f6672cb5aca5652f16",
    "validation_evaluation_sha256": "5bd8d59c10e6343b237b169d2766af6db91207b9ce15f72f9ec818750042b6b5",
    "validation_comparison_sha256": "b07888529f4a12b4b20dcbb11f492fbcdf692b880e1ac290e09bf2271bdcb4ca",
    "source_fingerprint": "e4b0c7d546d8b7203e5ca20fc16df0799424b32ccbdff4dd83bece38f303609f",
    "validation_score": 0.01687356223974362,
}


def holdout_phase_spec(phase, physical=False):
    if phase == "holdout_v5":
        return ["fast", "adaptive"], "holdout", 8640, None
    return ORIGINAL_PHASE_SPEC(phase, physical)


def effective_cpu_count():
    counts = [os.cpu_count() or 1]
    try:
        counts.append(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            counts.append(max(1, math.floor(int(quota) / int(period))))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if quota > 0:
            counts.append(max(1, math.floor(quota / period)))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return max(1, min(counts))


def resolve_workers(requested, available_gib, cpus):
    """Six GiB is a startup reserve per worker, not a measured memory limit."""
    if available_gib is None or not math.isfinite(available_gib) or available_gib < 6:
        raise RuntimeError(f"Available RAM {available_gib} GiB; need at least 6 GiB")
    maximum = min(4, max(1, int(cpus)), math.floor(available_gib / 6))
    selected = maximum if str(requested) == "auto" else int(requested)
    if not 1 <= selected <= maximum:
        raise ValueError(f"Requested {selected} workers; CPU/RAM allow at most {maximum}. Use workers=auto.")
    return selected


def validate_selection():
    from smart_buildings.policy_artifact import read_policy_artifact
    from smart_buildings.run_experiment import verify_manifest
    from run_zone_v5 import completed_rows
    if engine.sha(engine.PACKAGE) != SELECTION["package_sha256"]:
        raise ValueError("Use the original smartbuildingdata Dataset paired with the completed validation checkpoint")
    engine.verify_package()
    suite = engine.read(engine.MANIFEST)
    verify_manifest(suite)
    if len(suite["holdout"]) != 10:
        raise ValueError("Expected ten complete, existing holdout scenarios")
    output = engine.OUTPUT / "validation"
    for filename in ("run.json", "evaluation.json", "comparison.json"):
        key = "validation_" + filename.replace(".json", "") + "_sha256"
        if not (output / filename).is_file() or engine.sha(output / filename) != SELECTION[key]:
            raise ValueError("Attach sb_v5_checkpoint (2).zip from the completed 45/45 validation, not the old 17-episode checkpoint")
    paths = [engine.ROOT / engine.POLICIES[k] for k in ("fast", "demand", "adaptive")]
    run, rows = completed_rows(output, engine.ROOT, engine.MANIFEST, paths, "validation", 8640)
    if run["source_fingerprint"] != SELECTION["source_fingerprint"]:
        raise ValueError("Validation simulator source identity differs")
    for key, expected in (("fast", SELECTION["fast_source_sha256"]),
                          ("adaptive", SELECTION["candidate_source_sha256"])):
        artifact = read_policy_artifact(engine.POLICIES[key], engine.ROOT)
        if artifact["sha256"] != expected:
            raise ValueError(f"Frozen {key} controller differs from the selected validation candidate")
    selected = [r for r in rows if r["policy"] in ("thermal_mpc_public30_fast", SELECTION["candidate"])]
    if len(selected) != 30 or any(r.get("policy_diagnostics", {}).get("fallbacks") != 0 for r in selected):
        raise ValueError("Fast and Adaptive validation must have complete coverage and zero fallbacks")
    return {"schema_version": 1, "selection": SELECTION, "split": "holdout", "steps": 8640,
            "scenarios": suite["holdout"], "expected_episodes": 20,
            "suite_sha256": engine.sha(engine.MANIFEST), "driver_sha256": engine.sha(Path(__file__)),
            "selection_uses_holdout": False, "holdout_weather_previously_used": True}


def seal_protocol(protocol):
    path = engine.OUTPUT / "holdout_v5_protocol.json"
    if path.exists() and engine.read(path) != protocol:
        previous = engine.read(path)
        before = {k: v for k, v in previous.items() if k != "driver_sha256"}
        after = {k: v for k, v in protocol.items() if k != "driver_sha256"}
        if before != after or previous.get("driver_sha256") not in COMPATIBLE_DRIVER_SHA256:
            raise ValueError("Existing holdout protocol differs; preserve it and use a new experiment")
        # Only the known worker-selector upgrade is compatible. Keep the sealed
        # scientific protocol untouched and record the orchestration change.
        history = engine.OUTPUT / "holdout_v5_driver_history.json"
        drivers = engine.read(history)["drivers"] if history.exists() else [previous["driver_sha256"]]
        if protocol["driver_sha256"] not in drivers:
            drivers.append(protocol["driver_sha256"])
        engine.write(history, {"scientific_protocol_sha256": engine.sha(path), "drivers": drivers,
                               "change": "CPU/RAM-aware worker selection only; no policy or simulator changes"})
    if not path.exists():
        engine.write(path, protocol)


def finish_report():
    status = engine.read(engine.OUTPUT / "status.json")
    if status.get("state") != "complete":
        return
    path = engine.OUTPUT / "holdout_v5/comparison.json"
    report = engine.read(path)
    if report.get("completed_results") != 20 or report.get("steps") != 8640:
        raise ValueError("Holdout comparison is incomplete")
    candidate = next(r for r in report["ranking"] if r["policy"] == SELECTION["candidate"])
    baseline = next(r for r in report["ranking"] if r["policy"] == "thermal_mpc_public30_fast")
    report.update(candidate_fixed_before_holdout=SELECTION["candidate"],
                  selection_source="verified completed 45-episode validation",
                  holdout_weather_previously_used=True, automatic_tuning=False,
                  beats_fast_on_holdout=bool(candidate["eligible"] and candidate["score"] < baseline["score"]),
                  kaggle_submission=False, gateway_runtime_verified=False)
    engine.write(path, report)
    print("Holdout complete. Adaptive beats Fast:", report["beats_fast_on_holdout"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("holdout_v5",), default="holdout_v5")
    parser.add_argument("--workers", choices=("auto", "1", "2", "3", "4"), default="auto")
    parser.add_argument("--max-minutes", type=float, default=420)
    parser.add_argument("--checkpoint", type=Path, default=engine.ROOT.parent / "sb_v5_holdout_checkpoint.zip")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    args.with_physical = False
    if not 0 < args.max_minutes <= 480:
        parser.error("max-minutes must be greater than zero and at most 480")
    from run_zone_v5 import configure_environment, file_lock
    configure_environment(engine.ROOT)
    if args.check:
        protocol = validate_selection()
        print(json.dumps({"verified": True, "simulation_started": False,
                          "expected_episodes": protocol["expected_episodes"]}, indent=2))
        return
    with file_lock(engine.OUTPUT / "runner.lock"):
        try:
            if args.resume_from:
                print("Restored files:", engine.restore_checkpoint(args.resume_from), flush=True)
            protocol = validate_selection()
            seal_protocol(protocol)
            available = engine.available_memory_gib()
            cpus = effective_cpu_count()
            args.workers = resolve_workers(args.workers, available, cpus)
            print(f"Resources: {cpus} effective CPU cores, {available:.2f} GiB available RAM; "
                  f"using {args.workers} workers with one BLAS thread each", flush=True)
            engine.write(engine.OUTPUT / "holdout_v5_resources.json", {
                "effective_cpu_cores": cpus, "available_memory_gib": available,
                "selected_workers": args.workers, "startup_reserve_gib_per_worker": 6,
                "blas_threads_per_worker": 1})
            if engine.shutil.disk_usage(engine.ROOT).free < 5 * 2**30:
                raise RuntimeError("Need at least 5 GiB free workspace disk")
            engine.phase_spec = holdout_phase_spec
            engine.evaluate(args)
            finish_report()
        except BaseException as error:
            engine.write(engine.OUTPUT / "status.json", {"phase": "holdout_v5",
                         "state": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                         "error": f"{type(error).__name__}: {error}"})
            raise
        finally:
            print("Checkpoint:", args.checkpoint, "files:", engine.checkpoint(args.checkpoint), flush=True)


if __name__ == "__main__":
    if os.name != "nt":
        def interrupted(signum, frame):
            raise KeyboardInterrupt(f"Signal {signum}")
        signal.signal(signal.SIGTERM, interrupted)
    main()

"""Fit, freeze and evaluate architecture ablations against the existing Fast.

Run with --workers 4; monitor in a second terminal with --watch.
Smoke checks test execution only. Selection uses all 15 generated validation
scenarios at 8640 steps. The selected candidate and Fast then run on the 10
existing local holdout scenarios; their weather strips were used previously.
No Kaggle submission is made and no existing Fast artifact is overwritten.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
JOB = ROOT / "training_runs/mpc_v4_round"
SUITE = ROOT / "training_runs/public30_round/manifest.json"
DATA = ROOT / "training_runs/thermal_data_public30"
REFERENCE = ROOT / "training_runs/thermal_public30_balanced/model.npz"
MODEL = ROOT / "training_runs/thermal_public30_constrained"
FAST = ROOT / "training_runs/mpc_public30_fast/policy.json"
FAST_SHA256 = "707f74e5b8c78297b51dab7c0f5d1a3731ee107c21c3a283ee91f0b698a2d623"
NAMES = ("water", "state", "planner", "cost", "thermal", "physical", "guarded")
FIT_ALPHA = 10.0


class RunnerAlreadyActive(ValueError):
    pass


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    from smart_buildings.run_experiment import write_json
    write_json(path, value)


def status(phase, **details):
    value = {"phase": phase, "updated_utc": datetime.now(timezone.utc).isoformat(), **details}
    save(JOB / "status.json", value)
    print(json.dumps(value), flush=True)


@contextmanager
def lock():
    JOB.mkdir(parents=True, exist_ok=True)
    with (JOB / "runner.lock").open("a+b") as handle:
        handle.seek(0, 2)
        if not handle.tell():
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RunnerAlreadyActive("Another V4 runner is active; use --watch") from error
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RunnerAlreadyActive("Another V4 runner is active; use --watch") from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


class WindowsChildJob:
    """Own only this launched child and descendants, including pool workers."""

    def __init__(self, child):
        import ctypes
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
                        ("flags", wintypes.DWORD), ("min_working_set", ctypes.c_size_t),
                        ("max_working_set", ctypes.c_size_t), ("active_processes", wintypes.DWORD),
                        ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                        ("scheduling", wintypes.DWORD)]

        class Counters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in
                        ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [("basic", BasicLimits), ("io", Counters), ("process_memory", ctypes.c_size_t),
                        ("job_memory", ctypes.c_size_t), ("peak_process_memory", ctypes.c_size_t),
                        ("peak_job_memory", ctypes.c_size_t)]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel.TerminateJobObject.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        self.kernel = kernel
        self.handle = kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.
        if (not kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))
                or not kernel.AssignProcessToJobObject(self.handle, wintypes.HANDLE(int(child._handle)))):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise OSError(f"Cannot isolate the evaluation child in an owned Windows job: {error}")

    def terminate(self):
        if not self.kernel.TerminateJobObject(self.handle, 1):
            import ctypes
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def stop_child(child, job=None):
    """Stop this owned process group and wait before allowing lock release."""
    if os.name == "nt":
        if child.poll() is None:
            try:
                child.send_signal(signal.CTRL_BREAK_EVENT)
            except OSError:
                pass
    else:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == "nt" and job is None:
            # Isolation may have been denied before Python started workers.
            # Target the child created above and its tree, never process names.
            subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           check=False, timeout=10)
        elif os.name != "nt":
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        if job is not None:
            # Also stop descendants if the parent already exited after BREAK.
            job.terminate()
    child.wait(timeout=10)


def run_module(module, *arguments):
    command = [sys.executable, "-u", "-X", "utf8", "-m", module, *map(str, arguments)]
    with (JOB / "pipeline.log").open("a", encoding="utf-8") as log:
        log.write("\n" + json.dumps(command) + "\n")
        log.flush()
        options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        child = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                 errors="replace", bufsize=1, **options)
        job = None
        try:
            if os.name == "nt":
                job = WindowsChildJob(child)
            for line in child.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = child.wait()
        except BaseException:
            stop_child(child, job)
            raise
        finally:
            if job is not None:
                job.close()
            child.stdout.close()
    if code:
        raise RuntimeError(f"{module} failed with exit code {code}; see {JOB / 'pipeline.log'}")


def check():
    from smart_buildings.policy_artifact import read_policy_artifact
    from smart_buildings.run_experiment import verify_manifest
    suite = read(SUITE)
    verify_manifest(suite)
    artifact = read_policy_artifact(FAST)
    if artifact["sha256"] != FAST_SHA256:
        raise ValueError("The Fast control differs from the recorded Kaggle/public30 artifact")
    if [len(suite[k]) for k in ("train", "validation", "holdout")] != [30, 15, 10]:
        raise ValueError("Expected the existing public30/generated15/generated10 suite")
    buildings = [{s["building"] for s in suite[k]} for k in ("train", "validation", "holdout")]
    if any(buildings[i] & buildings[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Building identities overlap across splits")
    print("Verified frozen Fast and 30 train / 15 validation / 10 holdout scenarios.", flush=True)
    return suite


def verify_fit_protocol(report, model, model_path):
    from smart_buildings.fit_constrained_thermal import invariants
    from smart_buildings.policy_artifact import file_hash

    expected = {
        "reference_model_sha256": file_hash(REFERENCE),
        "dataset_manifest_sha256": file_hash(DATA / "manifest.json"),
        "fitter_sha256": file_hash(ROOT / "smart_buildings/fit_constrained_thermal.py"),
        "constrained_target": "both", "alpha": FIT_ALPHA,
        "fitter": "constrained_ridge", "zone_weighting": "equal-building",
        "cost_weighting": "equal-building",
    }
    for key, value in expected.items():
        if report.get(key) != value or model.metadata.get(key) != value:
            raise ValueError(f"Constrained model fit protocol differs: {key}")
    if report.get("model_sha256") != file_hash(model_path):
        raise ValueError("Constrained model does not match its fit report")
    checks = invariants(model)
    for group, keys in {
        "thermal": ("off_pair_nonexpansive", "air_water_exchange_nonnegative"),
        "cost": ("energy_carbon_action_coefficients_nonnegative", "fan_monotonic"),
    }.items():
        for key in keys:
            if checks[group][key] is not True or report.get("invariants", {}).get(group, {}).get(key) is not True:
                raise ValueError(f"Constrained model invariant failed: {group}/{key}")


def fit_and_freeze():
    from smart_buildings.export_mpc import export_mpc
    from smart_buildings.policy_artifact import file_hash, read_policy_artifact
    from smart_buildings.thermal.model import ThermalModel
    if not (MODEL / "report.json").is_file():
        status("fitting", workers=1)
        run_module("smart_buildings.fit_constrained_thermal", "--dataset", DATA,
                   "--reference-model", REFERENCE, "--output", MODEL, "--target", "both",
                   "--alpha", FIT_ALPHA, "--diagnostics-samples", 256)
    report = read(MODEL / "report.json")
    constrained_path = MODEL / "model.npz"
    original, constrained = ThermalModel.load(REFERENCE), ThermalModel.load(constrained_path)
    verify_fit_protocol(report, constrained, constrained_path)
    paths = {"original": REFERENCE, "both": constrained_path}
    for kind in ("cost", "thermal"):
        destination = JOB / "models" / kind / "model.npz"
        candidate = ThermalModel(
            *(getattr(constrained if kind == "thermal" else original, key)
              for key in ("thermal_mean", "thermal_scale", "thermal_coef")),
            *(getattr(constrained if kind == "cost" else original, key)
              for key in ("component_mean", "component_scale", "component_coef")),
            metadata={**constrained.metadata, "architecture_ablation": kind,
                      "constrained_target": kind,
                      "copied_thermal_dynamics": kind == "cost",
                      "copied_reward_component_model": kind == "thermal",
                      "reference_model_sha256": file_hash(REFERENCE),
                      "constrained_parent_sha256": file_hash(constrained_path)},
            max_delta=original.max_delta)
        if not destination.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            candidate.save(destination)
        else:
            import numpy as np
            saved = ThermalModel.load(destination)
            for key in ("thermal_mean", "thermal_scale", "thermal_coef",
                        "component_mean", "component_scale", "component_coef"):
                np.testing.assert_array_equal(getattr(saved, key), getattr(candidate, key))
            if saved.metadata != candidate.metadata:
                raise ValueError(f"Different model already exists at {destination}")
        paths[kind] = destination
    status("exporting")
    base = read(FAST.parent / "export.json")["planner_config"]
    configs = {
        "water": {"demand_water_reset": True},
        "state": {"consistent_state_candidates": True},
        "planner": {"demand_water_reset": True, "consistent_state_candidates": True},
        "cost": {}, "thermal": {},
        "physical": {"demand_water_reset": True, "consistent_state_candidates": True},
        "guarded": {"demand_water_reset": True, "consistent_state_candidates": True,
                    "adaptation_confidence_gate": True},
    }
    artifacts = [FAST]
    for name in NAMES:
        model = paths["both" if name in ("physical", "guarded") else
                      name if name in ("cost", "thermal") else "original"]
        output = JOB / "policies" / name
        export_mpc(model, output, {**base, **configs[name]}, f"thermal_mpc_v4_{name}")
        artifacts.append(output / "policy.json")
    plan = {"schema_version": 1, "suite_sha256": file_hash(SUITE),
            "dataset_manifest_sha256": file_hash(DATA / "manifest.json"),
            "artifacts": [read_policy_artifact(path) for path in artifacts],
            "validation_scenarios": 15, "holdout_scenarios": 10,
            "holdout_weather_previously_used": True,
            "selection": "lowest validation score, no fallbacks, mean/p95 inference at most 1.25x Fast"}
    if (JOB / "plan.json").is_file() and read(JOB / "plan.json") != plan:
        raise ValueError("V4 plan differs from the existing experiment; preserve it and use a new round")
    save(JOB / "plan.json", plan)
    return artifacts


def validated_evaluation(artifacts, split, output, smoke=False):
    """Require the requested complete experiment, including all cached rows."""
    from smart_buildings.policy_artifact import file_hash, read_policy_artifact
    from smart_buildings.run_experiment import (
        aggregate_results, digest, select_scenarios, verify_run_inputs,
    )
    run, evaluation = read(output / "run.json"), read(output / "evaluation.json")
    scenarios = select_scenarios(read(SUITE)[split], 2 if smoke else None)
    expected_artifacts = [read_policy_artifact(path) for path in artifacts]
    names = [artifact["name"] for artifact in expected_artifacts]
    steps = 288 if smoke else 8640
    if (not names or len(names) != len(set(names)) or run.get("split") != split
            or run.get("steps") != steps or run.get("smoke_test") != smoke
            or run.get("scenarios") != scenarios or run.get("artifacts") != expected_artifacts
            or run.get("manifest_sha256") != file_hash(SUITE) or run.get("baseline") != names[0]):
        raise ValueError("Cached evaluation differs from the requested policies, split or protocol")
    expected = len(names) * len(scenarios)
    if (evaluation.get("expected_results") != expected or evaluation.get("completed_results") != expected
            or evaluation.get("split") != split or evaluation.get("steps") != steps
            or evaluation.get("smoke_test") != smoke or evaluation.get("baseline") != names[0]):
        raise ValueError("Evaluation is incomplete or uses a different protocol")
    rows, paths = [], set()
    for artifact in expected_artifacts:
        for scenario in scenarios:
            path = output / artifact["name"] / scenario["building"] / scenario["weather"] / "summary.json"
            paths.add(path)
            row = read(path)
            signature = digest({"run": run, "policy": artifact["name"], "scenario": scenario})
            if row.get("signature") != signature or row.get("artifact") != artifact:
                raise ValueError(f"Summary does not belong to this frozen experiment: {path}")
            rows.append(row)
    if paths != set(output.glob("*/*/*/summary.json")):
        raise ValueError("Evaluation contains unexpected scenario or policy summaries")
    ranking = aggregate_results(rows, scenarios, names, steps, names[0])
    recorded = evaluation.get("ranking", [])
    if len(recorded) != len(names) or {row.get("policy") for row in recorded} != set(names):
        raise ValueError("Evaluation ranking has missing or duplicate policies")
    for expected_row in ranking:
        row = next(item for item in recorded if item["policy"] == expected_row["policy"])
        for key, value in expected_row.items():
            actual = row.get(key)
            if isinstance(value, float):
                matches = (isinstance(actual, (int, float)) and math.isfinite(actual)
                           and math.isclose(actual, value, rel_tol=1e-10, abs_tol=1e-12))
            else:
                matches = actual == value
            if not matches:
                raise ValueError(f"Recorded ranking differs from scenario summaries: {row['policy']}/{key}")
    # Historical reads may outlive unrelated source changes, after completeness
    # and requested identities above have been established. Resume stays strict.
    verify_run_inputs(run, strict_source=False)
    return {**evaluation, "ranking": ranking}


def evaluate(artifacts, split, output, workers, smoke=False):
    if (output / "evaluation.json").is_file():
        return validated_evaluation(artifacts, split, output, smoke)
    status("smoke" if smoke else split, workers=workers, run_dir=str(output),
           expected_jobs=len(artifacts) * (2 if smoke else (15 if split == "validation" else 10)))
    arguments = ["--manifest", SUITE, "--policy", *artifacts, "--output", output,
                 "--split", split, "--steps", 288 if smoke else 8640, "--workers", workers]
    if smoke:
        arguments += ["--scenarios", 2]
    run_module("smart_buildings.run_experiment", *arguments)
    return validated_evaluation(artifacts, split, output, smoke)


def paired_diagnostics(records, baseline):
    reference = {(row["building"], row["weather"]): row for row in baseline}
    pairs = [{"building": row["building"], "weather": row["weather"],
              "score": row["score"], "baseline_score": reference[(row["building"], row["weather"])]["score"],
              "score_delta": row["score"] - reference[(row["building"], row["weather"])]["score"]}
             for row in records]

    def summarize(selected):
        count = len(selected)
        worst = max(selected, key=lambda row: row["score_delta"])
        return {"scenarios": count, "score": math.fsum(row["score"] for row in selected) / count,
                "baseline_score": math.fsum(row["baseline_score"] for row in selected) / count,
                "score_delta": math.fsum(row["score_delta"] for row in selected) / count,
                "wins": sum(row["score_delta"] < 0 for row in selected),
                "losses": sum(row["score_delta"] > 0 for row in selected),
                "ties": sum(row["score_delta"] == 0 for row in selected),
                "worst_regression": worst if worst["score_delta"] > 0 else None}

    by_climate, by_building = {}, {}
    for climate in sorted({row["weather"].rsplit("_", 1)[0] for row in pairs}):
        by_climate[climate] = summarize([row for row in pairs if row["weather"].rsplit("_", 1)[0] == climate])
    for building in sorted({row["building"] for row in pairs}):
        by_building[building] = summarize([row for row in pairs if row["building"] == building])
    return {"paired": summarize(pairs), "by_climate": by_climate, "by_building": by_building}


def select():
    plan = read(JOB / "plan.json")
    artifacts = [ROOT / artifact["artifact_path"] for artifact in plan["artifacts"]]
    evaluation = validated_evaluation(artifacts, "validation", JOB / "validation")
    rows = [read(p) for p in (JOB / "validation").glob("*/*/*/summary.json")]
    baseline_name = plan["artifacts"][0]["name"]
    by_policy = {}
    for artifact in plan["artifacts"]:
        selected = [r for r in rows if r["policy"] == artifact["name"]]
        if len(selected) != 15 or any(r["total_steps"] != 8640 for r in selected):
            raise ValueError("Selection requires complete, full-length paired validation")
        by_policy[artifact["name"]] = selected
    base = by_policy[baseline_name]
    def latency(records, metric):
        values = [r["policy_latency_ms"][metric] for r in records]
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError("Validation contains invalid inference latency measurements")
        return math.fsum(values) / len(values)
    eligible = []
    for row in evaluation["ranking"]:
        records = by_policy[row["policy"]]
        failures = sum(r["policy_diagnostics"]["fallbacks"] for r in records)
        mean_ratio = latency(records, "mean") / latency(base, "mean")
        p95_ratio = latency(records, "p95") / latency(base, "p95")
        details = {**row, "fallbacks": failures, "mean_inference_ratio": mean_ratio,
                   "p95_inference_ratio": p95_ratio,
                   "eligible": failures == 0 and max(mean_ratio, p95_ratio) <= 1.25,
                   **paired_diagnostics(records, base)}
        eligible.append(details)
    passing = [r for r in eligible if r["eligible"]]
    if not passing:
        raise ValueError("No validation policy passed the fallback and inference-latency gates; holdout was not started")
    winner = min(passing, key=lambda r: r["score"])
    selection = {"baseline": baseline_name, "winner": winner["policy"], "ranking": eligible,
                 "gateway_runtime_verified": False, "holdout_weather_previously_used": True}
    save(JOB / "selection.json", selection)
    paths = [ROOT / a["artifact_path"] for a in plan["artifacts"]
             if a["name"] in (baseline_name, winner["policy"])]
    return paths, selection


def watch(once=False):
    while True:
        if not once and sys.stdout.isatty():
            print("\033[2J\033[H", end="", flush=True)
        current = read(JOB / "status.json") if (JOB / "status.json").exists() else {"phase": "not_started"}
        print("MPC V4 ARCHITECTURE EXPERIMENTS")
        print(json.dumps(current, indent=2))
        for phase in ("smoke", "validation", "holdout"):
            folder = JOB / phase
            if not (folder / "run.json").exists():
                continue
            run = read(folder / "run.json")
            total = len(run["scenarios"]) * len(run["artifacts"])
            done = list(folder.glob("*/*/*/summary.json"))
            active = []
            steps = len(done) * run["steps"]
            for p in folder.glob("*/*/*/progress.json"):
                if not p.with_name("summary.json").exists():
                    row = read(p)
                    steps += row["completed_steps"]
                    active.append(row)
            print(f"\n{phase}: {len(done)}/{total} episodes; {steps:,}/{total * run['steps']:,} steps")
            for row in active:
                print(f"  {row['policy']} {row['building']}/{row['weather']} "
                      f"{row['completed_steps']}/{row['target_steps']} {row['status']}")
        if (JOB / "selection.json").exists():
            print("\nValidation selection:", json.dumps(read(JOB / "selection.json"), indent=2))
        if current["phase"] in ("fitting", "exporting", "failed") and (JOB / "pipeline.log").exists():
            with (JOB / "pipeline.log").open("rb") as handle:
                handle.seek(0, 2)
                handle.seek(max(0, handle.tell() - 4000))
                print("\nRecent log:\n" + "\n".join(handle.read().decode("utf-8", "replace").splitlines()[-8:]))
        if once or current["phase"] in ("complete", "failed", "interrupted"):
            return
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--watch", action="store_true")
    group.add_argument("--once", action="store_true")
    group.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["PYTHONUTF8"], os.environ["PYTHONIOENCODING"] = "1", "utf-8"
    if args.watch or args.once:
        watch(args.once)
        return
    check()
    if args.check:
        return
    with lock():
        try:
            artifacts = fit_and_freeze()
            evaluate(artifacts, "train", JOB / "smoke", args.workers, smoke=True)
            smoke_rows = [read(p) for p in (JOB / "smoke").glob("*/*/*/summary.json")]
            if any(r["policy_diagnostics"]["fallbacks"] for r in smoke_rows):
                raise ValueError("Smoke encountered model fallbacks; full validation was not started")
            evaluate(artifacts, "validation", JOB / "validation", args.workers)
            selected, selection = select()
            evaluate(selected, "holdout", JOB / "holdout", args.workers)
            status("complete", selection=selection["winner"],
                   holdout=read(JOB / "holdout/evaluation.json"),
                   holdout_weather_previously_used=True, gateway_runtime_verified=False)
        except KeyboardInterrupt:
            status("interrupted")
            raise
        except Exception as error:
            status("failed", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. Completed episodes are retained; run the same command to resume.")
        raise SystemExit(130)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)

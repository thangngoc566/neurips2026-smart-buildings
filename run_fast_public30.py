"""Run or monitor the frozen Fast policy on all 30 public, full-length episodes.

Run:   .venv/Scripts/python.exe run_fast_public30.py --workers 4
Watch: .venv/Scripts/python.exe run_fast_public30.py --watch
Check: .venv/Scripts/python.exe run_fast_public30.py --check
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "training_runs/public30_round/manifest.json"
POLICY = ROOT / "training_runs/mpc_public30_fast/policy.json"
OUTPUT = ROOT / "training_runs/mpc_fast_public30_full"
REFERENCES = ROOT / "baseline_returns.json"
NAME = "thermal_mpc_public30_fast"
FAST_SHA256 = "707f74e5b8c78297b51dab7c0f5d1a3731ee107c21c3a283ee91f0b698a2d623"
SCENARIOS = 30
STEPS = 8640


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def key(row):
    return f"{row['building']}/{row['weather']}"


def preflight():
    from smart_buildings.policy_artifact import read_policy_artifact
    from smart_buildings.run_experiment import verify_manifest, verify_run_inputs

    manifest = read(MANIFEST)
    verify_manifest(manifest)
    scenarios = manifest["train"]
    if len(scenarios) != SCENARIOS or {key(row) for row in scenarios} != set(read(REFERENCES)):
        raise ValueError("Expected exactly the 30 public baseline scenarios, without duplicates")
    artifact = read_policy_artifact(POLICY)
    if artifact["name"] != NAME or artifact["sha256"] != FAST_SHA256:
        raise ValueError("This command requires the verified Public30 Fast policy")
    if (OUTPUT / "run.json").is_file():
        verify_run_inputs(read(OUTPUT / "run.json"),
                          strict_source=not (OUTPUT / "evaluation.json").is_file())
    print(f"Verified: {NAME}, {SCENARIOS} public scenarios x {STEPS} steps", flush=True)
    print(f"Output: {OUTPUT}", flush=True)
    return scenarios


def comparison():
    from smart_buildings.run_experiment import verify_run_inputs

    run = read(OUTPUT / "run.json")
    evaluation = read(OUTPUT / "evaluation.json")
    verify_run_inputs(run, strict_source=False)
    refs = read(REFERENCES)
    expected = {key(row) for row in run["scenarios"]}
    if (run["steps"] != STEPS or len(run["scenarios"]) != SCENARIOS
            or expected != set(refs) or [row["name"] for row in run["artifacts"]] != [NAME]):
        raise ValueError("Comparison requires only Fast on all 30 public scenarios at 8640 steps")
    if evaluation["completed_results"] != SCENARIOS or evaluation["expected_results"] != SCENARIOS:
        raise ValueError("Evaluation is incomplete")
    rows = [read(OUTPUT / NAME / s["building"] / s["weather"] / "summary.json")
            for s in run["scenarios"]]
    for scenario, row in zip(run["scenarios"], rows):
        if (key(row) != key(scenario) or row["policy"] != NAME or row["total_steps"] != STEPS
                or not math.isfinite(row["total_reward"])
                or not math.isclose(row["score"], abs(row["total_reward"]) / STEPS,
                                    rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError("Scenario summary does not match the required evaluation")
    score = math.fsum(abs(row["total_reward"]) / STEPS for row in rows) / SCENARIOS
    ranked = next(row for row in evaluation["ranking"] if row["policy"] == NAME)
    if not math.isclose(score, ranked["score"], rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Aggregate score does not match the evaluator")
    baselines = []
    for name in ("bang_bang", "fixed_setpoint", "pid", "pid_water"):
        reference_score = math.fsum(abs(refs[k][name]) / STEPS for k in expected) / SCENARIOS
        baselines.append({"policy": name, "score": reference_score,
                          "fast_improvement_percent": 100 * (reference_score - score) / reference_score,
                          "fast_scenarios_better": sum(abs(row["total_reward"]) < abs(refs[key(row)][name])
                                                       for row in rows)})
    return {"complete": True, "split": "public_train", "policy": NAME,
            "scenarios": SCENARIOS, "steps_per_scenario": STEPS, "score": score,
            "baseline_returns_sha256": hashlib.sha256(REFERENCES.read_bytes()).hexdigest(),
            "baselines": sorted(baselines, key=lambda row: row["score"])}


def print_comparison(report):
    print(f"\nFINAL PUBLIC TRAIN SCORE: {report['score']:.8f} (lower is better)")
    print(f"{'Reference':<18} {'Score':>12} {'Fast improvement':>19} {'Fast wins':>12}")
    for row in report["baselines"]:
        print(f"{row['policy']:<18} {row['score']:>12.8f} "
              f"{row['fast_improvement_percent']:>18.2f}% {row['fast_scenarios_better']:>9}/30")
    print("This score uses public training scenarios; Kaggle evaluates different scenarios.")


def progress():
    scenarios = read(MANIFEST)["train"]
    done = running = failed = completed_steps = 0
    active = []
    for scenario in scenarios:
        folder = OUTPUT / NAME / scenario["building"] / scenario["weather"]
        if (folder / "summary.json").is_file():
            row = read(folder / "summary.json")
            if row["total_steps"] != STEPS:
                raise ValueError(f"Incomplete summary: {folder}")
            done += 1
            completed_steps += STEPS
        elif (folder / "progress.json").is_file():
            row = read(folder / "progress.json")
            completed_steps += row["completed_steps"]
            failed += row["status"] == "failed"
            running += row["status"] == "running"
            active.append(row)
    total_steps = len(scenarios) * STEPS
    print(f"FAST PUBLIC30 | {time.strftime('%H:%M:%S')} | refresh every 10 seconds")
    print(f"Finished: {done}/{len(scenarios)} | In progress: {running} | Failed: {failed} "
          f"| Waiting: {len(scenarios) - done - len(active)}")
    print(f"Steps: {completed_steps:,}/{total_steps:,} ({100 * completed_steps / total_steps:.2f}%)")
    print("Per-scenario progress is saved every 288 steps. Ctrl+C closes this monitor.")
    print(f"\n{'Scenario':<39} {'Steps':>12} {'Percent':>9} {'Elapsed':>10} {'Status':>10}")
    for row in active:
        seconds = int(row["elapsed_seconds"])
        elapsed = f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}"
        print(f"{key(row):<39} {row['completed_steps']:>7}/{STEPS} "
              f"{100 * row['completed_steps'] / STEPS:>8.1f}% {elapsed:>10} {row['status']:>10}")
        if row.get("error"):
            print(f"  {row['error']}")
    if not (OUTPUT / "run.json").exists():
        print("\nWaiting for the evaluation command to start.")
    if (OUTPUT / "evaluation.json").is_file():
        print_comparison(comparison())
        print(f"\nResults: {OUTPUT}")
        return True
    if done == len(scenarios):
        print("\nAll episodes finished; waiting for final input checks and aggregation.")
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--watch", action="store_true", help="Refresh the progress dashboard")
    mode.add_argument("--once", action="store_true", help="Print one progress snapshot")
    mode.add_argument("--check", action="store_true", help="Verify inputs without running episodes")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    if args.watch or args.once:
        while True:
            if args.watch and sys.stdout.isatty():
                print("\033[2J\033[H", end="", flush=True)
            if progress() or args.once:
                return 0
            time.sleep(10)
    preflight()
    if args.check:
        return 0
    if (OUTPUT / "evaluation.json").is_file():
        print_comparison(comparison())
        print(f"\nResults: {OUTPUT}")
        return 0
    command = [sys.executable, "-u", "-X", "utf8", "-m", "smart_buildings.run_experiment",
               "--manifest", str(MANIFEST), "--policy", str(POLICY), "--split", "train",
               "--steps", str(STEPS), "--scenarios", str(SCENARIOS),
               "--workers", str(args.workers), "--output", str(OUTPUT)]
    print(f"Evaluating with {args.workers} workers. Keep evaluation code and data unchanged.", flush=True)
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode:
        return result.returncode
    report = comparison()
    from smart_buildings.run_experiment import write_json
    write_json(OUTPUT / "baseline_comparison.json", report)
    print_comparison(report)
    print(f"\nResults: {OUTPUT}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped. Completed scenario summaries are retained.")
        raise SystemExit(130)
    except (OSError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)

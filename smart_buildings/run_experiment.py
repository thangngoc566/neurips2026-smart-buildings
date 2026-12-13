"""Evaluate frozen policies locally on the exact scenarios in a split manifest.

Run from starter-kit, for example:
    .venv/Scripts/python -m smart_buildings.run_experiment \\
        --output training_runs/local_smoke --split train --steps 288 --scenarios 2

Validation and holdout require all their scenarios and full 8,640-step episodes.
No Kaggle request is made. Existing matching runs can resume; changed inputs
require a new output directory.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time
import tomllib

import numpy as np

from smart_buildings.policy_artifact import (
    file_hash, instantiate_policy, project_path, read_policy_artifact,
)
from smart_buildings.thermal.features import validate_action
from smart_buildings.telemetry import EpisodeTelemetry


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FULL_STEPS = 8640


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def latency_summary(seconds):
    values = np.asarray(seconds, dtype=float) * 1000.0
    return {
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def run_episode(env, policy, steps, progress_callback=None):
    started = time.perf_counter()
    obs, _ = env.reset()
    rewards, policy_times, simulator_times = [], [], []
    spec = env.action_spec()
    with EpisodeTelemetry(env) as telemetry:
        for index in range(steps):
            t0 = time.perf_counter()
            action = validate_action(policy.get_action(obs), spec)
            policy_times.append(time.perf_counter() - t0)
            telemetry.before_step(action, getattr(policy, "diagnostics", None))
            t0 = time.perf_counter()
            obs, reward, terminated, truncated, _ = env.step(action)
            simulator_times.append(time.perf_counter() - t0)
            if not math.isfinite(float(reward)):
                raise ValueError(f"Non-finite reward at step {index + 1}")
            telemetry.after_step(reward)
            rewards.append(float(reward))
            if progress_callback and (len(rewards) % 288 == 0 or len(rewards) == steps):
                progress_callback(len(rewards), time.perf_counter() - started)
            if terminated or truncated:
                if len(rewards) != steps:
                    raise RuntimeError(f"Episode ended after {len(rewards)} of {steps} required steps")
                break
    if len(rewards) != steps:
        raise RuntimeError(f"Episode returned {len(rewards)} of {steps} required steps")
    total_reward = math.fsum(rewards)
    return {
        "total_steps": len(rewards),
        "total_reward": total_reward,
        "avg_reward": total_reward / len(rewards),
        "score": abs(total_reward / len(rewards)),
        "episode_wall_seconds": time.perf_counter() - started,
        "policy_latency_ms": latency_summary(policy_times),
        "simulator_latency_ms": latency_summary(simulator_times),
        "telemetry": telemetry.summary(),
    }


def _load_environment(config_dir):
    from smart_buildings.evaluate import load_hybrid_environment
    # Generated gin files refer to weather/floor plans relative to starter-kit.
    # Each worker is a separate process, so this cannot race another scenario.
    os.chdir(PROJECT_ROOT)
    return load_hybrid_environment(config_dir / "config.gin")


def _create_metadata(env, config_dir):
    from smart_buildings.evaluate import create_building_meta_data
    return create_building_meta_data(env, config_dir)


def run_job(job):
    output = Path(job["summary_path"])
    if output.is_file():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous.get("signature") != job["signature"]:
            raise ValueError(f"Different cached experiment at {output}")
        if previous.get("total_steps") != job["steps"]:
            raise ValueError(f"Incomplete cached episode at {output}")
        return previous
    progress_path = output.with_name("progress.json")
    progress = {
        "policy": job["artifact"]["name"],
        "building": job["scenario"]["building"],
        "weather": job["scenario"]["weather"],
        "target_steps": job["steps"], "completed_steps": 0,
        "status": "running", "elapsed_seconds": 0.0,
    }
    write_json(progress_path, progress)
    started = time.perf_counter()
    env = None
    try:
        config_dir = project_path(job["scenario"]["config_dir"])
        env = _load_environment(config_dir)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        metadata = _create_metadata(env, config_dir)
        policy = instantiate_policy(job["artifact"], metadata, env.action_spec())

        def update(count, elapsed):
            progress.update(completed_steps=count, elapsed_seconds=elapsed)
            write_json(progress_path, progress)

        summary = {
            "signature": job["signature"], "policy": job["artifact"]["name"],
            "building": job["scenario"]["building"], "weather": job["scenario"]["weather"],
            "artifact": job["artifact"],
            **run_episode(env, policy, job["steps"], update),
        }
        summary["job_wall_seconds"] = time.perf_counter() - started
        if isinstance(getattr(policy, "diagnostics", None), dict):
            summary["policy_diagnostics"] = policy.diagnostics
        write_json(output, summary)
        progress.update(status="complete", completed_steps=summary["total_steps"],
                        elapsed_seconds=summary["job_wall_seconds"])
        write_json(progress_path, progress)
        return summary
    except BaseException as error:
        progress.update(status="failed", error=f"{type(error).__name__}: {error}",
                        elapsed_seconds=time.perf_counter() - started)
        write_json(progress_path, progress)
        raise
    finally:
        if env is not None:
            env.close()


def select_scenarios(scenarios, limit=None):
    if limit is None:
        return list(scenarios)
    if not 1 <= limit <= len(scenarios):
        raise ValueError(f"Scenario limit must be between 1 and {len(scenarios)}")
    groups = {}
    for item in scenarios:
        groups.setdefault(item["weather"].rsplit("_", 1)[0], []).append(item)
    ordered = []
    for offset in range(max(map(len, groups.values()))):
        for station_index, station in enumerate(sorted(groups)):
            group = groups[station]
            if offset < len(group):
                ordered.append(group[(offset + station_index) % len(group)])
    return ordered[:limit]


def verify_manifest(manifest, project_root=PROJECT_ROOT):
    hashes = manifest.get("input_hashes")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Manifest must contain prepared input_hashes")
    for name, expected in hashes.items():
        path = project_path(name, project_root)
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"Prepared input changed: {name}")


def validate_request(split, steps, limit):
    if not 1 <= steps <= FULL_STEPS:
        raise ValueError(f"steps must be between 1 and {FULL_STEPS}")
    if split != "train" and (steps != FULL_STEPS or limit is not None):
        raise ValueError("Validation and holdout require all scenarios and 8640 steps")


def aggregate_results(rows, scenarios, names, steps, baseline):
    expected = {(name, item["building"], item["weather"]) for name in names for item in scenarios}
    actual = [(row["policy"], row["building"], row["weather"]) for row in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Result coverage differs from the expected policy/scenario pairs")
    for row in rows:
        if row["total_steps"] != steps or not math.isfinite(row["total_reward"]):
            raise ValueError("Results contain incomplete episodes or non-finite returns")
        score = abs(row["total_reward"] / steps)
        if not math.isfinite(row["score"]) or not math.isclose(row["score"], score, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("Scenario score does not match total_reward / total_steps")
    base = {(r["building"], r["weather"]): r for r in rows if r["policy"] == baseline}
    base_score = math.fsum(row["score"] for row in base.values()) / len(base)
    ranking = []
    for name in names:
        selected = [row for row in rows if row["policy"] == name]
        score = math.fsum(row["score"] for row in selected) / len(selected)
        deltas = [row["score"] - base[(row["building"], row["weather"])]["score"] for row in selected]
        ranking.append({
            "policy": name, "score": score, "scenarios": len(selected),
            "worst_scenario_score": max(row["score"] for row in selected),
            "baseline": baseline,
            "improvement_percent": 100 * (base_score - score) / base_score if base_score else None,
            "scenarios_better": sum(delta < 0 for delta in deltas),
            "scenarios_worse": sum(delta > 0 for delta in deltas),
            "scenarios_equal": sum(delta == 0 for delta in deltas),
        })
    return sorted(ranking, key=lambda item: item["score"])


def runtime_source_hashes(project_root=PROJECT_ROOT):
    """Pin simulation/evaluation code, not unrelated policies or test files.

    Frozen inference sources and weights are pinned separately by artifacts.
    features.py supplies action validation; collect_rollouts supplies RewardCapture.
    """
    root = Path(project_root)
    paths = {root / "smart_buildings" / name for name in (
        "__init__.py", "evaluate.py", "run_experiment.py", "policy_artifact.py",
        "telemetry.py", "collect_rollouts.py", "thermal/features.py",
    )}
    paths.update(path for path in (root / "smart_buildings/smart_control").rglob("*.py")
                 if not (path.name.startswith("test_") or path.name.endswith("_test.py")
                         or path.name == "test_utils.py"))
    return {path.relative_to(root).as_posix(): file_hash(path)
            for path in sorted(paths) if path.is_file()}


def source_fingerprint(project_root=PROJECT_ROOT, *, version=2):
    root = Path(project_root)
    if version == 1:
        # Preserve strict source checking for legacy unfinished runs.
        return digest({path.relative_to(root).as_posix(): file_hash(path)
                       for path in sorted((root / "smart_buildings").rglob("*.py"))})
    if version != 2:
        raise ValueError(f"Unsupported source fingerprint version: {version}")
    return digest(runtime_source_hashes(root))


def environment_identity(project_root=PROJECT_ROOT):
    """Record actual installed versions, interpreter, and dependency lock identity."""
    root = Path(project_root)
    packages = {"numpy", "numba", "pandas", "scipy", "gymnasium", "gin-config", "protobuf"}
    project = root / "pyproject.toml"
    if project.is_file():
        settings = tomllib.loads(project.read_text(encoding="utf-8"))
        packages.update(re.split(r"[<>=!~ ;\[]", dependency, maxsplit=1)[0]
                        for dependency in settings.get("project", {}).get("dependencies", []))
    versions = {}
    for name in sorted(packages):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": sys.version,
        "implementation": platform.python_implementation(),
        "platform": platform.system(), "machine": platform.machine(),
        "packages": versions,
        "project_files": {name: file_hash(root / name) if (root / name).is_file() else None
                          for name in ("pyproject.toml", "uv.lock")},
    }


def verify_run_inputs(run, project_root=PROJECT_ROOT, *, strict_source=True):
    """Check immutable inputs; by default also reject runtime/source drift.

    strict_source=False is for reading completed historical evaluations only.
    The caller must establish completeness. Resume and final aggregation retain
    the strict default, including environment checks for version-2 runs.
    """
    version = run.get("source_fingerprint_version", 1)
    if version not in (1, 2):
        raise ValueError(f"Unsupported source fingerprint version: {version}")
    if version == 2 and digest(run.get("runtime_source_hashes")) != run["source_fingerprint"]:
        raise ValueError("Recorded runtime source hashes do not match the run fingerprint")
    if strict_source:
        if source_fingerprint(project_root, version=version) != run["source_fingerprint"]:
            raise ValueError("Python source changed during evaluation; choose a new output directory")
        if version >= 2 and environment_identity(project_root) != run.get("environment_identity"):
            raise ValueError("Runtime environment changed during evaluation; choose a new output directory")
    manifest_path = project_path(run["manifest_path"], project_root)
    if file_hash(manifest_path) != run["manifest_sha256"]:
        raise ValueError("Scenario manifest changed during evaluation")
    verify_manifest(json.loads(manifest_path.read_text(encoding="utf-8")), project_root)
    for hashes in run["scenario_hashes"].values():
        for name, expected in hashes.items():
            if file_hash(project_path(name, project_root)) != expected:
                raise ValueError(f"Scenario input changed during evaluation: {name}")
    for previous in run["artifacts"]:
        if read_policy_artifact(previous["artifact_path"], project_root) != previous:
            raise ValueError(f"Policy artifact changed during evaluation: {previous['name']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=Path("training_runs/manifest.json"))
    parser.add_argument("--policy", nargs="+", type=Path, default=[Path("configs/policies/pid_kp035.json")])
    parser.add_argument("--baseline", help="Policy name used for paired comparisons (default: first policy)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "holdout"), default="train")
    parser.add_argument("--steps", type=int, default=FULL_STEPS)
    parser.add_argument("--scenarios", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        validate_request(args.split, args.steps, args.scenarios)
        if args.workers < 1:
            raise ValueError("workers must be positive")
        manifest_path = project_path(args.manifest)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        verify_manifest(manifest)
        artifacts = [read_policy_artifact(path) for path in args.policy]
        names = [item["name"] for item in artifacts]
        if len(set(names)) != len(names):
            raise ValueError("Each policy artifact must have a distinct name")
        baseline = args.baseline or names[0]
        if baseline not in names:
            raise ValueError("baseline must name one of the evaluated policies")
        scenarios = select_scenarios(manifest[args.split], args.scenarios)
        if not scenarios:
            raise ValueError("Selected split is empty")
        pairs = [(item["building"], item["weather"]) for item in scenarios]
        if len(set(pairs)) != len(pairs):
            raise ValueError("Manifest contains duplicate scenarios")
        scenario_hashes = {}
        for item in scenarios:
            for name in ("building", "weather"):
                if Path(item[name]).name != item[name] or item[name] in (".", ".."):
                    raise ValueError("Scenario identifiers must be simple folder names")
            config_dir = project_path(item["config_dir"])
            files = sorted(path for path in config_dir.rglob("*") if path.is_file())
            if not (config_dir / "config.gin").is_file():
                raise ValueError(f"Missing config.gin: {config_dir}")
            scenario_hashes[f"{item['building']}/{item['weather']}"] = {
                path.relative_to(PROJECT_ROOT).as_posix(): file_hash(path) for path in files
            }
        run = {
            "schema_version": 2, "split": args.split, "steps": args.steps,
            "smoke_test": args.steps != FULL_STEPS,
            "local_only": True, "baseline": baseline,
            "manifest_path": manifest_path.relative_to(PROJECT_ROOT).as_posix(),
            "manifest_sha256": file_hash(manifest_path), "scenarios": scenarios,
            "artifacts": artifacts, "scenario_hashes": scenario_hashes,
            "source_fingerprint_version": 2,
            "runtime_source_hashes": runtime_source_hashes(),
            "source_fingerprint": source_fingerprint(),
            "environment_identity": environment_identity(),
        }
        output = project_path(args.output)
        run_path = output / "run.json"
        if run_path.is_file():
            if json.loads(run_path.read_text(encoding="utf-8")) != run:
                raise ValueError("Output contains a different experiment; choose a new --output directory")
        elif output.exists() and any(output.iterdir()):
            raise ValueError("Output is not empty and has no run.json; choose a new --output directory")
        write_json(run_path, run)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))

    jobs = []
    for item in scenarios:
        for artifact in artifacts:
            job = {
                "artifact": artifact, "scenario": item, "steps": args.steps,
                "signature": digest({"run": run, "policy": artifact["name"], "scenario": item}),
                "summary_path": str(output / artifact["name"] / item["building"] / item["weather"] / "summary.json"),
            }
            jobs.append(job)
    print(f"LOCAL {args.split}: {len(artifacts)} policies x {len(scenarios)} scenarios x {args.steps} steps", flush=True)
    if run["smoke_test"]:
        print("SMOKE TEST: short-horizon scores are not comparable to full-episode scores.", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_job, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            print(f"[{index}/{len(jobs)}] {row['policy']} {row['building']}/{row['weather']} score={row['score']:.6f}", flush=True)
    verify_run_inputs(run)
    ranking = aggregate_results(rows, scenarios, names, args.steps, baseline)
    rows.sort(key=lambda row: (row["policy"], row["building"], row["weather"]))
    fields = ["policy", "building", "weather", "total_steps", "score", "total_reward", "episode_wall_seconds", "job_wall_seconds", "policy_p50_ms", "policy_p95_ms", "policy_max_ms"]
    with (output / "scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            compact = {name: row[name] for name in fields if name in row}
            compact.update(policy_p50_ms=row["policy_latency_ms"]["p50"],
                           policy_p95_ms=row["policy_latency_ms"]["p95"],
                           policy_max_ms=row["policy_latency_ms"]["max"])
            writer.writerow(compact)
    write_json(output / "ranking.json", ranking)
    write_json(output / "evaluation.json", {
        "split": args.split, "steps": args.steps, "smoke_test": run["smoke_test"],
        "expected_results": len(jobs), "completed_results": len(rows),
        "baseline": baseline, "ranking": ranking,
    })
    print(f"Saved local evaluation to {output}", flush=True)


if __name__ == "__main__":
    main()

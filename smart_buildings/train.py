"""Search global controller parameters and evaluate one frozen candidate.

Examples (from starter-kit):
    python -m smart_buildings.train --output training_runs/round_00 \
        --steps 288 --scenarios 2
    python -m smart_buildings.train --output training_runs/round_01 \
        --steps 2016 --scenarios 5 --trials 8 --workers 2
    python -m smart_buildings.train --output training_runs/round_01_validation \
        --split validation --steps 8640 \
        --parameters training_runs/round_01/best_policy.json --workers 2

Each invocation writes resumable per-scenario summaries, ranked scores and a
candidate artifact. Short runs use their actual step count. Selection on train
is provisional. Use full validation runs before choosing a submission.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def source_hash():
    result = hashlib.sha256()
    for path in sorted((PROJECT_ROOT / "smart_buildings").rglob("*.py")):
        result.update(path.relative_to(PROJECT_ROOT).as_posix().encode())
        result.update(path.read_bytes())
    return result.hexdigest()


def candidates(count, seed, artifact=None):
    """Reference plus interpretable ablations, followed by a seeded search."""
    if artifact is not None:
        params = dict(artifact["parameters"])
        return [("baseline", {})] + ([("selected", params)] if params else [])
    initial = [
        ("baseline", {}),
        ("lower_gain", {"kp": 0.35}),
        ("higher_gain", {"kp": 0.65}),
        ("faster_damper", {"zone_damper_full_k": 1.25}),
        ("gentler_reheat", {"reheat_full_k": 3.0}),
        ("lower_water", {"water_reset_full_k": 6.0}),
        ("water_demand", {"water_effort_quantile": 0.5}),
        ("zone_tail", {"tail_weight": 0.5}),
    ]
    from smart_buildings.baselines.tunable_policy import TunablePolicy

    rng = random.Random(seed)
    while len(initial) < count:
        params = {key: rng.uniform(low, high)
                  for key, (low, high) in TunablePolicy.PARAMETER_RANGES.items()}
        initial.append((f"search_{len(initial):03d}", params))
    return initial[:count]


def select_scenarios(scenarios, limit):
    """Select distinct climates and alternate buildings for a short screen."""
    if limit is None:
        return scenarios
    groups = {}
    for item in scenarios:
        station = item["weather"].rsplit("_", 1)[0]
        groups.setdefault(station, []).append(item)
    ordered = []
    for offset in range(max(map(len, groups.values()))):
        for station_index, station in enumerate(sorted(groups)):
            group = groups[station]
            if offset < len(group):
                ordered.append(group[(offset + station_index) % len(group)])
    return ordered[:limit]


def export_submission(output, parameters):
    """Package NumPy-only controllers and a Kaggle inference-server notebook."""
    modules = ("pid.py", "pid_plus.py", "tunable_policy.py")
    parts = []
    for filename in modules:
        source = (PROJECT_ROOT / "smart_buildings/baselines" / filename).read_text(encoding="utf-8")
        lines = [line for line in source.splitlines()
                 if not line.startswith("from smart_buildings.baselines.")]
        parts.append("\n".join(lines))
    parts.append(
        "class TransferPolicy(TunablePolicy):\n"
        "    def __init__(self, building_meta_data, action_spec):\n"
        f"        super().__init__(building_meta_data, action_spec, {parameters!r})\n"
    )
    source = "\n\n".join(parts) + "\n"
    (output / "submission_policy.py").write_text(source, encoding="utf-8")
    gateway = (
        "from kaggle_evaluation import smart_buildings_inference_server\n\n"
        "class MyPolicy(smart_buildings_inference_server.Policy):\n"
        "    def __init__(self, building_meta_data, action_spec):\n"
        "        super().__init__(building_meta_data, action_spec)\n"
        "        self.controller = TransferPolicy(building_meta_data, action_spec)\n\n"
        "    def get_action(self, obs):\n"
        "        return self.controller.get_action(obs)\n\n"
        "smart_buildings_inference_server.SmartBuildingsInferenceServer(MyPolicy).run()\n"
    )
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                    "name": "python3"}},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "id": "round-info",
             "source": ["# Frozen HVAC policy\n", "Run in the competition notebook environment, "
                        "using its current inference-server template. Internet access must be off.\n"]},
            {"cell_type": "code", "metadata": {}, "id": "controller", "outputs": [],
             "execution_count": None, "source": source.splitlines(keepends=True)},
            {"cell_type": "code", "metadata": {}, "id": "gateway", "outputs": [],
             "execution_count": None, "source": gateway.splitlines(keepends=True)},
        ],
    }
    write_json(output / "submission_notebook.ipynb", notebook)


def run_job(job):
    # Gin holds process-global state, so workers are processes, never threads.
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from smart_buildings.baselines.tunable_policy import TunablePolicy

    output = Path(job["summary_path"])
    if output.exists():
        previous = read_json(output)
        if previous.get("signature") == job["signature"]:
            return previous

    config_dir = PROJECT_ROOT / job["scenario"]["config_dir"]
    started = time.perf_counter()
    progress_path = output.with_name("progress.json")
    progress = {
        "candidate": job["candidate"],
        "building": job["scenario"]["building"],
        "weather": job["scenario"]["weather"],
        "target_steps": job["steps"],
        "completed_steps": 0,
        "elapsed_seconds": 0.0,
        "finished": False,
    }
    write_json(progress_path, progress)
    env = load_hybrid_environment(config_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    metadata = create_building_meta_data(env, config_dir)
    policy = TunablePolicy(metadata, env.action_spec(), job["parameters"])
    obs, _ = env.reset()
    rewards = []
    for _ in range(job["steps"]):
        obs, reward, terminated, truncated, _ = env.step(policy.get_action(obs))
        if not math.isfinite(float(reward)):
            raise ValueError(f"Non-finite reward for {job['scenario']}")
        rewards.append(float(reward))
        if len(rewards) % 288 == 0 or len(rewards) == job["steps"]:
            progress.update(completed_steps=len(rewards),
                            elapsed_seconds=time.perf_counter() - started)
            write_json(progress_path, progress)
        if terminated or truncated:
            break
    if len(rewards) != job["steps"]:
        raise RuntimeError(f"Episode ended after {len(rewards)} of {job['steps']} steps")
    summary = {
        "signature": job["signature"],
        "candidate": job["candidate"],
        "parameters": job["parameters"],
        "building": job["scenario"]["building"],
        "weather": job["scenario"]["weather"],
        "total_steps": len(rewards),
        "total_reward": sum(rewards),
        "avg_reward": sum(rewards) / len(rewards),
        "score": abs(sum(rewards) / len(rewards)),
        "elapsed_seconds": time.perf_counter() - started,
    }
    env.close()
    write_json(output, summary)
    progress["finished"] = True
    write_json(progress_path, progress)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=Path("training_runs/manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "holdout"), default="train")
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument("--scenarios", type=int)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--parameters", type=Path)
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= 8640 or args.trials < 1 or args.workers < 1:
        parser.error("steps must be 1..8640; trials and workers must be positive")
    if args.scenarios is not None and args.scenarios < 1:
        parser.error("scenarios must be positive")
    if args.split != "train" and args.trials > 1:
        parser.error("parameter search is available on the train split only")
    if args.split == "holdout" and (args.steps != 8640 or args.scenarios is not None):
        parser.error("holdout requires all scenarios and 8640 steps")
    if args.split != "train" and args.parameters is None:
        parser.error("validation and holdout require a frozen --parameters artifact")
    if args.parameters and args.trials != 1:
        parser.error("--parameters evaluates a frozen candidate; leave --trials at 1")

    os.chdir(PROJECT_ROOT)
    manifest = read_json(PROJECT_ROOT / args.manifest)
    for name, expected in manifest["input_hashes"].items():
        path = PROJECT_ROOT / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            parser.error(f"prepared input changed: {name}; prepare a new experiment manifest")
    scenarios = select_scenarios(manifest[args.split], args.scenarios)
    if not scenarios:
        parser.error("selected split has no scenarios")
    artifact = read_json(PROJECT_ROOT / args.parameters) if args.parameters else None
    options = candidates(args.trials, args.seed, artifact)
    output = PROJECT_ROOT / args.output
    provenance = {"source_hash": source_hash(), "manifest_hash": digest(manifest)}
    run = {**provenance, "split": args.split, "steps": args.steps,
           "scenarios": scenarios, "candidates": options, "seed": args.seed}
    run_path = output / "run.json"
    if run_path.exists() and read_json(run_path) != json.loads(json.dumps(run)):
        parser.error("output contains a different experiment; choose a new --output directory")
    write_json(run_path, run)

    jobs = []
    for candidate, params in options:
        for scenario in scenarios:
            config_dir = PROJECT_ROOT / scenario["config_dir"]
            # The manifest also fingerprints the weather CSV and source YAMLs.
            input_hash = hashlib.sha256()
            for filename in ("config.gin", "floor_plan.npy", "zone_map.npy"):
                input_hash.update((config_dir / filename).read_bytes())
            job = {"candidate": candidate, "parameters": params, "scenario": scenario,
                   "steps": args.steps,
                   "signature": digest({**provenance, "parameters": params,
                                        "scenario": scenario, "steps": args.steps,
                                        "inputs": input_hash.hexdigest()}),
                   "summary_path": str(output / candidate / scenario["building"] /
                                       scenario["weather"] / "summary.json")}
            jobs.append(job)
    if args.split != "train":
        # Pair baseline and candidate episodes so validation comparisons arrive early.
        jobs.sort(key=lambda job: (job["scenario"]["building"],
                                   job["scenario"]["weather"], job["candidate"]))
    print(f"{args.split}: {len(options)} candidates x {len(scenarios)} scenarios x "
          f"{args.steps} steps; {args.workers} worker(s)", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_job, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), start=1):
            summary = future.result()
            rows.append(summary)
            print(f"[{index}/{len(jobs)}] {summary['candidate']} "
                  f"{summary['building']}/{summary['weather']} "
                  f"score={summary['score']:.6f}", flush=True)
    rows.sort(key=lambda row: (row["candidate"], row["building"], row["weather"]))
    baseline = {(row["building"], row["weather"]): row["score"]
                for row in rows if row["candidate"] == "baseline"}
    ranked = []
    for candidate, params in options:
        selected = [row for row in rows if row["candidate"] == candidate]
        score = sum(row["score"] for row in selected) / len(selected)
        base_score = sum(baseline.values()) / len(baseline)
        ranked.append({"candidate": candidate, "parameters": params, "score": score,
                       "improvement_percent": (100 * (base_score - score) / base_score
                                               if base_score else 0.0),
                       "worst_scenario_score": max(row["score"] for row in selected)})
    ranked.sort(key=lambda item: item["score"])
    write_json(output / "ranking.json", ranked)
    with (output / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
        columns = ["candidate", "building", "weather", "total_steps", "score",
                   "total_reward", "elapsed_seconds"]
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    winner = ranked[0]
    if args.split == "holdout":
        frozen = next(item for item in ranked if item["parameters"] == artifact["parameters"])
        write_json(output / "evaluation.json", {
            "frozen_policy": frozen, "baseline": next(row for row in ranked
                                                       if row["candidate"] == "baseline"),
            "split": args.split, "steps": args.steps, **provenance,
        })
        print(f"Saved frozen holdout evaluation in {output / 'evaluation.json'}", flush=True)
        return
    write_json(output / "best_policy.json", {
        "policy_class": "smart_buildings.baselines.tunable_policy.TunablePolicy",
        "parameters": winner["parameters"],
        "selection": {"split": args.split, "steps": args.steps,
                      "scenarios": len(scenarios), "score": winner["score"],
                      "candidate": winner["candidate"], **provenance},
    })
    export_submission(output, winner["parameters"])
    print(f"Saved {output / 'ranking.json'}; best={winner['candidate']} "
          f"score={winner['score']:.6f}", flush=True)


if __name__ == "__main__":
    main()

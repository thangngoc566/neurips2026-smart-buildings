"""Collect reproducible, delay-preserving TRAIN trajectories for thermal fitting.

Raw observations are stored at T+1 instants, while commands and rewards have T
rows. Sensor/action alignment is deliberately left to model fitting. No physical
simulator state is read. Validation and holdout are never collection inputs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from smart_buildings.policy_artifact import (
    file_hash, instantiate_policy, project_path, read_policy_artifact,
)
from smart_buildings.thermal.features import validate_action


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("baseline", "explore")
COMPONENT_NAMES = ("comfort_regret", "energy_cost", "carbon_emission")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, datetime.tzinfo):
        return str(getattr(value, "zone", value))
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [json_value(item) for item in sorted(value)]
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_value(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def train_scenarios(manifest, limit):
    """Select different climates and rotate buildings, always from train."""
    scenarios = manifest.get("train", [])
    if not scenarios:
        raise ValueError("Prepared manifest has no train scenarios")
    if limit is not None and not 1 <= limit <= len(scenarios):
        raise ValueError(f"scenarios must be between 1 and {len(scenarios)}")
    pairs = [(item["building"], item["weather"]) for item in scenarios]
    if len(pairs) != len(set(pairs)):
        raise ValueError("Prepared train scenarios contain duplicates")
    for item in scenarios:
        for field in ("building", "weather"):
            if not isinstance(item[field], str) or Path(item[field]).name != item[field] or item[field] in (".", ".."):
                raise ValueError("Scenario identifiers must be simple folder names")
    if limit is None:
        return list(scenarios)
    groups = {}
    for item in scenarios:
        groups.setdefault(item["weather"].rsplit("_", 1)[0], []).append(item)
    ordered = []
    for offset in range(max(map(len, groups.values()))):
        for index, station in enumerate(sorted(groups)):
            group = groups[station]
            if offset < len(group):
                ordered.append(group[(offset + index) % len(group)])
    return ordered[:limit]


class RewardCapture:
    """Tap the response from the existing reward call, without recomputing it."""

    def __init__(self, reward_function):
        self.reward_function = reward_function
        self.original = reward_function.compute_reward
        self.response = None
        self.calls = 0

    def __enter__(self):
        def captured(*args, **kwargs):
            response = self.original(*args, **kwargs)
            self.response = response
            self.calls += 1
            return response
        self.reward_function.compute_reward = captured
        return self

    def __exit__(self, *exc):
        self.reward_function.compute_reward = self.original

    def begin_step(self):
        self.response = None
        self.calls = 0

    def components(self):
        if self.calls != 1 or self.response is None:
            raise RuntimeError(f"Expected exactly one reward call per step; observed {self.calls}")
        response = self.response
        result = np.asarray([
            -response.normalized_productivity_regret,
            response.normalized_energy_cost,
            response.normalized_carbon_emission,
        ], dtype=np.float64)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite reward components")
        return result


class ExplorationProfile:
    """Hold bounded perturbations for blocks while advancing PID once per step."""

    def __init__(self, metadata, seed, block_steps=12):
        self.metadata = metadata
        self.rng = np.random.default_rng(seed)
        self.block_steps = block_steps
        self.block = -1
        self.offsets = None
        self.mode = None

    def apply(self, action, step):
        result = {key: np.array(value, copy=True) for key, value in action.items()}
        continuous, discrete = result["continuous_action"], result["discrete_action"]
        block = step // self.block_steps
        if block != self.block:
            self.block = block
            self.offsets = self.rng.uniform(-0.18, 0.18, len(continuous))
            self.mode = ("cool", "heat", "perturb", "perturb", "perturb")[block % 5]
        meta = self.metadata
        for index in meta.get("pressure_indices", []):
            continuous[index] += self.offsets[index]
        for index in meta.get("recirculation_indices", []):
            continuous[index] += self.offsets[index]
        for fields in meta.get("zone_action_indices", {}).values():
            for index in fields.values():
                continuous[index] += self.offsets[index]
        ahus = list(meta.get("ahu_zone_assignments", {}))
        if ahus and self.mode in ("cool", "heat"):
            ahu_index = (block // 5) % len(ahus)
            # The official hybrid layout puts one run bit per AHU then pump.
            if len(discrete) != len(ahus) + 1:
                raise ValueError("Unsupported discrete layout for exploration")
            discrete[ahu_index] = 1
            continuous[meta["temp_indices"][ahu_index]] = -0.5 if self.mode == "cool" else 1.0
            continuous[meta["pressure_indices"][ahu_index]] = -0.6
            recirc = meta.get("recirculation_indices", [])
            if ahu_index < len(recirc):
                continuous[recirc[ahu_index]] = 1.0
            for room in meta["ahu_zone_assignments"][ahus[ahu_index]]:
                zone = room.replace("room_", "VAV_", 1)
                indices = meta.get("zone_action_indices", {}).get(zone, {})
                if "supply_air_damper_percentage_command" in indices:
                    continuous[indices["supply_air_damper_percentage_command"]] = 0.0
                if "reheat_valve_percentage_command" in indices:
                    continuous[indices["reheat_valve_percentage_command"]] = -1.0 if self.mode == "cool" else 0.0
            if self.mode == "heat":
                discrete[-1] = 1
                continuous[meta.get("water_indices", [])] = 0.0
                pressure = meta.get("pressure_indices", [])
                if len(pressure) == len(ahus) + 1:
                    continuous[pressure[-1]] = 0.0
        result["continuous_action"] = np.clip(continuous, -1.0, 1.0)
        return result


def collect_episode(env, policy, metadata, steps, profile, seed, progress_callback=None):
    if profile not in PROFILES or not 1 <= steps <= 8640:
        raise ValueError("Use a known collection profile and 1..8640 steps")
    obs, _ = env.reset()
    obs = np.asarray(obs, dtype=np.float32)
    if obs.ndim != 1 or not np.isfinite(obs).all():
        raise ValueError("Invalid initial observation")
    observations = [np.array(obs, copy=True)]
    continuous, discrete, rewards, components, terminated_flags, truncated_flags = [], [], [], [], [], []
    exploration = ExplorationProfile(metadata, seed) if profile == "explore" else None
    started = time.perf_counter()
    with RewardCapture(env.reward_function) as capture:
        for step in range(steps):
            action = policy.get_action(obs)
            if exploration is not None:
                action = exploration.apply(action, step)
            action = validate_action(action, env.action_spec())
            # Copy before env.step so a mutable environment cannot alter commands.
            continuous.append(action["continuous_action"].copy())
            discrete.append(action["discrete_action"].copy())
            capture.begin_step()
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_obs = np.asarray(next_obs, dtype=np.float32)
            if next_obs.shape != observations[0].shape or not np.isfinite(next_obs).all():
                raise ValueError(f"Invalid observation at step {step + 1}")
            if not np.isfinite(reward):
                raise ValueError(f"Non-finite reward at step {step + 1}; discard this episode")
            components.append(capture.components())
            rewards.append(float(reward))
            terminated_flags.append(bool(terminated))
            truncated_flags.append(bool(truncated))
            observations.append(next_obs.copy())
            obs = next_obs
            if progress_callback and ((step + 1) % 288 == 0 or step + 1 == steps):
                progress_callback(step + 1, time.perf_counter() - started)
            if terminated or truncated:
                if step + 1 != steps:
                    raise RuntimeError(f"Collection ended after {step + 1} of {steps} required steps")
                break
    return {
        "observations": np.asarray(observations, dtype=np.float32),
        "continuous_action": np.asarray(continuous, dtype=np.float32),
        "discrete_action": np.asarray(discrete, dtype=np.int32),
        "rewards": np.asarray(rewards, dtype=np.float64),
        "reward_components": np.asarray(components, dtype=np.float64),
        "terminated": np.asarray(terminated_flags, dtype=bool),
        "truncated": np.asarray(truncated_flags, dtype=bool),
    }


def collect_job(job):
    output = Path(job["output"])
    episode_dir = output / "episodes" / job["scenario"]["building"] / job["scenario"]["weather"] / job["profile"]
    summary_path = episode_dir / "summary.json"
    if summary_path.is_file():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if previous.get("signature") != job["signature"]:
            raise ValueError(f"Existing episode has different inputs: {episode_dir}")
        record = previous["episode"]
        for path_key, hash_key in (("data", "sha256"), ("metadata", "metadata_sha256")):
            if file_hash(output / record[path_key]) != record[hash_key]:
                raise ValueError(f"Cached dataset file changed: {record[path_key]}")
        return record
    episode_dir.mkdir(parents=True, exist_ok=True)
    progress_path = episode_dir / "progress.json"
    progress = {"scenario": job["scenario"], "profile": job["profile"], "target_steps": job["steps"],
                "completed_steps": 0, "status": "running"}
    write_json(progress_path, progress)
    env = None
    started = time.perf_counter()
    try:
        from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
        os.chdir(PROJECT_ROOT)
        np.random.seed(job["seed"])
        config_dir = project_path(job["scenario"]["config_dir"])
        env = load_hybrid_environment(config_dir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        metadata = create_building_meta_data(env, config_dir)
        policy = instantiate_policy(job["policy"], metadata, env.action_spec())

        def update(count, elapsed):
            progress.update(completed_steps=count, elapsed_seconds=elapsed)
            write_json(progress_path, progress)

        data = collect_episode(env, policy, metadata, job["steps"], job["profile"], job["seed"], update)
        metadata_path = episode_dir / "metadata.json"
        write_json(metadata_path, {"building_meta_data": metadata, "scenario": job["scenario"],
                                  "profile": job["profile"], "steps": job["steps"], "policy": job["policy"],
                                  "seed": job["seed"], "observation_delay_steps": 1,
                                  "reward_component_names": list(COMPONENT_NAMES)})
        data_path = episode_dir / "rollout.npz"
        temporary = episode_dir / "rollout.tmp.npz"
        np.savez_compressed(temporary, **data)
        temporary.replace(data_path)
        record = {"data": data_path.relative_to(output).as_posix(),
                  "metadata": metadata_path.relative_to(output).as_posix(),
                  "sha256": file_hash(data_path), "metadata_sha256": file_hash(metadata_path),
                  "building": job["scenario"]["building"], "weather": job["scenario"]["weather"],
                  "profile": job["profile"], "steps": job["steps"]}
        write_json(summary_path, {"signature": job["signature"], "episode": record,
                                  "elapsed_seconds": time.perf_counter() - started})
        progress.update(status="complete", completed_steps=job["steps"],
                        elapsed_seconds=time.perf_counter() - started)
        write_json(progress_path, progress)
        return record
    except BaseException as error:
        progress.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(progress_path, progress)
        raise
    finally:
        if env is not None:
            env.close()


def verify_prepared_inputs(manifest):
    hashes = manifest.get("input_hashes", {})
    if not hashes:
        raise ValueError("Prepared manifest has no input hashes")
    for name, expected in hashes.items():
        if file_hash(project_path(name)) != expected:
            raise ValueError(f"Prepared input changed: {name}")


def collection_source_hashes():
    paths = [Path(__file__), PROJECT_ROOT / "smart_buildings/evaluate.py",
             PROJECT_ROOT / "smart_buildings/thermal/features.py",
             PROJECT_ROOT / "smart_buildings/policy_artifact.py"]
    paths.extend((PROJECT_ROOT / "smart_buildings/smart_control").rglob("*.py"))
    return {path.relative_to(PROJECT_ROOT).as_posix(): file_hash(path) for path in sorted(set(paths))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("training_runs/manifest.json"))
    parser.add_argument("--policy", type=Path, default=Path("configs/policies/pid_kp035.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train",), default="train")
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument("--scenarios", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args(argv)
    try:
        if not 2 <= args.steps <= 8640 or args.workers < 1 or not 0 <= args.seed < 2**32:
            raise ValueError("Use 2..8640 steps, positive workers and a uint32 seed")
        if len(set(args.profiles)) != len(args.profiles):
            raise ValueError("Collection profiles must be distinct")
        manifest_path = project_path(args.manifest)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        verify_prepared_inputs(manifest)
        scenarios = train_scenarios(manifest, args.scenarios)
        policy = read_policy_artifact(args.policy)
        scenario_hashes = {}
        for item in scenarios:
            config_dir = project_path(item["config_dir"])
            if not (config_dir / "config.gin").is_file():
                raise ValueError(f"Missing config.gin: {config_dir}")
            for path in sorted(config_dir.rglob("*")):
                if path.is_file():
                    scenario_hashes[path.relative_to(PROJECT_ROOT).as_posix()] = file_hash(path)
        output = project_path(args.output)
        run = {"schema_version": 1, "split": "train", "steps": args.steps,
               "scenarios": scenarios, "profiles": args.profiles, "seed": args.seed,
               "policy": policy, "prepared_manifest": manifest_path.relative_to(PROJECT_ROOT).as_posix(),
               "prepared_manifest_sha256": file_hash(manifest_path),
               "scenario_hashes": scenario_hashes, "source_hashes": collection_source_hashes(),
               "observation_delay_steps": 1, "reward_component_names": list(COMPONENT_NAMES)}
        run_path = output / "run.json"
        if run_path.exists():
            if json.loads(run_path.read_text(encoding="utf-8")) != run:
                raise ValueError("Output contains a different collection run; choose a new --output")
        elif output.exists() and any(output.iterdir()):
            raise ValueError("Output is not empty; choose a new --output")
        write_json(run_path, run)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))

    jobs = []
    for scenario in scenarios:
        scenario_seed = (args.seed + int(digest(scenario)[:8], 16)) % 2**32
        for profile in args.profiles:
            job = {"output": str(output), "scenario": scenario, "profile": profile,
                   "steps": args.steps, "seed": scenario_seed, "policy": policy}
            job["signature"] = digest({"run": run, "scenario": scenario, "profile": profile})
            jobs.append(job)
    print(f"TRAIN collection: {len(scenarios)} scenarios x {len(args.profiles)} profiles x {args.steps} steps", flush=True)
    episodes = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(collect_job, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), 1):
            episode = future.result()
            episodes.append(episode)
            print(f"[{index}/{len(jobs)}] {episode['building']}/{episode['weather']}/{episode['profile']}", flush=True)
    # A fitting manifest is published only when every expected episode completed.
    verify_prepared_inputs(manifest)
    if file_hash(manifest_path) != run["prepared_manifest_sha256"] or collection_source_hashes() != run["source_hashes"]:
        raise ValueError("Collection inputs/code changed while collecting; no fitting manifest published")
    if read_policy_artifact(args.policy) != policy:
        raise ValueError("Policy artifact changed while collecting")
    for name, expected in scenario_hashes.items():
        if file_hash(project_path(name)) != expected:
            raise ValueError(f"Scenario changed while collecting: {name}")
    episodes.sort(key=lambda row: (row["building"], row["weather"], row["profile"]))
    expected = {(item["building"], item["weather"], profile) for item in scenarios for profile in args.profiles}
    actual = {(item["building"], item["weather"], item["profile"]) for item in episodes}
    if actual != expected or len(episodes) != len(expected):
        raise ValueError("Collection episode coverage is incomplete")
    write_json(output / "manifest.json", {**run, "episodes": episodes,
                                          "transitions": len(episodes) * args.steps})
    print(f"Saved TRAIN dataset to {output / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()

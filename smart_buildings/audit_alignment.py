"""Audit sensor timing on a short TRAIN rollout before fitting a thermal model.

The physical temperatures read here are simulator-only diagnostic values. They
must never become policy inputs or be mixed into the normal training dataset.
Nothing in this command changes the simulator or competition reward.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def alignment_report(before, after, returned, tolerance=1e-4):
    """Distinguish a delayed sensor from an aligned one, ignoring flat steps."""
    before, after, returned = (
        np.asarray(values, dtype=np.float64) for values in (before, after, returned)
    )
    if before.ndim != 2 or before.shape != after.shape or before.shape != returned.shape:
        raise ValueError("Expected matching nonempty [step, zone] temperature arrays")
    if not before.size or not all(np.isfinite(x).all() for x in (before, after, returned)):
        raise ValueError("Temperature diagnostics must be finite and nonempty")
    changing = np.max(np.abs(after - before), axis=1) > tolerance
    pre_error = np.abs(returned - before)
    post_error = np.abs(returned - after)
    result = "inconclusive"
    if np.any(changing):
        if np.max(pre_error[changing]) <= tolerance:
            result = "next_observation_matches_pre_step_physical_state"
        elif np.max(post_error[changing]) <= tolerance:
            result = "next_observation_matches_post_step_physical_state"
    return {
        "result": result,
        "informative_steps": int(np.sum(changing)),
        "steps": int(before.shape[0]),
        "zones": int(before.shape[1]),
        "tolerance_kelvin": tolerance,
        "mean_error_vs_pre_step_kelvin": float(np.mean(pre_error)),
        "max_error_vs_pre_step_kelvin": float(np.max(pre_error)),
        "mean_error_vs_post_step_kelvin": float(np.mean(post_error)),
        "max_error_vs_post_step_kelvin": float(np.max(post_error)),
        "diagnostic_only": True,
    }


def cooling_pulse(action, metadata):
    """A brief, valid intervention using the documented AHU-then-pump layout."""
    result = {key: np.array(value, copy=True) for key, value in action.items()}
    continuous = result["continuous_action"]
    discrete = result["discrete_action"]
    if len(discrete) != len(metadata["temp_indices"]) + 1:
        raise ValueError("Unexpected discrete layout for the diagnostic pulse")
    discrete[:] = 1
    discrete[-1] = 0  # Hot-water pump: cooling-only intervention.
    continuous[metadata["temp_indices"]] = -1.0
    continuous[metadata["pressure_indices"]] = -0.5
    continuous[metadata["recirculation_indices"]] = 1.0
    continuous[metadata["water_indices"]] = -1.0
    for indices in metadata["zone_action_indices"].values():
        damper = indices.get("supply_air_damper_percentage_command")
        reheat = indices.get("reheat_valve_percentage_command")
        if damper is not None:
            continuous[damper] = 1.0
        if reheat is not None:
            continuous[reheat] = -1.0
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("training_runs/manifest.json"))
    parser.add_argument("--building", default="building_train_1")
    parser.add_argument("--weather", default="atlanta_2")
    parser.add_argument("--policy", type=Path, default=Path("configs/policies/pid_kp035.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--pulse-start", type=int, default=8)
    parser.add_argument("--pulse-steps", type=int, default=4)
    args = parser.parse_args(argv)
    if not 4 <= args.steps <= 288:
        parser.error("use 4..288 steps for this diagnostic")
    if args.pulse_start < 0 or args.pulse_steps < 1 or args.pulse_start + args.pulse_steps > args.steps:
        parser.error("the cooling pulse must fit inside the diagnostic rollout")
    output = PROJECT_ROOT / args.output
    if output.exists() and any(output.iterdir()):
        parser.error("output is not empty; choose a new diagnostic directory")
    manifest_path = PROJECT_ROOT / args.manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    matches = [x for x in manifest["train"]
               if x["building"] == args.building and x["weather"] == args.weather]
    if len(matches) != 1:
        parser.error("select exactly one scenario from the TRAIN split")
    for name, expected in manifest["input_hashes"].items():
        path = PROJECT_ROOT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            parser.error(f"prepared input changed: {name}")

    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from smart_buildings.policy_artifact import instantiate_policy, read_policy_artifact
    from smart_buildings.thermal.features import BuildingAdapter

    config_dir = PROJECT_ROOT / matches[0]["config_dir"]
    artifact = read_policy_artifact(PROJECT_ROOT / args.policy, project_root=PROJECT_ROOT)
    output.mkdir(parents=True, exist_ok=True)
    # Scenario gin files contain project-relative asset paths.
    os.chdir(PROJECT_ROOT)
    env = load_hybrid_environment(config_dir / "config.gin")
    started = time.perf_counter()
    try:
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        metadata = create_building_meta_data(env, config_dir)
        adapter = BuildingAdapter(metadata, env.action_spec())
        policy = instantiate_policy(artifact, metadata, env.action_spec(), project_root=PROJECT_ROOT)
        obs, _ = env.reset()
        observations = [np.array(obs, copy=True)]
        before, after, returned, continuous, discrete, rewards = [], [], [], [], [], []
        rows = []

        def physical_temperatures():
            # Privileged simulator access is isolated to this diagnostic helper.
            temperatures = env.building.simulator.building.get_zone_average_temps()
            return np.asarray([temperatures[z.replace("VAV_", "room_", 1)]
                               for z in adapter.zone_ids], dtype=np.float64)

        for step in range(args.steps):
            timestamp = str(env.building.current_timestamp)
            pre = physical_temperatures()
            action = policy.get_action(obs)  # Advance PID state once per real step.
            mode = "cooling_pulse" if args.pulse_start <= step < args.pulse_start + args.pulse_steps else "pid"
            if mode == "cooling_pulse":
                action = cooling_pulse(action, metadata)
            action = adapter.validate_action(action)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            if not np.isfinite(reward):
                raise ValueError(f"non-finite reward at diagnostic step {step}")
            post = physical_temperatures()
            observed = adapter.zone_temperatures(next_obs)
            before.append(pre)
            after.append(post)
            returned.append(observed)
            observations.append(np.array(next_obs, copy=True))
            continuous.append(action["continuous_action"])
            discrete.append(action["discrete_action"])
            rewards.append(float(reward))
            rows.append({
                "step": step, "timestamp": timestamp, "mode": mode, "reward": float(reward),
                "pre_step_mean_kelvin": float(np.mean(pre)),
                "post_step_mean_kelvin": float(np.mean(post)),
                "returned_mean_kelvin": float(np.mean(observed)),
                "error_vs_pre_step_kelvin": float(np.max(np.abs(observed - pre))),
                "error_vs_post_step_kelvin": float(np.max(np.abs(observed - post))),
            })
            obs = next_obs
            if (step + 1) % max(1, args.steps // 4) == 0:
                print(f"alignment audit: {step + 1}/{args.steps} steps", flush=True)
            if (terminated or truncated) and step + 1 < args.steps:
                raise RuntimeError("diagnostic episode ended early")
        report = alignment_report(before, after, returned)
        report.update({
            "scenario": matches[0], "policy": str(args.policy),
            "policy_sha256": artifact["sha256"],
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "pulse_start": args.pulse_start, "pulse_steps": args.pulse_steps,
            "elapsed_seconds": time.perf_counter() - started,
            "recommendation": (
                "Preserve observation/action history; check delayed targets before fitting dynamics. "
                "Physical temperatures in this trace are diagnostic-only, never policy inputs."
            ),
        })
        np.savez_compressed(
            output / "diagnostic_trace.npz", observation=np.asarray(observations),
            continuous_action=np.asarray(continuous), discrete_action=np.asarray(discrete),
            reward=np.asarray(rewards), physical_before=np.asarray(before),
            physical_after=np.asarray(after), returned_temperature=np.asarray(returned),
            zone_ids=np.asarray(adapter.zone_ids),
        )
        with (output / "trace.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()

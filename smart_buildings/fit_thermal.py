"""Fit a small thermal model on collected TRAIN episodes and export NumPy weights.

No competition validation or holdout data is read. Hyperparameters are chosen
by leaving whole training buildings out, then the final model uses all train
episodes. Forecast diagnostics use recorded controls and persistent weather.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from smart_buildings.thermal.features import BuildingAdapter
from smart_buildings.thermal.model import (
    COMPONENT_FEATURES, THERMAL_FEATURES, ThermalModel, component_features,
    fit_ridge, with_time_context, zone_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dataset_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Dataset path escapes its directory: {name}")
    return path


def make_adapter(metadata):
    spec = {
        "continuous_action": SimpleNamespace(shape=(int(metadata["n_continuous_action"]),), minimum=-1.0, maximum=1.0),
        "discrete_action": SimpleNamespace(shape=(int(metadata["n_discrete_action"]),), minimum=0, maximum=1),
    }
    return BuildingAdapter(metadata, spec)


def load_dataset(directory):
    root = Path(directory).resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("split") != "train":
        raise ValueError("Thermal training requires a schema-1 TRAIN dataset")
    if manifest.get("observation_delay_steps") != 1:
        raise ValueError("This thermal feature schema expects the audited one-step sensor delay")
    episodes = []
    for record in manifest["episodes"]:
        data_path, metadata_path = (_dataset_path(root, record[key]) for key in ("data", "metadata"))
        if file_hash(data_path) != record["sha256"] or file_hash(metadata_path) != record["metadata_sha256"]:
            raise ValueError(f"Collected episode changed: {record['data']}")
        metadata_record = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata = metadata_record["building_meta_data"]
        adapter = make_adapter(metadata)
        with np.load(data_path, allow_pickle=False) as archive:
            arrays = {name: np.array(archive[name], copy=True) for name in (
                "observations", "continuous_action", "discrete_action", "rewards", "reward_components",
                "terminated", "truncated")}
        steps = len(arrays["rewards"])
        expected = {
            "observations": (steps + 1, len(adapter.field_names)),
            "continuous_action": (steps, adapter.n_continuous),
            "discrete_action": (steps, adapter.n_discrete),
            "rewards": (steps,), "reward_components": (steps, 3),
            "terminated": (steps,), "truncated": (steps,),
        }
        if steps < 4 or any(arrays[name].shape != shape for name, shape in expected.items()):
            raise ValueError(f"Invalid episode shapes: {record['data']}")
        if any(not np.isfinite(values).all() for values in arrays.values()):
            raise ValueError(f"Non-finite episode values: {record['data']}")
        if np.any(arrays["reward_components"] < -1e-8):
            raise ValueError("Expected nonnegative comfort/energy/carbon penalties")
        if np.any(arrays["terminated"][:-1]) or np.any(arrays["truncated"][:-1]):
            raise ValueError("Episode contains a terminal flag before its last transition")
        arrays.update({"adapter": adapter, "metadata": metadata,
                       "building": record["building"], "weather": record["weather"],
                       "record": record})
        episodes.append(arrays)
    if not episodes:
        raise ValueError("Dataset contains no episodes")
    return manifest, episodes, file_hash(manifest_path)


def action_at(episode, index):
    return {"continuous_action": episode["continuous_action"][index],
            "discrete_action": episode["discrete_action"][index]}


def episode_training_arrays(episode):
    """Keep t>=2 and pair the thermal target with a[t-1], never a[t]."""
    adapter, observations = episode["adapter"], episode["observations"]
    x, y, cx, cy = [], [], [], []
    for t in range(2, len(episode["rewards"])):
        current, previous, following = observations[t], observations[t - 1], observations[t + 1]
        temperatures = adapter.zone_temperatures(current)
        previous_temperatures = adapter.zone_temperatures(previous)
        target = adapter.zone_temperatures(following) - temperatures
        if np.any((temperatures < 230) | (temperatures > 360)) or np.any((previous_temperatures < 230) | (previous_temperatures > 360)):
            raise ValueError("Implausible decoded temperatures after burn-in; check sensor normalization")
        thermal_state = with_time_context(adapter, current, previous)
        x.append(zone_features(adapter, thermal_state, previous, action_at(episode, t - 1)))
        y.append(target)
        # Reward t is evaluated on the post-action physical temperature. The
        # sensor reveals that temperature only in obs[t+2], while obs[t+1]
        # provides the correct post-action clock, occupancy and actuator data.
        # This is an offline target alignment, never a future policy input.
        if t + 2 < len(observations):
            post_action = observations[t + 1].copy()
            post_action[list(adapter.zone_temp_indices)] = observations[t + 2][list(adapter.zone_temp_indices)]
            cx.append(component_features(adapter, post_action, action_at(episode, t)))
            cy.append(episode["reward_components"][t])
    return np.concatenate(x), np.concatenate(y), np.asarray(cx), np.asarray(cy)


def _predict_ridge(features, parameters):
    mean, scale, coef = parameters
    return coef[0] + ((features - mean) / scale) @ coef[1:]


def select_alpha(x, y, groups, alphas):
    buildings = sorted(set(groups))
    if len(buildings) < 2:
        return float(alphas[0]), {"available": False, "reason": "need at least two training buildings"}
    rows = []
    for alpha in alphas:
        folds = []
        for building in buildings:
            test = groups == building
            train = ~test
            parameters = fit_ridge(x[train], y[train], alpha)
            predicted = np.clip(_predict_ridge(x[test], parameters), -3.0, 3.0)
            ar = fit_ridge(x[train, 1:2], y[train], alpha)
            folds.append({
                "building": building, "zone_transitions": int(np.sum(test)),
                "model_mae_kelvin": float(np.mean(np.abs(predicted - y[test]))),
                "persistence_mae_kelvin": float(np.mean(np.abs(y[test]))),
                "autoregressive_mae_kelvin": float(np.mean(np.abs(_predict_ridge(x[test, 1:2], ar) - y[test]))),
            })
        rows.append({"alpha": float(alpha), "mean_building_mae_kelvin": float(np.mean([fold["model_mae_kelvin"] for fold in folds])), "folds": folds})
    winner = min(rows, key=lambda row: row["mean_building_mae_kelvin"])
    return winner["alpha"], {"available": True, "selected_alpha": winner["alpha"], "candidates": rows}


def forecast_diagnostics(model, episode, ar_parameters, horizons=(1, 6, 12), max_starts=8):
    rows = {}
    adapter, observations = episode["adapter"], episode["observations"]
    for horizon in horizons:
        if len(episode["rewards"]) <= horizon + 2:
            continue
        starts = np.unique(np.linspace(2, len(episode["rewards"]) - horizon - 1, max_starts).astype(int))
        errors, persistent_errors, ar_errors = [], [], []
        for start in starts:
            previous = observations[start - 1].copy()
            current = with_time_context(adapter, observations[start], previous)
            persistent = adapter.zone_temperatures(current)
            ar_temperature = persistent.copy()
            ar_delta = persistent - adapter.zone_temperatures(previous)
            for offset in range(horizon):
                following, _ = model.predict_next(adapter, current, previous,
                                                  action_at(episode, start + offset - 1),
                                                  metadata=episode["metadata"])
                previous, current = current, following
                ar_delta = np.clip(_predict_ridge(ar_delta[:, None], ar_parameters), -3.0, 3.0)
                ar_temperature += ar_delta
            target = adapter.zone_temperatures(observations[start + horizon])
            errors.extend(np.abs(adapter.zone_temperatures(current) - target))
            persistent_errors.extend(np.abs(persistent - target))
            ar_errors.extend(np.abs(ar_temperature - target))
        rows[str(horizon * 5)] = {
            "minutes": horizon * 5, "starts": int(len(starts)),
            "model_mae_kelvin": float(np.mean(errors)),
            "model_p95_abs_error_kelvin": float(np.percentile(errors, 95)),
            "persistence_mae_kelvin": float(np.mean(persistent_errors)),
            "autoregressive_mae_kelvin": float(np.mean(ar_errors)),
        }
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.1, 1.0, 10.0])
    args = parser.parse_args(argv)
    if any(not np.isfinite(alpha) or alpha <= 0 for alpha in args.alphas):
        parser.error("alphas must be finite and positive")
    dataset, output = PROJECT_ROOT / args.dataset, PROJECT_ROOT / args.output
    if output.exists() and any(output.iterdir()):
        parser.error("output is not empty; choose a new model output directory")
    manifest, episodes, dataset_hash = load_dataset(dataset)
    blocks = []
    for index, episode in enumerate(episodes, 1):
        arrays = episode_training_arrays(episode)
        blocks.append(arrays)
        print(f"features {index}/{len(episodes)}: {episode['building']}/{episode['weather']}, {len(arrays[0])} zone transitions", flush=True)
    x, y, cx, cy = (np.concatenate([block[i] for block in blocks]) for i in range(4))
    groups = np.concatenate([np.repeat(episode["building"], len(block[0])) for episode, block in zip(episodes, blocks)])
    cost_groups = np.concatenate([np.repeat(episode["building"], len(block[2])) for episode, block in zip(episodes, blocks)])
    alpha, cv = select_alpha(x, y, groups, args.alphas)
    provenance = {
        "dataset_manifest_sha256": dataset_hash, "dataset": str(args.dataset),
        "observation_delay_steps": 1, "burn_in_steps": 2, "alpha": alpha,
        "thermal_context": "previous_observation_timestamp",
        "component_context": "post_action_state_at_reward_timestamp",
        "component_alignment": "obs[t+1] with zone temperatures from obs[t+2], action[t], penalty[t]",
        "thermal_features": list(THERMAL_FEATURES), "component_features": list(COMPONENT_FEATURES),
        "training_buildings": sorted(set(groups)), "episodes": len(episodes),
        "zone_transitions": len(x), "cost_transitions": len(cx),
        "source_sha256": {str(path.relative_to(PROJECT_ROOT)): file_hash(path) for path in (
            Path(__file__), Path(__file__).parent / "thermal/model.py", Path(__file__).parent / "thermal/features.py")},
    }
    model = ThermalModel.fit(x, y, cx, cy, alpha, provenance)
    forecasts = []
    if len(set(groups)) > 1:
        for building in sorted(set(groups)):
            mask, cost_mask = groups != building, cost_groups != building
            held_model = ThermalModel.fit(x[mask], y[mask], cx[cost_mask], cy[cost_mask], alpha)
            ar = fit_ridge(x[mask, 1:2], y[mask], alpha)
            for episode in episodes:
                if episode["building"] == building:
                    forecasts.append({"building": building, "weather": episode["weather"],
                                      "profile": episode["record"].get("profile"),
                                      "horizons": forecast_diagnostics(held_model, episode, ar)})
    train_predictions = np.clip(_predict_ridge(x, (model.thermal_mean, model.thermal_scale, model.thermal_coef)), -3.0, 3.0)
    component_predictions = np.maximum(_predict_ridge(cx, (model.component_mean, model.component_scale, model.component_coef)), 0.0)
    report = {**provenance, "group_validation": cv, "held_building_forecasts": forecasts,
              "train_mae_kelvin": float(np.mean(np.abs(train_predictions - y))),
              "train_persistence_mae_kelvin": float(np.mean(np.abs(y))),
              "train_component_mae": np.mean(np.abs(component_predictions - cy), axis=0).tolist(),
              "diagnostic_only": True,
              "note": "Forecast error is not the competition score. Select the controller by separate closed-loop local validation."}
    output.mkdir(parents=True, exist_ok=True)
    model.save(output / "model.npz")
    report["model_sha256"] = file_hash(output / "model.npz")
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"model": str(output / "model.npz"), "alpha": alpha,
                      "train_mae_kelvin": report["train_mae_kelvin"],
                      "group_validation_available": cv["available"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Refit only thermal dynamics, giving each training building equal weight."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from smart_buildings.fit_thermal import episode_training_arrays, load_dataset
from smart_buildings.policy_artifact import file_hash, project_path
from smart_buildings.run_experiment import write_json
from smart_buildings.thermal.model import ThermalModel, fit_ridge


def fit_equal_building_ridge(features, targets, buildings, alpha):
    """Weighted Ridge with total row weight N and an unpenalized intercept."""
    features = np.asarray(features, dtype=float)
    targets = np.asarray(targets, dtype=float)
    buildings = np.asarray(buildings)
    if (features.ndim != 2 or not len(features) or
            targets.shape != (len(features),) or buildings.shape != targets.shape):
        raise ValueError("Expected aligned feature, target and building rows")
    if not np.isfinite(features).all() or not np.isfinite(targets).all():
        raise ValueError("Fit data must be finite")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Ridge alpha must be positive and finite")

    labels, groups, counts = np.unique(buildings, return_inverse=True, return_counts=True)
    weight_per_building = len(features) / len(labels)
    per_row = weight_per_building / counts
    weights = per_row[groups]
    mean = np.average(features, axis=0, weights=weights)
    target_mean = float(np.average(targets, weights=weights))
    design = features - mean
    variance = np.einsum("i,ij,ij->j", weights, design, design) / weights.sum()
    scale = np.sqrt(variance)
    scale[scale < 1e-8] = 1.0
    root_weights = np.sqrt(weights)
    design /= scale
    design *= root_weights[:, None]
    penalty = alpha * np.eye(features.shape[1])
    slopes = np.linalg.solve(
        design.T @ design + penalty,
        design.T @ ((targets - target_mean) * root_weights),
    )
    shares = {
        str(label): {
            "zone_rows": int(count),
            "original_fraction": float(count / len(features)),
            "weight_per_row": float(weight),
            "weighted_fraction": float(count * weight / weights.sum()),
        }
        for label, count, weight in zip(labels, counts, per_row, strict=True)
    }
    return (mean, scale, np.r_[target_mean, slopes]), shares


def verify_expansion(reference_manifest, new_manifest, expected_hash):
    """Expansion must preserve every prior trajectory and add train episodes."""
    if file_hash(reference_manifest) != expected_hash:
        raise ValueError("Expansion parent does not match the dataset of the reference model")
    old_manifest = json.loads(reference_manifest.read_text(encoding="utf-8"))
    for field in ("split", "schema_version", "observation_delay_steps", "steps", "profiles"):
        if old_manifest[field] != new_manifest[field]:
            raise ValueError(f"Expansion uses different collection {field}")

    def inputs(manifest):
        records = {
            (row["building"], row["weather"], row["profile"]): (row["sha256"], row["metadata_sha256"])
            for row in manifest["episodes"]
        }
        if len(records) != len(manifest["episodes"]):
            raise ValueError("Duplicate trajectory in a fit dataset")
        return records

    previous, expanded = inputs(old_manifest), inputs(new_manifest)
    if not previous.items() < expanded.items():
        raise ValueError("Expanded dataset must add episodes and preserve every reference trajectory")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expand-from", type=Path,
                        help="Parent TRAIN manifest. Verify the strict superset and refit the reward model too.")
    args = parser.parse_args(argv)
    dataset = project_path(args.dataset)
    reference_path = project_path(args.reference_model)
    output = project_path(args.output)
    if output.exists() and any(output.iterdir()):
        parser.error("output is not empty; choose a new model output directory")
    reference = ThermalModel.load(reference_path)
    manifest, episodes, dataset_hash = load_dataset(dataset)
    reference_dataset_hash = reference.metadata["dataset_manifest_sha256"]
    if args.expand_from:
        verify_expansion(project_path(args.expand_from), manifest, reference_dataset_hash)
    elif reference_dataset_hash != dataset_hash:
        parser.error("reference model and refit must use the same TRAIN dataset; use --expand-from for a superset")
    alpha = float(reference.metadata["alpha"])

    labels = sorted({episode["building"] for episode in episodes})
    index_by_building = {building: index for index, building in enumerate(labels)}
    feature_blocks, target_blocks, group_blocks = [], [], []
    component_blocks, component_targets = [], []
    for index, episode in enumerate(episodes, 1):
        x, y, cx, cy = episode_training_arrays(episode)
        feature_blocks.append(x)
        target_blocks.append(y)
        group_blocks.append(np.full(len(x), index_by_building[episode["building"]], dtype=np.int32))
        if args.expand_from:
            component_blocks.append(cx)
            component_targets.append(cy)
        print(f"features {index}/{len(episodes)}: {episode['building']}/{episode['weather']}, "
              f"{len(x)} zone rows", flush=True)
    features = np.concatenate(feature_blocks)
    targets = np.concatenate(target_blocks)
    groups = np.concatenate(group_blocks)
    del feature_blocks, target_blocks, group_blocks

    parameters, shares_by_group = fit_equal_building_ridge(features, targets, groups, alpha)
    shares = {building: shares_by_group[str(i)] for i, building in enumerate(labels)}
    zone_transitions = len(features)
    del features, targets, groups
    cost_transitions = reference.metadata.get("cost_transitions")
    cost_parameters = (reference.component_mean, reference.component_scale, reference.component_coef)
    if args.expand_from:
        cx = np.concatenate(component_blocks)
        cy = np.concatenate(component_targets)
        cost_parameters = fit_ridge(cx, cy, alpha)
        cost_transitions = len(cx)
    reference_hash = file_hash(reference_path)
    provenance = {
        **reference.metadata,
        "dataset": str(args.dataset),
        "dataset_manifest_sha256": dataset_hash,
        "reference_dataset_manifest_sha256": reference_dataset_hash,
        "training_buildings": labels,
        "episodes": len(episodes),
        "zone_transitions": zone_transitions,
        "cost_transitions": cost_transitions,
        "zone_weighting": "equal-building",
        "zone_weight_by_building": shares,
        "reference_model_sha256": reference_hash,
        "balanced_fitter_sha256": file_hash(Path(__file__)),
        "copied_reward_component_model": not args.expand_from,
    }
    model = ThermalModel(*parameters, *cost_parameters, metadata=provenance, max_delta=reference.max_delta)
    output.mkdir(parents=True, exist_ok=True)
    weights_path = output / "model.npz"
    model.save(weights_path)
    write_json(output / "report.json", {**provenance, "model_sha256": file_hash(weights_path)})

    print(json.dumps({"model": str(args.output / "model.npz"),
                      "alpha": alpha, "zone_weight_by_building": shares}, indent=2), flush=True)


if __name__ == "__main__":
    main()

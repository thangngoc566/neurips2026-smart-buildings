"""Fit schema-2 physical-sign Ridge models using equal building weights.

Example (run from starter-kit):
    python -m smart_buildings.fit_constrained_thermal --dataset training_runs/thermal_data_public30 \
        --reference-model training_runs/thermal_public30_balanced/model.npz \
        --output training_runs/thermal_public30_constrained --target both --alpha 10

Targets cost/thermal preserve the other part of the reference byte-for-byte
at the array level. Fit both once to create isolated variants without collecting
or extracting features again. This command never reads validation or holdout.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from smart_buildings.fit_thermal import episode_training_arrays, load_dataset
from smart_buildings.policy_artifact import file_hash, project_path
from smart_buildings.run_experiment import write_json
from smart_buildings.thermal.model import COMPONENT_FEATURES, THERMAL_FEATURES, ThermalModel


class BuildingStatistics:
    """Per-building sufficient statistics; no concatenated zone trajectories."""

    def __init__(self, features, targets=1):
        self.features, self.targets = features, targets
        self.groups = {}

    def add(self, building, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        if x.shape != (len(y), self.features) or y.shape != (len(x), self.targets) or not len(x):
            raise ValueError("Expected nonempty aligned features and targets")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Fit data must be finite")
        block = {"n": len(x), "x": x.sum(axis=0), "y": y.sum(axis=0),
                 "xx": x.T @ x, "xy": x.T @ y, "yy": (y * y).sum(axis=0)}
        if any(not np.isfinite(value).all() for name, value in block.items() if name != "n"):
            raise ValueError("Non-finite sufficient statistics")
        if building not in self.groups:
            self.groups[building] = block
        else:
            for name, value in block.items():
                self.groups[building][name] += value

    def pooled(self):
        if not self.groups:
            raise ValueError("No training rows")
        n = sum(group["n"] for group in self.groups.values())
        shares, sums = {}, {}
        for building, group in self.groups.items():
            weight = n / (len(self.groups) * group["n"])
            shares[building] = {"rows": group["n"], "original_fraction": group["n"] / n,
                                "weight_per_row": weight, "weighted_fraction": 1 / len(self.groups)}
            for name in ("x", "y", "xx", "xy", "yy"):
                sums[name] = sums.get(name, 0) + weight * group[name]
        mean, target_mean = sums["x"] / n, sums["y"] / n
        covariance = sums["xx"] - n * np.outer(mean, mean)
        covariance = (covariance + covariance.T) * .5
        variance = np.diag(covariance).copy() / n
        tolerance = 1e-8 * max(float(np.max(np.abs(sums["xx"]))) / n, 1.0)
        if np.any(variance < -tolerance):
            raise ValueError("Invalid feature covariance")
        scale = np.sqrt(np.maximum(variance, 0))
        scale[scale < 1e-8] = 1.0
        gram = covariance / scale[:, None] / scale[None, :]
        rhs = (sums["xy"] - n * np.outer(mean, target_mean)) / scale[:, None]
        y_variance = sums["yy"] / n - target_mean ** 2
        return {"rows": n, "mean": mean, "scale": scale, "target_mean": target_mean,
                "gram": gram, "rhs": rhs, "target_variance": y_variance, "shares": shares}


def thermal_bounds():
    lower, upper = np.full(len(THERMAL_FEATURES), -np.inf), np.full(len(THERMAL_FEATURES), np.inf)
    index = {name: i for i, name in enumerate(THERMAL_FEATURES)}
    # In HVAC-off contrast mode a = temp/10 - outside/20 - return/10.
    # Each exchange rate <= 1/3 gives a in [-1, 0]. With trend q in [-.5,0],
    # |1+a+q| + |q| <= 1, so the two-state contrast recurrence is nonexpansive.
    # This is a prior-only stability envelope, not a full MPC/RLS guarantee.
    for name, low, high in (("temperature_centered", -10 / 3, 0),
                            ("outside_minus_zone", 0, 20 / 3),
                            ("return_minus_zone", 0, 10 / 3),
                            ("last_temperature_delta", -.5, 0),
                            ("air_heat_transfer", 0, np.inf),
                            ("reheat_transfer", 0, np.inf)):
        lower[index[name]], upper[index[name]] = low, high
    return lower, upper


def component_bounds(column):
    lower, upper = np.full(len(COMPONENT_FEATURES), -np.inf), np.full(len(COMPONENT_FEATURES), np.inf)
    constrained = (("comfort_shortfall", "comfort_tail", "occupied_shortfall") if column == 0 else
                   ("fan_power", "cooling_power", "reheat_power", "pump_power", "run_fraction",
                    "water_temperature_centered"))
    if column not in (0, 1, 2):
        raise ValueError("Unknown reward component")
    for name in constrained:
        lower[COMPONENT_FEATURES.index(name)] = 0
    return lower, upper


def fit_statistics(statistics, alpha, bounds, *, max_iter=1000):
    """Exact sufficient-statistics reduction, then a bounded Ridge LS solve.

    G=X'WX and h=X'Wy determine the centered least-squares objective up to an
    additive constant. A square root R and z with R'R=G, R'z=h replace millions
    of rows. Stacking sqrt(alpha)*I is the original Ridge penalty, not a clip
    applied to an unconstrained solution. Bounds are converted from raw to
    standardized feature units before scipy.optimize.lsq_linear.
    """
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite")
    pooled = statistics.pooled()
    gram, rhs = pooled["gram"], pooled["rhs"]
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    threshold = max(float(np.max(np.abs(eigenvalues))), 1.0) * 1e-10
    if np.min(eigenvalues) < -threshold:
        raise ValueError("Feature Gram matrix is not positive semidefinite")
    # Roundoff-only zero eigenvalues are removed before factorization.
    eigenvalues = np.maximum(eigenvalues, 0.0)
    keep = eigenvalues > threshold
    root = np.sqrt(eigenvalues[keep])[:, None] * eigenvectors[:, keep].T
    labels = (eigenvectors[:, keep].T @ rhs) / np.sqrt(eigenvalues[keep])[:, None]
    design = np.vstack((root, np.sqrt(alpha) * np.eye(statistics.features)))
    coefficients, reports = [], []
    for column in range(statistics.targets):
        lower, upper = bounds(column)
        lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        if (lower.shape != (statistics.features,) or upper.shape != lower.shape
                or np.isnan(lower).any() or np.isnan(upper).any() or np.any(lower >= upper)):
            raise ValueError("Invalid coefficient bounds")
        lower, upper = lower * pooled["scale"], upper * pooled["scale"]
        target = np.r_[labels[:, column], np.zeros(statistics.features)]
        result = lsq_linear(design, target, bounds=(lower, upper), tol=1e-10,
                            max_iter=max_iter, lsq_solver="exact")
        if (not result.success or not np.isfinite(result.x).all()
                or np.any(result.x < lower - 1e-8) or np.any(result.x > upper + 1e-8)):
            raise ValueError(f"Constrained solver failed for column {column}: {result.message}")
        coefficients.append(np.r_[pooled["target_mean"][column], result.x])
        reports.append({"column": column, "status": int(result.status), "message": result.message,
                        "iterations": int(result.nit), "optimality": float(result.optimality),
                        "active_bounds": int(np.count_nonzero(result.active_mask))})
    coef = np.column_stack(coefficients)
    if statistics.targets == 1:
        coef = coef[:, 0]
    return (pooled["mean"], pooled["scale"], coef), pooled, reports


def linear_rmse(pooled, parameters):
    mean, scale, coef = parameters
    coef = np.asarray(coef)
    if coef.ndim == 1:
        coef = coef[:, None]
    slopes = coef[1:] / scale[:, None]
    centered = slopes * pooled["scale"][:, None]
    bias = coef[0] + (pooled["mean"] - mean) @ slopes - pooled["target_mean"]
    squared = (bias ** 2 + pooled["target_variance"]
               - 2 * np.sum(centered * pooled["rhs"], axis=0) / pooled["rows"]
               + np.sum(centered * (pooled["gram"] @ centered), axis=0) / pooled["rows"])
    if not np.isfinite(squared).all() or np.min(squared) < -1e-7:
        raise ValueError("Invalid training residual statistics")
    return np.sqrt(np.maximum(squared, 0)).tolist()


def invariants(model):
    thermal = dict(zip(THERMAL_FEATURES, model.thermal_coef[1:] / model.thermal_scale))
    a = thermal["temperature_centered"] / 10 - thermal["outside_minus_zone"] / 20 - thermal["return_minus_zone"] / 10
    q = thermal["last_temperature_delta"]
    norm = abs(1 + a + q) + abs(q)
    roots = np.roots([1, -(1 + a + q), q])
    raw = model.component_coef[1:] / model.component_scale[:, None]
    action = [COMPONENT_FEATURES.index(name) for name in
              ("fan_power", "cooling_power", "reheat_power", "pump_power", "run_fraction", "water_temperature_centered")]
    increments = (raw[COMPONENT_FEATURES.index("fan_power"), 1:] * .2 ** 1.5
                  + raw[COMPONENT_FEATURES.index("run_fraction"), 1:])
    return {"thermal": {"off_pair_max_norm_bound": float(norm),
                         "off_pair_spectral_radius": float(np.max(np.abs(roots))),
                         "off_pair_nonexpansive": bool(norm <= 1 + 1e-8),
                         "air_water_exchange_nonnegative": bool(min(thermal["air_heat_transfer"], thermal["reheat_transfer"]) >= -1e-8)},
            "cost": {"energy_carbon_action_coefficients_nonnegative": bool(np.min(raw[action, 1:]) >= -1e-8),
                      "fan_increment_200pa_energy_carbon": increments.tolist(),
                      "fan_monotonic": bool(np.min(increments) >= -1e-8)}}


def sample_metrics(blocks, parameters, *, clip):
    by_building = defaultdict(list)
    mean, scale, coef = parameters
    for building, x, y in blocks:
        prediction = coef[0] + ((x - mean) / scale) @ coef[1:]
        prediction = np.maximum(prediction, 0) if clip == "cost" else np.clip(prediction, -3, 3)
        by_building[building].append(np.abs(prediction - y))
    means = [np.mean(np.concatenate(values), axis=0) for values in by_building.values()]
    return np.mean(means, axis=0).tolist()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", choices=("cost", "thermal", "both"), required=True)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--diagnostics-samples", type=int, default=256,
                        help="Evenly spaced rows per episode, for sampled TRAIN calibration only")
    args = parser.parse_args(argv)
    if args.diagnostics_samples < 1:
        parser.error("diagnostics-samples must be positive")
    dataset, reference_path, output = map(project_path, (args.dataset, args.reference_model, args.output))
    if output.exists() and any(output.iterdir()):
        parser.error("output is not empty; choose a new model directory")
    reference = ThermalModel.load(reference_path)
    alpha = float(reference.metadata["alpha"] if args.alpha is None else args.alpha)
    if not np.isfinite(alpha) or alpha <= 0:
        parser.error("alpha must be positive and finite")
    manifest, episodes, dataset_hash = load_dataset(dataset)
    if dataset_hash != reference.metadata["dataset_manifest_sha256"]:
        parser.error("Reference and constrained fit must use the same TRAIN dataset")
    thermal_stats, cost_stats = BuildingStatistics(len(THERMAL_FEATURES)), BuildingStatistics(len(COMPONENT_FEATURES), 3)
    thermal_samples, cost_samples = [], []
    for index, episode in enumerate(episodes, 1):
        x, y, cx, cy = episode_training_arrays(episode)
        building = episode["building"]
        thermal_stats.add(building, x, y)
        cost_stats.add(building, cx, cy)
        for blocks, features, labels in ((thermal_samples, x, y), (cost_samples, cx, cy)):
            selected = np.unique(np.linspace(0, len(features) - 1, min(len(features), args.diagnostics_samples)).astype(int))
            blocks.append((building, features[selected].copy(), labels[selected].copy()))
        print(f"features {index}/{len(episodes)}: {building}/{episode['weather']}, {len(x)} zone rows", flush=True)
        del x, y, cx, cy
    thermal = (reference.thermal_mean, reference.thermal_scale, reference.thermal_coef)
    cost = (reference.component_mean, reference.component_scale, reference.component_coef)
    reference_thermal, reference_cost = thermal, cost
    solver = {}
    if args.target in ("thermal", "both"):
        thermal, _, solver["thermal"] = fit_statistics(thermal_stats, alpha, lambda _: thermal_bounds())
    if args.target in ("cost", "both"):
        cost, _, solver["cost"] = fit_statistics(cost_stats, alpha, component_bounds)
    metadata = {**reference.metadata, "dataset": str(args.dataset), "dataset_manifest_sha256": dataset_hash,
                "reference_model_sha256": file_hash(reference_path), "alpha": alpha,
                "fitter": "constrained_ridge", "constrained_target": args.target,
                "zone_weighting": "equal-building", "cost_weighting": "equal-building",
                "copied_thermal_dynamics": args.target == "cost", "copied_reward_component_model": args.target == "thermal",
                "fitter_sha256": file_hash(Path(__file__))}
    model = ThermalModel(*thermal, *cost, metadata=metadata, max_delta=reference.max_delta)
    checks = invariants(model)
    if args.target in ("thermal", "both") and not all(checks["thermal"][name] for name in ("off_pair_nonexpansive", "air_water_exchange_nonnegative")):
        raise ValueError("Constrained thermal invariants failed")
    if args.target in ("cost", "both") and not all(checks["cost"][name] for name in ("energy_carbon_action_coefficients_nonnegative", "fan_monotonic")):
        raise ValueError("Constrained cost invariants failed")
    pooled_thermal, pooled_cost = thermal_stats.pooled(), cost_stats.pooled()
    report = {**metadata, "episodes": len(episodes), "zone_transitions": pooled_thermal["rows"],
              "cost_transitions": pooled_cost["rows"], "zone_weight_by_building": pooled_thermal["shares"],
              "cost_weight_by_building": pooled_cost["shares"], "solver": solver, "invariants": checks,
              "reference_invariants": invariants(reference),
              "weighted_train_raw_linear_rmse": {"thermal": linear_rmse(pooled_thermal, thermal), "cost": linear_rmse(pooled_cost, cost)},
              "reference_weighted_train_raw_linear_rmse": {"thermal": linear_rmse(pooled_thermal, reference_thermal), "cost": linear_rmse(pooled_cost, reference_cost)},
              "sampled_train_mae": {"thermal": sample_metrics(thermal_samples, thermal, clip="thermal"), "cost": sample_metrics(cost_samples, cost, clip="cost")},
              "reference_sampled_train_mae": {"thermal": sample_metrics(thermal_samples, reference_thermal, clip="thermal"), "cost": sample_metrics(cost_samples, reference_cost, clip="cost")},
              "diagnostics_sample_rows": {"thermal": sum(len(x) for _, x, _ in thermal_samples), "cost": sum(len(x) for _, x, _ in cost_samples)},
              "stability_scope": "Prior HVAC-off AHU temperature contrast only; not a guarantee for HVAC-on, adaptive RLS or closed-loop MPC.",
              "diagnostics_scope": "TRAIN calibration, evenly sampled rows per episode with equal building averages. Not validation or competition score."}
    output.mkdir(parents=True, exist_ok=True)
    model.save(output / "model.npz")
    write_json(output / "report.json", {**report, "model_sha256": file_hash(output / "model.npz")})
    print(json.dumps({"output": str(args.output), "target": args.target, "invariants": checks}, indent=2), flush=True)


if __name__ == "__main__":
    main()

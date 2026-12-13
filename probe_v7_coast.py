"""Training-only probe of one-hour temperature drift with all air handlers off.

No new simulator runs, validation or holdout data are needed. Future
actions select observed examples, never features. This is a conditional
forecast test on logged PID traces, not a counterfactual energy estimate.
"""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

if __name__ == "__main__":
    for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[env] = "1"

import numpy as np
from smart_buildings.baselines.zone_demand_policy import ZoneDemandPolicy

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "training_runs/thermal_data_public30"
OUT = ROOT / "training_runs/v7_analysis"
H = 12
FEATURES = ["outside_minus_zone", "mean_minus_zone", "last_delta", "comfort_now",
            "comfort_soon", "delta_15m", "delta_30m", "delta_60m", "outside_delta_60m",
            "hour_sin", "hour_cos", "zone_minus_295", "building_delta_15m"]


def checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Data digest differs: {path}")
    return path


def select_windows(discrete, people, *, shutdown=False):
    # Tobs[t] = Tphysical[t-1]. Twelve observed increments reflect controls
    # t-1 up to and including t+10. Labels are sampled on a fixed hourly grid.
    if len(people) != len(discrete) + 1:
        raise ValueError("Observation count must be action count plus one")
    t = np.arange(H, len(people) - H, 1 if shutdown else H)
    on = np.any(discrete[:, :-1] != 0, axis=1)
    if shutdown:
        # The observed increment up to t still reflects an active handler.
        # The first off action, at t-1, is pending. Sample each qualifying
        # shutdown once, even if the off interval lasts several hours.
        t = t[on[t - 2]]
    counts = np.r_[0, np.cumsum(on)]
    return t[(people[t] == 0) & (counts[t + H - 1] == counts[t - 1])]


def decision_origins(actions, people):
    if len(people) != len(actions) + 1:
        raise ValueError("Observation count must be action count plus one")
    dec = np.arange(H, len(people) - H - 1)
    on = np.any(actions[:, :-1] != 0, axis=1)
    counts = np.r_[0, np.cumsum(on)]
    return dec[(people[dec] == 0) & on[dec-1] & (counts[dec+H] == counts[dec])]


def features(temp, outside, context, t):
    # Include only sensor values available at or before t.
    current = temp[t]
    def column(x):
        return np.broadcast_to(x[:, None], current.shape)
    return np.stack([
        column(outside[t]) - current, current.mean(axis=1, keepdims=True) - current,
        current - temp[t-1], column(context[t, 0]), column(context[t, 1]),
        current - temp[t-3], current - temp[t-6], current - temp[t-H],
        column(outside[t] - outside[t-H]), column(context[t, 2]), column(context[t, 3]),
        current - 295., column((current - temp[t-3]).mean(axis=1))
    ], axis=-1)


def example(row):
    meta = json.loads(checked(TRAIN / row["metadata"], row["metadata_sha256"]).read_text("utf-8"))
    if any(meta["scenario"][k] != row[k] for k in ("building", "weather")) or (
        meta["profile"] != row["profile"] or meta["observation_delay_steps"] != 1
    ):
        raise ValueError("Mismatched rollout metadata")
    with np.load(checked(TRAIN / row["data"], row["sha256"]), allow_pickle=False) as z:
        obs, actions, cont = z["observations"], z["discrete_action"], z["continuous_action"]
        if len(actions) != row["steps"] or not np.isfinite(obs).all():
            raise ValueError("Invalid training trajectory")
        plant = ZoneDemandPolicy(meta["building_meta_data"], {
            k: SimpleNamespace(shape=z[k].shape[1:]) for k in ("continuous_action", "discrete_action")})
        adapter = plant.adapter
    if len(adapter.ahu_ids) + 1 != actions.shape[1]:
        raise ValueError("Unexpected command layout")
    native = obs * adapter._stds + adapter._means
    idx = adapter.field_indices
    people = native[:, idx["num_occupants"]]
    temp = native[:, adapter.zone_temp_indices]
    outside = native[:, [i for k, i in idx.items() if k.endswith("outside_air_temperature_sensor")]].mean(axis=1)
    context = native[:, [idx[k] for k in ("comfort_mode_now", "comfort_mode_soon", "hod_sin_000", "hod_cos_000")]]
    def batch(t):
        return dict(building=row["building"], weather=row["weather"], profile=row["profile"], t=t,
                    x=features(temp, outside, context, t), y=temp[t + H] - temp[t], outside=outside[t])
    shutdown = select_windows(actions, people, shutdown=True)
    # At the decision to shut down one observation earlier, the last ON
    # action is pending. Evaluate a distinct target Tobs[t+13]-Tobs[t],
    # i.e. physical T[t+12]-T[t-1]. No future occupancy filter here.
    dec = decision_origins(actions, people)
    before = batch(dec)
    before["y"] = temp[dec + H + 1] - temp[dec]
    pending = np.zeros_like(before["y"])
    for j, t in enumerate(dec):
        state = plant._decode_state(obs[t-1])
        last = dict(continuous_action=cont[t-1], discrete_action=actions[t-1])
        pending[j] = plant.estimate_delivered_heat_kw(state, last, temperatures=temp[t])
    before["x"] = np.concatenate([before["x"], pending[..., None]], axis=-1)
    return batch(select_windows(actions, people)), batch(shutdown), before


def fit(train, n):
    # Equal weight per building/weather pair, then per available profile,
    # then per window and room. Standardisation is learned inside each fold.
    from collections import Counter
    sizes = Counter((r["building"], r["weather"]) for r in train)
    xx = np.zeros((n + 1, n + 1))
    xy = np.zeros(n + 1)
    for r in train:
        y = r["y"].ravel()
        x = np.column_stack([np.ones(len(y)), r["x"][..., :n].reshape(-1, n)])
        w = 1 / (len(sizes) * sizes[r["building"], r["weather"]] * len(y))
        xx += w * (x.T @ x)
        xy += w * (x.T @ y)
    var = np.maximum(np.diag(xx) - xx[0] ** 2, 1.e-10)
    var[0] = 0.
    return np.linalg.solve(xx + .001 * np.diag(var), xy)


def evaluate(train, test, *, event=False, decision=False):
    models = ({"ridge_event": fit(train, len(FEATURES))} if event else
              {"ridge_short": fit(train, 5), "ridge_history": fit(train, len(FEATURES))})
    if decision:
        models["ridge_event_pending_kw"] = fit(train, len(FEATURES)+1)
    for r in test:
        x, y = r["x"], r["y"]
        pred = {"persistence": np.zeros_like(y), "linear_30m": ((H+int(decision))/6) * x[..., 6]}
        pred.update({name: b[0] + x[..., :len(b)-1] @ b[1:] for name, b in models.items()})
        r.setdefault("errors", {}).update({k: np.abs(v - y) for k, v in pred.items()})


def metrics(data, subset=lambda x: np.ones(len(x), dtype=bool)):
    selected = [(r, subset(r["outside"])) for r in data]
    selected = [(r, mask) for r, mask in selected if mask.any()]
    if not selected:
        return {"windows": 0}
    pairs = {(r["building"], r["weather"]) for r, _ in selected}
    out = {"windows": sum(int(mask.sum()) for _, mask in selected),
           "scenario_count": len(pairs), "buildings": len({b for b, _ in pairs}),
           "zone_targets": sum(int(mask.sum()) * r["y"].shape[1] for r, mask in selected)}
    for k in selected[0][0]["errors"]:
        groups = {pair: [] for pair in pairs}
        pooled = []
        for r, mask in selected:
            err = r["errors"][k][mask].ravel()
            groups[r["building"], r["weather"]].append(float(err.mean()))
            pooled.append(err)
        out[k] = {"scenario_macro_mae_k": float(np.mean([np.mean(groups[key]) for key in sorted(groups)])),
                  "pooled_p95_abs_k": float(np.quantile(np.concatenate(pooled), .95))}
    return out


def main():
    manifest = json.loads((TRAIN / "manifest.json").read_text("utf-8"))
    expected = {(s["building"], s["weather"], p) for s in manifest["scenarios"] for p in manifest["profiles"]}
    actual = [(r["building"], r["weather"], r["profile"]) for r in manifest["episodes"]]
    if manifest["split"] != "train" or len(actual) != 60 or len(expected) != 60 or set(actual) != expected:
        raise ValueError("Expected the complete 30-scenario training suite with two profiles")
    all_rows, shutdown_rows, decision_rows = zip(*(example(row) for row in manifest["episodes"]))
    data = [r for r in all_rows if len(r["y"])]
    transitions = [r for r in shutdown_rows if len(r["y"])]
    decisions = [r for r in decision_rows if len(r["y"])]
    buildings = sorted({r["building"] for r in data})
    if len(buildings) != 6:
        raise ValueError("Expected to cover all six train buildings")
    folds = {}
    for b in buildings:
        test = [r for r in data if r["building"] == b]
        extra = [r for r in transitions if r["building"] == b]
        evaluate([r for r in data if r["building"] != b], test + extra)
        evaluate([r for r in transitions if r["building"] != b], extra, event=True)
        evaluate([r for r in decisions if r["building"] != b],
                 [r for r in decisions if r["building"] == b], event=True, decision=True)
        folds[b] = metrics(test)
    result = dict(
        train_manifest_sha256=hashlib.sha256((TRAIN / "manifest.json").read_bytes()).hexdigest(),
        profiles=manifest["profiles"], transitions=manifest["transitions"], horizon_minutes=60,
        features=FEATURES, ridge_short_features=FEATURES[:5], training_folds=6,
        selection="Zero occupancy at origin. Hourly grid vs first off action pending vs final on action pending.",
        decision_target="Physical temperature after 60 minutes off minus latest delayed observation (65 min span).",
        event_features="Same features as ridge_history. Pending variant adds previously commanded estimated zone kW.",
        limits="PID trajectories only. Profile windows can be correlated. No future data in predictors. No control score.",
        overall=metrics(data), by_held_out_building=folds,
        shutdown_also_on_hourly_grid=sum(int((r["t"] % H == 0).sum()) for r in transitions),
        shutdown_stress=metrics(transitions),
        shutdown_below_0c=metrics(transitions, lambda t: t < 273.15),
        decision=metrics(decisions), decision_below_0c=metrics(decisions, lambda t: t < 273.15),
        decision_by_profile={p:metrics([r for r in decisions if r["profile"] == p]) for p in manifest["profiles"]},
        decision_by_building={b:metrics([r for r in decisions if r["building"] == b]) for b in buildings},
        below_0c=metrics(data, lambda t: t < 273.15),
        above_25c=metrics(data, lambda t: t > 298.15),
        coverage=[{**{k:r[k] for k in ("building","weather","profile")}, "windows":len(r["y"])} for r in all_rows])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coast_probe.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("overall","shutdown_stress","decision","decision_below_0c")}, indent=2))


if __name__ == "__main__":
    main()

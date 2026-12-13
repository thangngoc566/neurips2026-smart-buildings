"""Train-only, six-fold leave-building-out probe of delayed temperature errors.

At decision t the previous command is known. We observe the temperature at
the start of its interval and forecast its endpoint (the next observation).
The endpoint can update the physical observer only *after* the prediction.
No simulated score or counterfactual action effect is inferred from this MAE.
"""
from collections import Counter
import hashlib
import json

import run_hybrid_v6 as h
h.configure()
import numpy as np
from export_v7_research import ROOT, JOB
from smart_buildings.policy_artifact import instantiate_policy, read_policy_artifact

DATA = ROOT / "training_runs/thermal_data_public30"
FEATURES = ["bias", "physical_delta", "last_delta", "previous_error", "airflow_fraction",
            "heating", "cooling", "mass_gap", "outside_gap", "neighbour_gap", "comfort",
            "comfort_change", "external_load", "water_gap_when_heating"]


def checked(row, key):
    path = DATA / row[key]
    digest = row["sha256" if key == "data" else "metadata_sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Changed input {path}")
    return path


def sample(row, artifact):
    meta = json.loads(checked(row, "metadata").read_bytes())
    if meta["observation_delay_steps"] != 1 or any(
            row[k] != meta["scenario"][k] for k in ("building", "weather")):
        raise ValueError("Unexpected delay or scenario")
    p = instantiate_policy(artifact, meta["building_meta_data"], None)
    with np.load(checked(row, "data"), allow_pickle=False) as z:
        obs = z["observations"].astype(float)
        cmd, on = (z["continuous_action"].astype(float) + 1.) * .5, z["discrete_action"]
    # For command k, the initial temperature arrives at k+1. The label
    # arrives at k+2. The very last action cannot be evaluated.
    temp = obs[:, p.zone_obs_idx] * p.zone_t_std + p.zone_t_mean
    start, end = temp[1:-1], temp[2:]
    obs, cmd, on = obs[:-2], cmd[:-1], on[:-1]
    if min(np.min(p.zone_vav_flow_idx), np.min(p.zone_damper_act_idx),
           np.min(p.zone_reheat_act_idx), p.hws_temp_sensor_idx) < 0:
        raise ValueError("Probe requires complete VAV and tank sensors")
    outside = obs[:, p.ahus[0]["oat_idx"]]
    outside = np.where(outside > 100., outside, p.oat_mean + p.oat_std * outside)
    tank = obs[:, p.hws_temp_sensor_idx]
    tank = np.where(tank > 150., tank, 330. + 20. * tank)
    vf = obs[:, p.zone_vav_flow_idx]
    base = np.where((vf > .1) & (vf < 20.), vf, 2.) * np.maximum(.1, cmd[:, p.zone_damper_act_idx])
    air, supply = np.zeros_like(start), np.zeros_like(start)
    for ctrl in p.ahus:
        i = ctrl["zone_indices"]
        rel = np.sqrt(np.maximum(.1, cmd[:, ctrl["pressure_idx"]]))
        flow = base[:, i] * rel[:, None]
        total = flow.sum(axis=1)
        ret = (flow * start[:, i]).sum(axis=1) / total
        recirc = np.minimum(.7, cmd[:, ctrl["recirc_idx"]])
        mixed = outside + recirc * (ret - outside)
        supply[:, i] = np.minimum(mixed, 285. + 20. * cmd[:, ctrl["temp_idx"]])[:, None]
        scale = np.minimum(1., 20. / total) * on[:, ctrl["run_discrete_idx"]]
        air[:, i] = 1207.2 * flow * scale[:, None]
    dp = 20. * cmd[:, p.water_pressure_idx]
    water = 125.4 * cmd[:, p.zone_reheat_act_idx] * (
        on[:, p.water_discrete_idx] * np.sqrt(dp))[:, None]
    reheat = np.minimum(air, water) * np.maximum(0., tank[:, None] - supply)
    reheat = np.minimum(reheat, air * np.maximum(0., 308.15 - supply))
    mode = (obs[:, p.cmode_now_idx] > .5).astype(float)[:, None]
    internal = (2. + 8. * mode) * p.zone_area
    mass = start[0].copy()
    ext = np.zeros_like(mass)
    predictions, mass_gap, disturbance = [np.empty_like(start) for _ in range(3)]
    for k in range(len(start)):
        mass_gap[k] = mass - start[k]
        disturbance[k] = ext / p.g_tot
        predictions[k] = (p.g_air * start[k] + p.u_mass * mass + air[k] * supply[k]
                          + reheat[k] + ext + internal[k]) / (p.g_tot + air[k])
        # Measurement becomes available for the next iteration only.
        error_w = (end[k] - predictions[k]) * (p.g_tot + air[k])
        ext = .6 * ext + .4 * np.clip(ext + error_w, -120000., 120000.)
        mass = (p.c_mass * mass + p.u_mass * end[k]) / (p.c_mass + p.u_mass)
    residual = end - predictions
    q = (air * (supply - start) + reheat) / p.g_tot
    # Fixed subsampling for memory. Rotate offsets across days to cover
    # different phases of hourly schedules. Keep all rooms at a given time.
    k = np.arange(12, len(start), 5)
    cur = start[k]
    xs = [np.ones_like(cur), predictions[k] - cur, cur - start[k-1], residual[k-1],
          air[k] / p.g_tot, np.maximum(0., q[k]), np.minimum(0., q[k]), mass_gap[k],
          outside[k, None] - cur, cur.mean(axis=1, keepdims=True) - cur, mode[k],
          mode[k] - mode[k-1], disturbance[k], (tank[k, None] - 320.) * (reheat[k] > 0)]
    x = np.stack([np.broadcast_to(a, cur.shape) for a in xs], axis=-1)
    if not np.isfinite(x).all() or not np.isfinite(residual).all():
        raise ValueError("Invalid trajectory")
    adaptive = online_errors(x, residual[k], .995)
    # Test the five-minute update frequency used by the deployed candidate
    # on precisely the same measurement subset as the 25-minute probe.
    all_x = np.stack([np.full_like(start, .1), predictions - start, start - temp[:-2],
                      np.vstack([np.zeros_like(residual[0]), residual[:-1]]),
                      np.maximum(0., q), np.minimum(0., q), .25 * mass_gap], axis=-1)
    every_step = prequential(all_x, residual, .999)[k]
    return (row["building"], row["weather"], x.reshape(-1, len(xs)).astype(np.float32),
            residual[k].ravel(), (air[k] > 0).ravel(), adaptive.ravel(), every_step.ravel())


def online_errors(x, y, forgetting):
    z = x[:, :, [0, 1, 2, 3, 5, 6, 7]] * np.array([.1, 1., 1., 1., 1., 1., .25])
    return prequential(z, y, forgetting)


def prequential(z, y, forgetting):
    """Local RLS, reset every episode. Predict first, update afterwards."""
    nrooms, dim = z.shape[1:]
    theta = np.zeros((nrooms, dim))
    cov = np.tile(2. * np.eye(dim), (nrooms, 1, 1))
    out = np.empty_like(y)
    for t, inputs in enumerate(z):
        prediction = (inputs * theta).sum(axis=1)
        out[t] = y[t] - np.clip(prediction, -.4, .4)
        px = np.einsum("nij,nj->ni", cov, inputs)
        gain = px / (forgetting + (inputs * px).sum(axis=1, keepdims=True))
        theta += gain * np.clip(y[t] - prediction, -.5, .5)[:, None]
        cov = (cov - gain[:, :, None] * px[:, None, :]) / forgetting
    return out


def study():
    manifest = DATA / "manifest.json"
    episodes = json.loads(manifest.read_bytes())["episodes"]
    groups = Counter((r["building"], r["weather"]) for r in episodes)
    if len(groups) != 30 or set(groups.values()) != {2}:
        raise ValueError("Require two profiles per training scenario")
    artifact = read_policy_artifact(JOB / "policies/team_v42/policy.json")
    rows = [sample(row, artifact) for row in episodes]
    buildings = sorted(set(row[0] for row in rows))
    if len(buildings) != 6:
        raise ValueError("Expected six training buildings")
    # Equal weight per episode, irrespective of the floor area / room count.
    stats = []
    for b, _, x, y, _, _, _ in rows:
        x = x.astype(float)
        stats.append((b, x.T @ x / len(y), x.T @ y / len(y)))
    folds = {}
    for held in buildings:
        gram = np.mean([g for b, g, _ in stats if b != held], axis=0)
        rhs = np.mean([r for b, _, r in stats if b != held], axis=0)
        penalty = np.maximum(1e-8, np.diag(gram)) * 1e-3
        penalty[0] = 0.
        weights = np.linalg.solve(gram + np.diag(penalty), rhs)
        errors = []
        for b, _, x, y, active, local, every in rows:
            if b == held:
                corrected = y - np.clip(x @ weights, -.4, .4)
                errors.append([np.abs(z).mean() for z in (y, corrected, y[active], corrected[active],
                                                           local, local[active], every, every[active])])
        folds[held] = np.mean(errors, axis=0).tolist()
    result = dict(manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  features=FEATURES, samples=sum(len(r[3]) for r in rows),
                  columns=["physics_mae_k", "ridge_mae_k", "active_physics_mae_k", "active_ridge_mae_k",
                           "online_25m_mae_k", "active_online_25m_mae_k",
                           "online_5m_mae_k", "active_online_5m_mae_k"],
                  folds=folds, mean=np.mean(list(folds.values()), axis=0).tolist())
    h.save(JOB / "residual_cv.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))

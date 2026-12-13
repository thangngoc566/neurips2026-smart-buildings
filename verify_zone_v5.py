"""Recorded-history export parity and a controlled all-AHU demand check.

These are interface/algorithm diagnostics, not simulator evaluation scores.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from smart_buildings.baselines.zone_demand_policy import ZoneDemandPolicy
from smart_buildings.baselines.adaptive_inverse_policy import AdaptiveInversePolicy
from smart_buildings.policy_artifact import instantiate_policy, read_policy_artifact
from smart_buildings.run_experiment import write_json


ROOT = Path(__file__).resolve().parent


def main():
    data_root = ROOT / "training_runs/thermal_data_public30"
    manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    record = next(row for row in manifest["episodes"] if row["building"] == "building_train_2"
                  and row["weather"].startswith("atlanta") and row["profile"] == "baseline")
    metadata = json.loads((data_root / record["metadata"]).read_text(encoding="utf-8"))["building_meta_data"]
    spec = {"continuous_action": SimpleNamespace(shape=(metadata["n_continuous_action"],), minimum=-1., maximum=1.),
            "discrete_action": SimpleNamespace(shape=(metadata["n_discrete_action"],), minimum=0, maximum=1)}
    with np.load(data_root / record["data"], allow_pickle=False) as data:
        observations = data["observations"]
    fields = metadata["observation_field_names"]
    occupied = np.flatnonzero((observations[:, fields.index("comfort_mode_now")] > .5)
                             & (observations[:, fields.index("num_occupants")] > 0))
    start = max(3, int(occupied[0])) if len(occupied) else 100
    frames = observations[start:start + 96]
    results = []
    for key, cls in (("demand", ZoneDemandPolicy), ("adaptive", AdaptiveInversePolicy)):
        artifact = read_policy_artifact(ROOT / f"training_runs/zone_v5_round/policies/{key}/policy.json")
        live, frozen = cls(metadata, spec), instantiate_policy(artifact, metadata, spec)
        for obs in frames:
            expected, actual = live.get_action(obs), frozen.get_action(obs)
            for name in expected:
                np.testing.assert_array_equal(expected[name], actual[name])
        if live.diagnostics != frozen.diagnostics:
            raise AssertionError("Live and frozen diagnostics differ")
        if live.diagnostics["fallbacks"]:
            raise AssertionError("Recorded-history parity encountered controller fallbacks")
        results.append({"policy": artifact["name"], "sha256": artifact["sha256"],
                        "identical_frames": len(frames), "fallbacks": live.diagnostics["fallbacks"]})
    # All AHUs contain one cold room, while every group mean stays comfortable.
    fixture = ZoneDemandPolicy(metadata, spec)
    adapter = fixture.adapter
    native = adapter.native_observation(frames[0])
    native[adapter._zone_indices] = 295.5
    for zones in adapter.ahu_zone_ids.values():
        if len(zones) < 2:
            raise AssertionError("Diagnostic requires multi-zone AHUs")
        native[adapter.field_indices[f"{zones[0]}_zone_air_temperature_sensor"]] = 293.
    for name, index in adapter.field_indices.items():
        if name.endswith("zone_air_heating_temperature_setpoint_sensor"):
            native[index] = 294.
        elif name.endswith("zone_air_cooling_temperature_setpoint_sensor"):
            native[index] = 297.
    for name, value in {"hod_sin_000": np.sin(9 * np.pi / 12), "hod_cos_000": np.cos(9 * np.pi / 12),
                        "dow_sin_000": 0., "dow_cos_000": 1., "comfort_mode_now": 1.,
                        "comfort_mode_soon": 1., "num_occupants": 20.,
                        "hws_supply_water_temperature_sensor": 350.}.items():
        if name in adapter.field_indices:
            native[adapter.field_indices[name]] = value
    obs = ((native - adapter._means) / np.where(adapter._stds > 0, adapter._stds, 1.)).astype(np.float32)
    cases = []
    for key in ("fast", "demand", "adaptive"):
        path = (ROOT / "training_runs/mpc_public30_fast/policy.json" if key == "fast" else
                ROOT / f"training_runs/zone_v5_round/policies/{key}/policy.json")
        artifact = read_policy_artifact(path)
        policy = instantiate_policy(artifact, metadata, spec)
        action = policy.get_action(obs)
        active = [ahu for ahu, roles in adapter.ahu_action_indices.items()
                  if action["discrete_action"][roles["run"]]]
        if key == "fast" and active:
            raise AssertionError("Control no longer reproduces the mean-temperature cancellation")
        if key != "fast" and len(active) != len(adapter.ahu_ids):
            raise AssertionError("New controller failed to request every needed AHU")
        cases.append({"policy": artifact["name"], "active_ahus": active})
    report = {"diagnostic_only": True, "real_simulator": False,
              "metadata_scenario": record["building"] + "/" + record["weather"],
              "recorded_history_start": start, "export_parity": results,
              "controlled_synthetic_occupied_state": {"required_ahus": len(adapter.ahu_ids), "cases": cases},
              "scope": "Checks reachability and export parity only; no new competition score is measured."}
    write_json(ROOT / "training_runs/zone_v5_round/verification.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

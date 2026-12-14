"""Check the packaged checkpoint, causal RLS and gateway routing.

Local verification can reuse the system CPU Torch package with the existing
simulator environment. This path adjustment is never included in the notebook.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import os
import tempfile
import time

if importlib.util.find_spec("torch") is None:
    sys.path.append(str(Path(sys.base_prefix) / "Lib/site-packages"))

import run_hybrid_v6 as h
h.configure()
import numpy as np
import torch
from smart_buildings.baselines.zone_demand_policy_test import fixture
from smart_buildings.policy_artifact import read_policy_artifact, instantiate_policy, file_hash
from smart_buildings.thermal.features import validate_action

ROOT = Path(__file__).resolve().parent
JOB = ROOT / "training_runs/gnn_v6_online_submission"
DIST = ROOT / "dist/kaggle/gnn_v6_online"
MANIFEST = JOB / "policy/policy.json"


def verify():
    artifact = read_policy_artifact(MANIFEST)
    report = h.read(DIST / "release.json")
    notebook = h.read(DIST / "SUBMIT_GNN_V6_ONLINE.ipynb")
    assert file_hash(DIST / "SUBMIT_GNN_V6_ONLINE.ipynb") == report["notebook_sha256"]
    assert hashlib.sha256("".join(notebook["cells"][2]["source"]).encode()).hexdigest() == artifact["sha256"]
    compact = torch.load(DIST / "hierarchical_gnn_inference.pt", map_location="cpu", weights_only=True)
    original = torch.load(ROOT.parent / "hierarchical_gnn_latest_fixed.pt", map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "weather_state_dict"):
        assert set(compact[key]) == set(original[key])
        assert all(torch.equal(t, original[key][k]) for k, t in compact[key].items())
    cases = 0
    for ahus, outside in ((1, 260.), (9, 290.), (9, 310.)):
        meta, spec, obs = fixture(ahus=ahus, temperature=np.tile([292., 301.], ahus), outside=outside)
        p = instantiate_policy(artifact, meta, spec)
        module = sys.modules[type(p).__module__]
        reference = module.SubmissionPolicy(meta, spec,
                         ckpt_path=ROOT.parent / "hierarchical_gnn_latest_fixed.pt", weather_path=None)
        neural = {k: t.clone() for k, t in p.model.state_dict().items()}
        initial = p.augmenter.rls.theta.copy()
        for i in range(48):
            a = p.get_action(obs)
            b = reference.get_action(obs)
            validate_action(a, spec)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
        assert p.augmenter.rls.n_updates >= 46
        assert np.any(p.augmenter.rls.theta != initial)
        assert all(torch.equal(t, p.model.state_dict()[k]) for k, t in neural.items())
        p.reset()
        assert p.augmenter.rls.n_updates == 0
        np.testing.assert_array_equal(initial, p.augmenter.rls.theta)
        cases += 48

    data = Path(os.environ.get("SB_TRAINING_DATA", ROOT / "training_runs/thermal_data_public30"))
    traces = h.read(data / "manifest.json")["episodes"]
    for city in ("atlanta", "denver", "fairbanks", "phoenix", "singapore"):
        row = next(r for r in traces if r["building"] == "building_train_1"
                   and r["weather"].startswith(city) and r["profile"] == "baseline")
        assert file_hash(data / row["metadata"]) == row["metadata_sha256"]
        assert file_hash(data / row["data"]) == row["sha256"]
        meta = h.read(data / row["metadata"])["building_meta_data"]
        with np.load(data / row["data"], allow_pickle=False) as z:
            spec = {k: SimpleNamespace(shape=z[k].shape[1:], minimum=-1. if k == "continuous_action" else 0.,
                                      maximum=1.) for k in ("continuous_action", "discrete_action")}
            p = instantiate_policy(artifact, meta, spec)
            for obs in z["observations"][480:576]:
                validate_action(p.get_action(obs), spec)
                cases += 1
        assert p.augmenter.rls.n_updates >= 94
        assert np.isfinite(p.augmenter.rls.theta).all()

    counts = {}
    for hidden in (False, True):
        cap = "HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS"
        meta, spec, obs = fixture(ahus=1, temperature=[292., 301.])
        seen = {}

        class SDKPolicy:
            def __init__(self, *_):
                pass

        class Server:
            def __init__(self, cls):
                self.policy = cls(meta, spec)

            def run(self, **kwargs):
                if hidden:
                    assert cap not in os.environ and not kwargs
                else:
                    assert os.environ[cap] == "48" and "competition_data_folder" in kwargs
                for _ in range(48):
                    validate_action(self.policy.get_action(obs), spec)
                seen["rls_updates"] = self.policy.controller.augmenter.rls.n_updates

        sdk = SimpleNamespace(Policy=SDKPolicy, SmartBuildingsInferenceServer=Server)
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as temporary, patch.dict(os.environ):
            folder = Path(temporary)
            (folder / "smart_buildings/evaluation_scenarios").mkdir(parents=True)
            module = ModuleType("_gnn_notebook_test_" + str(int(hidden)))
            module.__dict__.update(sdk=sdk, COMPETITION_ROOT=folder)
            sys.modules[module.__name__] = module
            if hidden:
                os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
                os.environ[cap] = "48"
            else:
                os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
            with patch.dict(sys.modules, {"gateway": SimpleNamespace(MAX_STEPS_ENV_VAR=cap)}):
                for item in notebook["cells"][2:]:
                    source = "".join(item["source"]).replace(
                        'output=Path("/kaggle/working")', "output=COMPETITION_ROOT")
                    exec(compile(source, "notebook_gateway_test", "exec"), module.__dict__)
            assert seen["rls_updates"] >= 46
            counts["competition_rerun" if hidden else "public"] = seen["rls_updates"]
            sys.modules.pop(module.__name__, None)

    result = {"policy_sha256": artifact["sha256"], "weights_equal_to_original": True,
              "actions_equal_to_original_checkpoint": True, "neural_weights_unchanged": True,
              "rls_coefficients_updated": True, "resets_per_scenario": True,
              "bounded_actions_checked": cases, "gateway_mock_rls_updates": counts,
              "official_gateway_executed": False, "full_validation_completed": False}
    h.save(JOB / "verification.json", result)
    print(json.dumps(result, indent=2))


def smoke():
    from smart_buildings.run_experiment import _load_environment, _create_metadata, run_episode
    artifact = read_policy_artifact(MANIFEST)
    for weather in ("fairbanks_1", "phoenix_5"):
        scenario = ROOT / "smart_buildings/training_scenarios/building_train_1" / weather
        env = _load_environment(scenario)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.
        try:
            p = instantiate_policy(artifact, _create_metadata(env, scenario), env.action_spec())
            stats = run_episode(env, p, 288)
            stats["diagnostics"] = p.diagnostics
            stats["policy_sha256"] = artifact["sha256"]
            stats["purpose"] = "288-step execution smoke, not full validation"
            assert p.augmenter.rls.n_updates >= 286
            assert np.isfinite(p.augmenter.rls.theta).all()
            h.save(JOB / ("smoke_" + weather + ".json"), stats)
            print(weather, "passed", stats["total_steps"], "steps, RLS updates",
                  p.augmenter.rls.n_updates, flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    smoke() if args.smoke else verify()

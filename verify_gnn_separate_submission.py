"""Verify the external checkpoint loader and equivalence to embedded weights."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

if importlib.util.find_spec("torch") is None:
    sys.path.append(str(Path(sys.base_prefix) / "Lib/site-packages"))

import run_hybrid_v6 as h
h.configure()
import numpy as np
import torch
from smart_buildings.baselines.zone_demand_policy_test import fixture
from smart_buildings.thermal.features import validate_action

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist/kaggle/gnn_v6_online_separate"
PREVIOUS = ROOT / "dist/kaggle/gnn_v6_online"
WEIGHTS = DIST / "weights/hierarchical_gnn_inference.pt"
NOTEBOOK = DIST / "SUBMIT_GNN_V6_ONLINE_SEPARATE.ipynb"


@contextmanager
def loaded(source, name):
    module = ModuleType(name)
    sys.modules[name] = module
    try:
        exec(compile(source, name, "exec"), module.__dict__)
        yield module
    finally:
        sys.modules.pop(name, None)


def verify():
    report = h.read(DIST / "release.json")
    new = h.read(NOTEBOOK)
    old = h.read(PREVIOUS / "SUBMIT_GNN_V6_ONLINE.ipynb")
    assert hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest() == report["notebook_sha256"]
    assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == report["inference_checkpoint_sha256"]
    assert WEIGHTS.read_bytes() == (PREVIOUS / "hierarchical_gnn_inference.pt").read_bytes()
    source = "".join(new["cells"][2]["source"])
    assert "_EMBEDDED_WEIGHTS_B85" not in source
    assert hashlib.sha256(source.encode()).hexdigest() == report["policy_source_sha256"]
    assert new["cells"][1]["source"] == old["cells"][1]["source"]
    pairs = 0
    gateway_updates = {}
    with patch.dict(os.environ, {"SB_GNN_V6_WEIGHTS_ROOT": str(WEIGHTS.parent)}):
        with loaded(source, "_dataset_policy_check") as newer, loaded(
                "".join(old["cells"][2]["source"]), "_embedded_policy_check") as older:
            for ahus, outside in ((1, 260.), (9, 290.), (9, 310.)):
                meta, spec, obs = fixture(ahus=ahus, temperature=np.tile([292., 301.], ahus), outside=outside)
                p, reference = newer.TransferPolicy(meta, spec), older.TransferPolicy(meta, spec)
                initial = p.augmenter.rls.theta.copy()
                neural = {k: v.clone() for k, v in p.model.state_dict().items()}
                for _ in range(48):
                    actual = p.get_action(obs)
                    expected = reference.get_action(obs)
                    validate_action(actual, spec)
                    for key in actual:
                        np.testing.assert_array_equal(actual[key], expected[key])
                    pairs += 1
                assert p.augmenter.rls.n_updates >= 46 and np.any(p.augmenter.rls.theta != initial)
                assert all(torch.equal(v, p.model.state_dict()[k]) for k, v in neural.items())

            with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as empty:
                try:
                    newer._resolve_dataset_checkpoint(empty)
                except RuntimeError as error:
                    assert "PRIVATE model weights dataset" in str(error)
                else:
                    raise AssertionError("Missing checkpoint was accepted")
                wrong = Path(empty) / WEIGHTS.name
                wrong.write_bytes(b"wrong model")
                try:
                    newer._resolve_dataset_checkpoint(empty)
                except RuntimeError as error:
                    assert "differs from this notebook" in str(error)
                else:
                    raise AssertionError("Incorrect checkpoint was accepted")
                correct = Path(empty) / "valid_dataset" / WEIGHTS.name
                correct.parent.mkdir()
                shutil.copyfile(WEIGHTS, correct)
                assert newer._resolve_dataset_checkpoint(empty) == correct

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
                    seen["updates"] = self.policy.controller.augmenter.rls.n_updates

            with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as tmp, patch.dict(os.environ):
                root = Path(tmp)
                official = root / "official_competition"
                (official / "smart_buildings/evaluation_scenarios").mkdir(parents=True)
                model_dir = root / "my_private_weights"
                model_dir.mkdir()
                shutil.copyfile(WEIGHTS, model_dir / WEIGHTS.name)
                os.environ["SB_GNN_V6_WEIGHTS_ROOT"] = str(root)
                if hidden:
                    os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
                    os.environ[cap] = "48"
                else:
                    os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
                module = ModuleType("_dataset_gateway_" + str(int(hidden)))
                module.__dict__.update(
                    sdk=SimpleNamespace(Policy=SDKPolicy, SmartBuildingsInferenceServer=Server),
                    COMPETITION_ROOT=official,
                )
                sys.modules[module.__name__] = module
                try:
                    with patch.dict(sys.modules, {"gateway": SimpleNamespace(MAX_STEPS_ENV_VAR=cap)}):
                        for cell in new["cells"][2:]:
                            code = "".join(cell["source"]).replace(
                                'output=Path("/kaggle/working")', "output=COMPETITION_ROOT")
                            exec(compile(code, "dataset_gateway_test", "exec"), module.__dict__)
                    assert seen["updates"] >= 46
                    gateway_updates["hidden" if hidden else "public"] = seen["updates"]
                finally:
                    sys.modules.pop(module.__name__, None)
    result = dict(policy_sha256=report["policy_source_sha256"], notebook_bytes=NOTEBOOK.stat().st_size,
                  weights_bytes=WEIGHTS.stat().st_size, weights_equal_to_embedded_release=True,
                  action_pairs_equal=pairs, missing_weights_rejected=True, wrong_weights_rejected=True,
                  correct_copy_selected_among_duplicates=True, rls_coefficients_updated=True,
                  neural_weights_unchanged=True, gateway_mock_rls_updates=gateway_updates,
                  official_gateway_executed=False, full_validation_completed=False)
    (DIST / "verification.json").write_bytes(
        (json.dumps(result, indent=2) + "\n").encode())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    verify()

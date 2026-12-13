"""Release-gate and SDK interface checks; no thermal simulation or gateway sockets."""

import ast
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

import adaptive_gateway_entry as gateway_entry
import run_v5_holdout as holdout
from package_kaggle import ROOT, build_holdout_notebook
from prepare_v5_release import EXPECTED_ADAPTIVE, build_offline_notebook


class HoldoutReleaseTest(unittest.TestCase):
    def test_auto_workers_follow_cpu_and_memory_headroom(self):
        self.assertEqual(holdout.resolve_workers("auto", 27, 4), 4)
        self.assertEqual(holdout.resolve_workers("auto", 27, 2), 2)
        self.assertEqual(holdout.resolve_workers("auto", 20, 4), 3)
        self.assertEqual(holdout.resolve_workers("auto", 13, 4), 2)
        self.assertEqual(holdout.resolve_workers("auto", 7, 4), 1)
        self.assertEqual(holdout.resolve_workers("auto", 100, 64), 4)

    def test_manual_workers_cannot_exceed_available_resources(self):
        self.assertEqual(holdout.resolve_workers("4", 27, 4), 4)
        with self.assertRaises(ValueError):
            holdout.resolve_workers("4", 20, 4)
        with self.assertRaises(ValueError):
            holdout.resolve_workers("4", 27, 2)
        with self.assertRaises(RuntimeError):
            holdout.resolve_workers("auto", 5, 4)

    def test_cpu_quota_limits_reported_host_cores(self):
        def read_cgroup(path, *args, **kwargs):
            if path.name == "cpu.max":
                return "400000 100000"
            raise FileNotFoundError(path)
        with (patch.object(os, "cpu_count", return_value=64),
              patch.object(os, "sched_getaffinity", return_value=set(range(8)), create=True),
              patch.object(Path, "read_text", autospec=True, side_effect=read_cgroup)):
            self.assertEqual(holdout.effective_cpu_count(), 4)

    def test_twenty_episode_protocol_does_not_include_demand_or_v4(self):
        self.assertEqual(holdout.holdout_phase_spec("holdout_v5"), (["fast", "adaptive"], "holdout", 8640, None))
        self.assertEqual(holdout.holdout_phase_spec("validation"), (["fast", "demand", "adaptive"], "validation", 8640, None))

    def test_wrong_package_is_rejected_before_reading_holdout_results(self):
        with patch.object(holdout.engine, "sha", return_value="wrong"):
            with self.assertRaisesRegex(ValueError, "original smartbuildingdata"):
                holdout.validate_selection()

    def test_protocol_cannot_be_changed_after_first_seal(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(holdout.engine, "OUTPUT", Path(directory)):
            original = {"candidate": "adaptive", "scenarios": ["one"]}
            holdout.seal_protocol(original)
            path = Path(directory) / "holdout_v5_protocol.json"
            before = path.read_bytes()
            holdout.seal_protocol(original)
            with self.assertRaisesRegex(ValueError, "protocol differs"):
                holdout.seal_protocol({"candidate": "demand", "scenarios": ["one"]})
            self.assertEqual(path.read_bytes(), before)

    def test_worker_upgrade_preserves_old_scientific_protocol(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(holdout.engine, "OUTPUT", Path(directory)):
            old = {"candidate": "adaptive", "steps": 8640,
                   "driver_sha256": next(iter(holdout.COMPATIBLE_DRIVER_SHA256))}
            holdout.seal_protocol(old)
            path = Path(directory) / "holdout_v5_protocol.json"
            before = path.read_bytes()
            holdout.seal_protocol({**old, "driver_sha256": "new-worker-driver"})
            self.assertEqual(path.read_bytes(), before)
            history = json.loads((Path(directory) / "holdout_v5_driver_history.json").read_text())
            self.assertEqual(history["drivers"], [old["driver_sha256"], "new-worker-driver"])

    def test_unknown_driver_change_cannot_migrate_protocol(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(holdout.engine, "OUTPUT", Path(directory)):
            old = {"candidate": "adaptive", "driver_sha256": "unknown-driver"}
            holdout.seal_protocol(old)
            with self.assertRaisesRegex(ValueError, "protocol differs"):
                holdout.seal_protocol({**old, "driver_sha256": "new-worker-driver"})

    @unittest.skipUnless((ROOT.parent / "sb_v5_checkpoint (2).zip").is_file(), "requires supplied validation checkpoint")
    def test_selection_gate_reads_all_actual_signed_validation_results(self):
        original = ROOT / "dist/kaggle/previous_packages/c83f0ac2bde81d427ab64fda2eb5d8f02e661c47f874e24a56ce9fb660d4310b.zip"
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            with zipfile.ZipFile(original) as archive:
                package = directory / "sb_kaggle_package.json"
                package.write_bytes(archive.read("smart-buildings/sb_kaggle_package.json"))
            with zipfile.ZipFile(ROOT.parent / "sb_v5_checkpoint (2).zip") as archive:
                prefix = "training_runs/kaggle_v5/validation/"
                for name in archive.namelist():
                    if name.startswith(prefix):
                        target = directory / "results" / name.removeprefix("training_runs/kaggle_v5/")
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(archive.read(name))
                environment = json.loads(archive.read(prefix + "run.json"))["environment_identity"]
            # Artifact-only integration read: simulate the already-recorded Linux
            # interpreter for this test, never rewrite its run/summary signatures.
            with (patch.object(holdout.engine, "PACKAGE", package),
                  patch.object(holdout.engine, "OUTPUT", directory / "results"),
                  patch.object(holdout.engine, "verify_package"),
                  patch("smart_buildings.run_experiment.environment_identity", return_value=environment)):
                protocol = holdout.validate_selection()
            self.assertEqual(protocol["expected_episodes"], 20)
            self.assertEqual(protocol["selection"]["candidate"], "zone_v5_adaptive")
            self.assertFalse(protocol["selection_uses_holdout"])

    def test_holdout_notebook_embeds_only_new_driver_and_resumes_full_validation(self):
        nb = build_holdout_notebook()
        namespace = {"WORKING": Path("/kaggle/working")}
        exec("".join(nb["cells"][2]["source"]), namespace)
        self.assertEqual(namespace["PHASE"], "holdout_v5")
        self.assertEqual(namespace["WORKERS"], "auto")
        self.assertEqual(namespace["MIN_VALIDATION_COMPLETED"], 45)
        self.assertEqual(namespace["RUNNER_SCRIPT"], "run_v5_holdout.py")
        self.assertEqual(namespace["CHECKPOINT_OUTPUT"].name, "sb_v5_holdout_checkpoint.zip")
        for i, c in enumerate(nb["cells"]):
            if c["cell_type"] == "code":
                compile("".join(c["source"]), f"cell{i}", "exec")
        self.assertNotIn("(ROOT / 'run_kaggle_experiments.py').write", "".join(nb["cells"][3]["source"]))


class OfflineGatewayTest(unittest.TestCase):
    def make_sdk(self):
        calls = []
        class Policy:
            def __init__(self, metadata, spec):
                self.building_meta_data, self.action_spec = metadata, spec
        class Server:
            def __init__(self, policy_class):
                self.policy_class = policy_class
            def run(self, **kwargs):
                calls.append((kwargs, os.environ.get(gateway_entry.CAP_ENV)))
        return SimpleNamespace(Policy=Policy, SmartBuildingsInferenceServer=Server), calls

    def test_hidden_rerun_serves_without_smoke_cap_or_local_gateway_kwargs(self):
        sdk, calls = self.make_sdk()
        with patch.dict(os.environ, {"KAGGLE_IS_COMPETITION_RERUN": "1", gateway_entry.CAP_ENV: "48"}):
            gateway_entry.run_offline_gateway(object, sdk, None, EXPECTED_ADAPTIVE)
            self.assertNotIn(gateway_entry.CAP_ENV, os.environ)
        self.assertEqual(calls, [({}, None)])

    def test_smoke_alias_also_serves_hidden_submission_instead_of_crashing(self):
        sdk, calls = self.make_sdk()
        with patch.dict(os.environ, {"KAGGLE_IS_COMPETITION_RERUN": "1"}):
            gateway_entry.run_offline_gateway(object, sdk, None, EXPECTED_ADAPTIVE, smoke_only=True)
        self.assertEqual(calls, [({}, None)])

    def test_delivered_notebooks_start_rerun_server_and_return_valid_first_action(self):
        from smart_buildings.baselines.zone_demand_policy_test import fixture
        from smart_buildings.thermal.features import validate_action
        metadata, spec, obs = fixture(ahus=2)
        for smoke_only in (True, False):
            sdk, _ = self.make_sdk()
            actions = []
            class Server:
                def __init__(self, policy_class):
                    self.policy_class = policy_class
                def run(self, **kwargs):
                    self_test.assertEqual(kwargs, {})
                    self_test.assertNotIn(gateway_entry.CAP_ENV, os.environ)
                    policy = self.policy_class(metadata, spec)
                    actions.append(validate_action(policy.get_action(obs), spec))
                    self_test.assertEqual(policy.controller.diagnostics["fallbacks"], 0)
            self_test = self
            sdk.SmartBuildingsInferenceServer = Server
            notebook = build_offline_notebook(smoke_only)
            namespace = {"__name__": "__main__", "sdk": sdk, "COMPETITION_ROOT": None}
            with patch.dict(os.environ, {"KAGGLE_IS_COMPETITION_RERUN": "1", gateway_entry.CAP_ENV: "48"}):
                exec(compile("".join(notebook["cells"][2]["source"]), "controller_cell", "exec"), namespace)
                exec(compile("".join(notebook["cells"][3]["source"]), "gateway_cell", "exec"), namespace)
            self.assertEqual(len(actions), 1)

    def test_local_gateway_uses_only_public_data_and_restores_environment(self):
        sdk, calls = self.make_sdk()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "smart_buildings/evaluation_scenarios").mkdir(parents=True)
            env = {k: v for k, v in os.environ.items() if k != "KAGGLE_IS_COMPETITION_RERUN"}
            env[gateway_entry.CAP_ENV] = "100"
            with (patch.dict(os.environ, env, clear=True),
                  patch.object(gateway_entry.importlib, "import_module", return_value=SimpleNamespace(MAX_STEPS_ENV_VAR=gateway_entry.CAP_ENV))):
                report = gateway_entry.run_offline_gateway(object, sdk, directory, EXPECTED_ADAPTIVE, output=directory)
                self.assertEqual(os.environ[gateway_entry.CAP_ENV], "100")
            self.assertEqual(calls, [({"competition_data_folder": str(directory)}, "48")])
            self.assertEqual(report["local_steps_per_scenario"], 48)
            self.assertFalse(report["full_hidden_run_verified"])

    def test_unknown_gateway_cap_fails_instead_of_running_all_full_episodes(self):
        sdk, calls = self.make_sdk()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "smart_buildings/evaluation_scenarios").mkdir(parents=True)
            env = {k: v for k, v in os.environ.items() if k != "KAGGLE_IS_COMPETITION_RERUN"}
            with patch.dict(os.environ, env, clear=True), patch.object(gateway_entry.importlib, "import_module", return_value=object()):
                with self.assertRaisesRegex(RuntimeError, "smoke cap"):
                    gateway_entry.run_offline_gateway(object, sdk, directory, EXPECTED_ADAPTIVE, output=directory)
        self.assertEqual(calls, [])

    def test_both_notebooks_embed_exact_validated_controller_bytes(self):
        original = (ROOT / "training_runs/zone_v5_round/policies/adaptive/submission_policy.py").read_bytes()
        for smoke_only in (True, False):
            notebook = build_offline_notebook(smoke_only)
            embedded = "".join(notebook["cells"][2]["source"]).encode()
            # cell() trims the trailing newline only; executable bytes are kept
            # verbatim by the release builder below, including that newline.
            self.assertEqual(hashlib.sha256(embedded).hexdigest(), EXPECTED_ADAPTIVE)
            self.assertEqual(embedded, original)
            for c in notebook["cells"]:
                if c["cell_type"] == "code":
                    source = "".join(c["source"])
                    compile(source, "notebook", "exec")
                    self.assertNotIn('"pip", "install"', source)
                    self.assertNotIn("uv venv", source)

    def test_real_frozen_controller_actions_pass_through_wrapper_unchanged(self):
        from smart_buildings.baselines.zone_demand_policy_test import fixture
        from smart_buildings.thermal.features import validate_action
        source = (ROOT / "training_runs/zone_v5_round/policies/adaptive/submission_policy.py").read_bytes()
        scope = {"__name__": "_offline_interface_test"}
        exec(compile(source, "validated_policy.py", "exec"), scope)
        controller = scope["TransferPolicy"]
        sdk, _ = self.make_sdk()
        wrapped_class = gateway_entry.policy_wrapper(controller, sdk)
        meta, spec, obs = fixture(ahus=2, temperature=[292., 299., 294., 295.])
        wrapped, direct = wrapped_class(meta, spec), controller(meta, spec)
        for _ in range(50):
            actual = validate_action(wrapped.get_action(obs), spec)
            expected = direct.get_action(obs)
            for name in expected:
                np.testing.assert_array_equal(actual[name], expected[name])
        self.assertEqual(wrapped.controller.diagnostics["steps"], 50)
        fresh = wrapped_class(meta, spec)
        self.assertEqual(fresh.controller.diagnostics["steps"], 0)

    def test_official_sdk_agent_resets_controller_at_scenario_boundary(self):
        official = ROOT.parent.parent / "neurips2026-smart-buildings/kaggle_evaluation/smart_buildings_inference_server.py"
        if not official.is_file():
            self.skipTest("Official SDK snapshot is not available")
        from typing import cast
        from smart_buildings.baselines.zone_demand_policy_test import fixture
        tree = ast.parse(official.read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PolicyAgent")
        future = ast.parse("from __future__ import annotations").body[0]
        code = ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[]))
        class RemoteAgent:
            pass
        sdk, _ = self.make_sdk()
        scope = {"RemoteAgent": RemoteAgent, "DefaultPolicy": sdk.Policy,
                 "BUILDING_META_DATA": "building_meta_data", "cast": cast,
                 "spaces": SimpleNamespace(Dict=dict)}
        exec(compile(code, "official_policy_agent.py", "exec"), scope)
        policy_scope = {"__name__": "_official_agent_interface_test"}
        source = (ROOT / "training_runs/zone_v5_round/policies/adaptive/submission_policy.py").read_bytes()
        exec(compile(source, "selected_policy.py", "exec"), policy_scope)
        wrapped = gateway_entry.policy_wrapper(policy_scope["TransferPolicy"], sdk)
        agent = scope["PolicyAgent"](wrapped)
        metadata, spec, obs = fixture(ahus=1)
        with self.assertRaisesRegex(RuntimeError, "first turn"):
            agent.choose_action(spec, obs, {})
        agent.choose_action(spec, obs, {"building_meta_data": metadata})
        for _ in range(5):
            agent.choose_action(spec, obs, {})
        previous = agent._policy
        self.assertEqual(previous.controller.diagnostics["steps"], 6)
        agent.choose_action(spec, obs, {"building_meta_data": metadata})
        self.assertIsNot(previous, agent._policy)
        self.assertEqual(agent._policy.controller.diagnostics["steps"], 1)


if __name__ == "__main__":
    unittest.main()

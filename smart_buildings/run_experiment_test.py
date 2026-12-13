"""Local-evaluation guardrails, with tiny in-memory environments."""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from smart_buildings import run_experiment as experiment
from smart_buildings.policy_artifact import instantiate_policy, read_policy_artifact


def action_spec():
    return {
        "continuous_action": SimpleNamespace(shape=(2,), low=np.array([-1., -1.]), high=np.array([1., 1.])),
        "discrete_action": SimpleNamespace(shape=(1,), low=np.array([0]), high=np.array([1])),
    }


class Policy:
    def get_action(self, obs):
        return {"continuous_action": np.array([0.2, -0.5]), "discrete_action": np.array([1])}


class Environment:
    def __init__(self, rewards=(-1., -2.), end_at=None):
        self.rewards = rewards
        self.end_at = end_at
        self.count = 0
        self.closed = False

    def reset(self):
        self.count = 0
        return np.array([0.]), {}

    def action_spec(self):
        return action_spec()

    def step(self, action):
        reward = self.rewards[self.count % len(self.rewards)]
        self.count += 1
        return np.array([float(self.count)]), reward, self.count == self.end_at, False, {}

    def close(self):
        self.closed = True


class LocalExperimentTest(unittest.TestCase):
    def test_fractional_discrete_action_is_rejected_before_cast(self):
        action = Policy().get_action(None)
        action["discrete_action"] = np.array([0.7])
        with self.assertRaisesRegex(ValueError, "binary|0 or 1"):
            experiment.validate_action(action, action_spec())

    def test_invalid_continuous_values_and_shape_are_rejected(self):
        for values in ([np.nan, 0.], [np.inf, 0.], [1.01, 0.], [0.]):
            with self.subTest(values=values):
                action = Policy().get_action(None)
                action["continuous_action"] = np.asarray(values)
                with self.assertRaises(ValueError):
                    experiment.validate_action(action, action_spec())

    def test_action_is_copied_and_has_gateway_dtypes(self):
        original = Policy().get_action(None)
        validated = experiment.validate_action(original, action_spec())
        self.assertEqual(validated["continuous_action"].dtype, np.float32)
        self.assertEqual(validated["discrete_action"].dtype, np.int32)
        validated["continuous_action"][0] = -1.
        self.assertEqual(original["continuous_action"][0], 0.2)

    def test_episode_uses_actual_steps_and_reports_policy_latency(self):
        summary = experiment.run_episode(Environment(end_at=2), Policy(), 2)
        self.assertEqual(summary["total_steps"], 2)
        self.assertEqual(summary["total_reward"], -3.)
        self.assertEqual(summary["score"], 1.5)
        self.assertGreater(summary["policy_latency_ms"]["max"], 0.)
        self.assertGreater(summary["episode_wall_seconds"], 0.)

    def test_early_termination_is_not_a_successful_short_episode(self):
        with self.assertRaisesRegex(RuntimeError, "after 1 of 2"):
            experiment.run_episode(Environment(end_at=1), Policy(), 2)

    def test_nonfinite_reward_fails(self):
        with self.assertRaisesRegex(ValueError, "Non-finite reward"):
            experiment.run_episode(Environment(rewards=(float("-inf"),)), Policy(), 2)

    def test_environment_is_closed_when_a_policy_fails(self):
        env = Environment()
        with tempfile.TemporaryDirectory() as directory:
            job = {
                "summary_path": str(Path(directory) / "summary.json"),
                "signature": "example", "steps": 2,
                "scenario": {"building": "building_1", "weather": "hot_1", "config_dir": "."},
                "artifact": {"name": "test"},
            }
            with patch.object(experiment, "_load_environment", return_value=env), \
                 patch.object(experiment, "_create_metadata", return_value={}), \
                 patch.object(experiment, "instantiate_policy", side_effect=RuntimeError("bad policy")):
                with self.assertRaisesRegex(RuntimeError, "bad policy"):
                    experiment.run_job(job)
            self.assertTrue(env.closed)
            progress = json.loads((Path(directory) / "progress.json").read_text())
            self.assertEqual(progress["status"], "failed")
            self.assertFalse((Path(directory) / "summary.json").exists())

    def test_validation_and_holdout_cannot_be_screened(self):
        for split in ("validation", "holdout"):
            with self.subTest(split=split):
                with self.assertRaises(ValueError):
                    experiment.validate_request(split, 288, None)
                with self.assertRaises(ValueError):
                    experiment.validate_request(split, 8640, 1)
                experiment.validate_request(split, 8640, None)

    def test_missing_or_duplicate_scenarios_fail_aggregation(self):
        scenarios = [{"building": "one", "weather": "hot"}, {"building": "two", "weather": "cold"}]
        row = {"policy": "base", "building": "one", "weather": "hot", "total_steps": 2, "total_reward": -2., "score": 1.}
        for rows in ([row], [row, row]):
            with self.subTest(count=len(rows)):
                with self.assertRaisesRegex(ValueError, "coverage"):
                    experiment.aggregate_results(rows, scenarios, ["base"], 2, "base")

    def test_ranking_uses_equal_weight_scenarios_and_paired_deltas(self):
        scenarios = [{"building": "one", "weather": "hot"}, {"building": "two", "weather": "cold"}]
        rows = []
        for name, scores in (("base", [2., 8.]), ("candidate", [3., 3.])):
            for scenario, score in zip(scenarios, scores):
                rows.append({"policy": name, **scenario, "total_steps": 2, "total_reward": -2 * score, "score": score})
        ranking = experiment.aggregate_results(rows, scenarios, ["base", "candidate"], 2, "base")
        self.assertEqual(ranking[0]["policy"], "candidate")
        self.assertEqual(ranking[0]["score"], 3.)
        self.assertEqual(ranking[0]["improvement_percent"], 40.)
        self.assertEqual(ranking[0]["scenarios_better"], 1)
        self.assertEqual(ranking[0]["scenarios_worse"], 1)

    def test_inconsistent_score_is_not_accepted_from_cached_results(self):
        scenarios = [{"building": "one", "weather": "hot"}]
        rows = [{"policy": "base", **scenarios[0], "total_steps": 2, "total_reward": -4., "score": 1.}]
        with self.assertRaisesRegex(ValueError, "does not match"):
            experiment.aggregate_results(rows, scenarios, ["base"], 2, "base")

    def test_source_hash_is_checked_when_loading_frozen_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "frozen.py"
            source.write_text("class Policy:\n    def __init__(self, metadata, spec): pass\n    def get_action(self, obs): return {}\n", encoding="utf-8")
            manifest = {
                "schema_version": 1, "name": "example", "source": "frozen.py",
                "class_name": "Policy", "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
            (root / "policy.json").write_text(json.dumps(manifest), encoding="utf-8")
            artifact = read_policy_artifact("policy.json", root)
            policy = instantiate_policy(artifact, {}, {}, root)
            self.assertEqual(policy.get_action(None), {})
            source.write_text(source.read_text() + "\n# changed\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source changed"):
                instantiate_policy(artifact, {}, {}, root)
            with self.assertRaisesRegex(ValueError, "source changed"):
                read_policy_artifact("policy.json", root)

    def test_changed_prepared_inputs_fail_manifest_check(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "weather.csv"
            source.write_text("1,2\n", encoding="utf-8")
            manifest = {"input_hashes": {"weather.csv": hashlib.sha256(source.read_bytes()).hexdigest()}}
            experiment.verify_manifest(manifest, root)
            source.write_text("3,4\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Prepared input changed"):
                experiment.verify_manifest(manifest, root)

    def test_frozen_model_weights_are_rechecked_before_instantiation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "policy.py"
            source.write_text("class Policy:\n    def __init__(self, metadata, spec): pass\n    def get_action(self, obs): return {}\n", encoding="utf-8")
            weights = root / "weights.npz"
            weights.write_bytes(b"original-model")
            record = {
                "schema_version": 1, "name": "learned", "source": "policy.py",
                "class_name": "Policy", "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "assets": {"weights.npz": hashlib.sha256(weights.read_bytes()).hexdigest()},
            }
            (root / "artifact.json").write_text(json.dumps(record), encoding="utf-8")
            artifact = read_policy_artifact("artifact.json", root)
            instantiate_policy(artifact, {}, {}, root)
            weights.write_bytes(b"different-model")
            with self.assertRaisesRegex(ValueError, "asset changed"):
                instantiate_policy(artifact, {}, {}, root)

    def test_inputs_modified_during_evaluation_block_final_ranking(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weather = root / "weather.csv"
            weather.write_text("original", encoding="utf-8")
            config = root / "config.gin"
            config.write_text("original config", encoding="utf-8")
            manifest = {"input_hashes": {"weather.csv": hashlib.sha256(weather.read_bytes()).hexdigest()}}
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            run = {
                "source_fingerprint": "unchanged",
                "manifest_path": "manifest.json",
                "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "scenario_hashes": {"one/hot": {"config.gin": hashlib.sha256(config.read_bytes()).hexdigest()}},
                "artifacts": [],
            }
            with patch.object(experiment, "source_fingerprint", return_value="unchanged"):
                experiment.verify_run_inputs(run, root)
                config.write_text("edited while evaluating", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "changed during evaluation"):
                    experiment.verify_run_inputs(run, root)
            with patch.object(experiment, "source_fingerprint", return_value="new source"):
                with self.assertRaisesRegex(ValueError, "Python source changed"):
                    experiment.verify_run_inputs(run, root)

    def test_runtime_fingerprint_excludes_tests_and_unrelated_inference_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = ["smart_buildings/smart_control/physics.py",
                     "smart_buildings/smart_control/physics_test.py",
                     "smart_buildings/run_experiment_test.py",
                     "smart_buildings/thermal/planner.py",
                     "smart_buildings/baselines/experimental.py",
                     "smart_buildings/thermal/features.py"]
            for name in files:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("original", encoding="utf-8")
            before = experiment.source_fingerprint(root)
            for name in files[1:5]:
                (root / name).write_text("unrelated edit", encoding="utf-8")
            self.assertEqual(experiment.source_fingerprint(root), before)
            (root / files[0]).write_text("changed physics", encoding="utf-8")
            self.assertNotEqual(experiment.source_fingerprint(root), before)

    def test_dependency_lock_is_part_of_environment_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock = root / "uv.lock"
            lock.write_text("original environment", encoding="utf-8")
            before = experiment.environment_identity(root)
            self.assertEqual(before["packages"]["numpy"], np.__version__)
            lock.write_text("changed environment", encoding="utf-8")
            self.assertNotEqual(experiment.environment_identity(root), before)

    def test_historical_source_drift_does_not_bypass_scenario_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.gin"
            config.write_text("original", encoding="utf-8")
            hashes = {"config.gin": hashlib.sha256(config.read_bytes()).hexdigest()}
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"input_hashes": hashes}), encoding="utf-8")
            run = {"source_fingerprint": "historical-source",
                   "manifest_path": "manifest.json",
                   "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                   "scenario_hashes": {"building/hot": hashes}, "artifacts": []}
            with patch.object(experiment, "source_fingerprint", return_value="current-source"):
                experiment.verify_run_inputs(run, root, strict_source=False)
                with self.assertRaisesRegex(ValueError, "Python source changed"):
                    experiment.verify_run_inputs(run, root)
                config.write_text("changed scenario", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Prepared input changed"):
                    experiment.verify_run_inputs(run, root, strict_source=False)

    def test_new_run_rejects_environment_drift_during_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.gin"
            config.write_text("original", encoding="utf-8")
            hashes = {"config.gin": hashlib.sha256(config.read_bytes()).hexdigest()}
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"input_hashes": hashes}), encoding="utf-8")
            lock = root / "uv.lock"
            lock.write_text("original environment", encoding="utf-8")
            run = {"source_fingerprint_version": 2,
                   "runtime_source_hashes": experiment.runtime_source_hashes(root),
                   "source_fingerprint": experiment.source_fingerprint(root),
                   "environment_identity": experiment.environment_identity(root),
                   "manifest_path": "manifest.json",
                   "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                   "scenario_hashes": {"building/hot": hashes}, "artifacts": []}
            experiment.verify_run_inputs(run, root)
            lock.write_text("different environment", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Runtime environment changed"):
                experiment.verify_run_inputs(run, root)
            experiment.verify_run_inputs(run, root, strict_source=False)


if __name__ == "__main__":
    unittest.main()

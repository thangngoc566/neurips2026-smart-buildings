"""Reference reuse must preserve provenance and reject incompatible experiments."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_zone_v5 as zone
from smart_buildings.policy_artifact import file_hash, read_policy_artifact
from smart_buildings.run_experiment import aggregate_results, digest, environment_identity, runtime_source_hashes, source_fingerprint


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class ReferenceReuseTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.runner = zone.ZoneRound(self.root)
        self.train = [{"building": f"train_{index}", "weather": f"{climate}_2",
                       "config_dir": f"scenarios/train_{index}/{climate}_2"}
                      for index, climate in enumerate(("atlanta", "denver", "fairbanks"))]
        self.validation = [{"building": f"val_{building}", "weather": f"{climate}_1",
                            "config_dir": f"scenarios/val_{building}/{climate}_1"}
                           for building in range(3)
                           for climate in ("atlanta", "denver", "fairbanks", "phoenix", "singapore")]
        inputs = {}
        for scenario in self.train + self.validation:
            path = self.root / scenario["config_dir"] / "config.gin"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixed scenario", encoding="utf-8")
            inputs[path.relative_to(self.root).as_posix()] = file_hash(path)
        write(self.runner.suite, {"train": self.train, "validation": self.validation,
                                 "holdout": [], "input_hashes": inputs})
        self.fast = self.make_policy(zone.FAST_NAME, self.runner.fast)
        self.fast_pin = patch.object(zone, "FAST_SHA256", read_policy_artifact(self.fast, self.root)["sha256"])
        self.fast_pin.start()
        self.addCleanup(self.fast_pin.stop)
        others = [self.make_policy(f"v4_other_{index}") for index in range(7)]
        self.reference_policies = [self.fast, *others]
        self.candidates = [self.make_policy(name) for name in zone.CANDIDATE_NAMES]
        self.make_run(self.runner.reference, self.reference_policies,
                      {zone.FAST_NAME: 0.04, **{f"v4_other_{index}": 0.05 + index * 0.001 for index in range(7)}})
        self.make_run(self.runner.job / "validation", self.candidates,
                      dict(zip(zone.CANDIDATE_NAMES, (0.03, 0.02))))

    def make_policy(self, name, path=None):
        path = path or self.root / "policies" / name / "policy.json"
        source = path.with_name("policy.py")
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(f"class Policy:\n    name = {name!r}\n", encoding="utf-8")
        write(path, {"schema_version": 1, "name": name,
                     "source": source.relative_to(self.root).as_posix(),
                     "class_name": "Policy", "sha256": file_hash(source)})
        return path

    def make_run(self, output, policies, scores):
        artifacts = [read_policy_artifact(path, self.root) for path in policies]
        names = [item["name"] for item in artifacts]
        scenario_hashes = {f"{s['building']}/{s['weather']}": {
            (self.root / s["config_dir"] / "config.gin").relative_to(self.root).as_posix():
                file_hash(self.root / s["config_dir"] / "config.gin")} for s in self.validation}
        run = {"schema_version": 2, "split": "validation", "steps": 8640, "smoke_test": False,
               "baseline": names[0], "manifest_path": self.runner.suite.relative_to(self.root).as_posix(),
               "manifest_sha256": file_hash(self.runner.suite), "scenarios": self.validation,
               "artifacts": artifacts, "scenario_hashes": scenario_hashes,
               "source_fingerprint_version": 2, "runtime_source_hashes": runtime_source_hashes(self.root),
               "source_fingerprint": source_fingerprint(self.root),
               "environment_identity": environment_identity(self.root)}
        write(output / "run.json", run)
        rows = []
        for artifact in artifacts:
            for scenario in self.validation:
                name = artifact["name"]
                score = scores[name]
                row = {"policy": name, **scenario, "artifact": artifact,
                       "signature": digest({"run": run, "policy": name, "scenario": scenario}),
                       "score": score, "total_steps": 8640, "total_reward": -score * 8640,
                       "policy_diagnostics": {"fallbacks": 0},
                       "policy_latency_ms": {"mean": 2., "p50": 1., "p95": 3., "max": 5.},
                       "telemetry": {"reward_components": {"weighted_samples": 8640,
                           "weighted_penalty_totals": {"comfort_regret": score * 0.6 * 8640,
                                                       "energy_cost": score * 0.2 * 8640,
                                                       "carbon_emission": score * 0.2 * 8640}}}}
                rows.append(row)
                write(output / name / scenario["building"] / scenario["weather"] / "summary.json", row)
        ranking = aggregate_results(rows, self.validation, names, 8640, names[0])
        write(output / "evaluation.json", {"split": "validation", "steps": 8640, "smoke_test": False,
              "baseline": names[0], "expected_results": len(rows), "completed_results": len(rows), "ranking": ranking})

    def test_independent_reference_is_recomputed_without_rewriting_original_signatures(self):
        files = [self.runner.reference / "run.json", self.runner.reference / "evaluation.json",
                 *self.runner.reference.glob("*/*/*/summary.json")]
        before = {p: file_hash(p) for p in files}
        report = self.runner.compare(self.candidates)
        self.assertEqual(report["best_validation_policy"], "zone_v5_adaptive")
        self.assertAlmostEqual(report["baseline_reference"]["score"], 0.04)
        self.assertAlmostEqual(report["ranking"][0]["score"], 0.02)
        self.assertAlmostEqual(report["ranking"][0]["improvement_percent"], 50.)
        self.assertEqual(report["ranking"][0]["paired"]["wins"], 15)
        self.assertEqual(report["ranking"][0]["by_climate"]["denver"]["scenarios"], 3)
        self.assertAlmostEqual(report["ranking"][0]["by_climate"]["denver"]["weighted_mean_penalty_components"]["comfort_regret"], 0.012)
        self.assertAlmostEqual(report["ranking"][0]["by_building"]["val_0"]["baseline_weighted_mean_penalty_components"]["energy_cost"], 0.008)
        self.assertFalse(report["holdout_evaluated"])
        self.assertEqual(before, {p: file_hash(p) for p in files})

    def test_partial_reference_coverage_is_rejected_even_if_header_claims_complete(self):
        path = next((self.runner.reference / zone.FAST_NAME).glob("*/*/summary.json"))
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing a required summary"):
            self.runner.baseline()

    def test_fabricated_aggregate_score_is_rejected(self):
        path = self.runner.reference / "evaluation.json"
        evaluation = zone.read(path)
        next(row for row in evaluation["ranking"] if row["policy"] == zone.FAST_NAME)["score"] = 0.0008
        write(path, evaluation)
        with self.assertRaisesRegex(ValueError, "Recorded ranking differs"):
            self.runner.baseline()

    def test_copying_a_signature_from_reference_into_new_run_is_rejected(self):
        reference = next((self.runner.reference / zone.FAST_NAME).glob("*/*/summary.json"))
        destination = next((self.runner.job / "validation" / zone.CANDIDATE_NAMES[0]).glob("*/*/summary.json"))
        row = zone.read(destination)
        row["signature"] = zone.read(reference)["signature"]
        write(destination, row)
        with self.assertRaisesRegex(ValueError, "Original summary signature"):
            self.runner.compare(self.candidates)

    def test_modified_scenario_cannot_be_reused(self):
        path = self.root / self.validation[0]["config_dir"] / "config.gin"
        path.write_text("different input", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Prepared input changed"):
            self.runner.baseline()

    def test_reference_with_another_runtime_environment_is_rejected(self):
        path = self.runner.reference / "run.json"
        run = zone.read(path)
        run["environment_identity"]["python"] = "different interpreter"
        write(path, run)
        # An altered run must not pass old signatures either; regenerate them only
        # inside this synthetic fixture to exercise the independent environment gate.
        for p in self.runner.reference.glob("*/*/*/summary.json"):
            row = zone.read(p)
            scenario = next(s for s in run["scenarios"] if s["building"] == row["building"] and s["weather"] == row["weather"])
            row["signature"] = digest({"run": run, "policy": row["policy"], "scenario": scenario})
            write(p, row)
        with self.assertRaisesRegex(ValueError, "Runtime environment changed"):
            self.runner.baseline()

    def test_short_candidate_episode_is_rejected(self):
        path = next((self.runner.job / "validation").glob("*/*/*/summary.json"))
        row = zone.read(path)
        row["total_steps"] = 864
        write(path, row)
        with self.assertRaisesRegex(ValueError, "incomplete episodes"):
            self.runner.compare(self.candidates)

    def test_v4_status_complete_alone_is_not_a_launch_gate(self):
        write(self.runner.v4 / "status.json", {"phase": "complete"})
        ready, reason = self.runner.v4_gate()
        self.assertFalse(ready)
        self.assertIn("holdout", reason)

    def test_active_v4_waits_without_starting_a_child(self):
        snapshot = {"disk_free_gib": {"D:\\": 20, "C:\\": 5}, "workspace_drive": "D:\\",
                    "commit_headroom_gib": 10, "physical_available_gib": 3}
        with patch.object(self.runner, "v4_gate", return_value=(False, "still running")), \
             patch.object(zone, "resource_snapshot", return_value=snapshot), \
             patch.object(self.runner, "status") as status, \
             patch.object(zone.time, "sleep", side_effect=KeyboardInterrupt), \
             patch.object(self.runner, "run_module") as launch:
            with self.assertRaises(KeyboardInterrupt):
                self.runner.wait_ready(1)
            launch.assert_not_called()
            self.assertEqual(status.call_args.args[0], "waiting_v4")


class ResourceAndLockTest(unittest.TestCase):
    def test_commit_ram_and_both_disks_have_independent_safety_gates(self):
        snapshot = {"disk_free_gib": {"C:\\": 1.9, "D:\\": 4.9}, "workspace_drive": "D:\\",
                    "commit_headroom_gib": 5.9, "physical_available_gib": 1.4}
        self.assertEqual(len(zone.resource_reasons(snapshot, 1)), 4)
        snapshot.update(disk_free_gib={"C:\\": 2.1, "D:\\": 5.1},
                        commit_headroom_gib=6.1, physical_available_gib=1.6)
        self.assertEqual(zone.resource_reasons(snapshot, 1), [])
        self.assertTrue(zone.resource_reasons(snapshot, 2))

    def test_duplicate_runner_cannot_acquire_owned_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "runner.lock"
            with zone.file_lock(path):
                with self.assertRaises(OSError):
                    with zone.file_lock(path):
                        pass
            with zone.file_lock(path):
                pass


if __name__ == "__main__":
    unittest.main()

"""Runner integrity checks with temporary cached episodes, never simulations."""

from contextlib import nullcontext
import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import run_mpc_v4 as driver
from smart_buildings.policy_artifact import file_hash
from smart_buildings.run_experiment import aggregate_results, digest


class RunnerTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="mpc_v4_runner_test_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.job, self.suite = self.root / "round", self.root / "suite.json"
        for name, value in (("JOB", self.job), ("SUITE", self.suite)):
            self.enterContext(patch.object(driver, name, value))
        self.enterContext(patch("smart_buildings.run_experiment.verify_run_inputs"))
        climates = ("atlanta", "denver", "fairbanks", "phoenix", "singapore")
        scenarios = [{"building": f"building_val_{i // 5}", "weather": f"{climates[i % 5]}_1",
                      "config_dir": f"unused/scenario_{i}"} for i in range(15)]
        self.write(self.suite, {"train": scenarios[:2], "validation": scenarios, "holdout": []})
        self.artifacts = [{"name": name, "sha256": name + "_hash",
                           "artifact_path": str(self.root / "policies" / name / "policy.json")}
                          for name in ("fast", "candidate")]
        self.paths = [Path(artifact["artifact_path"]) for artifact in self.artifacts]
        by_path = dict(zip(self.paths, self.artifacts))
        self.enterContext(patch("smart_buildings.policy_artifact.read_policy_artifact",
                                side_effect=lambda path: by_path[Path(path)]))
        self.output = self.job / "validation"
        self.run = {"split": "validation", "steps": 8640, "smoke_test": False,
                    "baseline": "fast", "scenarios": scenarios, "artifacts": self.artifacts,
                    "manifest_sha256": file_hash(self.suite)}
        self.rows = []
        for artifact in self.artifacts:
            for scenario in scenarios:
                score = .1 if artifact["name"] == "fast" else .09
                row = {**scenario, "policy": artifact["name"], "artifact": artifact,
                       "total_steps": 8640, "score": score, "total_reward": -8640 * score,
                       "signature": digest({"run": self.run, "policy": artifact["name"], "scenario": scenario}),
                       "policy_latency_ms": {"mean": 1., "p95": 2.},
                       "policy_diagnostics": {"fallbacks": 0}}
                self.rows.append(row)
                self.write(self.summary_path(row), row)
        self.evaluation = {"split": "validation", "steps": 8640, "smoke_test": False,
                           "baseline": "fast", "expected_results": 30, "completed_results": 30,
                           "ranking": aggregate_results(self.rows, scenarios, ["fast", "candidate"], 8640, "fast")}
        self.write(self.output / "run.json", self.run)
        self.write(self.output / "evaluation.json", self.evaluation)
        self.write(self.job / "plan.json", {"artifacts": self.artifacts})

    @staticmethod
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def summary_path(self, row):
        return self.output / row["policy"] / row["building"] / row["weather"] / "summary.json"

    def test_complete_cache_is_reused_without_starting_jobs(self):
        with patch.object(driver, "run_module") as launch:
            result = driver.evaluate(self.paths, "validation", self.output, 4)
        launch.assert_not_called()
        self.assertEqual(result["completed_results"], 30)
        self.assertEqual(result["ranking"][0]["policy"], "candidate")

    def test_cache_rejects_different_policy_request(self):
        with self.assertRaisesRegex(ValueError, "requested policies"):
            driver.validated_evaluation(self.paths[:1], "validation", self.output)

    def test_cache_rejects_missing_episode_despite_complete_aggregate(self):
        self.summary_path(self.rows[0]).unlink()
        with self.assertRaises(OSError):
            driver.validated_evaluation(self.paths, "validation", self.output)

    def test_cache_rejects_falsified_aggregate_score(self):
        altered = copy.deepcopy(self.evaluation)
        altered["ranking"][0]["score"] *= .5
        self.write(self.output / "evaluation.json", altered)
        with self.assertRaisesRegex(ValueError, "ranking differs"):
            driver.validated_evaluation(self.paths, "validation", self.output)

    def test_selection_stops_when_every_policy_fails_gates(self):
        for row in self.rows:
            row["policy_diagnostics"]["fallbacks"] = 1
            self.write(self.summary_path(row), row)
        with self.assertRaisesRegex(ValueError, "No validation policy passed"):
            driver.select()
        self.assertFalse((self.job / "selection.json").exists())

    def test_selection_reports_pairing_climate_and_building_coverage(self):
        paths, selection = driver.select()
        self.assertEqual(selection["winner"], "candidate")
        self.assertEqual(set(paths), set(self.paths))
        candidate = next(row for row in selection["ranking"] if row["policy"] == "candidate")
        self.assertEqual(candidate["paired"]["wins"], 15)
        self.assertEqual(candidate["paired"]["losses"], 0)
        self.assertEqual(len(candidate["by_climate"]), 5)
        self.assertEqual(len(candidate["by_building"]), 3)
        self.assertTrue(all(row["scenarios"] == 3 for row in candidate["by_climate"].values()))
        self.assertIsNone(candidate["paired"]["worst_regression"])

    def test_pairing_reports_worst_regression_without_changing_gate(self):
        baseline = [row for row in self.rows if row["policy"] == "fast"]
        candidate = copy.deepcopy([row for row in self.rows if row["policy"] == "candidate"])
        candidate[0]["score"] = .2
        result = driver.paired_diagnostics(candidate, baseline)
        self.assertEqual(result["paired"]["wins"], 14)
        self.assertEqual(result["paired"]["losses"], 1)
        self.assertAlmostEqual(result["paired"]["worst_regression"]["score_delta"], .1)

    def test_rejected_lock_never_overwrites_live_runner_status(self):
        with patch.object(sys, "argv", ["run_mpc_v4.py"]), patch.object(driver, "check"), \
                patch.object(driver, "lock", side_effect=driver.RunnerAlreadyActive("busy")), \
                patch.object(driver, "status") as status, patch.object(driver, "fit_and_freeze") as fit:
            with self.assertRaises(driver.RunnerAlreadyActive):
                driver.main()
        status.assert_not_called()
        fit.assert_not_called()

    def test_owned_runner_failure_is_recorded(self):
        with patch.object(sys, "argv", ["run_mpc_v4.py"]), patch.object(driver, "check"), \
                patch.object(driver, "lock", return_value=nullcontext()), \
                patch.object(driver, "fit_and_freeze", side_effect=ValueError("bad fit")), \
                patch.object(driver, "status") as status:
            with self.assertRaisesRegex(ValueError, "bad fit"):
                driver.main()
        status.assert_called_once_with("failed", error="ValueError: bad fit")

    def test_fit_protocol_rejects_wrong_target_data_or_fitter(self):
        checks = {"thermal": {"off_pair_nonexpansive": True, "air_water_exchange_nonnegative": True},
                  "cost": {"energy_carbon_action_coefficients_nonnegative": True, "fan_monotonic": True}}
        metadata = {"reference_model_sha256": "sha:model.npz", "dataset_manifest_sha256": "sha:manifest.json",
                    "fitter_sha256": "sha:fit_constrained_thermal.py", "constrained_target": "both",
                    "alpha": 10., "fitter": "constrained_ridge", "zone_weighting": "equal-building",
                    "cost_weighting": "equal-building"}
        report = {**metadata, "model_sha256": "sha:model.npz", "invariants": checks}
        with patch("smart_buildings.policy_artifact.file_hash", side_effect=lambda path: "sha:" + Path(path).name), \
                patch("smart_buildings.fit_constrained_thermal.invariants", return_value=checks):
            driver.verify_fit_protocol(report, SimpleNamespace(metadata=metadata), self.root / "model.npz")
            for key, value in (("constrained_target", "cost"), ("dataset_manifest_sha256", "changed"),
                               ("fitter_sha256", "old_fitter"), ("alpha", 1.)):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "fit protocol"):
                    driver.verify_fit_protocol({**report, key: value}, SimpleNamespace(metadata=metadata),
                                               self.root / "model.npz")

    def test_interrupted_child_is_stopped_before_job_handle_closes(self):
        events = []
        child, job = MagicMock(), Mock()
        child.stdout.__iter__.side_effect = KeyboardInterrupt()
        job.close.side_effect = lambda: events.append("job_closed")
        with patch.object(driver.subprocess, "Popen", return_value=child), \
                patch.object(driver, "WindowsChildJob", return_value=job), \
                patch.object(driver, "stop_child", side_effect=lambda *args: events.append("child_stopped")):
            with self.assertRaises(KeyboardInterrupt):
                driver.run_module("unused_test_module")
        self.assertEqual(events[0], "child_stopped")
        if driver.os.name == "nt":
            self.assertEqual(events[1], "job_closed")

    def test_stop_waits_after_forced_owned_job_termination(self):
        child, job = Mock(), Mock()
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("owned_child", 5), 0]
        with patch.object(driver.os, "killpg", create=True):
            driver.stop_child(child, job)
        job.terminate.assert_called_once_with()
        self.assertEqual(child.wait.call_count, 2)


if __name__ == "__main__":
    unittest.main()

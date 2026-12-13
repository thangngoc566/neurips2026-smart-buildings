"""Checkpoint and launch-budget tests; these never start the simulator."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import run_kaggle_experiments as runner


class PortableTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.package = self.root / runner.PACKAGE.name
        self.package.write_text('{"schema_version":1}', encoding="utf-8")

    def test_roundtrip_results_only(self):
        folder = self.root / "training_runs/kaggle_v5"
        folder.mkdir(parents=True)
        (folder / "status.json").write_text('{"state":"budget_reached"}')
        (folder / "runner.lock").write_text("0")
        (folder / "unwanted.py").write_text("raise Exception()")
        source = self.root / "checkpoint.zip"
        self.assertEqual(runner.checkpoint(source, self.root), 1)
        target = self.root / "other"
        target.mkdir()
        (target / runner.PACKAGE.name).write_bytes(self.package.read_bytes())
        self.assertEqual(runner.restore_checkpoint(source, target), 1)
        self.assertEqual((target / "training_runs/kaggle_v5/status.json").read_text(), '{"state":"budget_reached"}')
        self.assertFalse((target / "training_runs/kaggle_v5/unwanted.py").exists())

    def archive(self, files):
        path = self.root / "restore.zip"
        record = {"schema_version": 1, "package_sha256": runner.sha(self.package),
                  "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("checkpoint.json", json.dumps(record))
            for name, data in files.items():
                z.writestr(name, data)
        return path

    def test_path_traversal_rejected_before_any_write(self):
        good = "training_runs/kaggle_v5/status.json"
        bad = "training_runs/kaggle_v5/../../../outside.json"
        source = self.archive({good: b"{}", bad: b"{}"})
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            runner.restore_checkpoint(source, self.root)
        self.assertFalse((self.root / good).exists())

    def test_existing_results_never_overwritten(self):
        path = self.root / "training_runs/kaggle_v5/status.json"
        path.parent.mkdir(parents=True)
        path.write_text("original")
        source = self.archive({"training_runs/kaggle_v5/status.json": b"changed"})
        with self.assertRaisesRegex(ValueError, "replace existing"):
            runner.restore_checkpoint(source, self.root)
        self.assertEqual(path.read_text(), "original")

    def test_environment_drift_rejected_before_restore(self):
        name = "training_runs/kaggle_v5/validation/run.json"
        source = self.archive({name: b"{}"})
        with patch("smart_buildings.run_experiment.verify_run_inputs", side_effect=ValueError("Runtime environment changed")):
            with self.assertRaisesRegex(ValueError, "environment"):
                runner.restore_checkpoint(source, self.root)
        self.assertFalse((self.root / name).exists())

    def test_different_package_rejected(self):
        source = self.archive({})
        self.package.write_text("different")
        with self.assertRaisesRegex(ValueError, "different package"):
            runner.restore_checkpoint(source, self.root)

    def test_manifest_detects_damaged_files(self):
        p = self.root / "controller.py"
        p.write_text("v1")
        self.package.write_text(json.dumps({"kind": "smart-buildings-kaggle-evaluation", "schema_version": 1,
                                           "files": {p.name: runner.sha(p)}}))
        runner.verify_package(self.root)
        p.write_text("v2")
        with self.assertRaisesRegex(ValueError, "changed"):
            runner.verify_package(self.root)

    def test_splits_preserve_full_validation_and_separate_holdout(self):
        self.assertEqual(runner.phase_spec("validation"), (["fast", "demand", "adaptive"], "validation", 8640, None))
        self.assertEqual(runner.phase_spec("holdout_v4"), (["fast", "physical"], "holdout", 8640, None))

    def test_resume_notebook_is_ready_for_seventeen_completed_episodes(self):
        from package_kaggle import build_notebook
        nb = build_notebook("validation", 2, 17)
        namespace = {"WORKING": self.root}
        exec("".join(nb["cells"][2]["source"]), namespace)
        self.assertEqual(namespace["PHASE"], "validation")
        self.assertEqual(namespace["WORKERS"], 2)
        self.assertEqual(namespace["MIN_VALIDATION_COMPLETED"], 17)
        self.assertTrue(namespace["AUTO_RESTORE"])
        self.assertIsNone(namespace["CHECKPOINT_INPUT"])
        for index, item in enumerate(nb["cells"]):
            if item["cell_type"] == "code":
                compile("".join(item["source"]), f"cell_{index}", "exec")
        self.assertIn("FileLink(CHECKPOINT_OUTPUT.name)", "".join(nb["cells"][5]["source"]))

    def test_setup_uses_pinned_runtime_with_other_kernel_versions(self):
        source = Path(__file__).with_name("kaggle_setup.py").read_text(encoding="utf-8")
        for kernel_version in ((3, 11, 9), (3, 13, 1)):
            with (self.subTest(kernel_version=kernel_version),
                  patch("sys.version_info", kernel_version),
                  patch("pathlib.Path.is_file", autospec=True, side_effect=lambda p: p.name == "kaggle_requirements.txt"),
                  patch("subprocess.run") as run,
                  patch("subprocess.check_output", return_value="3.12.10\n"),
                  patch("builtins.print")):
                namespace = {"prepare_project": lambda *_: self.root}
                exec(compile(source, "kaggle_setup.py", "exec"), namespace)
                commands = [call.args[0] for call in run.call_args_list]
                self.assertEqual(len(commands), 4)
                self.assertIn("uv==0.9.18", commands[0])
                self.assertIn("--managed-python", commands[1])
                self.assertIn("3.12.10", commands[1])
                self.assertNotIn("--system-site-packages", commands[1])
                self.assertIn(str(namespace["PYTHON"]), commands[2])
                self.assertEqual(commands[3][0], str(namespace["PYTHON"]))
                self.assertEqual(commands[3][-1], "--check")

    def test_setup_rejects_an_existing_environment_with_wrong_version(self):
        source = Path(__file__).with_name("kaggle_setup.py").read_text(encoding="utf-8")
        with (patch("pathlib.Path.is_file", return_value=True), patch("subprocess.run") as run,
              patch("subprocess.check_output", return_value="3.13.1\n")):
            with self.assertRaisesRegex(RuntimeError, "Wrong environment interpreter"):
                exec(compile(source, "kaggle_setup.py", "exec"), {"prepare_project": lambda *_: self.root})
            run.assert_not_called()

    def test_notebook_accepts_identical_package_in_dataset_and_previous_output(self):
        from package_kaggle import build_notebook
        working, inputs = self.root / "working", self.root / "input"
        working.mkdir()
        data = b"frozen weights"
        files = {"weights.json": data, "kaggle_requirements.txt": b"numpy==2.0.2",
                 "run_kaggle_experiments.py": b"# frozen evaluator", "pyproject.toml": b"[project]"}
        record = {"kind": "smart-buildings-kaggle-evaluation", "schema_version": 1,
                  "files": {name: hashlib.sha256(value).hexdigest() for name, value in files.items()}}
        for name in ("dataset", "previous-notebook-output"):
            source = inputs / name
            source.mkdir(parents=True)
            (source / runner.PACKAGE.name).write_text(json.dumps(record))
            for filename, value in files.items():
                (source / filename).write_bytes(value)
            extra = source / "training_runs/kaggle_v5/validation/run.json"
            extra.parent.mkdir(parents=True)
            extra.write_text("do not copy this old output")
        notebook = build_notebook()
        for index, c in enumerate(notebook["cells"]):
            if c["cell_type"] == "code":
                compile("".join(c["source"]), f"cell_{index}", "exec")
        bootstrap = "".join(notebook["cells"][1]["source"])
        bootstrap = bootstrap.replace('Path("/kaggle/working")', f"Path({str(working)!r})")
        bootstrap = bootstrap.replace('Path("/kaggle/input")', f"Path({str(inputs)!r})")
        exec(compile(bootstrap, "bootstrap", "exec"), {})
        self.assertEqual((working / "smart-buildings/weights.json").read_bytes(), data)
        self.assertFalse((working / "smart-buildings/training_runs").exists())

    def test_bootstrap_repairs_missing_requirements_and_keeps_results(self):
        from kaggle_bootstrap import prepare_project
        working, inputs = self.root / "working", self.root / "input"
        working.mkdir()
        source = inputs / "dataset"
        source.mkdir(parents=True)
        files = {"kaggle_requirements.txt": b"numpy==2.0.2", "run_kaggle_experiments.py": b"# frozen", "pyproject.toml": b"[project]"}
        record = {"kind": "smart-buildings-kaggle-evaluation", "schema_version": 1,
                  "files": {name: hashlib.sha256(value).hexdigest() for name, value in files.items()}}
        (source / "sb_kaggle_package.json").write_text(json.dumps(record))
        for name, value in files.items():
            (source / name).write_bytes(value)
        with patch("builtins.print"):
            target = prepare_project(working, inputs)
            result = target / "training_runs/kaggle_v5/status.json"
            result.parent.mkdir(parents=True)
            result.write_text("preserve")
            (target / "kaggle_requirements.txt").unlink()
            prepare_project(working, inputs)
        self.assertEqual((target / "kaggle_requirements.txt").read_bytes(), files["kaggle_requirements.txt"])
        self.assertEqual(result.read_text(), "preserve")

    def test_bootstrap_accepts_renamed_zip_and_missing_working_directory(self):
        from kaggle_bootstrap import prepare_project
        working, inputs = self.root / "working", self.root / "input"
        working.mkdir()
        inputs.mkdir()
        files = {"kaggle_requirements.txt": b"numpy==2.0.2", "run_kaggle_experiments.py": b"# frozen", "pyproject.toml": b"[project]"}
        record = {"kind": "smart-buildings-kaggle-evaluation", "schema_version": 1,
                  "files": {name: hashlib.sha256(value).hexdigest() for name, value in files.items()}}
        with zipfile.ZipFile(inputs / "my-upload (1).zip", "w") as archive:
            archive.writestr("smart-buildings/sb_kaggle_package.json", json.dumps(record))
            for name, value in files.items():
                archive.writestr("smart-buildings/" + name, value)
        with patch("builtins.print"):
            target = prepare_project(working, inputs)
        self.assertEqual((target / "kaggle_requirements.txt").read_bytes(), files["kaggle_requirements.txt"])

    def test_setup_without_package_fails_before_downloads(self):
        source = Path(__file__).with_name("kaggle_setup.py").read_text(encoding="utf-8")
        def no_package(*_):
            raise RuntimeError("Add Input")
        with patch("subprocess.run") as run:
            with self.assertRaisesRegex(RuntimeError, "Add Input"):
                exec(compile(source, "setup", "exec"), {"prepare_project": no_package})
            run.assert_not_called()

    def test_auto_extracted_checkpoint_can_be_rebuilt_and_restored(self):
        from kaggle_run_cell import checkpoint_zip, find_checkpoint
        inputs, working = self.root / "input", self.root / "working"
        inputs.mkdir(); working.mkdir()
        archive_path = self.archive({"training_runs/kaggle_v5/status.json": b'{"state":"complete"}'})
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(inputs)
        source, record = find_checkpoint(inputs)
        self.assertEqual(source.name, "checkpoint.json")
        rebuilt = checkpoint_zip(source, working)
        self.assertEqual(runner.restore_checkpoint(rebuilt, self.root), 1)
        self.assertEqual(runner.read(self.root / "training_runs/kaggle_v5/status.json")["state"], "complete")

    def test_identical_zip_and_extracted_checkpoint_are_one_choice(self):
        from kaggle_run_cell import find_checkpoint
        inputs = self.root / "input"
        inputs.mkdir()
        archive_path = self.archive({})
        import shutil
        shutil.copyfile(archive_path, inputs / "checkpoint.zip")
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(inputs)
        source, _ = find_checkpoint(inputs)
        self.assertTrue(source.is_file())

    def test_extracted_checkpoint_unsafe_path_is_rejected(self):
        from kaggle_run_cell import checkpoint_zip
        inputs = self.root / "input"
        inputs.mkdir()
        record = {"schema_version": 1, "package_sha256": runner.sha(self.package),
                  "files": {"training_runs/kaggle_v5/../../../outside.json": "0" * 64}}
        source = inputs / "checkpoint.json"
        source.write_text(json.dumps(record))
        with self.assertRaisesRegex(RuntimeError, "checkpoint"):
            checkpoint_zip(source, self.root)

    def test_validation_without_smoke_or_checkpoint_never_launches(self):
        from kaggle_run_cell import launch_evaluation
        with patch("subprocess.Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "smoke"):
                launch_evaluation(self.root, self.root, self.root / "input", sys.executable,
                                  "validation", 1, 420, self.root / "result.zip")
            popen.assert_not_called()

    def test_auto_extracted_checkpoint_adds_resume_argument(self):
        from kaggle_run_cell import launch_evaluation
        inputs = self.root / "input"
        inputs.mkdir()
        archive_path = self.archive({"training_runs/kaggle_v5/status.json": b'{"state":"complete"}',
                                     "training_runs/kaggle_v5/smoke/run.json": b"{}",
                                     "training_runs/kaggle_v5/smoke/evaluation.json": b"{}"})
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(inputs)
        with patch("subprocess.Popen") as popen, patch("builtins.print"):
            from io import StringIO
            popen.return_value.stdout = StringIO("")
            popen.return_value.wait.return_value = 0
            launch_evaluation(self.root, self.root, inputs, sys.executable,
                              "validation", 1, 420, self.root / "result.zip")
            command = popen.call_args.args[0]
            self.assertIn("--resume-from", command)
            self.assertTrue(Path(command[command.index("--resume-from") + 1]).is_file())

    def test_missing_smoke_checkpoint_rejected_before_process(self):
        from kaggle_run_cell import launch_evaluation
        inputs = self.root / "input"
        inputs.mkdir()
        archive_path = self.archive({"training_runs/kaggle_v5/status.json": b'{"state":"failed"}'})
        import shutil
        shutil.copyfile(archive_path, inputs / "failed-checkpoint.zip")
        with patch("subprocess.Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "smoke hoàn tất"):
                launch_evaluation(self.root, self.root, inputs, sys.executable,
                                  "validation", 1, 420, self.root / "result.zip")
            popen.assert_not_called()

    def test_resume_profile_rejects_checkpoint_with_only_sixteen_episodes(self):
        from kaggle_run_cell import launch_evaluation
        inputs = self.root / "input"
        inputs.mkdir()
        files = {"training_runs/kaggle_v5/smoke/run.json": b"{}",
                 "training_runs/kaggle_v5/smoke/evaluation.json": b"{}"}
        files.update({f"training_runs/kaggle_v5/validation/policy/building/weather_{i}/summary.json": b"{}" for i in range(16)})
        archive_path = self.archive(files)
        import shutil
        shutil.copyfile(archive_path, inputs / "sb_v5_checkpoint (1).zip")
        with patch("subprocess.Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "16.*17"):
                launch_evaluation(self.root, self.root, inputs, sys.executable,
                                  "validation", 2, 420, self.root / "result.zip", min_validation_completed=17)
            popen.assert_not_called()

    def test_resume_profile_accepts_seventeen_episodes_in_renamed_zip(self):
        from kaggle_run_cell import launch_evaluation
        from io import StringIO
        inputs = self.root / "input"
        inputs.mkdir()
        files = {"training_runs/kaggle_v5/smoke/run.json": b"{}",
                 "training_runs/kaggle_v5/smoke/evaluation.json": b"{}"}
        files.update({f"training_runs/kaggle_v5/validation/policy/building/weather_{i}/summary.json": b"{}" for i in range(17)})
        archive_path = self.archive(files)
        import shutil
        shutil.copyfile(archive_path, inputs / "sb_v5_checkpoint (1).zip")
        with patch("subprocess.Popen") as popen, patch("builtins.print"):
            popen.return_value.stdout = StringIO("")
            popen.return_value.wait.return_value = 0
            launch_evaluation(self.root, self.root, inputs, sys.executable,
                              "validation", 2, 420, self.root / "result.zip", min_validation_completed=17)
            command = popen.call_args.args[0]
            self.assertIn("--resume-from", command)
            self.assertIn("(1).zip", command[command.index("--resume-from") + 1])

    def test_failed_status_is_preserved_before_checkpoint_restore(self):
        from kaggle_run_cell import launch_evaluation
        from io import StringIO
        inputs = self.root / "input"
        inputs.mkdir()
        archive_path = self.archive({"training_runs/kaggle_v5/status.json": b'{"state":"complete"}',
                                     "training_runs/kaggle_v5/smoke/run.json": b"{}",
                                     "training_runs/kaggle_v5/smoke/evaluation.json": b"{}"})
        import shutil
        shutil.copyfile(archive_path, inputs / "smoke-checkpoint.zip")
        status = self.root / "training_runs/kaggle_v5/status.json"
        status.parent.mkdir(parents=True)
        original = '{"state":"failed","error":"missing smoke/run.json"}'
        status.write_text(original)
        with patch("subprocess.Popen") as popen, patch("builtins.print"):
            popen.return_value.stdout = StringIO("")
            popen.return_value.wait.return_value = 0
            launch_evaluation(self.root, self.root, inputs, sys.executable,
                              "validation", 1, 420, self.root / "result.zip")
        self.assertFalse(status.exists())
        preserved = list((self.root / "training_runs/kaggle_v5_previous_status").glob("*.json"))
        self.assertEqual(len(preserved), 1)
        self.assertEqual(preserved[0].read_text(), original)

    def test_failed_process_displays_original_error_and_log(self):
        from kaggle_run_cell import launch_evaluation
        from unittest.mock import MagicMock
        folder = self.root / "training_runs/kaggle_v5"
        (folder / "smoke").mkdir(parents=True)
        (folder / "smoke/evaluation.json").write_text("{}")
        (folder / "status.json").write_text(json.dumps({"state": "failed", "error": "Original failure"}))
        (folder / "validation_engine.log").write_text("Useful simulator traceback\n")
        with patch("subprocess.Popen") as popen, patch("builtins.print") as printed:
            child = MagicMock()
            child.stdout = MagicMock()
            child.stdout.__iter__.return_value = iter([])
            child.wait.return_value = 1
            popen.return_value = child
            with self.assertRaisesRegex(RuntimeError, "LAST ENGINE LOG"):
                launch_evaluation(self.root, self.root, self.root / "input", sys.executable,
                                  "validation", 1, 420, self.root / "result.zip")
            output = " ".join(str(arg) for call in printed.call_args_list for arg in call.args)
            self.assertIn("Original failure", output)
            self.assertIn("Useful simulator traceback", output)

    def test_budget_saves_partial_instead_of_reporting_complete(self):
        output = self.root / "training_runs/kaggle_v5"
        output.mkdir(parents=True)
        manifest = self.root / "manifest.json"
        manifest.write_text("{}")
        real_popen = subprocess.Popen

        def fake_engine(command, **kwargs):
            return real_popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)

        def stop(child, owned):
            child.terminate()
            child.wait(timeout=10)

        args = argparse.Namespace(phase="smoke", with_physical=False, workers=1,
                                  max_minutes=0.0000001, checkpoint=self.root / "checkpoint.zip")
        with (patch.object(runner, "ROOT", self.root), patch.object(runner, "OUTPUT", output),
              patch.object(runner, "MANIFEST", manifest), patch.object(runner, "checkpoint") as checkpoint,
              patch.object(runner, "stop_owned", side_effect=stop),
              patch("smart_buildings.run_experiment.verify_manifest"),
              patch("smart_buildings.policy_artifact.read_policy_artifact"),
              patch.object(runner.subprocess, "Popen", side_effect=fake_engine)):
            runner.evaluate(args)
            checkpoint.assert_called()
        self.assertEqual(runner.read(output / "status.json")["state"], "budget_reached")
        self.assertFalse((output / "smoke/evaluation.json").exists())


if __name__ == "__main__":
    unittest.main()

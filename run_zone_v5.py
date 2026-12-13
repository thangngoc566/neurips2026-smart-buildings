"""Evaluate two zone controllers against the existing, immutable Fast reference.

Run:   .venv/Scripts/python.exe run_zone_v5.py --workers 1
Check: .venv/Scripts/python.exe run_zone_v5.py --check
Watch: .venv/Scripts/python.exe run_zone_v5.py --watch

Only six TRAIN smoke episodes and 30 full validation episodes are new. The 15
Fast reference episodes are independently verified and reused without copying
or changing their signatures. This driver never evaluates or selects on holdout.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from run_mpc_v4 import WindowsChildJob, stop_child, paired_diagnostics


ROOT = Path(__file__).resolve().parent
FAST_NAME = "thermal_mpc_public30_fast"
FAST_SHA256 = "707f74e5b8c78297b51dab7c0f5d1a3731ee107c21c3a283ee91f0b698a2d623"
CANDIDATE_NAMES = ("zone_v5_demand", "zone_v5_adaptive")
SMOKE_CASES = 3
SMOKE_STEPS = 864
FULL_STEPS = 8640


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    from smart_buildings.run_experiment import write_json
    write_json(path, value)


def freeze(path, value):
    if path.is_file():
        if read(path) != value:
            raise ValueError(f"Existing experiment identities differ: {path}")
    else:
        save(path, value)


@contextmanager
def file_lock(path, create=True):
    """Nonblocking process lock; probing V4 never creates or writes its file."""
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b" if create else "r+b") as handle:
        if create:
            handle.seek(0, 2)
            if not handle.tell():
                handle.write(b"0")
                handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def resource_snapshot(root):
    drives = {Path(root).anchor, Path(os.environ.get("SystemDrive", "C:") + "/").anchor} if os.name == "nt" else {"/"}
    disks = {drive: shutil.disk_usage(drive).free / 2**30 for drive in sorted(drives)}
    result = {"disk_free_gib": disks, "workspace_drive": Path(root).anchor}
    if os.name == "nt":
        import ctypes

        class PerformanceInfo(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong)] + [
                (name, ctypes.c_size_t) for name in ("CommitTotal", "CommitLimit", "CommitPeak",
                    "PhysicalTotal", "PhysicalAvailable", "SystemCache", "KernelTotal",
                    "KernelPaged", "KernelNonpaged", "PageSize")] + [
                (name, ctypes.c_ulong) for name in ("HandleCount", "ProcessCount", "ThreadCount")]

        info = PerformanceInfo()
        info.cb = ctypes.sizeof(info)
        if ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), info.cb):
            result["commit_headroom_gib"] = (info.CommitLimit - info.CommitTotal) * info.PageSize / 2**30
            result["physical_available_gib"] = info.PhysicalAvailable * info.PageSize / 2**30
        else:
            result["memory_error"] = "Windows GetPerformanceInfo unavailable"
    return result


def resource_reasons(snapshot, workers):
    reasons = []
    for drive, free in snapshot["disk_free_gib"].items():
        minimum = 5 if drive == snapshot.get("workspace_drive") else 2
        if free < minimum:
            reasons.append(f"{drive} has less than {minimum} GiB free")
    if "memory_error" in snapshot:
        reasons.append(snapshot["memory_error"])
    if snapshot.get("commit_headroom_gib", float("inf")) < 6 * workers:
        reasons.append(f"Need at least {6 * workers} GiB Windows commit headroom")
    if snapshot.get("physical_available_gib", float("inf")) < 1.5:
        reasons.append("Need at least 1.5 GiB available physical memory")
    return reasons


def configure_environment(root):
    cache = root / ".cache/zone_v5"
    for name, folder in (("TEMP", "tmp"), ("TMP", "tmp"), ("NUMBA_CACHE_DIR", "numba"),
                         ("MPLCONFIGDIR", "matplotlib"), ("XDG_CACHE_HOME", "xdg")):
        destination = cache / folder
        destination.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(destination)
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["PYTHONUTF8"], os.environ["PYTHONIOENCODING"] = "1", "utf-8"


def component_means(rows):
    if not rows or not all(row.get("telemetry", {}).get("reward_components", {}).get("weighted_samples") == FULL_STEPS for row in rows):
        return None
    return {component: math.fsum(row["telemetry"]["reward_components"]["weighted_penalty_totals"][component]
            / FULL_STEPS for row in rows) / len(rows)
            for component in ("comfort_regret", "energy_cost", "carbon_emission")}


def completed_rows(output, root, suite_path, artifacts, split, steps, limit=None):
    """Validate every original signature; never manufacture a reference-run signature."""
    from smart_buildings.policy_artifact import file_hash, read_policy_artifact
    from smart_buildings.run_experiment import aggregate_results, digest, select_scenarios, verify_run_inputs

    run, evaluation = read(output / "run.json"), read(output / "evaluation.json")
    expected_artifacts = [read_policy_artifact(path, root) for path in artifacts]
    names = [item["name"] for item in expected_artifacts]
    scenarios = select_scenarios(read(suite_path)[split], limit)
    smoke = steps != FULL_STEPS
    if (not names or len(set(names)) != len(names) or run.get("artifacts") != expected_artifacts
            or run.get("scenarios") != scenarios or run.get("split") != split or run.get("steps") != steps
            or run.get("smoke_test") != smoke or run.get("baseline") != names[0]
            or run.get("manifest_path") != suite_path.relative_to(root).as_posix()
            or run.get("manifest_sha256") != file_hash(suite_path)
            or run.get("source_fingerprint_version") != 2):
        raise ValueError("Completed run does not match the requested protocol or identities")
    count = len(names) * len(scenarios)
    if (evaluation.get("completed_results") != count or evaluation.get("expected_results") != count
            or evaluation.get("split") != split or evaluation.get("steps") != steps
            or evaluation.get("smoke_test") != smoke or evaluation.get("baseline") != names[0]):
        raise ValueError("Completed evaluation has partial coverage or a different protocol")
    paths, rows = set(), []
    for artifact in expected_artifacts:
        for scenario in scenarios:
            path = output / artifact["name"] / scenario["building"] / scenario["weather"] / "summary.json"
            if not path.is_file():
                raise ValueError(f"Completed evaluation is missing a required summary: {path}")
            row = read(path)
            if (row.get("signature") != digest({"run": run, "policy": artifact["name"], "scenario": scenario})
                    or row.get("artifact") != artifact):
                raise ValueError(f"Original summary signature or artifact differs: {path}")
            paths.add(path)
            rows.append(row)
    if paths != set(output.glob("*/*/*/summary.json")):
        raise ValueError("Completed evaluation has unexpected summaries")
    ranking = aggregate_results(rows, scenarios, names, steps, names[0])
    recorded = evaluation.get("ranking", [])
    if len(recorded) != len(names) or {row.get("policy") for row in recorded} != set(names):
        raise ValueError("Recorded ranking has missing or duplicate policies")
    for result in ranking:
        saved = next(row for row in recorded if row["policy"] == result["policy"])
        for key, value in result.items():
            actual = saved.get(key)
            matches = (isinstance(actual, (int, float)) and math.isfinite(actual)
                       and math.isclose(actual, value, rel_tol=1e-10, abs_tol=1e-12)) if isinstance(value, float) else actual == value
            if not matches:
                raise ValueError(f"Recorded ranking differs from recomputed summaries: {result['policy']}/{key}")
    # Baseline reuse requires the SAME runtime/environment, not merely a valid historical read.
    verify_run_inputs(run, root, strict_source=True)
    return run, rows


class ZoneRound:
    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()
        self.job = self.root / "training_runs/zone_v5_round"
        self.suite = self.root / "training_runs/public30_round/manifest.json"
        self.reference = self.root / "training_runs/mpc_v4_round/validation"
        self.v4 = self.root / "training_runs/mpc_v4_round"
        self.fast = self.root / "training_runs/mpc_public30_fast/policy.json"

    def status(self, phase, **details):
        value = {"phase": phase, "updated_utc": datetime.now(timezone.utc).isoformat(), **details}
        save(self.job / "status.json", value)
        print(json.dumps(value), flush=True)

    def baseline(self):
        from smart_buildings.policy_artifact import file_hash, read_policy_artifact
        fast = read_policy_artifact(self.fast, self.root)
        if fast["name"] != FAST_NAME or fast["sha256"] != FAST_SHA256:
            raise ValueError("Fast artifact differs from the frozen Kaggle/public30 control")
        run = read(self.reference / "run.json")
        if len(run.get("artifacts", [])) != 8 or len(run.get("scenarios", [])) != 15:
            raise ValueError("Expected the complete 120-result V4 validation reference")
        paths = [self.root / item["artifact_path"] for item in run["artifacts"]]
        verified, all_rows = completed_rows(self.reference, self.root, self.suite, paths, "validation", FULL_STEPS)
        if fast not in verified["artifacts"]:
            raise ValueError("The reference did not evaluate this exact frozen Fast artifact")
        rows = [row for row in all_rows if row["policy"] == FAST_NAME]
        if len(rows) != 15:
            raise ValueError("Fast reference coverage is incomplete")
        score = math.fsum(row["score"] for row in rows) / 15
        record = {"policy": FAST_NAME, "score": score, "scenarios": 15, "steps": FULL_STEPS,
                  "run_path": (self.reference / "run.json").relative_to(self.root).as_posix(),
                  "run_sha256": file_hash(self.reference / "run.json"),
                  "evaluation_sha256": file_hash(self.reference / "evaluation.json"),
                  "artifact": fast,
                  "summary_sha256": {f"{row['building']}/{row['weather']}": file_hash(
                      self.reference / FAST_NAME / row["building"] / row["weather"] / "summary.json") for row in rows},
                  "source_fingerprint": verified["source_fingerprint"],
                  "environment_identity": verified["environment_identity"]}
        return verified, rows, record

    def export(self):
        from export_zone_v5 import export_zone_policies
        from smart_buildings.policy_artifact import read_policy_artifact
        paths = [Path(path) for path in export_zone_policies(root=self.root)]
        artifacts = [read_policy_artifact(path, self.root) for path in paths]
        if [item["name"] for item in artifacts] != list(CANDIDATE_NAMES):
            raise ValueError("Exporter must provide exactly ZoneDemand and AdaptiveInverse")
        return paths, artifacts

    def v4_gate(self):
        if not (self.v4 / "status.json").is_file() or read(self.v4 / "status.json").get("phase") != "complete":
            return False, "Waiting for V4 holdout and final status to complete"
        output = self.v4 / "holdout"
        if not (output / "evaluation.json").is_file():
            return False, "V4 final holdout report is missing"
        run, evaluation = read(output / "run.json"), read(output / "evaluation.json")
        expected = len(run["artifacts"]) * len(run["scenarios"])
        if (run.get("split") != "holdout" or run.get("steps") != FULL_STEPS
                or len(run["scenarios"]) != 10 or expected != 20
                or evaluation.get("expected_results") != expected or evaluation.get("completed_results") != expected
                or len(list(output.glob("*/*/*/summary.json"))) != expected):
            return False, "V4 holdout coverage is incomplete"
        lock_path = self.v4 / "runner.lock"
        if lock_path.exists():
            try:
                with file_lock(lock_path, create=False):
                    pass
            except OSError:
                return False, "V4 runner still owns its process lock"
        return True, "V4 holdout complete; no old holdout scores used for V5"

    def wait_ready(self, workers):
        while True:
            ready, reason = self.v4_gate()
            snapshot = resource_snapshot(self.root)
            reasons = resource_reasons(snapshot, workers)
            if ready and not reasons:
                return snapshot
            self.status("waiting_v4" if not ready else "waiting_resources", reason=reason if not ready else reasons,
                        resources=snapshot, resource_wait_reasons=reasons, workers=workers)
            time.sleep(30)

    def run_module(self, *arguments):
        command = [sys.executable, "-u", "-X", "utf8", "-m", "smart_buildings.run_experiment", *map(str, arguments)]
        with (self.job / "pipeline.log").open("a", encoding="utf-8") as log:
            log.write("\n" + json.dumps(command) + "\n")
            log.flush()
            options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
            child = subprocess.Popen(command, cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace", bufsize=1, **options)
            owned = None
            try:
                if os.name == "nt":
                    owned = WindowsChildJob(child)
                for line in child.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                code = child.wait()
            except BaseException:
                stop_child(child, owned)
                raise
            finally:
                if owned is not None:
                    owned.close()
                child.stdout.close()
        if code:
            raise RuntimeError(f"Evaluation failed with exit code {code}; completed summaries are retained")

    def evaluate(self, policies, phase, workers):
        smoke = phase == "smoke"
        output = self.job / phase
        split, steps, limit = ("train", SMOKE_STEPS, SMOKE_CASES) if smoke else ("validation", FULL_STEPS, None)
        if not (output / "evaluation.json").is_file():
            resources = self.wait_ready(workers)
            # Revalidate the baseline immediately before launching new simulation work.
            self.baseline()
            self.status(phase, workers=workers, expected_jobs=len(policies) * (limit or 15), resources=resources)
            arguments = ["--manifest", self.suite, "--policy", *policies, "--output", output,
                         "--split", split, "--steps", steps, "--workers", workers]
            if limit is not None:
                arguments += ["--scenarios", limit]
            self.run_module(*arguments)
        return completed_rows(output, self.root, self.suite, policies, split, steps, limit)

    def compare(self, policies):
        reference_run, baseline, provenance = self.baseline()
        run, rows = completed_rows(self.job / "validation", self.root, self.suite, policies, "validation", FULL_STEPS)
        for key in ("source_fingerprint_version", "source_fingerprint", "runtime_source_hashes",
                    "environment_identity", "manifest_sha256", "scenarios", "scenario_hashes", "steps"):
            if run.get(key) != reference_run.get(key):
                raise ValueError(f"Candidate and reference protocols differ: {key}")
        base_score = provenance["score"]
        ranking = []
        for name in (FAST_NAME, *CANDIDATE_NAMES):
            selected = baseline if name == FAST_NAME else [row for row in rows if row["policy"] == name]
            score = math.fsum(row["score"] for row in selected) / len(selected)
            diagnostics = [row.get("policy_diagnostics", {}) for row in selected]
            known_fallbacks = all(isinstance(item.get("fallbacks"), int) for item in diagnostics)
            failures = sum(item["fallbacks"] for item in diagnostics) if known_fallbacks else None
            components = component_means(selected)
            paired = paired_diagnostics(selected, baseline)
            for group_name, field in (("by_climate", "weather"), ("by_building", "building")):
                for group, details in paired[group_name].items():
                    def belongs(row):
                        return (row[field].rsplit("_", 1)[0] if field == "weather" else row[field]) == group
                    details["weighted_mean_penalty_components"] = component_means([row for row in selected if belongs(row)])
                    details["baseline_weighted_mean_penalty_components"] = component_means([row for row in baseline if belongs(row)])
            ranking.append({"policy": name, "score": score,
                            "improvement_percent": 100 * (base_score - score) / base_score if base_score else None,
                            "fallbacks": failures, "fallback_diagnostics_available": known_fallbacks,
                            "eligible": known_fallbacks and failures == 0,
                            "weighted_mean_penalty_components": components,
                            "policy_latency_ms": {metric: math.fsum(row["policy_latency_ms"][metric] for row in selected) / len(selected)
                                                  for metric in ("mean", "p50", "p95", "max")},
                            **paired})
        ranking.sort(key=lambda row: (row["score"], row["policy"]))
        passing = [row for row in ranking if row["eligible"]]
        return {"complete": True, "split": "validation", "scenarios": 15, "steps": FULL_STEPS,
                "baseline_reference": provenance, "ranking": ranking,
                "best_validation_policy": passing[0]["policy"] if passing else None,
                "smoke_is_execution_only": True, "holdout_evaluated": False, "kaggle_submitted": False,
                "gateway_runtime_verified": False,
                "latency_note": "Descriptive only: these are arithmetic means of episode-level latency summaries, including episode maxima. The reused baseline used mixed/recovered worker conditions; no eligibility ratio gate."}

    def run(self, workers):
        with file_lock(self.job / "runner.lock"):
            try:
                policies, artifacts = self.export()
                _, _, baseline = self.baseline()
                from smart_buildings.policy_artifact import file_hash
                freeze(self.job / "plan.json", {"schema_version": 1, "artifacts": artifacts,
                       "baseline_reference": baseline, "suite_sha256": file_hash(self.suite),
                       "smoke": {"split": "train", "scenarios": SMOKE_CASES, "steps": SMOKE_STEPS,
                                 "purpose": "execution and action validity only; no quality selection"},
                       "validation": {"scenarios": 15, "steps": FULL_STEPS, "new_episodes": 30},
                       "automatic_holdout": False})
                _, smoke = self.evaluate(policies, "smoke", workers)
                if any(row.get("policy_diagnostics", {}).get("fallbacks", 0) for row in smoke):
                    raise ValueError("Smoke reported controller fallbacks; validation was not started")
                self.evaluate(policies, "validation", workers)
                report = self.compare(policies)
                save(self.job / "comparison.json", report)
                self.status("complete", best_validation_policy=report["best_validation_policy"],
                            comparison_path=str(self.job / "comparison.json"), holdout_evaluated=False)
            except KeyboardInterrupt:
                self.status("interrupted")
                raise
            except Exception as error:
                self.status("failed", error=f"{type(error).__name__}: {error}")
                raise

    def watch(self, once=False):
        while True:
            if not once and sys.stdout.isatty():
                print("\033[2J\033[H", end="", flush=True)
            state = read(self.job / "status.json") if (self.job / "status.json").exists() else {"phase": "not_started"}
            print("ZONE V5: 2 CANDIDATES, REUSED FAST REFERENCE")
            print(json.dumps(state, indent=2))
            for phase in ("smoke", "validation"):
                folder = self.job / phase
                if not (folder / "run.json").is_file():
                    continue
                run = read(folder / "run.json")
                total = len(run["scenarios"]) * len(run["artifacts"])
                done = list(folder.glob("*/*/*/summary.json"))
                active = [read(p) for p in folder.glob("*/*/*/progress.json") if not p.with_name("summary.json").exists()]
                steps = len(done) * run["steps"] + sum(row["completed_steps"] for row in active)
                print(f"\n{phase}: {len(done)}/{total} episodes; {steps:,}/{total * run['steps']:,} steps")
                for row in active:
                    print(f"  {row['policy']} {row['building']}/{row['weather']} {row['completed_steps']}/{row['target_steps']} {row['status']}")
            if (self.job / "comparison.json").is_file():
                for row in read(self.job / "comparison.json")["ranking"]:
                    print(f"{row['policy']:<27} {row['score']:.8f} improvement={row['improvement_percent']:.3f}%")
            if once or state["phase"] in ("complete", "failed", "interrupted"):
                return
            time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--once", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    runner = ZoneRound()
    if args.watch or args.once:
        runner.watch(args.once)
        return
    configure_environment(runner.root)
    if args.check:
        runner.export()
        _, _, reference = runner.baseline()
        ready, reason = runner.v4_gate()
        print(json.dumps({"verified": True, "baseline": reference["score"],
                          "v4_gate_ready": ready, "v4_gate_reason": reason,
                          "resources": resource_snapshot(runner.root), "simulation_started": False}, indent=2))
        return
    runner.run(args.workers)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped; complete episodes are retained. Rerun the same command to resume.")
        raise SystemExit(130)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)

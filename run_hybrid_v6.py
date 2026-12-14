"""Resumable smoke -> full validation -> selected-candidate fresh holdout.

Default one worker, each episode gets a fresh process. No Kaggle submission.
Monitor: python run_hybrid_v6.py --watch
Pause: create training_runs/hybrid_v6_round/STOP; restart with --run to resume.
"""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from run_mpc_v4 import WindowsChildJob, stop_child, paired_diagnostics
from run_zone_v5 import (file_lock, resource_snapshot, resource_reasons,
                         completed_rows, component_means)

ROOT = Path(__file__).resolve().parent
JOB = ROOT / "training_runs/hybrid_v6_round"
BASELINE = "zone_v5_adaptive"
HYBRIDS = ("hybrid_v6_energy", "hybrid_v6_geometry")
SMOKE_STEPS, SMOKE_CASES, FULL_STEPS = 864, 5, 8640


class Paused(Exception):
    pass


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    from smart_buildings.run_experiment import write_json
    write_json(path, value)


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen protocol changed: {path}; use a new round")
    else:
        save(path, value)


def configure():
    cache = ROOT / ".cache/hybrid_v6"
    for key, leaf in (("TEMP", "tmp"), ("TMP", "tmp"), ("NUMBA_CACHE_DIR", "numba"),
                      ("MPLCONFIGDIR", "matplotlib"), ("XDG_CACHE_HOME", "xdg")):
        directory = cache / leaf
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(directory)
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"


def choose_validation(rows):
    baseline = [row for row in rows if row["policy"] == BASELINE]
    if not baseline:
        raise ValueError("Selection requires the paired V5 baseline")
    base = {(row["building"], row["weather"]): row for row in baseline}
    if len(base) != len(baseline):
        raise ValueError("Duplicate baseline scenarios")
    baseline_mean = math.fsum(row["score"] for row in baseline) / len(baseline)
    names = sorted({row["policy"] for row in rows})
    ranking = []
    for name in names:
        selected = [row for row in rows if row["policy"] == name]
        keys = [(row["building"], row["weather"]) for row in selected]
        if (len(keys) != len(set(keys)) or set(keys) != set(base)
                or any(row["total_steps"] != FULL_STEPS or not math.isfinite(row["score"]) for row in selected)):
            raise ValueError("Selection requires complete paired full-length episodes")
        mean = math.fsum(row["score"] for row in selected) / len(selected)
        fallback = sum(row.get("policy_diagnostics", {}).get("fallbacks", 0) for row in selected)
        regressions = [row for row in selected if row["score"] - base[(row["building"], row["weather"])]["score"]
                       > max(.002, .10 * base[(row["building"], row["weather"])]["score"])]
        geometry_ok = name != "hybrid_v6_geometry" or all(
            row.get("policy_diagnostics", {}).get("geometry_available") is True for row in selected)
        eligible = name in HYBRIDS and fallback == 0 and not regressions and geometry_ok and mean < baseline_mean
        ranking.append({"policy": name, "score": mean,
            "improvement_percent": 100 * (baseline_mean - mean) / baseline_mean if baseline_mean else None,
            "fallbacks": fallback, "large_regressions": len(regressions), "eligible": eligible,
            "geometry_check_passed": geometry_ok, "components": component_means(selected),
            "policy_mean_ms": math.fsum(row["policy_latency_ms"]["mean"] for row in selected) / len(selected),
            "paired_diagnostics": paired_diagnostics(selected, baseline)})
    ranking.sort(key=lambda row: row["score"])
    eligible = [row for row in ranking if row["eligible"]]
    winner = eligible[0]["policy"] if eligible else BASELINE
    return {"ranking": ranking, "selected_policy": winner,
        "selection_split": "validation", "smoke_used_for_quality_selection": False,
        "team_v2_is_diagnostic_only_pending_observer_fixes": True,
        "gate": {"mean_must_beat_v5": True, "fallbacks": 0,
                 "max_scenario_regression": "max(0.002, 10% of baseline scenario score)",
                 "geometry_candidate_requires_parsed_geometry": True}}


class Round:
    def __init__(self, workers):
        self.workers = workers
        self.phase = "preparing"
        self.suite = JOB / "manifest.json"
        self.artifacts = []
        self.pins = None

    def status(self, state, **details):
        value = {"phase": self.phase, "state": state, "pid": os.getpid(),
                 "workers": self.workers, "updated_utc": datetime.now(timezone.utc).isoformat(), **details}
        save(JOB / "status.json", value)
        return value

    def stopping(self):
        if (JOB / "STOP").exists():
            raise Paused("STOP file is present; remove it and resume when ready")

    def code_identity(self):
        from smart_buildings.policy_artifact import file_hash
        from smart_buildings.run_experiment import source_fingerprint, environment_identity
        return {"runtime_fingerprint": source_fingerprint(), "environment": environment_identity(),
                "drivers": {name: file_hash(ROOT / name) for name in (
                    "run_hybrid_v6.py", "run_hybrid_v6_engine.py", "export_hybrid_v6.py", "prepare_hybrid_v6.py")}}

    def verify_code(self):
        if self.pins is not None and self.code_identity() != self.pins:
            raise ValueError("Pinned driver/runtime changed; stop and use a new experiment round")

    def wait_resources(self):
        while True:
            self.stopping()
            snapshot = resource_snapshot(ROOT)
            reasons = resource_reasons(snapshot, self.workers)
            if not reasons:
                return snapshot
            self.status("waiting_resources", reasons=reasons, resources=snapshot)
            time.sleep(10)

    def evaluate(self, phase, artifacts):
        self.phase = phase
        smoke = phase == "smoke"
        split = "train" if smoke else phase
        steps, limit = (SMOKE_STEPS, SMOKE_CASES) if smoke else (FULL_STEPS, None)
        folder = JOB / phase
        failures = 0
        while not (folder / "evaluation.json").is_file():
            self.stopping()
            self.verify_code()
            resources = self.wait_resources()
            self.status("running", resources=resources)
            command = [sys.executable, "-X", "utf8", "-u", str(ROOT / "run_hybrid_v6_engine.py"),
                       "--manifest", str(self.suite), "--policy", *map(str, artifacts),
                       "--output", str(folder), "--split", split, "--steps", str(steps),
                       "--workers", str(self.workers)]
            if smoke:
                command += ["--scenarios", str(SMOKE_CASES)]
            log_path = JOB / (phase + "_engine.log")
            with log_path.open("a", encoding="utf-8") as log:
                log.write("\n=== RESUMABLE ENGINE START ===\n")
                log.flush()
                child = subprocess.Popen(command, cwd=ROOT, env=os.environ.copy(),
                    stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                owned = None
                urgent = False
                try:
                    if os.name == "nt":
                        owned = WindowsChildJob(child)
                    while child.poll() is None:
                        self.stopping()
                        snapshot = resource_snapshot(ROOT)
                        urgent = (any(free < (3 if drive == snapshot["workspace_drive"] else 1)
                                      for drive, free in snapshot["disk_free_gib"].items())
                                  or snapshot.get("commit_headroom_gib", 100.) < 2.)
                        if urgent:
                            stop_child(child, owned)
                            self.status("waiting_resources", resources=snapshot,
                                        reason="Emergency reserve; unfinished episode will restart")
                            break
                        self.status("running", resources=snapshot, engine_pid=child.pid)
                        time.sleep(5)
                    code = child.wait()
                except BaseException:
                    stop_child(child, owned)
                    raise
                finally:
                    if owned is not None:
                        owned.close()
            if code:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-16000:]
                if any(token in tail for token in ("MemoryError", "ArrayMemoryError", "Unable to allocate")):
                    failures += 1
                    if failures <= 2:
                        self.status("recovering_memory", retry=failures)
                        time.sleep(15)
                        continue
                if urgent:
                    time.sleep(15)
                    continue
                raise RuntimeError(f"{phase} engine exited {code}; inspect {log_path.name}")
        self.verify_code()
        _, rows = completed_rows(folder, ROOT, self.suite, artifacts, split, steps, limit)
        if any(row.get("policy_diagnostics", {}).get("fallbacks", 0) for row in rows):
            raise ValueError(f"{phase} contains controller fallback; automatic selection stopped")
        return rows

    def run(self):
        from export_hybrid_v6 import export_all
        from prepare_hybrid_v6 import prepare
        from smart_buildings.policy_artifact import read_policy_artifact, file_hash
        with file_lock(JOB / "runner.lock"):
            try:
                self.stopping()
                configure()
                self.status("running")
                self.wait_resources()
                self.artifacts = export_all()
                self.suite = prepare()
                self.pins = self.code_identity()
                freeze(JOB / "protocol.json", {"schema_version": 1, "identity": self.pins,
                    "manifest_sha256": file_hash(self.suite),
                    "artifacts": [read_policy_artifact(path) for path in self.artifacts],
                    "smoke": {"steps": SMOKE_STEPS, "scenarios": SMOKE_CASES,
                              "purpose": "execution only; never quality selection"},
                    "validation": {"steps": FULL_STEPS, "scenarios": 15},
                    "holdout": {"steps": FULL_STEPS, "scenarios": 15, "selected_candidate_plus_v5": True},
                    "selection_gate": {"max_regression_abs": .002, "max_regression_fraction": .10},
                    "fresh_process_per_episode": True, "automatic_kaggle_submission": False})
                self.evaluate("smoke", self.artifacts)
                rows = self.evaluate("validation", self.artifacts)
                comparison = choose_validation(rows)
                save(JOB / "comparison.json", comparison)
                selection = {"selected_policy": comparison["selected_policy"],
                             "validation_evaluation_sha256": file_hash(JOB / "validation/evaluation.json"),
                             "validation_comparison_sha256": file_hash(JOB / "comparison.json")}
                freeze(JOB / "selection.json", selection)
                if selection["selected_policy"] == BASELINE:
                    self.phase = "complete"
                    self.status("complete", selected_policy=BASELINE,
                        reason="No hybrid passed validation; successful V5 remains selected", holdout_evaluated=False)
                    return
                chosen = [path for path in self.artifacts if read_policy_artifact(path)["name"] in (
                    BASELINE, selection["selected_policy"])]
                holdout = self.evaluate("holdout", chosen)
                report = choose_validation(holdout)
                report["selection_split"] = "frozen_validation_selection"
                report["holdout_is_confirmation_only"] = True
                report["validation_selected_policy"] = selection["selected_policy"]
                report["holdout_passed"] = report["selected_policy"] == selection["selected_policy"]
                save(JOB / "holdout_comparison.json", report)
                self.phase = "complete"
                self.status("complete", selected_policy=selection["selected_policy"],
                    holdout_evaluated=True, holdout_passed=report["holdout_passed"],
                    recommended_policy=selection["selected_policy"] if report["holdout_passed"] else BASELINE,
                    kaggle_submitted=False)
            except (Paused, KeyboardInterrupt) as error:
                self.status("paused", error=str(error))
            except BaseException as error:
                self.status("failed", error=f"{type(error).__name__}: {error}")
                raise


def watch(once=False):
    while True:
        state = read(JOB / "status.json") if (JOB / "status.json").exists() else {"phase": "not_started"}
        print("HYBRID V6 — ADAPTIVE + PHYSICAL ENERGY ALLOCATION")
        print(json.dumps(state, ensure_ascii=False, indent=2))
        for phase in ("smoke", "validation", "holdout"):
            folder = JOB / phase
            if not (folder / "run.json").exists():
                continue
            run = read(folder / "run.json")
            count = len(run["scenarios"]) * len(run["artifacts"])
            completed = list(folder.glob("*/*/*/summary.json"))
            active = [read(path) for path in folder.glob("*/*/*/progress.json")
                      if not path.with_name("summary.json").exists()]
            done = len(completed) * run["steps"] + sum(row["completed_steps"] for row in active)
            print(f"{phase}: {len(completed)}/{count} episodes; {done:,}/{count * run['steps']:,} steps")
            for row in active:
                print(f"  {row['policy']} {row['building']}/{row['weather']} "
                      f"{row['completed_steps']}/{row['target_steps']} {row['status']}")
        if (JOB / "comparison.json").exists():
            for row in read(JOB / "comparison.json")["ranking"]:
                print(f"{row['policy']:<27} {row['score']:.8f} improvement={row['improvement_percent']:.2f}%")
        if once or state.get("state") in ("complete", "failed", "paused"):
            return
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.watch or args.once:
        watch(args.once)
    elif args.run:
        Round(args.workers).run()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

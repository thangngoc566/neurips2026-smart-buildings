"""Resume V4 then V5 with one worker after checking available memory."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_mpc_v4 import WindowsChildJob, stop_child
from run_zone_v5 import (
    ROOT, configure_environment, file_lock, read, resource_reasons,
    resource_snapshot, save,
)


JOB = ROOT / "training_runs/local_resume"
STAGES = (("mpc_v4_round", "run_mpc_v4.py"),
          ("zone_v5_round", "run_zone_v5.py"))


def status(phase, **details):
    value = {"phase": phase, "updated_utc": datetime.now(timezone.utc).isoformat(),
             "pid": os.getpid(), "workers": 1, **details}
    save(JOB / "status.json", value)
    print(json.dumps(value), flush=True)


def launch_stage(name, script):
    while True:
        snapshot = resource_snapshot(ROOT)
        reasons = resource_reasons(snapshot, 1)
        if not reasons:
            break
        status("waiting_resources", next_stage=name, resources=snapshot,
               resource_wait_reasons=reasons)
        time.sleep(30)

    command = [sys.executable, "-u", "-X", "utf8", str(ROOT / script), "--workers", "1"]
    logfile = JOB / (name + ".log")
    options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
               if os.name == "nt" else {"start_new_session": True})
    child = owned = None
    with logfile.open("a", encoding="utf-8") as log:
        log.write("\n" + json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(),
                                    "command": command}) + "\n")
        log.flush()
        try:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log,
                                     stderr=subprocess.STDOUT, **options)
            if os.name == "nt":
                owned = WindowsChildJob(child)
            status("running", stage=name, child_pid=child.pid,
                   log=str(logfile.relative_to(ROOT)), resources=snapshot)
            code = child.wait()
            if code:
                raise RuntimeError(f"{name} exited with code {code}; see {logfile}")
            result = read(ROOT / "training_runs" / name / "status.json")
            if result.get("phase") != "complete":
                raise RuntimeError(f"{name} exited without a complete result")
        except BaseException:
            if child is not None:
                stop_child(child, owned)
            raise
        finally:
            if owned is not None:
                owned.close()


def watch(once):
    while True:
        state = read(JOB / "status.json") if (JOB / "status.json").exists() else {"phase": "not_started"}
        if not once and sys.stdout.isatty():
            print("\033[2J\033[H", end="", flush=True)
        print("LOCAL EXPERIMENTS: V4 -> V5, 1 WORKER")
        print(json.dumps(state, indent=2))
        for name, _ in STAGES:
            folder = ROOT / "training_runs" / name
            current = read(folder / "status.json")
            print(f"\n{name}: {current['phase']}")
            for phase in ("smoke", "validation", "holdout"):
                output = folder / phase
                if not (output / "run.json").exists():
                    continue
                run = read(output / "run.json")
                done = list(output.glob("*/*/*/summary.json"))
                total = len(run["scenarios"]) * len(run["artifacts"])
                print(f"  {phase}: {len(done)}/{total} episodes")
                for p in output.glob("*/*/*/progress.json"):
                    if p.with_name("summary.json").exists():
                        continue
                    progress = read(p)
                    print(f"    {progress['policy']} {progress['building']}/{progress['weather']} "
                          f"{progress['completed_steps']}/{progress['target_steps']} {progress['status']}")
        if once or state["phase"] in ("complete", "failed", "interrupted"):
            return
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--watch", action="store_true")
    group.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.watch or args.once:
        watch(args.once)
        return
    configure_environment(ROOT)
    with file_lock(JOB / "runner.lock"):
        try:
            for name, _ in STAGES:
                with file_lock(ROOT / "training_runs" / name / "runner.lock", create=False):
                    pass
            for name, script in STAGES:
                launch_stage(name, script)
            status("complete")
        except KeyboardInterrupt:
            status("interrupted")
            raise
        except Exception as error:
            status("failed", error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)

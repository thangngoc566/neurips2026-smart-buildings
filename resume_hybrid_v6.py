"""Resume the existing frozen study with a recorded IO-only Windows repair."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
JOB = ROOT / "training_runs/hybrid_v6_round"
BOOTSTRAP = ROOT / ".cache/hybrid_v6/io_retry_bootstrap/sitecustomize.py"
BOOTSTRAP_SOURCE = (
    "from pathlib import Path\nimport sys\nimport os\n"
    "_study_root = str(Path(__file__).resolve().parents[3])\n"
    "if _study_root not in sys.path:\n    sys.path.insert(0, _study_root)\n"
    "try:\n    from hybrid_v6_io_retry import install\n    install()\n"
    "except BaseException as _study_error:\n"
    "    os.write(2, ('Study IO overlay failed: ' + repr(_study_error) + '\\n').encode('utf-8'))\n"
    "    os._exit(91)\n"
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Frozen IO-repair record differs: {path}")
    else:
        path.write_bytes(raw)


def prepare_overlay():
    from run_hybrid_v6 import Round
    from run_zone_v5 import file_lock
    protocol = json.loads((JOB / "protocol.json").read_text(encoding="utf-8"))
    if Round(2).code_identity() != protocol["identity"]:
        raise ValueError("Scientific driver/runtime changed; cannot reuse this run")
    # A read-only lock probe prevents replacing a still-running supervisor.
    with file_lock(JOB / "runner.lock", create=False):
        pass
    BOOTSTRAP.parent.mkdir(parents=True, exist_ok=True)
    raw = BOOTSTRAP_SOURCE.encode("utf-8")
    if BOOTSTRAP.exists() and BOOTSTRAP.read_bytes() != raw:
        raise ValueError("Unexpected sitecustomize in the study cache")
    if not BOOTSTRAP.exists():
        BOOTSTRAP.write_bytes(raw)
    files = [ROOT / "hybrid_v6_io_retry.py", Path(__file__).resolve(), BOOTSTRAP]
    freeze(JOB / "io_retry_protocol.json", {"schema_version": 1,
        "output_root": JOB.relative_to(ROOT).as_posix(), "max_retry_seconds": 10.,
        "retry_winerrors": [5, 32, 33], "scientific_protocol_unchanged": True,
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in files}})
    original = []
    for phase in ("smoke", "validation", "holdout"):
        for path in sorted((JOB / phase).glob("*/*/*/summary.json")):
            original.append({"path": path.relative_to(JOB).as_posix(), "sha256": sha(path)})
    snapshot = JOB / "io_repair_preserved_results.json"
    if not snapshot.exists():
        freeze(snapshot, {"recorded_utc": datetime.now(timezone.utc).isoformat(), "results": original,
                          "scientific_protocol_sha256": sha(JOB / "protocol.json")})
    stored = json.loads(snapshot.read_text(encoding="utf-8"))
    for row in stored["results"]:
        if sha(JOB / row["path"]) != row["sha256"]:
            raise ValueError("A completed result changed after the IO failure")
    env = os.environ.copy()
    before = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(BOOTSTRAP.parent) + (os.pathsep + before if before else "")
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    probe = subprocess.run([sys.executable, "-c",
        "import os; assert getattr(os.replace, '_hybrid_v6_io_retry', False); print('IO retry overlay active')"],
        cwd=ROOT, env=env, check=True, text=True, capture_output=True)
    print(probe.stdout.strip(), flush=True)
    print(f"Preserved {len(stored['results'])} completed episodes; frozen science unchanged.", flush=True)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    env = prepare_overlay()
    if args.check:
        return
    code = subprocess.call([sys.executable, "-X", "utf8", "-u", str(ROOT / "run_hybrid_v6.py"),
                            "--run", "--workers", str(args.workers)], cwd=ROOT, env=env)
    if code:
        raise SystemExit(code)
    status = json.loads((JOB / "status.json").read_text(encoding="utf-8"))
    if status["state"] == "complete":
        subprocess.run([sys.executable, "-X", "utf8", "-u", str(ROOT / "finalize_hybrid_v6.py")],
                       cwd=ROOT, env=env, check=True)
    else:
        print("Study paused; completed results retained.", flush=True)


if __name__ == "__main__":
    main()

"""Bounded retries for transient Windows atomic-rename sharing failures.

Only replacements within this study's output directory are affected. File
contents, simulator, policy and evaluation signatures are unchanged. The
startup overlay is recorded separately instead of rewriting frozen drivers.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "training_runs/hybrid_v6_round"
PROTOCOL = OUTPUT / "io_retry_protocol.json"
MAX_SECONDS = 10.
_ORIGINAL_REPLACE = os.replace


def _inside_output(path):
    try:
        return Path(path).resolve().is_relative_to(OUTPUT.resolve())
    except (OSError, TypeError, ValueError):
        return False


def _log(source, target, attempts, elapsed, success):
    event = {"utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
             "source": str(source), "target": str(target), "retries": attempts,
             "elapsed_seconds": elapsed, "success": success}
    try:
        with (OUTPUT / f"io_retry_{os.getpid()}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")
    except OSError:
        pass  # Diagnostic logging must not replace the original IO result.


def retry_replace(source, target, **kwargs):
    if (not _inside_output(source) or not _inside_output(target)
            or kwargs.get("src_dir_fd") is not None or kwargs.get("dst_dir_fd") is not None):
        return _ORIGINAL_REPLACE(source, target, **kwargs)
    started = time.monotonic()
    attempts = 0
    while True:
        try:
            result = _ORIGINAL_REPLACE(source, target, **kwargs)
            if attempts:
                _log(source, target, attempts, time.monotonic() - started, True)
            return result
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            elapsed = time.monotonic() - started
            if elapsed >= MAX_SECONDS:
                _log(source, target, attempts, elapsed, False)
                raise
            attempts += 1
            time.sleep(min(.02 * 2 ** min(attempts - 1, 4), .25, MAX_SECONDS - elapsed))


def verify_overlay():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol["output_root"] != OUTPUT.relative_to(ROOT).as_posix():
        raise RuntimeError("Unexpected IO retry output scope")
    for relative, expected in protocol["source_sha256"].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Frozen IO retry overlay changed: {relative}")


def install():
    if getattr(os.replace, "_hybrid_v6_io_retry", False):
        return
    verify_overlay()
    retry_replace._hybrid_v6_io_retry = True
    os.replace = retry_replace

"""Freeze independently runnable local controllers without checking out branches."""
import hashlib
import json
from pathlib import Path
import subprocess

import v7_thermal

ROOT = Path(__file__).resolve().parent
JOB = ROOT / "training_runs/v7_research"
REFERENCE = ROOT / "training_runs/hybrid_v6_round"
V6 = REFERENCE / "policies/energy/policy.json"
SUITE = REFERENCE / "manifest.json"
STRESS = JOB / "stress.json"
TEAM_COMMIT = "fd7cff9cf1a09c5b718dab47dcc87578897bc07a"
TEAM_SHA = "52a1acf3aa2e04df7d318fb5e659eea41ad62c803d21086ff74d064856321c4e"
V6_SHA = "35f2cba24b366ddc094f9721c3212436094be68b41dbcf8b1aafca90397fdcc3"
TEAM_SUFFIX = b"\n\nclass TransferPolicy(TeamV2Policy):\n    name = 'team_v42_fd7cff9'\n"
CASES = [(1, "fairbanks_1"), (1, "phoenix_5"), (8, "phoenix_4"), (2, "fairbanks_2")]


def sha(src):
    return hashlib.sha256(src).hexdigest()


def frozen(path, data):
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to change frozen file {path}. Use a new round.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def freeze_json(path, obj):
    frozen(path, (json.dumps(obj, indent=2) + "\n").replace("\n", "\r\n").encode())


def team_source():
    existing = JOB / "policies/team_v42/submission_policy.py"
    if existing.exists():
        src = existing.read_bytes().removesuffix(TEAM_SUFFIX)
    else:
        mirror = ROOT / "training_runs/branch_audit/remote.git"
        src = subprocess.check_output(["git", "-C", str(mirror if mirror.is_dir() else ROOT),
            "show", TEAM_COMMIT + ":smart_buildings/baselines/team_v2.py"])
    if sha(src) != TEAM_SHA:
        raise ValueError("Unrecognized TeamV2 snapshot")
    return src


def export(folder, name, src):
    path = JOB / "policies" / folder / "submission_policy.py"
    compile(src, str(path), "exec")
    frozen(path, src)
    manifest = path.with_name("policy.json")
    freeze_json(manifest, dict(schema_version=1, name=name, source=path.relative_to(ROOT).as_posix(),
                               class_name="TransferPolicy", sha256=sha(src)))
    return manifest


def prepare():
    manifest = json.loads(SUITE.read_bytes())
    cases = {(r["building"], r["weather"]): r for r in manifest["train"]}
    freeze_json(STRESS, dict(version=1, train=[cases[f"building_train_{b}", w] for b, w in CASES],
                             input_hashes=manifest["input_hashes"]))
    v6 = V6.with_name("submission_policy.py").read_bytes()
    if sha(v6) != V6_SHA:
        raise ValueError("Unrecognized V6 energy snapshot")
    raw = team_source()
    team = export("team_v42", "team_v42_fd7cff9", raw + TEAM_SUFFIX)
    thermal = export("thermal", "v7_thermal", v7_thermal.build(raw.decode()).encode())
    return team, thermal


def coast_policy():
    import v7_v6_coast
    raw = V6.with_name("submission_policy.py").read_bytes()
    if sha(raw) != V6_SHA:
        raise ValueError("Unrecognized V6 energy snapshot")
    return export("coast", "v7_coast", v7_v6_coast.build(raw.decode()).encode())


def online_policy():
    import v7_online
    return export("online", "v7_online", v7_online.build(team_source().decode()).encode())


if __name__ == "__main__":
    for artifact in (*prepare(), coast_policy(), online_policy()):
        print(artifact.relative_to(ROOT))

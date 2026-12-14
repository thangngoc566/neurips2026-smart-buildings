"""Run the released cells through the starter-kit gateway with one public training case.

Local only. The SDK and assets come from the checkout. We change just the
input mount and working/output paths in memory. Never run as a competition rerun.
"""
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

import run_hybrid_v6 as h
h.configure()
from package_gnn_v8c import DIST, JOB, ROOT, WEIGHTS, NOTEBOOK, digest


def smoke():
    if "KAGGLE_IS_COMPETITION_RERUN" in os.environ:
        raise RuntimeError("Use this check only on local public scenarios")
    sys.path.insert(0, str(JOB / "sdk_packages"))
    sys.path.insert(0, str(ROOT / "kaggle_evaluation"))
    if os.name == "nt":
        sys.path.append(str(Path(sys.base_prefix) / "Lib/site-packages"))
    os.environ["SB_GNN_V6_WEIGHTS_ROOT"] = str(WEIGHTS.parent)
    notebook = h.read(NOTEBOOK)
    release = h.read(DIST / "release.json")
    assert digest(NOTEBOOK.read_bytes()) == release["notebook_sha256"]
    scratch = Path(tempfile.mkdtemp(dir=JOB, prefix="gateway_"))
    buildings = scratch / "smart_buildings"
    case = "building_train_1/phoenix_5"
    assets = ROOT / "smart_buildings/training_scenarios" / case
    data = buildings / "training_scenarios" / case
    fixture = buildings / "evaluation_scenarios" / case
    for folder in (data, fixture):
        folder.mkdir(parents=True)
        for filename in ("config.gin", "floor_plan.npy", "zone_map.npy", "config.yaml"):
            shutil.copyfile(assets / filename, folder / filename)
    weather = Path("smart_buildings/weather/csv/phoenix.csv")
    (scratch / weather).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / weather, scratch / weather)
    old_cwd = Path.cwd()
    print("Local public gateway", scratch, flush=True)
    try:
        os.chdir(scratch)
        state = globals()
        for i, item in enumerate(notebook["cells"][1:], 1):
            source = "".join(item["source"])
            if i == 1:
                source = source.replace('Path("/kaggle/input")', 'ROOT / "kaggle_evaluation"')
            if i == 3:
                state["COMPETITION_ROOT"] = scratch
                source = source.replace('output=Path("/kaggle/working")', 'output=Path.cwd()')
            exec(compile(source, f"v8c_gateway_{i}", "exec"), state)
        report = h.read(scratch / "adaptive_gateway_smoke.json")
        import polars as pl
        scores = pl.read_parquet(scratch / "submission.parquet")
        assert scores.height == 1 and scores["row_id"][0] == case
        assert math.isfinite(scores["reward"][0])
        assert report["policy_source_sha256"] == release["policy_source_sha256"]
        assert report["local_steps_per_scenario"] == 48 and report["gateway_smoke_completed"]
        report.update(fixture=case, fixture_source="public_training", official_local_sdk=True,
                      notebook_sha256=release["notebook_sha256"], rows=scores.height)
        h.save(JOB / "gateway_smoke.json", report)
        print(json.dumps(report, indent=2))
    finally:
        os.chdir(old_cwd)


if __name__ == "__main__":
    smoke()

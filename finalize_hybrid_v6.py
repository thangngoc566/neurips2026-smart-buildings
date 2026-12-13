"""After the sealed study finishes, verify results and package a passing winner.

--wait waits for the local pipeline; it never trains, selects on holdout, or
submits to Kaggle. No passing new policy means no new submission notebook.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
JOB = ROOT / "training_runs/hybrid_v6_round"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_once(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = data if isinstance(data, bytes) else (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Existing final output differs: {path}")
    else:
        path.write_bytes(raw)


def paired_interval(rows, candidate, baseline="zone_v5_adaptive"):
    base = {(row["building"], row["weather"]): row["score"] for row in rows if row["policy"] == baseline}
    groups = {}
    for row in rows:
        if row["policy"] == candidate:
            groups.setdefault(row["building"], []).append(row["score"] - base[(row["building"], row["weather"])])
    values = np.asarray([sum(value) for value in groups.values()])
    counts = np.asarray([len(value) for value in groups.values()])
    rng = np.random.default_rng(20261212)
    sampled = rng.integers(0, len(values), size=(5000, len(values)))
    means = values[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return {"mean_score_delta": float(values.sum() / counts.sum()),
            "building_cluster_bootstrap_95_percent": np.quantile(means, [.025, .975]).tolist(),
            "buildings": len(groups), "negative_delta_is_better": True,
            "note": "Few buildings and validation-based selection limit interpretation."}


def build_notebook(policy_source, policy_sha, name):
    from package_kaggle import cell
    bootstrap = (ROOT / "adaptive_gateway_bootstrap.py").read_text(encoding="utf-8")
    bootstrap += "\nsdk, COMPETITION_ROOT = load_official_sdk()\nprint('Official SDK loaded; Internet OFF inference.')\n"
    entry = (ROOT / "adaptive_gateway_entry.py").read_text(encoding="utf-8")
    entry += (
        "\nclass MyPolicy(sdk.Policy):\n"
        "    def __init__(self, building_meta_data, action_spec):\n"
        "        super().__init__(building_meta_data, action_spec)\n"
        "        self.controller = TransferPolicy(building_meta_data, action_spec)\n"
        "        if getattr(self.controller, 'use_geometry', False) and not self.controller.diagnostics.get('geometry_available'):\n"
        "            raise RuntimeError('Selected geometry policy requires decodable public room geometry')\n"
        "    def get_action(self, obs):\n"
        "        return self.controller.get_action(obs)\n"
        f"\nrun_offline_gateway(TransferPolicy, sdk, COMPETITION_ROOT, {policy_sha!r}, "
        "local_steps=48, policy_class=MyPolicy)\n"
    )
    notebook = {"nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}, "gateway_release": 2,
                     "selected_policy": name, "selected_policy_source_sha256": policy_sha},
        "cells": [cell("markdown", f"# {name} — frozen offline inference\n\n"
            "Selected on full validation and confirmed on a separate local holdout. "
            "Draft runs check gateway compatibility for 48 steps; hidden reruns use the full official protocol. "
            "Local scores do not predict a guaranteed Kaggle score."),
            cell("code", bootstrap), cell("code", policy_source), cell("code", entry)]}
    for index, item in enumerate(notebook["cells"]):
        if item["cell_type"] == "code":
            compile("".join(item["source"]), f"hybrid-notebook-cell-{index}", "exec")
    return notebook


def finalize():
    from run_zone_v5 import completed_rows, file_lock
    from smart_buildings.policy_artifact import read_policy_artifact
    from run_hybrid_v6 import Round, choose_validation

    with file_lock(JOB / "finalizer.lock"):
        expected = read(JOB / "finalizer_protocol.json")
        if expected != finalizer_identity():
            raise ValueError("Finalizer or gateway source changed while waiting")
        status, protocol = read(JOB / "status.json"), read(JOB / "protocol.json")
        if status["state"] != "complete":
            raise ValueError("The study has not completed")
        if Round(1).code_identity() != protocol["identity"]:
            raise ValueError("Study runtime/driver identity drifted")
        suite = JOB / "manifest.json"
        artifacts = [ROOT / item["artifact_path"] for item in protocol["artifacts"]]
        _, rows = completed_rows(JOB / "validation", ROOT, suite, artifacts, "validation", 8640)
        comparison = choose_validation(rows)
        if comparison != read(JOB / "comparison.json"):
            raise ValueError("Validation comparison does not match signed results")
        selection = read(JOB / "selection.json")
        if (selection["selected_policy"] != comparison["selected_policy"]
                or selection["validation_evaluation_sha256"] != sha(JOB / "validation/evaluation.json")
                or selection["validation_comparison_sha256"] != sha(JOB / "comparison.json")):
            raise ValueError("Frozen selection identity changed")
        winner = selection["selected_policy"]
        baseline = "zone_v5_adaptive"
        result = {"validation": comparison, "kaggle_submitted": False,
                  "new_notebook_exported": False, "recommended_policy": baseline,
                  "validation_intervals": {name: paired_interval(rows, name) for name in (
                      "hybrid_v6_energy", "hybrid_v6_geometry", "team_v2_ngot_f933c94")},
                  "holdout_generation": read(suite)["holdout_generation"]}
        if winner != baseline:
            chosen = [path for path in artifacts if read_policy_artifact(path)["name"] in (baseline, winner)]
            _, holdout_rows = completed_rows(JOB / "holdout", ROOT, suite, chosen, "holdout", 8640)
            confirmed = choose_validation(holdout_rows)["selected_policy"] == winner
            result.update(holdout_confirmed=confirmed,
                          holdout_interval=paired_interval(holdout_rows, winner))
            if confirmed:
                artifact = next(read_policy_artifact(path) for path in chosen if read_policy_artifact(path)["name"] == winner)
                source = (ROOT / artifact["source"]).read_text(encoding="utf-8")
                notebook = build_notebook(source, artifact["sha256"], winner)
                destination = ROOT / "dist/kaggle/hybrid_v6/SUBMIT_HYBRID_V6.ipynb"
                write_once(destination, notebook)
                result.update(recommended_policy=winner, new_notebook_exported=True,
                    notebook_path=destination.relative_to(ROOT).as_posix(), notebook_sha256=sha(destination),
                    policy_source_sha256=artifact["sha256"], real_gateway_smoke_executed=False)
        write_once(JOB / "final_report.json", result)
        print(json.dumps({key: value for key, value in result.items() if key not in (
            "validation", "holdout_generation", "validation_intervals")}, ensure_ascii=False, indent=2))
        return result


def finalizer_identity():
    return {name: sha(ROOT / name) for name in ("finalize_hybrid_v6.py",
        "adaptive_gateway_bootstrap.py", "adaptive_gateway_entry.py", "package_kaggle.py")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    write_once(JOB / "finalizer_protocol.json", finalizer_identity())
    if args.wait:
        while True:
            state = read(JOB / "status.json") if (JOB / "status.json").exists() else {}
            if state.get("state") == "complete":
                break
            if state.get("state") in ("failed", "paused"):
                print("Study stopped; no notebook exported.", flush=True)
                return
            time.sleep(20)
    finalize()


if __name__ == "__main__":
    main()

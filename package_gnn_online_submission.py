"""Package the trained ngot v6 GNN with online thermal identification.

The notebook contains its inference weights and uses the existing official
gateway wrapper. The GNN checkpoint and RLS initialisation retain the training
settings. RLS updates from observations in every scenario.
"""
import argparse
import ast
import base64
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import zlib

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import torch

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
JOB = ROOT / "training_runs/gnn_v6_online_submission"
DIST = ROOT / "dist/kaggle/gnn_v6_online"
COMMIT = "3c00f5eec6b07957153f1eb53a3db6873041ae6d"
CHECKPOINT = WORKSPACE / "hierarchical_gnn_latest_fixed.pt"
CHECKPOINT_SHA = "f33850c8f9072d54ca1ea3bdf481335c58946460a0aa939e9c42ed8f90699b99"
NAME = "gnn_v6_online_iter8"
NOTEBOOK = DIST / "SUBMIT_GNN_V6_ONLINE.ipynb"


def sha(value):
    return hashlib.sha256(value).hexdigest()


def write_release_file(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_bytes() != raw:
        pending = path.with_suffix(path.suffix + ".tmp")
        pending.write_bytes(raw)
        pending.replace(path)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def extract_definitions(source):
    """Retain core functions verbatim, including decorators and constants."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    selected = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if node.lineno < 33 or getattr(node, "module", "") == "smart_buildings.smart_control.simulator":
                selected.append(node)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef)) and 99 <= node.lineno < 2835:
            selected.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and (node.lineno == 67 or 99 <= node.lineno < 2835):
            selected.append(node)
    pieces = []
    for node in selected:
        first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        pieces.append("".join(lines[first-1:node.end_lineno]).rstrip())
    code = "\n\n".join(pieces)
    assert "class SubmissionPolicy:" in code and "class OnlineThermalID:" in code
    assert "_setup_paths()" not in code and "_prepare_smoke_mount" not in code
    # Constructor defaults in feature extraction resolve these at class creation.
    assert code.count("_UNSET = object()") == 1
    return code.replace("_UNSET = object()", "_UNSET = object()\nCHECKPOINT_PATH = None\nWEATHER_PATH = None") + "\n"


def package(checkpoint=CHECKPOINT):
    from finalize_hybrid_v6 import build_notebook
    from package_kaggle import cell

    raw = Path(checkpoint).read_bytes()
    if sha(raw) != CHECKPOINT_SHA:
        raise ValueError("Checkpoint changed")
    payload = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    if payload.get("version") != "6.0" or payload.get("iter") != 8:
        raise ValueError("Expected the reviewed iteration-8 v6 checkpoint")
    compact = {key: payload[key] for key in (
        "model_state_dict", "weather_state_dict", "hidden_dim", "macro_steps",
        "use_rls_override", "version", "iter")}
    buffer = BytesIO()
    torch.save(compact, buffer)
    weights = buffer.getvalue()
    compressed = zlib.compress(weights, level=9)
    encoded = base64.b85encode(compressed).decode("ascii")

    repo = ROOT
    original = subprocess.check_output(["git", "-c", "safe.directory=" + repo.as_posix(),
        "-C", str(repo), "show", COMMIT + ":kaggle_submit_v6.py"], encoding="utf-8")
    core = extract_definitions(original)
    suffix = """
import base64 as _sb64
import hashlib as _sbhash
import tempfile as _sbtemp
import zlib as _sbzip

torch.set_num_threads(1)

def _embedded_checkpoint():
    raw = _sbzip.decompress(_sb64.b85decode(_EMBEDDED_WEIGHTS_B85))
    if _sbhash.sha256(raw).hexdigest() != _INFERENCE_WEIGHTS_SHA256:
        raise RuntimeError("Embedded GNN checkpoint checksum mismatch")
    path = Path(_sbtemp.gettempdir()) / ("sb_gnn_v6_" + _INFERENCE_WEIGHTS_SHA256 + ".pt")
    if not path.is_file() or _sbhash.sha256(path.read_bytes()).hexdigest() != _INFERENCE_WEIGHTS_SHA256:
        path.write_bytes(raw)
    return path

class TransferPolicy(SubmissionPolicy):
    name = "gnn_v6_online_iter8"

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec,
                         ckpt_path=_embedded_checkpoint(), weather_path=None)
        if self.model is None or self.augmenter is None or self.augmenter.weather.model is None:
            raise RuntimeError("Required trained GNN / weather model did not load")
        if self.use_rls_override:
            raise RuntimeError("Checkpoint override settings differ from training")
        self.diagnostics = {"gnn_loaded": True, "weather_loaded": True, "trained_iteration": 8,
                            "rls_updates": 0, "fallbacks": 0}

    def get_action(self, obs):
        action = super().get_action(obs)
        self.diagnostics["rls_updates"] = self.augmenter.rls.n_updates
        return action
"""
    source = core + "\n_EMBEDDED_WEIGHTS_B85 = (\n" + "\n".join(
        "    " + repr(encoded[i:i+100]) for i in range(0, len(encoded), 100)) + "\n)\n"
    source += "_INFERENCE_WEIGHTS_SHA256 = " + repr(sha(weights)) + "\n" + suffix
    compile(source, "gnn_online_inference", "exec")
    artifact_source = JOB / "policy/submission_policy.py"
    manifest = dict(schema_version=1, name=NAME, class_name="TransferPolicy",
                    source=artifact_source.relative_to(ROOT).as_posix(), sha256=sha(source.encode()))
    notebook = build_notebook(source, manifest["sha256"], NAME)
    notebook["cells"][0] = cell("markdown", """# Smart Buildings | GNN v6 + Online RLS | checkpoint 8

The trained GNN and weather weights are embedded in this notebook.
Attach only the official competition dataset. Internet OFF. Accelerator None / CPU.
No archive.zip or separate checkpoint dataset is required.

The GNN uses the trained iteration-8 weights. RLS updates thermal coefficients
from observations during each scenario. The GNN weights stay fixed.
The thermal override flag remains false, matching checkpoint training.

Editor runs perform a short 48-step public gateway check.
Competition reruns serve the full official protocol.
This release has not been scored on the full local validation or Kaggle hidden test.
""")
    # Preserve verified source bytes rather than dedenting the embedded code.
    notebook["cells"][2]["source"] = source.splitlines(keepends=True)
    notebook["metadata"]["trained_iteration"] = 8
    notebook["metadata"]["online_learning"] = "OnlineThermalID RLS per scenario"
    notebook["metadata"]["neural_weights_frozen"] = True
    notebook["metadata"]["use_rls_override"] = bool(compact["use_rls_override"])
    notebook["metadata"]["full_validation_completed"] = False
    for item in notebook["cells"]:
        if item["cell_type"] == "code":
            compile("".join(item["source"]), "packaged_cell", "exec")
    report = dict(name=NAME, code_commit=COMMIT, original_checkpoint_sha256=CHECKPOINT_SHA,
                  original_checkpoint_bytes=len(raw), inference_checkpoint_sha256=sha(weights),
                  inference_checkpoint_bytes=len(weights), policy_source_sha256=manifest["sha256"],
                  notebook_sha256=sha(json_bytes(notebook)), notebook_bytes=len(json_bytes(notebook)),
                  trained_iteration=8, macro_steps=compact["macro_steps"],
                  rls_online=True, neural_weights_frozen=True,
                  use_rls_override=compact["use_rls_override"],
                  offline_validation_score=None, kaggle_submitted=False,
                  full_validation_completed=False)
    write_release_file(artifact_source, source.encode())
    write_release_file(artifact_source.with_name("policy.json"), json_bytes(manifest))
    write_release_file(DIST / "hierarchical_gnn_inference.pt", weights)
    write_release_file(NOTEBOOK, json_bytes(notebook))
    write_release_file(DIST / "release.json", json_bytes(report))
    write_release_file(JOB / "source_ngot_v6.py", original.encode())
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    package(parser.parse_args().checkpoint)

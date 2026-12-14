"""Build a small GNN + online RLS notebook with a separate weights dataset."""
import json
from pathlib import Path
import subprocess

from package_gnn_online_submission import (
    ROOT, COMMIT, extract_definitions, json_bytes, sha, write_release_file,
)
from finalize_hybrid_v6 import build_notebook
from package_kaggle import cell

PREVIOUS = ROOT / "dist/kaggle/gnn_v6_online"
DIST = ROOT / "dist/kaggle/gnn_v6_online_separate"
JOB = ROOT / "training_runs/gnn_v6_online_separate"
WEIGHTS_NAME = "hierarchical_gnn_inference.pt"
NAME = "gnn_v6_online_iter8_separate"
NOTEBOOK_NAME = "SUBMIT_GNN_V6_ONLINE_SEPARATE.ipynb"


WRAPPER = '''
import hashlib as _sbhash

torch.set_num_threads(1)

def _resolve_dataset_checkpoint(input_root=None):
    root = Path(input_root) if input_root is not None else Path(
        os.environ.get("SB_GNN_V6_WEIGHTS_ROOT", "/kaggle/input"))
    candidates = sorted(p for p in root.rglob(_WEIGHTS_FILENAME) if p.is_file())
    if not candidates:
        raise RuntimeError(
            "Add your PRIVATE model weights dataset containing " + _WEIGHTS_FILENAME +
            ". Upload the actual .pt file, not an extracted folder. Also keep the official competition dataset attached.")
    for path in candidates:
        if _sbhash.sha256(path.read_bytes()).hexdigest() == _WEIGHTS_SHA256:
            return path
    raise RuntimeError(
        "The attached model checkpoint differs from this notebook. "
        "Upload the hierarchical_gnn_inference.pt provided with this release.")

_DATASET_CHECKPOINT = _resolve_dataset_checkpoint()
print("GNN iteration-8 weights verified from dataset. RLS will learn per scenario.", flush=True)

class TransferPolicy(SubmissionPolicy):
    name = "gnn_v6_online_iter8_separate"

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec,
                         ckpt_path=_DATASET_CHECKPOINT, weather_path=None)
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
'''


def package():
    previous = json.loads((PREVIOUS / "release.json").read_bytes())
    weights = (PREVIOUS / WEIGHTS_NAME).read_bytes()
    if sha(weights) != previous["inference_checkpoint_sha256"]:
        raise ValueError("Original inference weights changed")
    original = subprocess.check_output(["git", "-c", "safe.directory=" + ROOT.as_posix(),
        "-C", str(ROOT), "show", COMMIT + ":kaggle_submit_v6.py"], encoding="utf-8")
    core = extract_definitions(original)
    source = core + "\n_WEIGHTS_FILENAME = " + repr(WEIGHTS_NAME)
    source += "\n_WEIGHTS_SHA256 = " + repr(sha(weights)) + "\n" + WRAPPER
    compile(source, "separate_weights_policy", "exec")
    notebook = build_notebook(source, sha(source.encode()), NAME)
    notebook["cells"][0] = cell("markdown", """# Smart Buildings | GNN v6 + Online RLS | Separate weights

1. Create a PRIVATE Kaggle dataset and upload hierarchical_gnn_inference.pt
   from this release. Keep the .pt file intact.
2. Attach that model dataset AND the official Smart Buildings competition dataset.
3. Internet OFF. Accelerator None / CPU. Save & Run All, then submit the saved version.

The trained GNN and weather networks load from the attached weights file.
The notebook finds it automatically under /kaggle/input and verifies its checksum.
No archive.zip is needed.

The GNN uses the iteration-8 checkpoint. RLS updates four thermal coefficients
per room from observations. Neural weights stay fixed. The thermal override
flag remains false, matching training.

Editor runs check the public gateway for 48 steps. Competition reruns use the
full official protocol. This model has not completed a full local validation.
""")
    notebook["cells"][2]["source"] = source.splitlines(keepends=True)
    notebook["metadata"].update({
        "trained_iteration": 8, "checkpoint_layout": "separate_dataset",
        "checkpoint_filename": WEIGHTS_NAME, "checkpoint_sha256": sha(weights),
        "neural_weights_frozen": True, "use_rls_override": False,
        "full_validation_completed": False,
    })
    for item in notebook["cells"]:
        if item["cell_type"] == "code":
            compile("".join(item["source"]), "separate_weights_cell", "exec")
    raw_notebook = json_bytes(notebook)
    artifact = dict(schema_version=1, name=NAME, class_name="TransferPolicy",
                    source=(JOB / "policy/submission_policy.py").relative_to(ROOT).as_posix(),
                    sha256=sha(source.encode()))
    report = dict(name=NAME, code_commit=COMMIT, trained_iteration=8,
                  checkpoint_layout="separate_dataset", checkpoint_filename=WEIGHTS_NAME,
                  inference_checkpoint_sha256=sha(weights), inference_checkpoint_bytes=len(weights),
                  policy_source_sha256=artifact["sha256"],
                  notebook_sha256=sha(raw_notebook), notebook_bytes=len(raw_notebook),
                  original_embedded_notebook_sha256=previous["notebook_sha256"],
                  neural_weights_frozen=True, rls_online=True, use_rls_override=False,
                  full_validation_completed=False, kaggle_submitted=False)
    write_release_file(DIST / NOTEBOOK_NAME, raw_notebook)
    write_release_file(DIST / "weights" / WEIGHTS_NAME, weights)
    write_release_file(DIST / "weights/model_info.json", json_bytes({
        "model": NAME, "version": "6.0", "iteration": 8,
        "sha256": sha(weights), "contains_gnn_and_weather_weights": True,
        "neural_weights_frozen": True, "rls_online": True,
    }))
    write_release_file(DIST / "release.json", json_bytes(report))
    write_release_file(JOB / "policy/submission_policy.py", source.encode())
    write_release_file(JOB / "policy/policy.json", json_bytes(artifact))
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    package()

"""Build V8-C from the pinned, separate-weights V6 notebook without touching V6."""
from hashlib import sha256
import json
from pathlib import Path

from finalize_hybrid_v6 import build_notebook
from package_kaggle import cell

ROOT = Path(__file__).resolve().parent
V6 = ROOT / "dist/kaggle/gnn_v6_online_separate"
V6_NOTEBOOK = V6 / "SUBMIT_GNN_V6_ONLINE_SEPARATE.ipynb"
BASE_SHA = "4407ab716642e9ae09ce5c422d5828ef8cf459332c0e12662f34a067cc1ca5b2"
DIST = ROOT / "dist/kaggle/gnn_v8c"
NOTEBOOK = DIST / "SUBMIT_GNN_V8C.ipynb"
JOB = ROOT / "training_runs/gnn_v8c"
NAME = "gnn_v8c"
WEIGHTS = V6 / "weights/hierarchical_gnn_inference.pt"
LAG = ROOT / "smart_buildings/ml/lagged_temperature.py"

WRAPPER = '''
class TransferPolicy(V6TransferPolicy):
    name = "gnn_v8c"

    def __init__(self, building_meta_data, action_spec, *, feedback=True):
        self.feedback = feedback
        super().__init__(building_meta_data, action_spec)
        self.diagnostics.update(self.refiner.diagnostics())

    def reset(self):
        super().reset()
        if self.augmenter is None:
            raise RuntimeError("V8-C requires the external GNN checkpoint")
        self.refiner = LaggedTemperature(self.augmenter.rls, feedback=self.feedback)
        self.actuator.temperature_refiner = self.refiner
        if hasattr(self, "diagnostics"):
            self.diagnostics.update(rls_updates=0, **self.refiner.diagnostics())

    def get_action(self, obs):
        result = super().get_action(obs)
        self.diagnostics.update(self.refiner.diagnostics())
        return result
'''


def digest(data):
    return sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(data, bytes):
        data = (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    if not path.exists() or path.read_bytes() != data:
        pending = path.with_suffix(path.suffix + ".tmp")
        pending.write_bytes(data)
        pending.replace(path)


def policy_source(base):
    # Both V6 branches (ordinary GNN commands and all-zero commands) estimate
    # the delayed temperature. Change only that estimate, before T_mass_hat.
    for denom in ("self.g_tot", "g_tot_eff"):
        marker = f"                ) / ({denom} + self._prev1_c_air)\n                t_mass_hat = "
        if base.count(marker) != 1:
            raise ValueError("V6 actuator prediction changed")
        hook = ('                if getattr(self, "temperature_refiner", None) is not None:\n'
                '                    t_hat = self.temperature_refiner.refine(self, tz_obs, t_hat)\n')
        base = base.replace(marker, marker.replace("                t_mass_hat = ", hook + "                t_mass_hat = "))
    if base.count("class TransferPolicy(SubmissionPolicy):") != 1:
        raise ValueError("Unexpected V6 wrapper")
    base = base.replace("class TransferPolicy(SubmissionPolicy):", "class V6TransferPolicy(SubmissionPolicy):")
    return base.rstrip() + "\n\n" + LAG.read_text(encoding="utf-8").rstrip() + "\n" + WRAPPER


def package():
    raw = V6_NOTEBOOK.read_bytes()
    if digest(raw) != BASE_SHA:
        raise ValueError("V6 baseline does not match the reviewed release")
    base = json.loads(raw)
    checkpoint = digest(WEIGHTS.read_bytes())
    if checkpoint != base["metadata"]["checkpoint_sha256"]:
        raise ValueError("V6 external weights changed")
    source = policy_source("".join(base["cells"][2]["source"]))
    policy_sha = digest(source.encode())
    notebook = build_notebook(source, policy_sha, NAME)
    notebook["cells"][0] = cell("markdown", """# Smart Buildings | V8-C | GNN + online RLS

Attach the official competition input and the same private weights dataset
as GNN v6 (hierarchical_gnn_inference.pt). Internet OFF, CPU, Save & Run All.

Four per-room thermal coefficients feed the frozen iteration-8 neural model.
A separate lagged-error coefficient corrects the temperature forecast used by
the controller when recent measurements support the correction. The final
adjustment is capped at 0.10 °C. All adaptive state resets per scenario.

Editor runs check the gateway for 48 steps. The competition rerun uses the
full protocol. Short local tests do not establish a leaderboard improvement.
""")
    notebook["cells"][2]["source"] = source.splitlines(keepends=True)
    metadata = dict(trained_iteration=8, checkpoint_layout="separate_dataset",
                    checkpoint_filename=WEIGHTS.name, checkpoint_sha256=checkpoint,
                    neural_weights_frozen=True, use_rls_override=False, temperature_feedback=True,
                    thermal_coefficients=4, lag_coefficients=1, full_validation_completed=False)
    notebook["metadata"].update(metadata)
    for i, item in enumerate(notebook["cells"]):
        if item["cell_type"] == "code":
            compile("".join(item["source"]), f"v8c_cell_{i}", "exec")
    encoded = (json.dumps(notebook, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    report = dict(name=NAME, **metadata, v6_sha256=BASE_SHA, notebook_sha256=digest(encoded),
                  policy_source_sha256=policy_sha, notebook_bytes=len(encoded),
                  inference_checkpoint_sha256=checkpoint, kaggle_submitted=False)
    policy_path = JOB / "policy/submission_policy.py"
    write(policy_path, source.encode())
    write(policy_path.with_name("policy.json"), dict(schema_version=1, name=NAME,
          class_name="TransferPolicy", source=policy_path.relative_to(ROOT).as_posix(), sha256=policy_sha))
    write(NOTEBOOK, encoded)
    write(DIST / "release.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(package(), indent=2))

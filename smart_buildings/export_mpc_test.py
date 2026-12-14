"""Standalone export, source parity and immutable-artifact checks."""

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import sys
from types import SimpleNamespace

import numpy as np

from smart_buildings.export_mpc import MODULE_PATHS, build_bundle, export_mpc
from smart_buildings.policy_artifact import instantiate_policy, read_policy_artifact


SOURCES = {
    "smart_buildings/thermal/features.py": "FEATURE_VALUE = 5\n",
    "smart_buildings/baselines/frozen_pid_kp035.py": "class TransferPolicy: pass\n",
    "smart_buildings/thermal/model.py": (
        "import numpy as np\n"
        "class ThermalModel:\n"
        "    @classmethod\n"
        "    def load(cls, source):\n"
        "        with np.load(source, allow_pickle=False) as data:\n"
        "            model = cls()\n"
        "            model.gain = float(data['gain'])\n"
        "        return model\n"
    ),
    "smart_buildings/thermal/planner.py": (
        "from .features import FEATURE_VALUE\n"
        "class Planner:\n"
        "    value = FEATURE_VALUE\n"
    ),
    "smart_buildings/baselines/mpc_policy.py": (
        "import numpy as np\n"
        "from smart_buildings.thermal.planner import Planner\n"
        "class MPCPolicy:\n"
        "    def __init__(self, metadata, action_spec, model=None, horizon=6):\n"
        "        self.model, self.horizon = model, horizon\n"
        "    def get_action(self, obs):\n"
        "        return {'continuous_action': np.asarray([obs[0] * self.model.gain + Planner.value + self.horizon], dtype=np.float32), 'discrete_action': np.asarray([1], dtype=np.int32)}\n"
    ),
}


def model_bytes(gain=3.):
    data = io.BytesIO()
    np.savez_compressed(data, gain=np.asarray(gain))
    return data.getvalue()


def prepare_project(root):
    for path, source in SOURCES.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    (root / "model.npz").write_bytes(model_bytes())


def real_policy_fixture():
    fields = [f"VAV_{zone}_zone_air_temperature_sensor" for zone in (1, 2)]
    fields += ["ahs_ahu_1_outside_air_temperature_sensor", "hod_sin_000", "hod_cos_000",
               "dow_sin_000", "dow_cos_000", "comfort_mode_now", "comfort_mode_soon", "num_occupants"]
    for zone in (1, 2):
        fields += [f"VAV_{zone}_zone_air_heating_temperature_setpoint_sensor",
                   f"VAV_{zone}_zone_air_cooling_temperature_setpoint_sensor"]
    ranges = {
        "ahu_1_supply_air_temperature_setpoint": (285., 305.),
        "ahu_1_supply_air_static_pressure_setpoint": (0., 2000.),
        "ahu_1_recirculation_percentage_command": (0., 1.),
        "supply_water_temperature_setpoint": (290., 360.),
        "differential_pressure_setpoint": (0., 20.),
        "supply_air_damper_percentage_command": (0., 1.),
        "reheat_valve_percentage_command": (0., 1.),
    }
    metadata = {
        "observation_field_names": fields, "n_continuous_action": 9, "n_discrete_action": 2,
        "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"]},
        "temp_indices": [0], "pressure_indices": [1, 4], "recirculation_indices": [2], "water_indices": [3],
        "zone_action_indices": {f"VAV_{zone}": {"supply_air_damper_percentage_command": 5 + 2 * (zone - 1),
                                                "reheat_valve_percentage_command": 6 + 2 * (zone - 1)}
                                for zone in (1, 2)},
        "observation_normalization_metadata": {"zone_air_temperature_sensor": {
            "sample_mean": 295., "sample_variance": 25., "sample_std": 5.}},
        "action_normalization_metadata": {name: {"min_native_value": low, "max_native_value": high,
                                                   "min_normalized_value": -1., "max_normalized_value": 1.}
                                            for name, (low, high) in ranges.items()},
        "comfort_temp_window": (294., 297.), "eco_temp_window": (288., 303.),
        "morning_start_hour": 6, "evening_start_hour": 19,
    }
    spec = {
        "continuous_action": SimpleNamespace(shape=(9,), minimum=-1., maximum=1.),
        "discrete_action": SimpleNamespace(shape=(2,), minimum=0, maximum=1),
    }
    obs = np.asarray([0.6, 0.8, 305., np.sin(8 * np.pi / 12), np.cos(8 * np.pi / 12),
                      0., 1., 1., 1., (20. - 125.) / 126., 294., 297., 294., 297.], dtype=np.float32)
    return metadata, spec, obs


class MPCExportTest(unittest.TestCase):
    def test_real_mpc_bundle_matches_live_actions_over_stateful_history(self):
        from smart_buildings.baselines.mpc_policy import MPCPolicy
        from smart_buildings.thermal.model import COMPONENT_FEATURES, THERMAL_FEATURES, ThermalModel
        root = Path(__file__).resolve().parents[1]
        thermal_coef = np.zeros(len(THERMAL_FEATURES) + 1)
        thermal_coef[0] = 0.01
        model = ThermalModel(np.zeros(len(THERMAL_FEATURES)), np.ones(len(THERMAL_FEATURES)), thermal_coef,
                             np.zeros(len(COMPONENT_FEATURES)), np.ones(len(COMPONENT_FEATURES)),
                             np.zeros((len(COMPONENT_FEATURES) + 1, 3)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            model.save(path)
            sources = {name: (root / name).read_text(encoding="utf-8") for name in MODULE_PATHS}
            source, _ = build_bundle(path.read_bytes(), sources, {"horizon": 2})
        namespace = {"__name__": "real_bundle_parity_test"}
        exec(compile(source, "standalone.py", "exec"), namespace)
        metadata, spec, obs = real_policy_fixture()
        live = MPCPolicy(metadata, spec, model=model, horizon=2)
        exported = namespace["TransferPolicy"](metadata, spec)
        for change in (0., 0.02, -0.01, 0.03):
            current = obs.copy()
            current[:2] += change
            expected, actual = live.get_action(current), exported.get_action(current)
            for name in ("continuous_action", "discrete_action"):
                np.testing.assert_array_equal(actual[name], expected[name])
        self.assertEqual(live.diagnostics["fallbacks"], 0)
        self.assertEqual(exported.diagnostics["fallbacks"], 0)

    def test_bundle_imports_use_private_namespace_and_embedded_weights(self):
        source, _ = build_bundle(model_bytes(), SOURCES, {"horizon": 2}, "candidate")
        namespace = {"__name__": "standalone_test"}
        exec(compile(source, "standalone.py", "exec"), namespace)
        policy = namespace["TransferPolicy"]({}, {})
        action = policy.get_action([1.])
        np.testing.assert_array_equal(action["continuous_action"], np.asarray([10.], dtype=np.float32))
        self.assertEqual(policy.name, "candidate")
        self.assertNotIn("kaggle_evaluation", source)
        package = sys.modules[namespace["_BUNDLE_NAMESPACE"]]
        self.assertEqual(package.thermal.features.FEATURE_VALUE, 5)

    def test_export_can_be_loaded_after_original_model_and_sources_are_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepare_project(root)
            export_mpc("model.npz", "output", {"horizon": 2}, project_root=root)
            for path in MODULE_PATHS:
                (root / path).unlink()
            (root / "model.npz").unlink()
            artifact = read_policy_artifact("output/policy.json", root)
            policy = instantiate_policy(artifact, {}, {}, root)
            np.testing.assert_array_equal(policy.get_action([1.])["continuous_action"], [10.])

    def test_notebook_runs_same_policy_and_has_separate_gateway(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepare_project(root)
            export_mpc("model.npz", "output", project_root=root)
            notebook = json.loads((root / "output/submission_notebook.ipynb").read_text(encoding="utf-8"))
            source = (root / "output/submission_policy.py").read_text(encoding="utf-8")
            self.assertEqual("".join(notebook["cells"][1]["source"]), source)
            gateway = "".join(notebook["cells"][2]["source"])
            self.assertIn("SmartBuildingsInferenceServer(MyPolicy).run()", gateway)
            artifact = json.loads((root / "output/policy.json").read_text())
            self.assertEqual(artifact["sha256"], hashlib.sha256(source.encode("utf-8")).hexdigest())

    def test_identical_export_is_reusable_but_changed_weights_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepare_project(root)
            first = export_mpc("model.npz", "output", project_root=root)
            self.assertEqual(first, export_mpc("model.npz", "output", project_root=root))
            (root / "model.npz").write_bytes(model_bytes(4.))
            with self.assertRaisesRegex(ValueError, "different export"):
                export_mpc("model.npz", "output", project_root=root)

    def test_modified_export_is_not_silently_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepare_project(root)
            export_mpc("model.npz", "output", project_root=root)
            (root / "output/submission_policy.py").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "export changed"):
                export_mpc("model.npz", "output", project_root=root)

    def test_invalid_model_fails_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepare_project(root)
            (root / "model.npz").write_bytes(b"not a model")
            with self.assertRaises(ValueError):
                export_mpc("model.npz", "output", project_root=root)
            self.assertFalse((root / "output").exists())

    def test_reserved_configuration_and_unsafe_policy_names_are_rejected(self):
        for config in ({"model_path": "unexpected"}, {"model": {}}, {"horizon": float("nan")}):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    build_bundle(model_bytes(), SOURCES, config)
        with self.assertRaises(ValueError):
            build_bundle(model_bytes(), SOURCES, name="../outside")


if __name__ == "__main__":
    unittest.main()

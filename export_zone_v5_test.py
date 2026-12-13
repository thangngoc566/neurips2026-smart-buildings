"""Portable source exports, dependency identity, and immutable output checks."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from export_zone_v5 import MODULE_PATHS, build_bundle, export_zone_policies


def sources():
    return {
        MODULE_PATHS[0]: "# The adapter dependency is embedded, never imported from the checkout.\n",
        MODULE_PATHS[1]: (
            "import numpy as np\n"
            "class ZoneDemandPolicy:\n"
            "    def __init__(self, building_meta_data, action_spec, gain=1.):\n"
            "        self.total = 0.\n        self.gain = gain\n"
            "    def get_action(self, obs):\n"
            "        self.total += float(obs[0]) * self.gain\n"
            "        return {'continuous_action': np.array([self.total], dtype=np.float32),\n"
            "                'discrete_action': np.array([1], dtype=np.int32)}\n"
        ),
        MODULE_PATHS[2]: (
            "from smart_buildings.baselines.zone_demand_policy import ZoneDemandPolicy\n"
            "class AdaptiveInversePolicy(ZoneDemandPolicy):\n"
            "    def get_action(self, obs):\n"
            "        action = super().get_action(obs)\n"
            "        action['continuous_action'] *= 2\n"
            "        return action\n"
        ),
    }


class ExportZoneTest(unittest.TestCase):
    def test_standalone_controllers_keep_independent_state_and_private_imports(self):
        inputs = sources()
        built = []
        for name, cls, paths in (("demand", "ZoneDemandPolicy", MODULE_PATHS[:2]),
                                 ("adaptive", "AdaptiveInversePolicy", MODULE_PATHS)):
            source, _ = build_bundle({p: inputs[p] for p in paths}, cls, {"gain": 0.5}, name)
            namespace = {"__name__": "_export_test"}
            exec(compile(source, "standalone.py", "exec"), namespace)
            built.append(namespace["TransferPolicy"]({}, {}))
            self.assertNotIn("inference_server", source)
        for step in range(1, 4):
            np.testing.assert_array_equal(built[0].get_action([1.])["continuous_action"], [step * 0.5])
            np.testing.assert_array_equal(built[1].get_action([1.])["continuous_action"], [step])

    def test_demand_identity_excludes_unrelated_adaptive_source(self):
        inputs = sources()
        selected = {p: inputs[p] for p in MODULE_PATHS[:2]}
        before = build_bundle(selected, "ZoneDemandPolicy", {}, "demand")
        inputs[MODULE_PATHS[2]] += "\n# New adaptive experiment\n"
        after = build_bundle({p: inputs[p] for p in MODULE_PATHS[:2]}, "ZoneDemandPolicy", {}, "demand")
        self.assertEqual(before, after)
        with self.assertRaises(ValueError):
            build_bundle(inputs, "ZoneDemandPolicy", {}, "demand")

    def test_export_reuse_is_immutable_and_notebook_controller_matches_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path, value in sources().items():
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(value, encoding="utf-8")
            paths = export_zone_policies(root)
            self.assertEqual(paths, export_zone_policies(root))
            for path in paths:
                notebook = json.loads(path.with_name("submission_notebook.ipynb").read_text(encoding="utf-8"))
                self.assertEqual("".join(notebook["cells"][1]["source"]),
                                 path.with_name("submission_policy.py").read_text(encoding="utf-8"))
                self.assertIn("SmartBuildingsInferenceServer", "".join(notebook["cells"][2]["source"]))
            paths[0].with_name("submission_policy.py").write_text("# changed\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                export_zone_policies(root)

    def test_rejects_missing_dependencies_and_nonportable_configuration(self):
        values = sources()
        with self.assertRaises(ValueError):
            build_bundle({}, "ZoneDemandPolicy", {}, "demand")
        for config in ({"action_spec": {}}, {"gain": float("nan")}, {"bad-key": 1}):
            with self.assertRaises(ValueError):
                build_bundle({p: values[p] for p in MODULE_PATHS[:2]}, "ZoneDemandPolicy", config, "demand")


if __name__ == "__main__":
    unittest.main()

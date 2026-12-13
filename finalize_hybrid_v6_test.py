import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from finalize_hybrid_v6 import build_notebook, paired_interval


class FinalizerTest(unittest.TestCase):
    def execute_hidden(self, geometry_available=True):
        source = ("class TransferPolicy:\n"
                  "    def __init__(self, meta, spec):\n"
                  "        self.use_geometry = True\n"
                  f"        self.diagnostics = {{'geometry_available': {geometry_available!r}}}\n"
                  "    def get_action(self, obs):\n"
                  "        return {'continuous_action': obs, 'discrete_action': obs}\n")
        notebook = build_notebook(source, "1" * 64, "hybrid_test")
        captured = {}

        class Policy:
            def __init__(self, metadata, action_spec):
                pass

        class Server:
            def __init__(self, policy_class):
                captured["policy"] = policy_class({}, None)

            def run(self, **kwargs):
                captured["kwargs"] = kwargs
                captured["action"] = captured["policy"].get_action(np.zeros(1))

        scope = {"sdk": SimpleNamespace(Policy=Policy, SmartBuildingsInferenceServer=Server),
                 "COMPETITION_ROOT": None}
        with patch.dict(os.environ, {"KAGGLE_IS_COMPETITION_RERUN": "1",
                                     "HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS": "48"}):
            for cell in notebook["cells"][2:]:
                exec(compile("".join(cell["source"]), "hybrid_cell", "exec"), scope)
            self.assertNotIn("HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS", os.environ)
        return captured, notebook

    def test_submission_routes_to_full_hidden_server(self):
        captured, notebook = self.execute_hidden()
        self.assertEqual(captured["kwargs"], {})
        self.assertIn("action", captured)
        self.assertEqual(notebook["metadata"]["selected_policy_source_sha256"], "1" * 64)

    def test_geometry_submission_cannot_silently_change_to_area_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "geometry"):
            self.execute_hidden(False)

    def test_interval_resamples_buildings(self):
        rows = []
        for building in ("b1", "b2"):
            for weather in ("a_1", "b_1", "c_1"):
                rows.extend([{"building": building, "weather": weather, "policy": "zone_v5_adaptive", "score": .02},
                             {"building": building, "weather": weather, "policy": "hybrid", "score": .018}])
        result = paired_interval(rows, "hybrid")
        self.assertEqual(result["buildings"], 2)
        np.testing.assert_allclose(result["building_cluster_bootstrap_95_percent"], [-.002, -.002])


if __name__ == "__main__":
    unittest.main()

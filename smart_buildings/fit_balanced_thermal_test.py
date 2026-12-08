"""Verify the weighted fit against the existing solver on replicated rows."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from smart_buildings.fit_balanced_thermal import fit_equal_building_ridge, verify_expansion
from smart_buildings.policy_artifact import file_hash
from smart_buildings.thermal.model import fit_ridge


class FitBalancedThermalTest(unittest.TestCase):
    def test_equal_building_weights_match_row_replication(self):
        features = np.array([[1., 1.], [2., 2.], [0., 2.], [2., 0.], [2., 1.], [3., 1.]])
        targets = np.array([2., 3., 0., 2., 1., 4.])
        groups = np.array(["small", "small", "large", "large", "large", "large"])
        alpha = 0.4
        weighted, report = fit_equal_building_ridge(features, targets, groups, alpha)

        repeats = [2, 2, 1, 1, 1, 1]
        size = sum(repeats)
        expected = fit_ridge(np.repeat(features, repeats, axis=0),
                             np.repeat(targets, repeats), alpha * size / len(targets))
        for actual, equivalent in zip(weighted, expected, strict=True):
            np.testing.assert_allclose(actual, equivalent, rtol=1e-12, atol=1e-12)
        for name, expected_count in (("small", 2), ("large", 4)):
            self.assertEqual(report[name]["zone_rows"], expected_count)
            self.assertAlmostEqual(report[name]["weighted_fraction"], 0.5)

    def test_expansion_reuses_identical_reference_episodes(self):
        previous = {"building": "a", "weather": "denver_1", "profile": "baseline",
                    "sha256": "previous_data", "metadata_sha256": "previous_metadata"}
        added = {**previous, "building": "b", "sha256": "added_data", "metadata_sha256": "added_metadata"}
        original = {"schema_version": 1, "split": "train", "profiles": ["baseline"],
                    "observation_delay_steps": 1, "steps": 288, "episodes": [previous]}
        expanded = {**original, "episodes": [previous, added]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(original), encoding="utf-8")
            verify_expansion(path, expanded, file_hash(path))
            changed = {**expanded, "episodes": [{**previous, "sha256": "changed"}, added]}
            with self.assertRaisesRegex(ValueError, "preserve every reference trajectory"):
                verify_expansion(path, changed, file_hash(path))


if __name__ == "__main__":
    unittest.main()

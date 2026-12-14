"""Tests for diagnostic conclusions, including non-identifiable flat traces."""

import unittest

import numpy as np

from smart_buildings.audit_alignment import alignment_report


class AlignmentReportTest(unittest.TestCase):
    def test_delayed_and_aligned_sensors_are_distinguished(self):
        before = np.array([[294.0, 295.0], [294.1, 295.2]])
        after = before + 0.1
        self.assertEqual(alignment_report(before, after, before)["result"],
                         "next_observation_matches_pre_step_physical_state")
        self.assertEqual(alignment_report(before, after, after)["result"],
                         "next_observation_matches_post_step_physical_state")

    def test_flat_trace_does_not_prove_alignment(self):
        flat = np.ones((3, 2)) * 294.0
        self.assertEqual(alignment_report(flat, flat, flat)["result"], "inconclusive")

    def test_inconsistent_sensor_is_inconclusive(self):
        before = np.ones((3, 2)) * 294.0
        after = before + 0.1
        report = alignment_report(before, after, after + 2.0)
        self.assertEqual(report["result"], "inconclusive")

    def test_nonfinite_diagnostic_is_rejected(self):
        with self.assertRaises(ValueError):
            alignment_report([[np.nan]], [[294.0]], [[294.0]])


if __name__ == "__main__":
    unittest.main()

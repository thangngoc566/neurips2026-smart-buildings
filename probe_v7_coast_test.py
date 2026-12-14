"""Alignment, causality and weighting tests for the offline V7 analysis."""
import unittest
import numpy as np

from probe_v7_coast import decision_origins, features, fit, metrics, select_windows


class CoastProbeTest(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((40, 3), dtype=int)
        self.a[:, -1] = 1  # water system is not an air handler
        self.people = np.zeros(41)

    def test_off_window_includes_pending_not_last_future_command(self):
        self.a[10, 0] = self.a[23, 1] = 1
        self.assertIn(12, select_windows(self.a, self.people, shutdown=True))
        self.a[22, 1] = 1
        self.assertNotIn(12, select_windows(self.a, self.people, shutdown=True))
        self.a[22, 1] = 0
        self.a[11, 1] = 1
        self.assertNotIn(12, select_windows(self.a, self.people))

    def test_decision_uses_previous_on_and_twelve_off(self):
        self.a[11, 0] = self.a[24, 0] = 1
        self.people[13:] = 1  # only occupancy at the forecast origin is used
        np.testing.assert_array_equal(decision_origins(self.a, self.people), [12])
        self.a[23, 1] = 1
        self.assertEqual(len(decision_origins(self.a, self.people)), 0)

    def test_decision_requires_revealed_label(self):
        self.a[26, 1] = 1
        np.testing.assert_array_equal(decision_origins(self.a, self.people), [27])
        self.a[27, 0] = 1
        self.assertEqual(len(decision_origins(self.a, self.people)), 0)

    def test_future_signals_do_not_change_predictors(self):
        rng = np.random.default_rng(17)
        signals = [rng.normal(size=s) for s in [(41, 3), 41, (41, 4)]]
        t = np.array([14])
        initial = features(*signals, t)
        for signal in signals:
            signal[15:] = np.nan
        np.testing.assert_array_equal(features(*signals, t), initial)

    def test_each_scenario_has_equal_influence(self):
        def row(b, value, n):
            return dict(building=b, weather="w", x=np.zeros((n, 2, 1)), y=np.full((n, 2), value),
                        errors={"m":np.full((n, 2), value)}, outside=np.zeros(n))
        rows = [row("a", 1., 10), row("a", 3., 2), row("b", 6., 1)]
        self.assertAlmostEqual(fit(rows, 1)[0], 4.)
        self.assertAlmostEqual(metrics(rows)["m"]["scenario_macro_mae_k"], 4.)


if __name__ == "__main__":
    unittest.main()

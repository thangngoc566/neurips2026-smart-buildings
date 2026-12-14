"""Constrained objective equivalence, physical invariants and isolated refits."""

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from smart_buildings.fit_balanced_thermal import fit_equal_building_ridge
from smart_buildings.fit_constrained_thermal import (
    BuildingStatistics, component_bounds, fit_statistics, invariants, linear_rmse, main, thermal_bounds,
)
from smart_buildings.thermal.model import COMPONENT_FEATURES, THERMAL_FEATURES, ThermalModel


def reference():
    rng = np.random.default_rng(4)
    return ThermalModel(np.zeros(16), np.ones(16), rng.normal(size=17),
                        np.zeros(15), np.ones(15), rng.normal(size=(16, 3)),
                        metadata={"alpha": 1., "dataset_manifest_sha256": "fixture"})


class FitConstrainedThermalTest(unittest.TestCase):
    def test_sufficient_statistics_match_full_weighted_ridge(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(130, 5))
        y = 2. + x @ np.array([1., -2., .5, .2, -.1]) + rng.normal(size=130) * .1
        groups = np.array(["small"] * 30 + ["large"] * 100)
        stats = BuildingStatistics(5)
        stats.add("small", x[:30], y[:30])
        stats.add("large", x[30:75], y[30:75])
        stats.add("large", x[75:], y[75:])
        actual, pooled, _ = fit_statistics(stats, .4, lambda _: (np.full(5, -np.inf), np.full(5, np.inf)))
        expected, _ = fit_equal_building_ridge(x, y, groups, .4)
        for first, second in zip(actual, expected):
            np.testing.assert_allclose(first, second, atol=1e-10, rtol=1e-10)
        predicted = actual[2][0] + ((x - actual[0]) / actual[1]) @ actual[2][1:]
        mse = np.mean([np.mean((predicted[groups == group] - y[groups == group]) ** 2)
                       for group in ("small", "large")])
        self.assertAlmostEqual(linear_rmse(pooled, actual)[0], np.sqrt(mse), places=10)
        self.assertEqual(pooled["shares"]["small"]["weighted_fraction"], .5)

    def test_constraints_are_solved_in_raw_feature_units(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(300, len(THERMAL_FEATURES))) * np.arange(1, 17)
        y = -4 * x[:, THERMAL_FEATURES.index("outside_minus_zone")] - x[:, 4]
        stats = BuildingStatistics(len(THERMAL_FEATURES))
        stats.add("building", x, y)
        parameters, _, _ = fit_statistics(stats, .1, lambda _: thermal_bounds())
        low, high = thermal_bounds()
        slopes = parameters[2][1:] / parameters[1]
        self.assertTrue(np.all(slopes >= low - 1e-9))
        self.assertTrue(np.all(slopes <= high + 1e-9))
        model = reference()
        constrained = ThermalModel(*parameters, model.component_mean, model.component_scale, model.component_coef)
        check = invariants(constrained)["thermal"]
        self.assertTrue(check["off_pair_nonexpansive"])
        self.assertTrue(check["air_water_exchange_nonnegative"])
        self.assertLessEqual(check["off_pair_spectral_radius"], 1 + 1e-8)

    def test_cost_solver_removes_negative_action_energy_slopes(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(300, len(COMPONENT_FEATURES)))
        y = rng.normal(size=(300, 3))
        y[:, 1] = -3 * x[:, COMPONENT_FEATURES.index("fan_power")] - x[:, COMPONENT_FEATURES.index("run_fraction")]
        y[:, 2] = -2 * x[:, COMPONENT_FEATURES.index("reheat_power")]
        stats = BuildingStatistics(15, 3)
        stats.add("building", x, y)
        parameters, _, _ = fit_statistics(stats, .1, component_bounds)
        prior = reference()
        model = ThermalModel(prior.thermal_mean, prior.thermal_scale, prior.thermal_coef, *parameters)
        self.assertTrue(invariants(model)["cost"]["energy_carbon_action_coefficients_nonnegative"])
        self.assertTrue(invariants(model)["cost"]["fan_monotonic"])

    def test_target_preserves_unmodified_reference_arrays(self):
        rng = np.random.default_rng(6)
        x, cx = rng.normal(size=(80, 16)), rng.normal(size=(30, 15))
        y, cy = rng.normal(size=80), rng.normal(size=(30, 3))
        prior = reference()
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            prior.save(root / "reference.npz")
            for target in ("cost", "thermal", "both"):
                output = root / target
                with (patch("smart_buildings.fit_constrained_thermal.project_path", side_effect=lambda p: Path(p).resolve()),
                      patch("smart_buildings.fit_constrained_thermal.load_dataset", return_value=(
                          {}, [{"building": "b1", "weather": "denver_1"}], "fixture")),
                      patch("smart_buildings.fit_constrained_thermal.episode_training_arrays", return_value=(x, y, cx, cy)),
                      contextlib.redirect_stdout(io.StringIO())):
                    main(["--dataset", str(root / "dataset"), "--reference-model", str(root / "reference.npz"),
                          "--output", str(output), "--target", target, "--diagnostics-samples", "10"])
                actual = ThermalModel.load(output / "model.npz")
                report = json.loads((output / "report.json").read_text())
                if target == "cost":
                    for field in ("thermal_mean", "thermal_scale", "thermal_coef"):
                        np.testing.assert_array_equal(getattr(actual, field), getattr(prior, field))
                elif target == "thermal":
                    for field in ("component_mean", "component_scale", "component_coef"):
                        np.testing.assert_array_equal(getattr(actual, field), getattr(prior, field))
                self.assertEqual(report["constrained_target"], target)
                self.assertEqual(report["diagnostics_sample_rows"], {"thermal": 10, "cost": 10})

    def test_rejects_nonfinite_data_invalid_bounds_and_solver_failure(self):
        stats = BuildingStatistics(2)
        with self.assertRaisesRegex(ValueError, "finite"):
            stats.add("bad", [[1., np.nan]], [1.])
        stats.add("good", [[1., 2.], [2., 0.], [0., 2.]], [1., 2., 3.])
        with self.assertRaisesRegex(ValueError, "bounds"):
            fit_statistics(stats, .1, lambda _: (np.ones(2), np.zeros(2)))
        with self.assertRaisesRegex(ValueError, "positive"):
            fit_statistics(stats, np.nan, lambda _: (np.zeros(2), np.ones(2)))
        failure = SimpleNamespace(success=False, message="iteration limit", x=np.zeros(2))
        with patch("smart_buildings.fit_constrained_thermal.lsq_linear", return_value=failure):
            with self.assertRaisesRegex(ValueError, "solver failed"):
                fit_statistics(stats, .1, lambda _: (np.zeros(2), np.ones(2)))


if __name__ == "__main__":
    unittest.main()

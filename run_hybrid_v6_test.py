"""Selection and immutable export regression checks; no thermal rollouts."""

import unittest
import numpy as np
from export_hybrid_v6 import build_hybrid_bundle
from run_hybrid_v6 import choose_validation, BASELINE
from smart_buildings.baselines.hybrid_energy_policy import HybridEnergyPolicy
from smart_buildings.baselines.zone_demand_policy_test import fixture


def row(name, building, score, fallbacks=0, geometry=True):
    return {"policy": name, "building": building, "weather": "denver_1", "score": score,
            "total_steps": 8640, "policy_diagnostics": {"fallbacks": fallbacks, "geometry_available": geometry},
            "policy_latency_ms": {"mean": 5.}, "telemetry": {}}


class HybridRoundTest(unittest.TestCase):
    def test_diagnostic_teamv2_is_not_automatically_promoted(self):
        rows = [row(BASELINE, "b1", .02), row("team_v2_ngot_f933c94", "b1", .001)]
        self.assertEqual(choose_validation(rows)["selected_policy"], BASELINE)

    def test_paired_score_and_regression_gate(self):
        rows = [row(BASELINE, "b1", .02), row(BASELINE, "b2", .02),
                row("hybrid_v6_energy", "b1", .001), row("hybrid_v6_energy", "b2", .024)]
        self.assertEqual(choose_validation(rows)["selected_policy"], BASELINE)
        rows[-1]["score"] = .019
        self.assertEqual(choose_validation(rows)["selected_policy"], "hybrid_v6_energy")

    def test_fallback_or_unavailable_geometry_blocks_selection(self):
        for issue in ("fallback", "geometry"):
            rows = [row(BASELINE, "b1", .02), row("hybrid_v6_geometry", "b1", .01,
                        fallbacks=int(issue == "fallback"), geometry=issue != "geometry")]
            self.assertEqual(choose_validation(rows)["selected_policy"], BASELINE)

    def test_incomplete_or_short_results_cannot_select(self):
        for issue in ("missing", "short"):
            rows = [row(BASELINE, "b1", .02), row(BASELINE, "b2", .02),
                    row("hybrid_v6_energy", "b1", .01)]
            if issue == "short":
                rows.append(row("hybrid_v6_energy", "b2", .01))
                rows[-1]["total_steps"] = 864
            with self.assertRaises(ValueError):
                choose_validation(rows)

    def test_frozen_and_live_actions_match_for_both_variants(self):
        for geometry in (False, True):
            source, _ = build_hybrid_bundle({"use_geometry": geometry}, "test_hybrid")
            scope = {"__name__": "_test_frozen_hybrid"}
            exec(compile(source, "frozen.py", "exec"), scope)
            meta, spec, obs = fixture(ahus=2, temperature=[292., 299., 294., 298.])
            meta["zone_areas_m2"] = {f"VAV_{i + 1}": float(60 + i * 40) for i in range(4)}
            live = HybridEnergyPolicy(meta, spec, use_geometry=geometry)
            frozen = scope["TransferPolicy"](meta, spec)
            for _ in range(16):
                a, b = live.get_action(obs), frozen.get_action(obs)
                for key in a:
                    np.testing.assert_array_equal(a[key], b[key])


if __name__ == "__main__":
    unittest.main()

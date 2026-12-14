"""Fast checks using the exact local snapshots and no new simulation episodes."""
import unittest
import numpy as np

import run_hybrid_v6 as h
import run_v7_research as study
from export_v7_research import prepare, coast_policy, online_policy
from smart_buildings.baselines.zone_demand_policy_test import fixture
from smart_buildings.policy_artifact import instantiate_policy, read_policy_artifact


class V7Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, thermal = prepare()
        cls.thermal = read_policy_artifact(thermal)
        cls.coast = read_policy_artifact(coast_policy())
        cls.online = read_policy_artifact(online_policy())

    def test_mixed_rooms_actions(self):
        for artifact in (self.thermal, self.coast, self.online):
            for outside in (248., 288., 309.):
                meta, spec, obs = fixture(ahus=9, temperature=np.tile([292., 301.], 9),
                                          outside=outside, water_temperature=314.)
                policy = instantiate_policy(artifact, meta, spec)
                for _ in range(4):
                    act = policy.get_action(obs)
                    for k, values in act.items():
                        self.assertEqual(values.shape, spec[k].shape)
                        self.assertTrue(np.all(np.isfinite(values)))
                        self.assertTrue(np.all((values >= spec[k].minimum) & (values <= spec[k].maximum)))
                self.assertFalse(getattr(policy, "diagnostics", {}).get("fallbacks"))

    def test_thermal_restores_error_history_and_resets(self):
        m, s, obs = fixture(ahus=1, temperature=[299., 299.], outside=305.)
        p = instantiate_policy(self.thermal, m, s)
        for _ in range(4):
            p.get_action(obs)
        saved = p.get_state()
        expected = p.get_action(obs)
        p.reset()
        np.testing.assert_allclose(p._err_k, .05)
        p.set_state(saved)
        np.testing.assert_array_equal(p._err_k, saved["err_k"])
        actual = p.get_action(obs)
        for key in expected:
            np.testing.assert_array_equal(expected[key], actual[key])

    def test_cooling_flow_feasible(self):
        m, s, _ = fixture(ahus=1)
        p = instantiate_policy(self.thermal, m, s)
        for n in (1, 4, 64):
            one = np.ones(n)
            for outside in (268., 291., 308.):
                t = np.linspace(299., 304., n)
                sat, pa, mix, d, c, ts = p._optimize_cool_ahu(
                    t, t, 294*one, 297*one, 2*one, 1500*one, 700*one, 2200*one,
                    0*one, 296.9*one, one > 0, outside, 1000.)
                self.assertTrue(200 <= pa <= 1000 and 0 <= mix <= .7 and 285 <= sat <= 305)
                self.assertTrue(np.all((d >= .1) & (d <= 1)))
                self.assertLessEqual(sum(c) / 1207.2, 20.000001)
                self.assertAlmostEqual(ts, min(sat, mix * np.average(t, weights=c) + (1-mix) * outside))

    def test_rls_only_updates_after_label_and_preserves_state(self):
        m, s, obs = fixture(ahus=1, temperature=[292., 299.])
        p = instantiate_policy(self.online, m, s)
        p.get_action(obs)
        p.get_action(obs)
        self.assertIsNotNone(p._rls_x)
        np.testing.assert_array_equal(p._rls_theta, 0.)
        p.get_action(obs)
        self.assertTrue(np.any(p._rls_theta))
        saved = p.get_state()
        expected = p.get_action(obs)
        p.reset()
        self.assertIsNone(p._rls_x)
        p.set_state(saved)
        actual = p.get_action(obs)
        for key in expected:
            np.testing.assert_array_equal(expected[key], actual[key])

    def test_coast_opening_and_close(self):
        for hour, occ, active in ((5+55/60, 0, True), (6, 0, True), (18+55/60, 10, False),
                                  (19, 10, False), (2, 0, False)):
            m, s, obs = fixture(ahus=1, temperature=292., hour=hour, occupancy=occ)
            p = instantiate_policy(self.coast, m, s)
            self.assertEqual(bool(p.get_action(obs)["discrete_action"][0]), active)
            self.assertEqual(p.diagnostics["fallbacks"], 0)

    def test_old_job_is_never_rebound_permanently(self):
        job = h.JOB
        with study.study_settings():
            self.assertNotEqual(job, h.JOB)
            self.assertEqual(h.SMOKE_CASES, 4)
        self.assertEqual(job, h.JOB)

    def test_mismatch_rejected_before_ranking(self):
        run = {"split": "train", "steps": 864, "manifest_sha256": "a", "scenario_hashes": {}}
        with self.assertRaisesRegex(ValueError, "scenario_hashes"):
            study.compare((run, []), ({**run, "scenario_hashes": {"other": "b"}}, []))

    def test_shortlist(self):
        for score, included in ((.012, True), (.016, False), (.022, False)):
            table = {study.BASE: .020, study.TEAM: .014, study.THERMAL: .013, study.COAST: score,
                     study.ONLINE: score}
            picked = study.shortlist({"ranking": [{"policy": k, "score": v} for k, v in table.items()]})
            self.assertEqual(study.COAST in picked, included)
            self.assertEqual(study.ONLINE in picked, score <= .020)
            self.assertEqual(picked[:2], [study.TEAM, study.THERMAL])

    def test_report_paired_across_reordered_results(self):
        cases = [dict(building=f"b{i}", weather=f"city{j}_7") for i in range(3) for j in range(5)]
        run = dict(split="validation", steps=8640, manifest_sha256="same", scenarios=cases,
                   scenario_hashes={}, source_fingerprint="same", environment_identity={})

        def rows(name, score):
            penalties = {"comfort_regret": 0., "energy_cost": score * 8640, "carbon_emission": 0.}
            return [dict(**sc, policy=name, score=score, total_reward=-8640*score, total_steps=8640,
                         policy_latency_ms={"max": 1.}, telemetry={"reward_components": {
                         "weighted_samples": 8640, "weighted_penalty_totals": penalties}}) for sc in cases]

        report = study.compare((run, rows(study.BASE, .03)), (run, rows(study.TEAM, .02)[::-1]),
                               (run, rows(study.ONLINE, .01)))
        self.assertEqual(report["ranking"][0]["scenarios_better"], 15)
        self.assertIn("-0.01000000", study.validation_notes(report))
        self.assertEqual(report["details"][study.ONLINE]["vs_team"]["paired"]["wins"], 15)

    def test_prequential_prediction_cannot_use_current_label(self):
        from probe_v7_residual import prequential
        x = np.ones((4, 2, 7))
        y = np.zeros((4, 2))
        y[2, 0] = 1.
        residual = prequential(x, y, .999)
        np.testing.assert_array_equal(residual[:3], y[:3])
        self.assertLess(residual[3, 0], 0.)
        np.testing.assert_array_equal(residual[:, 1], 0.)


if __name__ == "__main__":
    unittest.main()

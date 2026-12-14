"""Regression tests for delayed feedback, actuator integration, and packaged V8-C."""
from contextlib import ExitStack
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from verify_gnn_separate_submission import fixture, h, loaded, np, torch, validate_action
from package_gnn_v8c import BASE_SHA, DIST, NOTEBOOK, V6_NOTEBOOK, WEIGHTS, digest, policy_source
from smart_buildings.ml.lagged_temperature import LaggedTemperature


def source(path):
    return "".join(h.read(path)["cells"][2]["source"])


class LagTest(unittest.TestCase):
    def test_beta_uses_previous_signed_error(self):
        r = LaggedTemperature(SimpleNamespace(n_zones=2))
        r.raw = np.array([290., 300.])
        r.previous = np.tile(r.raw, (3, 1))
        r._settle(r.raw + [.2, .2])
        np.testing.assert_array_equal(r.beta, 0.)
        r._settle(r.raw + [.1, -.1])
        expected = 2 * .2 * .1 / (.999 + 2 * .2**2)
        np.testing.assert_allclose(r.beta, [expected, -expected])
        self.assertEqual(r.updates, 1)

    def test_gate_is_local_and_uses_already_settled_errors(self):
        thermal = SimpleNamespace(n_zones=2, confidence=lambda: 1.,
                                  predict_next_temp=lambda *args: np.array([291., 291.]))
        a = SimpleNamespace(_t_mass_obs=None, _prev2_oat_k=None, _prev1_c_air=None,
                            _prev1_t_sup=None, _prev1_reh_w=None, _prev1_cmode=False)
        r = LaggedTemperature(thermal)
        obs = np.array([290., 290.])
        base = obs.copy()
        base[0] = 288.
        np.testing.assert_array_equal(r.refine(a, obs, base), base)
        # Candidate was better in room zero only. Even a 3 K disagreement
        # cannot change the actuator estimate by more than 0.10 K.
        np.testing.assert_allclose(r.refine(a, obs, base), [288.1, 290.])
        self.assertEqual(r.corrected_rooms, 1)
        self.assertEqual(r.max_delta, .10)
        r.raw[0] = np.nan
        np.testing.assert_array_equal(r.refine(a, obs, base), base)
        self.assertTrue(np.isfinite(r.beta).all())
        self.assertEqual(r.invalid, 1)


class NotebookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {"SB_GNN_V6_WEIGHTS_ROOT": str(WEIGHTS.parent)}))
        cls.v6 = stack.enter_context(loaded(source(V6_NOTEBOOK), "_v6_test"))
        cls.v8 = stack.enter_context(loaded(source(NOTEBOOK), "_v8_test"))

    def test_release_matches_source_and_checkpoint(self):
        info = h.read(DIST / "release.json")
        self.assertEqual(digest(V6_NOTEBOOK.read_bytes()), BASE_SHA)
        self.assertEqual(digest(NOTEBOOK.read_bytes()), info["notebook_sha256"])
        self.assertEqual(digest(WEIGHTS.read_bytes()), info["checkpoint_sha256"])
        self.assertEqual(source(NOTEBOOK), policy_source(source(V6_NOTEBOOK)))
        self.assertEqual(digest(source(NOTEBOOK).encode()), info["policy_source_sha256"])
        self.assertNotIn("_EMBEDDED_WEIGHTS_B85", source(NOTEBOOK))

    def test_shadow_matches_v6_and_forecast_timing(self):
        for ahus in (1, 9):
            meta, spec, obs = fixture(ahus=ahus, temperature=np.tile([292., 299.], ahus))
            old = self.v6.TransferPolicy(meta, spec)
            shadow = self.v8.TransferPolicy(meta, spec, feedback=False)
            rls = shadow.augmenter.rls
            for i in range(72):
                obs[shadow.actuator.zone_obs_idx] += .03 * np.cos(i / 3)
                obs[8:8+ahus] = 286. + 16. * np.sin(i / 4)
                obs[4] = float(8 <= i < 56)
                obs[6] = 12. if 10 <= i < 45 else 0.
                actual = shadow.get_action(obs)
                expected = old.get_action(obs)
                for key in expected:
                    np.testing.assert_array_equal(actual[key], expected[key])
                if i >= 2:
                    np.testing.assert_allclose(shadow.refiner.last_error, rls.last_pred_err_k,
                                               atol=1e-11, rtol=0.)
            self.assertEqual(shadow.refiner.corrected_steps, 0)
            self.assertEqual(shadow.refiner.updates, 69)
            self.assertTrue(np.any(shadow.refiner.beta != 0.))
            np.testing.assert_array_equal(rls.theta, old.augmenter.rls.theta)

    def test_active_feedback_flows_to_commands_and_resets(self):
        meta, spec, obs = fixture(ahus=1, temperature=[292., 299.])
        p = self.v8.TransferPolicy(meta, spec)
        shadow = self.v8.TransferPolicy(meta, spec, feedback=False)
        nets = (p.model, p.augmenter.weather.model)
        state = [[x.clone() for x in net.parameters()] for net in nets]
        different = 0
        for i in range(96):
            obs[6] = 0. if i==0 else 12.
            obs[8] = 285. + 10*np.cos(i/5)
            obs[-4] = .8 + .2*np.sin(i)
            a = p.get_action(obs)
            b = shadow.get_action(obs)
            validate_action(a, spec)
            if i <= 9:
                np.testing.assert_array_equal(p.refiner.applied, 0.)
            if i >= 2:
                np.testing.assert_allclose(p.refiner.last_error, p.augmenter.rls.last_pred_err_k,
                                           atol=1e-11, rtol=0.)
            different += int(any(not np.array_equal(a[k], b[k]) for k in a))
        self.assertGreater(different, 0)
        self.assertGreater(p.diagnostics["feedback_steps"], 0)
        self.assertLessEqual(p.diagnostics["max_feedback_k"], .10)
        self.assertEqual(p.diagnostics["beta_updates"], 93)
        self.assertEqual(p.diagnostics["rls_updates"], 94)
        self.assertEqual(p.diagnostics["invalid_forecasts"], 0)
        for net, original in zip(nets, state):
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(net.parameters(),original)))
        p.reset()
        self.assertEqual(p.diagnostics["beta_updates"], 0)
        self.assertEqual(p.diagnostics["rls_updates"], 0)
        self.assertIsNone(p.refiner.raw)
        np.testing.assert_array_equal(p.refiner.beta, 0.)
        np.testing.assert_array_equal(p.refiner.P, 2.)
        fresh = self.v8.TransferPolicy(meta, spec)
        for _ in range(16):
            left, right = p.get_action(obs), fresh.get_action(obs)
            for key in left:
                np.testing.assert_array_equal(left[key], right[key])

    def test_zero_strategic_command_path(self):
        meta, spec, obs = fixture(ahus=1)
        p = self.v8.TransferPolicy(meta, spec)
        for i in range(25):
            obs[8] = 260.+i
            p.augmenter.extract(obs, p.actuator)
            validate_action(p.actuator.get_action(obs, None, None), spec)
            if i >= 2:
                np.testing.assert_allclose(p.refiner.last_error, p.augmenter.rls.last_pred_err_k,
                                           atol=1e-11, rtol=0.)
        self.assertEqual(p.refiner.updates, 22)


if __name__ == "__main__":
    unittest.main()

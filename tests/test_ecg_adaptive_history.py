import unittest
import numpy as np

import ecg_model as model
import ecg_adaptive_history as adaptive
from ecg_revision_mechanism import global_envelope
from ecg_reference import full_history


class AdaptiveHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.T = 425
        cls.D = 3
        rng = np.random.default_rng(20261004)
        cls.x = rng.uniform(-0.6, 1.6, (cls.T, cls.D))
        cls.x[130:215, 0] = 27.0
        cls.x[215:310, 1] = -27.0
        cls.x[310:, 2] = 28.0
        cls.head = np.array([2.0, -1.0, 0.5, 1.7, -0.9, 0.6, 2.2, -0.8, 0.4])
        cls.common = np.sin(np.arange(cls.T) / 17.0) * 0.1
        cls.fit = adaptive.pruned_bank(0.6, 8, cls.T - 1)
        cls.ref = full_history(cls.x, 0.6, 2.0, 0.05)

    def run_policy(self, policy, slots):
        return adaptive.solve(
            self.x,
            self.head,
            0.13,
            self.common,
            fit=self.fit,
            slots=slots,
            policy=policy,
            capture_diagnostics=True,
        )

    def test_conservative_promotion_seed_dominates_old_exact_trace(self):
        rho = self.fit["rho"]
        rng = np.random.default_rng(10)
        for n in (8, 9, 129, 310, 424):
            m = max(n - adaptive.W, 0)
            u = rng.normal(size=m)
            e = np.abs(rng.normal(size=m))
            mu = max(np.max(np.abs(u), initial=0.0), 1e-9)
            me = max(np.max(e, initial=0.0), 1e-9)
            for rate in rho:
                exact_u = sum(abs(u[t]) * rate ** (m - 1 - t) for t in range(m))
                exact_e = sum(e[t] * rate ** (m - 1 - t) for t in range(m))
                geometric = (1.0 - rate**m) / (1.0 - rate) if rate < 1.0 else m
                self.assertLessEqual(exact_u, mu * geometric + 1e-9)
                self.assertLessEqual(exact_e, me * geometric + 1e-9)

    def test_stream_bounds_survive_allocation_changes_and_resets(self):
        quiet = adaptive.solve(
            np.zeros((24, self.D)), self.head, 0.13, np.zeros(24), fit=self.fit, slots=1, policy="reactive"
        )
        self.assertEqual(quiet["stats"]["uncertain_spikes"], 0)
        self.assertEqual(quiet["stats"]["promotions"], 0)
        self.assertEqual(quiet["stats"]["slot_occupancy_peak"], 0)
        got = self.run_policy("reactive", 1)
        self.assertGreater(got["stats"]["promotions"], 0)
        self.assertGreater(got["stats"]["demotions"], 0)
        self.assertGreater(got["stats"]["fine_updates"], 100)
        ref = self.ref
        # Candidate nominal path is independent of allocation and matches the
        # full signed SOE trajectory from the established implementation.
        signed = model._plain(
            self.x,
            *model.coefficients(0.6, 2.0, 0.05),
            model.discrete_kernel(np.arange(1, 9), 0.6),
            self.fit["weights"],
            self.fit["rho"],
            1.0,
        )
        np.testing.assert_array_equal(got["spikes"], signed[0])
        signed_error = np.abs(signed[2] - ref["pre"])
        self.assertTrue(np.all(signed_error <= got["error_pre"] + 2e-10))
        np.testing.assert_array_equal(got["spikes"][got["certified"]], ref["spikes"][got["certified"]])
        reference_logit = 0.13 + self.common + model.readout_features(ref["spikes"]) @ self.head
        self.assertTrue(np.all(got["logit_lower"] <= reference_logit + 2e-10))
        self.assertTrue(np.all(reference_logit <= got["logit_upper"] + 2e-10))
        self.assertGreater(np.count_nonzero(~got["certified"]), 0)

    def test_reactive_refines_first_coarse_unknown_before_reset_commit(self):
        x = np.random.default_rng(20).uniform(-0.7, 1.6, (40, 1))
        head = np.ones(3)
        common = np.zeros(len(x))
        fit = adaptive.pruned_bank(0.6, 8, 199)
        coarse = adaptive.solve(
            x, head, 0.0, common, fit=fit, slots=0, policy="uniform", capture_diagnostics=True
        )
        fine = adaptive.solve(
            x, head, 0.0, common, fit=fit, slots=1, policy="reactive", capture_diagnostics=True
        )
        first = int(np.flatnonzero(~coarse["certified"][:, 0])[0])
        self.assertEqual(first, 25)
        self.assertTrue(np.all(coarse["certified"][:first, 0]))
        self.assertTrue(fine["certified"][first, 0])
        self.assertLess(fine["error_pre"][first, 0], coarse["error_pre"][first, 0])
        self.assertEqual(fine["stats"]["promotions"], 1)
        self.assertEqual(fine["schema"], adaptive.SCHEMA)
        reference = full_history(x, 0.6, 2.0, 0.05)
        np.testing.assert_array_equal(
            fine["spikes"][fine["certified"]], reference["spikes"][fine["certified"]]
        )

    def test_uniform_and_full_fine_share_nominal_with_existing_solvers(self):
        uniform = self.run_policy("uniform", 0)
        fine = self.run_policy("full_fine", self.D)
        old = model.certified_soe(self.x, self.head, 0.13, self.common, rank=8, horizon=self.T - 1)
        q, eta = model.coefficients(0.6, 2.0, 0.05)
        decay = np.exp(-2.0 / model.TAUS)
        coarse = global_envelope(
            self.x,
            q,
            eta,
            model.discrete_kernel(np.arange(1, 9), 0.6),
            self.fit["weights"],
            self.fit["rho"],
            self.fit["epsilon"],
            1.0,
            decay,
            self.head,
            0.13,
            self.common,
            0.6,
        )
        np.testing.assert_array_equal(uniform["spikes"], fine["spikes"])
        np.testing.assert_array_equal(fine["spikes"], old["spikes"])
        np.testing.assert_array_equal(uniform["certified"], coarse[4].astype(bool))
        np.testing.assert_allclose(uniform["error_pre"], coarse[3], rtol=0, atol=2e-12)
        np.testing.assert_allclose(fine["logit"], old["logit"], rtol=0, atol=2e-12)
        self.assertTrue(np.all(fine["error_pre"] <= uniform["error_pre"] + 1e-10))
        self.assertEqual(uniform["stats"]["fine_updates"], 0)
        self.assertEqual(fine["stats"]["fine_updates"], self.T * self.D)
        K = len(self.fit["weights"])
        M = len(model.TAUS)
        expected_uniform = 8 * (K * self.D + adaptive.W * self.D + 2 * self.D + 3 * self.D * M)
        self.assertEqual(uniform["state_bytes"], expected_uniform)

    def test_fused_pruned_three_trace_matches_established_certificate(self):
        fused = adaptive.fused_pruned_three_trace(
            self.x, self.head, 0.13, self.common, fit=self.fit, probability_threshold=0.47
        )
        old = model.certified_soe(self.x, self.head, 0.13, self.common, rank=8, horizon=self.T - 1)
        np.testing.assert_array_equal(fused["spikes"], old["spikes"])
        for key in ("logit", "logit_lower", "logit_upper"):
            np.testing.assert_allclose(fused[key], old[key], rtol=0, atol=2e-12)
        from scipy.special import expit
        from ecg_metrics import causal_alarm

        expected_l, _, _ = causal_alarm(expit(old["logit_lower"]), threshold=0.47)
        expected_u, _, _ = causal_alarm(expit(old["logit_upper"]), threshold=0.47)
        np.testing.assert_array_equal(fused["alarm_certified"], (expected_l >= 0.47) | (expected_u < 0.47))
        expected_state = 8 * (
            3 * (len(self.fit["weights"]) + adaptive.W) * self.D + 3 * self.D * len(model.TAUS)
        )
        self.assertEqual(fused["state_bytes"], expected_state)
        self.assertNotIn("error_pre", fused)


if __name__ == "__main__":
    unittest.main()

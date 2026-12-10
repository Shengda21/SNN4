import unittest
import numpy as np
from ecg_revision_mechanism import spans, policy_counts, global_envelope, model


class MechanismTests(unittest.TestCase):
    def test_budget_state_formula_matches_existing_solver(self):
        # Source formula and public implementation count the identical objects.
        for rank in (24, 32, 64):
            result = model.certified_soe(
                np.zeros((2, 64)), np.zeros(192), 0.0, np.zeros(2), rank=rank, horizon=8
            )
            self.assertEqual(result["state_bytes"] + result["kernel_bytes"] + 96, 1552 * rank + 17144)

    def test_history_gate_and_mask(self):
        # Later individually known spikes cannot restore a lost full prefix.
        final = np.array([1, 0, 1, 1, 0], bool)
        prefix = np.array([2, 1, 1, 1, 0])
        scoring = np.array([0, 1, 1, 1, 1], bool)
        got = policy_counts(final, prefix, scoring, 2)
        self.assertEqual(got["prefix_certified_frames"], 0)
        self.assertEqual(got["added_certified_frames"], 2)
        self.assertEqual(got["scored_frames"], 4)
        self.assertEqual(got["unresolved_frames"], 2)

    def test_maximal_spans_preserve_unscored_grid(self):
        starts, ends = spans([0, 1, 1, 0, 1, 1, 1])
        self.assertEqual(starts.tolist(), [1, 4])
        self.assertEqual(ends.tolist(), [3, 7])
        self.assertEqual(spans([])[0].tolist(), [])

    def test_global_bound_with_ambiguous_reset_and_true_kernel(self):
        x = np.random.default_rng(81).uniform(-0.1, 0.9, (160, 2))
        alpha = 0.6
        theta = 1.0
        q, eta = model.coefficients(alpha, 2.0, 0.05)
        fit = model.bank(alpha, 8, 160, 8, True)
        k = model.discrete_kernel(np.arange(1, 9), alpha)
        head = np.array([1.0, -1.0, 0.2, -0.1, 0.7, 0.1])
        decay = np.exp(-2.0 / model.TAUS)
        common = np.zeros(len(x))
        gs, pre, post, B, cert, zlo, zhi, logit = global_envelope(
            x, q, eta, k, fit["weights"], fit["rho"], fit["epsilon"], theta, decay, head, 0.0, common, alpha
        )
        nominal = model._plain(x, q, eta, k, fit["weights"], fit["rho"], theta)
        np.testing.assert_array_equal(gs, nominal[0])
        np.testing.assert_allclose(pre, nominal[2], atol=2e-14, rtol=0)
        np.testing.assert_allclose(logit, model.readout_features(gs) @ head, atol=2e-14, rtol=0)
        true_pre = np.zeros_like(x)
        true_post = np.zeros_like(x)
        true_spikes = np.zeros_like(gs)
        fullk = model.discrete_kernel(np.arange(1, len(x)), alpha)
        for n in range(len(x)):
            v = eta * x[n] + (q * (fullk[:n] @ true_post[n - 1 :: -1]) if n else 0.0)
            s = v >= theta
            true_pre[n] = v
            true_post[n] = v - theta * s
            true_spikes[n] = s
        self.assertTrue(np.any(cert == 0))
        self.assertTrue(np.all(np.abs(true_pre - pre) <= B + 1e-11))
        E = B + theta * (cert == 0)
        self.assertTrue(np.all(np.abs(true_post - post) <= E + 1e-11))
        z = model.readout_features(true_spikes) @ head
        self.assertTrue(np.all(z >= zlo - 1e-11))
        self.assertTrue(np.all(z <= zhi + 1e-11))


if __name__ == "__main__":
    unittest.main()

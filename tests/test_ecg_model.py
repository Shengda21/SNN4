import unittest
import numpy as np
from ecg_model import soe, certified_soe, readout_features, coefficients, TAUS
from ecg_reference import full_history
from baselines import run_soe


class ECGModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = np.random.default_rng(2).uniform(-0.7, 1.5, (768, 3))
        cls.x[600:620, 0] = 30.0
        cls.x[650:670, 1] = -30.0
        cls.head = np.array([1.0, -2.0, 0.5, -0.2, 0.8, -1.0, 0.4, 0.5, -0.8])
        cls.bias = 0.13
        cls.common = np.sin(np.arange(768) / 19) * 0.2
        cls.reference = full_history(cls.x, 0.6, 2.0, 0.05)
        cls.results = {
            rank: certified_soe(cls.x, cls.head, cls.bias, cls.common, rank=rank, horizon=767)
            for rank in (4, 8)
        }

    def test_compiled_plain_matches_established_soe_with_same_fit_horizon(self):
        x = np.random.default_rng(73).uniform(-0.6, 1.5, (257, 4))
        for alpha in (0.3, 0.6, 0.9):
            for recent in (0, 8):
                got = soe(x, alpha=alpha, rank=16, h=2.0, leak=0.05, recent=recent, horizon=len(x) - 1)
                old = run_soe(x, alpha, 2.0, 0.05, 1.0, 16, exact_recent=recent)
                np.testing.assert_array_equal(got["spikes"], old["spikes"])
                np.testing.assert_allclose(got["pre"], old["pre"], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(got["post"], old["post"], rtol=1e-12, atol=1e-12)

    def test_unconditional_envelopes_persist_after_true_spike_disagreements(self):
        got = self.results[4]
        ref = self.reference
        differences = got["spikes"] != ref["spikes"]
        self.assertGreater(np.count_nonzero(differences), 10)
        first = int(np.flatnonzero(np.any(differences, axis=1))[0])
        self.assertLess(first, len(self.x) - 100)
        for rank, got in self.results.items():
            pre_error = np.abs(got["pre"] - ref["pre"])
            post_ledger = got["error_pre"] + (~got["certified"]).astype(float)
            self.assertTrue(np.all(pre_error <= got["error_pre"] + 1e-10), rank)
            self.assertTrue(np.all(np.abs(got["post"] - ref["post"]) <= post_ledger + 1e-10), rank)
            self.assertGreater(np.count_nonzero(~got["certified"][first:]), 100)
            np.testing.assert_array_equal(got["spikes"][got["certified"]], ref["spikes"][got["certified"]])

    def test_individual_events_recertify_without_restoring_prefix(self):
        got = self.results[8]
        resumed = 0
        for j in range(self.x.shape[1]):
            unknown = np.flatnonzero(~got["certified"][:, j])
            self.assertGreater(len(unknown), 0)
            resumed += np.count_nonzero(got["certified"][unknown[0] + 1 :, j])
        self.assertGreater(resumed, 20)
        self.assertTrue(np.all(np.diff(got["prefix_count"]) <= 0))
        self.assertEqual(got["prefix_count"][-1], 0)
        self.assertGreater(np.count_nonzero(got["certified"][600:670]), 0)

    def test_signed_readout_encloses_full_history_and_candidate_features(self):
        reference_phi = readout_features(self.reference["spikes"])
        reference_z = self.bias + self.common + reference_phi @ self.head
        for rank, got in self.results.items():
            candidate_phi = readout_features(got["spikes"])
            candidate_z = self.bias + self.common + candidate_phi @ self.head
            np.testing.assert_allclose(got["logit"], candidate_z, atol=2e-12, rtol=2e-12)
            self.assertTrue(np.all(got["logit_lower"] <= reference_z + 2e-12), rank)
            self.assertTrue(np.all(reference_z <= got["logit_upper"] + 2e-12), rank)
            self.assertTrue(np.all(got["logit_lower"] <= candidate_z + 2e-12), rank)
            self.assertTrue(np.all(candidate_z <= got["logit_upper"] + 2e-12), rank)
            for threshold in (-4.0, 0.0, 4.0):
                decided = (got["logit_lower"] >= threshold) | (got["logit_upper"] < threshold)
                self.assertGreater(np.count_nonzero(decided), 0)
                np.testing.assert_array_equal(
                    candidate_z[decided] >= threshold, reference_z[decided] >= threshold
                )

    def test_affine_standardization_fold_uses_same_feature_order(self):
        rng = np.random.default_rng(65)
        mean = rng.normal(size=9)
        scale = rng.uniform(0.2, 2.0, 9)
        raw_weights = rng.normal(size=9)
        raw_bias = -0.27
        folded = raw_weights / scale
        bias = raw_bias - np.dot(folded, mean)
        got = certified_soe(self.x, folded, bias, self.common, rank=8, horizon=767)
        phi = readout_features(got["spikes"])
        original = (phi - mean) / scale @ raw_weights + raw_bias + self.common
        np.testing.assert_allclose(got["logit"], original, rtol=2e-12, atol=2e-12)
        ref_phi = readout_features(self.reference["spikes"])
        ref_z = (ref_phi - mean) / scale @ raw_weights + raw_bias + self.common
        self.assertTrue(np.all(got["logit_lower"] <= ref_z + 2e-12))
        self.assertTrue(np.all(ref_z <= got["logit_upper"] + 2e-12))

    def test_unknown_neuron_with_zero_readout_weight_does_not_block_task(self):
        x = np.column_stack((self.x[:, 0], np.zeros(len(self.x))))
        head = np.array([0.0, 0.0, 0.0, -1.0, 2.0, 0.5])
        got = certified_soe(x, head, 0.2, self.common, rank=4, horizon=767)
        self.assertGreater(np.count_nonzero(~got["certified"][:, 0]), 100)
        self.assertTrue(np.all(got["certified"][:, 1]))
        np.testing.assert_array_equal(got["logit_lower"], got["logit_upper"])
        np.testing.assert_allclose(got["logit"], 0.2 + self.common, atol=1e-14)

    def test_horizon_boundary_and_exact_recent_only_case(self):
        x = np.zeros((17, 2))
        head = np.ones(6)
        common = np.zeros(17)
        certified_soe(x, head, 0.0, common, horizon=16)
        with self.assertRaisesRegex(ValueError, "horizon"):
            certified_soe(x, head, 0.0, common, horizon=15)
        with self.assertRaisesRegex(ValueError, "horizon"):
            soe(x, horizon=15)
        tiny = certified_soe(np.zeros((1, 2)), head, 0.0, np.zeros(1), horizon=0)
        self.assertTrue(np.all(tiny["certified"]))
        self.assertEqual(tiny["epsilon"], 0.0)

    def test_invalid_certificate_inputs_are_rejected_before_hot_loop(self):
        x = np.zeros((8, 2))
        head = np.ones(6)
        common = np.zeros(8)
        for taus in ([-1.0, 2.0, 3.0], [0.0, 2.0, 3.0], [np.nan, 2.0, 3.0], [], [[1.0, 2.0, 3.0]]):
            with self.subTest(taus=taus), self.assertRaises(ValueError):
                certified_soe(x, head, 0.0, common, taus=taus, horizon=7)
        invalid = [
            {"rank": 0},
            {"rank": 1.5},
            {"recent": -1},
            {"horizon": -1},
            {"horizon": 8.5},
            {"alpha": 0.0},
            {"alpha": 1.1},
            {"h": 0.0},
            {"leak": -1.0},
            {"theta": 0.0},
            {"h": np.nan},
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                soe(x, **kwargs)
        for currents, weights, bias, drive in [
            (x[:, 0], head, 0.0, common),
            (x + np.nan, head, 0.0, common),
            (x, head + np.nan, 0.0, common),
            (x, head, np.inf, common),
            (x, head, 0.0, common + np.nan),
        ]:
            with self.assertRaises(ValueError):
                certified_soe(currents, weights, bias, drive)
        with self.assertRaises(ValueError):
            certified_soe(x, head, 0.0, common, alpha=1.0)
        with self.assertRaises(ValueError):
            readout_features(np.array([[0.5]]))

    def test_integer_solver_is_explicit_and_matches_implicit_euler(self):
        x = np.random.default_rng(9).uniform(-0.2, 1.3, (50, 2))
        got = soe(x, alpha=1.0, h=2.0, leak=0.05)
        q, eta = coefficients(1.0, 2.0, 0.05)
        u = np.zeros(2)
        expected = []
        for current in x:
            v = q * u + eta * current
            s = v >= 1.0
            expected.append(s)
            u = v - s
        np.testing.assert_array_equal(got["spikes"], expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)

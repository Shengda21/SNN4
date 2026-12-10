import json
from pathlib import Path
import unittest
import numpy as np
import ecg_model as model
import ecg_reset_envelope as old
import ecg_sparse_fine as sparse
from ecg_reference import full_history


class SparseFineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.T = 640
        cls.D = 6
        cls.x = np.random.default_rng(2).uniform(-0.7, 1.5, (cls.T, cls.D))
        cls.x[300:320, 0] = 30.0
        cls.x[350:370, 1] = -30.0
        cls.head = np.random.default_rng(7).normal(size=cls.D * 3)
        cls.common = 0.2 * np.sin(np.arange(cls.T) / 19.0)
        cls.fit = old.pruned_bank(0.6, 4, cls.T - 1)
        cls.error = old.pruned_error_bank(0.6, 12, cls.T - 1)
        cls.args = (cls.x, cls.head, 0.13, cls.common)
        cls.kw = dict(fit=cls.fit, groups=3, capture_diagnostics=True)
        cls.baseline = old.fused_uniform(*cls.args, **cls.kw)

    def call(self, ids, **kwargs):
        kw = dict(self.kw)
        kw.update(kwargs)
        return sparse.solve(*self.args, error_fit=self.error, selected_ids=ids, **kw)

    def test_zero_slots_bitwise_frozen_identity(self):
        keys = (
            "spikes",
            "logit",
            "probability",
            "alarm",
            "logit_lower",
            "logit_upper",
            "alarm_certified",
            "alarm_score_lower",
            "alarm_score_upper",
            "error_pre",
            "error_post",
            "certified",
        )
        for g in (0, 3, 6):
            r = self.call([], groups=g)
            b = old.fused_uniform(*self.args, **dict(self.kw, groups=g))
            for k in keys:
                np.testing.assert_array_equal(r[k], b[k], err_msg=k)
            self.assertEqual(r["state_bytes"], b["state_bytes"])
            self.assertEqual(r["kernel_bytes"], b["kernel_bytes"])
            self.assertEqual(r["extra_numeric_bytes"], 0)

    def test_subsets_keep_candidate_and_nest_bounds(self):
        for ids in ([1, 4], list(range(self.D))):
            r = self.call(ids)
            b = self.baseline
            for k in ("spikes", "logit", "probability", "alarm"):
                np.testing.assert_array_equal(r[k], b[k], err_msg=k)
            self.assertTrue(np.all(r["error_pre"] <= b["error_pre"] + 1e-12))
            self.assertTrue(np.all(r["error_post"] <= b["error_post"] + 1e-12))
            self.assertTrue(np.all(r["certified"] >= b["certified"]))
            self.assertTrue(np.all(r["logit_lower"] >= b["logit_lower"] - 1e-12))
            self.assertTrue(np.all(r["logit_upper"] <= b["logit_upper"] + 1e-12))
            self.assertTrue(np.all(r["alarm_certified"] >= b["alarm_certified"]))
            self.assertGreater(float(np.max(b["error_pre"] - r["error_pre"])), 1e-5)

    def test_direct_reference_and_all_lag_inheritance(self):
        r = self.call(list(range(self.D)))
        ref = full_history(self.x, 0.6, 2.0, 0.05, block_size=self.T)
        self.assertGreater(np.count_nonzero(r["spikes"] != ref["spikes"]), 0)
        self.assertTrue(np.all(abs(r["voltage"] - ref["pre"]) <= r["error_pre"] + 2e-10))
        post = r["voltage"] - r["spikes"]
        self.assertTrue(np.all(abs(post - ref["post"]) <= r["error_post"] + 2e-10))
        np.testing.assert_array_equal(r["spikes"][r["certified"]], ref["spikes"][r["certified"]])
        z = 0.13 + self.common + model.readout_features(ref["spikes"]) @ self.head
        self.assertTrue(np.all(r["logit_lower"] <= z + 2e-10))
        self.assertTrue(np.all(z <= r["logit_upper"] + 2e-10))
        # All-lag convolution of the saved error radii.
        # Group forcing convolved from the candidate post-reset values.
        q, _ = model.coefficients(0.6, 2.0, 0.05)
        w = model.discrete_kernel(np.arange(1, self.T + 1), 0.6)
        b = np.asarray(self.fit["weights"])
        rho = np.asarray(self.fit["rho"])
        eps = self.fit["epsilon"]
        incoming = np.maximum(abs(post[:, ::2]), abs(post[:, 1::2]))
        approx = np.array([np.sum(b * rho**j) for j in range(self.T)])
        for n in (0, 1, 8, 9, 100, 319, 500, self.T - 1):
            mass = 1.0 - ((n + 1.0) ** 0.4 - n**0.4)
            tailmass = max(0.0, 9.0**0.4 - 8.0**0.4 - ((n + 1.0) ** 0.4 - n**0.4)) if n > 8 else 0.0
            for d in range(self.D):
                magnitude = (
                    0.0 if n <= 8 else np.dot(approx[: n - 8], incoming[n - 9 :: -1, d // 2]) / (1 - eps)
                )
                umax = 0.0 if n == 0 else np.max(abs(post[:n, d]))
                delta = q * eps * min(tailmass * umax, magnitude)
                inherited = 0.0 if n == 0 else np.dot(w[:n], r["error_post"][n - 1 :: -1, d])
                cushion = 2e-12 * (1 + abs(r["voltage"][n, d]))
                self.assertGreaterEqual(r["error_pre"][n, d] - delta - cushion + 3e-10, q * inherited)

    def test_all_64_slots_against_full_fine_inheritance(self):
        banks = json.loads(
            (Path(__file__).resolve().parents[1] / "protocol/reset_balance_budget_banks.json").read_text()
        )
        fit = banks["nominal_banks"]["legacy_positive_refit"]
        error = banks["error_banks"]["14"]
        x = np.random.default_rng(21).uniform(-1.0, 2.0, (192, 64))
        args = (x, np.random.default_rng(22).normal(size=192), 0.2, np.zeros(192))
        r = sparse.solve(
            *args, fit=fit, error_fit=error, selected_ids=np.arange(64), groups=64, capture_diagnostics=True
        )
        full = old.solve(*args, fit=fit, error_fit=error, capture_diagnostics=True)
        for k in ("spikes", "logit", "probability", "alarm"):
            np.testing.assert_array_equal(r[k], full[k], err_msg=k)
        # Same individual magnitude trace; uniform additionally takes a min
        # with the maximum-amplitude allowance.
        self.assertTrue(np.all(r["error_pre"] <= full["error_pre"] + 2e-12))
        self.assertTrue(np.all(r["error_post"] <= full["error_post"] + 2e-12))

    def test_ledger_and_selector_validation(self):
        banks = json.loads(
            (Path(__file__).resolve().parents[1] / "protocol/reset_balance_budget_banks.json").read_text()
        )
        fit = banks["nominal_banks"]["legacy_positive_refit"]
        for Q, S, expected in [(11, 35, 49136), (14, 27, 49064)]:
            r = sparse.solve(
                np.zeros((2, 64)),
                np.zeros(192),
                0.0,
                np.zeros(2),
                fit=fit,
                error_fit=banks["error_banks"][str(Q)],
                selected_ids=np.arange(S),
            )
            self.assertEqual(r["numeric_bytes"], expected)
            self.assertEqual(r["extra_numeric_bytes"], 8 * Q * S + 16 * Q + 8 * S)
        for ids in ([2, 1], [1, 1], [-1], [self.D], [1.2]):
            with self.assertRaises(ValueError):
                self.call(ids)


if __name__ == "__main__":
    unittest.main()

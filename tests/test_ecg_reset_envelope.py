import unittest
from decimal import Decimal, localcontext
import numpy as np

import ecg_model as model
import ecg_asymmetric_history as frozen
import ecg_reset_envelope as reset
from ecg_reference import full_history


class ResetEnvelopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.T = 1024
        cls.x = np.random.default_rng(2).uniform(-0.7, 1.5, (cls.T, 3))
        cls.x[600:620, 0] = 30.0
        cls.x[650:670, 1] = -30.0
        cls.head = np.array([1.0, -2.0, 0.5, -0.2, 0.8, -1.0, 0.4, 0.5, -0.8])
        cls.common = 0.2 * np.sin(np.arange(cls.T) / 19.0)
        cls.fit = reset.pruned_bank(0.6, 4, cls.T - 1)
        cls.error_fit = reset.pruned_error_bank(0.6, 12, cls.T - 1)
        cls.reference = full_history(cls.x, 0.6, 2.0, 0.05, block_size=cls.T)

    def backends(self, module, **kwargs):
        args = (self.x, self.head, 0.13, self.common)
        common = dict(fit=self.fit, capture_diagnostics=True, **kwargs)
        return [
            module.solve(*args, error_fit=self.error_fit, **common),
            module.solve(*args, error_fit=self.error_fit, policy="adaptive", **common),
            module.fused_three(*args, **common),
            module.fused_uniform(*args, groups=0, **common),
            module.fused_uniform(*args, groups=self.x.shape[1], **common),
        ]

    def test_scalar_image_with_high_precision_sample_oracle(self):
        # Check point images with Decimal arithmetic on both sides of the discontinuity.
        cases = [
            (1.0, 0.0, 1.0),
            (1.0, 2.0**-54, 1.0),
            (1.0, 0.2, 1.0),
            (0.9, 0.1, 1.0),
            (1.1, 0.1, 1.0),
            (0.0, 3.0, 1.0),
            (-2.0, 0.5, 1.0),
            (20.0, 30.0, 1.0),
            (2.7, 0.8, 3.0),
            (1e9, 1e9, 1.0),
        ]
        rng = np.random.default_rng(4)
        cases += [
            (float(v), float(B), float(t))
            for v, B, t in zip(rng.uniform(-3, 5, 100), rng.uniform(0, 6, 100), rng.uniform(0.1, 4, 100))
        ]
        with localcontext() as ctx:
            ctx.prec = 70
            for v, B, theta in cases:
                got = reset.soft_reset_radius(v, B, theta)
                old = reset.soft_reset_radius(v, B, theta, "legacy")
                self.assertLessEqual(got, old)
                dv, db, dt = map(Decimal.from_float, (v, B, theta))
                center = dv - (dt if dv >= dt else 0)
                samples = [dv - db + 2 * db * Decimal(i) / 64 for i in range(65)]
                for z in (np.nextafter(theta, -np.inf), theta, np.nextafter(theta, np.inf)):
                    dz = Decimal.from_float(float(z))
                    if dv - db <= dz <= dv + db:
                        samples.append(dz)
                for point in samples:
                    actual = point - (dt if point >= dt else 0)
                    self.assertLessEqual(abs(actual - center), Decimal.from_float(got))
        # Known discontinuity closure: the threshold left limit is theta,
        # while the threshold point itself maps to zero.
        self.assertAlmostEqual(reset.soft_reset_radius(0.9, 0.2), 0.9, places=12)
        self.assertAlmostEqual(reset.soft_reset_radius(1.0, 0.2), 1.0, places=12)
        self.assertEqual(reset.soft_reset_radius(1.2, 0.1), 0.1)

    def test_legacy_matches_frozen_backends_exactly(self):
        for old, new in zip(self.backends(frozen), self.backends(reset, reset_policy="legacy")):
            for key in (
                "spikes",
                "logit",
                "logit_lower",
                "logit_upper",
                "probability",
                "alarm",
                "alarm_certified",
                "alarm_score_lower",
                "alarm_score_upper",
                "error_pre",
                "certified",
            ):
                np.testing.assert_array_equal(new[key], old[key], err_msg=key)
            for key in ("state_bytes", "kernel_bytes", "stats"):
                self.assertEqual(new[key], old[key])

    def test_tight_direct_containment_and_unchanged_candidate(self):
        q, eta = model.coefficients(0.6, 2.0, 0.05)
        nominal = model._plain(
            self.x,
            q,
            eta,
            model.discrete_kernel(np.arange(1, 9), 0.6),
            self.fit["weights"],
            self.fit["rho"],
            1.0,
        )
        ref = self.reference
        self.assertGreater(np.count_nonzero(nominal[0] != ref["spikes"]), 0)
        ref_logit = 0.13 + self.common + model.readout_features(ref["spikes"]) @ self.head
        for old, new in zip(
            self.backends(reset, reset_policy="legacy"), self.backends(reset, reset_policy="tight")
        ):
            for key in ("spikes", "logit", "probability", "alarm"):
                np.testing.assert_array_equal(new[key], old[key])
            self.assertTrue(np.all(np.abs(nominal[2] - ref["pre"]) <= new["error_pre"] + 2e-10))
            self.assertTrue(np.all(np.abs(nominal[1] - ref["post"]) <= new["error_post"] + 2e-10))
            np.testing.assert_array_equal(new["spikes"][new["certified"]], ref["spikes"][new["certified"]])
            self.assertTrue(np.all(new["logit_lower"] <= ref_logit + 2e-10))
            self.assertTrue(np.all(ref_logit <= new["logit_upper"] + 2e-10))
            self.assertTrue(np.all(new["error_pre"] <= old["error_pre"] + 2e-10))
            self.assertTrue(np.all(old["certified"] <= new["certified"]))
            self.assertGreater(np.max(old["error_post"] - new["error_post"]), 0.01)

    def test_long_threshold_driven_failure_like_sequence(self):
        # Repeated near-threshold events followed by a large opposite-sign
        # disturbance and recovery exercise the recurrent error histories.
        T = 4096
        q, eta = model.coefficients(0.6, 2.0, 0.05)
        x = np.full((T, 2), 1.0 / eta)
        x[:, 1] += 0.12 * np.sin(np.arange(T) / 7.0)
        x[1500:1600, 0] = 30.0
        x[1800:1900, 1] = -30.0
        fit = reset.pruned_bank(0.6, 4, T - 1)
        ref = full_history(x, 0.6, 2.0, 0.05, block_size=T)
        nominal = model._plain(
            x, q, eta, model.discrete_kernel(np.arange(1, 9), 0.6), fit["weights"], fit["rho"], 1.0
        )
        head = np.array([1.0, -0.4, 0.7, -0.6, 0.3, -0.8])
        common = np.zeros(T)
        error_fit = reset.pruned_error_bank(0.6, 8, T - 1)
        ref_logit = model.readout_features(ref["spikes"]) @ head
        for backend, extra in (
            (reset.solve, dict(error_fit=error_fit)),
            (reset.fused_three, {}),
            (reset.fused_uniform, dict(groups=2)),
        ):
            got = backend(x, head, 0.0, common, fit=fit, capture_diagnostics=True, **extra)
            self.assertGreater(got["stats"]["uncertain_spikes"], T)
            self.assertTrue(np.all(np.isfinite(got["error_post"])))
            self.assertTrue(np.all(np.abs(nominal[2] - ref["pre"]) <= got["error_pre"] + 5e-10))
            self.assertTrue(np.all(np.abs(nominal[1] - ref["post"]) <= got["error_post"] + 5e-10))
            self.assertTrue(np.all(got["logit_lower"] <= ref_logit + 5e-10))
            self.assertTrue(np.all(ref_logit <= got["logit_upper"] + 5e-10))

    def test_policy_and_scalar_validation(self):
        for args in ((0.0, -0.1, 1.0), (0.0, 1.0, 0.0), (np.nan, 1.0, 1.0)):
            with self.assertRaises(ValueError):
                reset.soft_reset_radius(*args)
        with self.assertRaises(ValueError):
            reset.soft_reset_radius(0.0, 1.0, reset_policy="unknown")
        for backend in (reset.solve, reset.fused_three, reset.fused_uniform):
            with self.assertRaises(ValueError):
                backend(self.x, self.head, 0.0, self.common, reset_policy="unknown")


if __name__ == "__main__":
    unittest.main()

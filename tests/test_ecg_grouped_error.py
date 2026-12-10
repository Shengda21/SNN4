from __future__ import annotations
import json, unittest
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from scipy.special import expit
import ecg_model as model
import ecg_reset_envelope as old
import ecg_grouped_error as new
from audit_parameter_bank import stable_kernel

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = {}


def banks():
    saved = json.loads((ROOT / "protocol/reset_balance_budget_banks.json").read_text(encoding="utf-8-sig"))
    return saved["nominal_banks"]["legacy_positive_refit"], saved["error_banks"]["11"]


def mean3(x):
    return np.array([np.mean(x[max(0, i - 2) : i + 1]) for i in range(len(x))])


def direct(x, alpha=0.6, h=2.0, leak=0.05, theta=1.0):
    q, eta = model.coefficients(alpha, h, leak)
    n, d = x.shape
    weights = stable_kernel(np.arange(1, n + 1), alpha)
    v = np.zeros_like(x)
    u = np.zeros_like(x)
    s = np.zeros_like(x, dtype=np.uint8)
    for t in range(n):
        v[t] = eta * x[t] + q * (weights[:t] @ u[t - 1 :: -1] if t else 0.0)
        s[t] = v[t] >= theta
        u[t] = v[t] - theta * s[t]
    return v, u, s


class GroupedErrorTests(unittest.TestCase):
    def test_candidate_identity_and_old_cert_preservation(self):
        fit, error = banks()
        rng = np.random.default_rng(771)
        x = rng.normal(0.8, 0.65, (160, 4))
        head = np.linspace(-1.4, 1.8, 12)
        common = np.sin(np.arange(len(x)) * 0.07)
        baseline = old.fused_uniform(
            x, head, 0.2, common, fit=fit, groups=2, reset_policy="tight", capture_diagnostics=True
        )
        result = new.solve(x, head, 0.2, common, fit=fit, error_fit=error, groups=2, capture_diagnostics=True)
        for key in ["spikes", "logit", "probability", "alarm"]:
            self.assertTrue(np.array_equal(result[key], baseline[key]), key)
        self.assertFalse(np.any(baseline["certified"] & ~result["certified"]))
        self.assertFalse(np.any(baseline["alarm_certified"] & ~result["alarm_certified"]))
        self.assertTrue(np.all(result["error_pre"] <= baseline["error_pre"]))
        self.assertTrue(np.all(result["error_post"] <= baseline["error_post"]))
        EVIDENCE["same_candidate_and_old_cert"] = dict(
            frames=len(x),
            D=4,
            bitwise_fields=["spikes", "logit", "probability", "alarm"],
            old_unknown=int((~baseline["certified"]).sum()),
            new_unknown=int((~result["certified"]).sum()),
            lost_alarm_certificates=int((baseline["alarm_certified"] & ~result["alarm_certified"]).sum()),
        )

    def test_direct_full_history_reference_and_guard_stress(self):
        fit, error = banks()
        N = 180
        D = 4
        rng = np.random.default_rng(105)
        families = [rng.normal(0.8, 0.65, (N, D))]
        # Adversarial arithmetic case built from a target value.
        target = np.empty((N, D))
        t = np.arange(N)
        target[:, 0] = 1.0 + np.where(t % 2, 1.0, -1.0) * 1e-13
        target[:, 1] = 0.4 + 0.25 * np.sin(t * 0.3)
        target[:, 2] = -0.1 + 0.15 * np.cos(t * 0.2)
        target[:, 3] = 1.01 + 0.03 * np.sin(t * 0.1)
        q, eta = model.coefficients(0.6, 2.0, 0.05)
        w = stable_kernel(np.arange(1, N + 1), 0.6)
        post = target - (target >= 1.0)
        x = np.empty_like(target)
        for i in range(N):
            x[i] = (target[i] - q * (w[:i] @ post[i - 1 :: -1] if i else 0.0)) / eta
        families.append(x)
        allstats = []
        for x in families:
            head = np.linspace(-1.2, 1.7, D * 3)
            common = 0.1 * np.sin(np.arange(N) * 0.05)
            r = new.solve(
                x,
                head,
                0.1,
                common,
                fit=fit,
                error_fit=error,
                groups=2,
                probability_threshold=0.25,
                capture_diagnostics=True,
            )
            baseline = old.fused_uniform(
                x,
                head,
                0.1,
                common,
                fit=fit,
                groups=2,
                reset_policy="tight",
                probability_threshold=0.25,
                capture_diagnostics=True,
            )
            for name in ["spikes", "logit", "probability", "alarm"]:
                self.assertTrue(np.array_equal(r[name], baseline[name]), name)
            self.assertFalse(np.any(baseline["certified"] & ~r["certified"]))
            self.assertFalse(np.any(baseline["alarm_certified"] & ~r["alarm_certified"]))
            self.assertTrue(np.all(r["error_pre"] <= baseline["error_pre"]))
            self.assertTrue(np.all(r["error_post"] <= baseline["error_post"]))
            v, u, s = direct(x)
            candidate_u = r["voltage"] - r["spikes"]
            verr = np.max(abs(v - r["voltage"]) - r["error_pre"])
            uerr = np.max(abs(u - candidate_u) - r["error_post"])
            self.assertLessEqual(verr, 5e-11)
            self.assertLessEqual(uerr, 5e-11)
            self.assertFalse(np.any(r["certified"] & (r["spikes"] != s)))
            refz = model.readout_features(s) @ head + 0.1 + common
            refscore = mean3(expit(refz))
            refalarm = refscore >= 0.25
            self.assertLessEqual(np.max(r["logit_lower"] - refz), 5e-11)
            self.assertLessEqual(np.max(refz - r["logit_upper"]), 5e-11)
            self.assertLessEqual(np.max(r["alarm_score_lower"] - refscore), 5e-11)
            self.assertLessEqual(np.max(refscore - r["alarm_score_upper"]), 5e-11)
            wrong = int(np.sum(r["alarm_certified"] & (r["alarm"] != refalarm)))
            self.assertEqual(wrong, 0)
            allstats.append(
                dict(
                    max_voltage_excess=float(max(0.0, verr)),
                    max_post_excess=float(max(0.0, uerr)),
                    candidate_reference_spike_differences=int(np.sum(r["spikes"] != s)),
                    internal_unknown=int((~r["certified"]).sum()),
                    baseline_internal_unknown=int((~baseline["certified"]).sum()),
                    baseline_alarm_certified=int(baseline["alarm_certified"].sum()),
                    new_alarm_certified=int(r["alarm_certified"].sum()),
                    lost_alarm_certificates=int((baseline["alarm_certified"] & ~r["alarm_certified"]).sum()),
                    wrong_certified=wrong,
                )
            )
        EVIDENCE["direct_reference_families"] = allstats
        self.assertGreater(allstats[1]["internal_unknown"], 0)

    def test_all_lags_positive_bank_and_group_convolution(self):
        fit, error = banks()
        H = int(error["horizon"])
        lags = np.arange(1, H + 1)
        true = stable_kernel(lags, 0.6)
        approx = np.zeros(H)
        for b, rho in zip(error["weights"], error["rho"]):
            approx += b * np.power(rho, lags - 1)
        eps = float(error["epsilon"])
        relative = float(np.max(abs(approx / true - 1.0)))
        self.assertLessEqual(relative, eps + 2e-14)
        self.assertLessEqual(float(np.max(true - approx / (1 - eps))), 2e-14)
        # All-lag convolution (delay one) of the current max(Epost).
        rng = np.random.default_rng(921)
        x = rng.normal(0.8, 0.65, (150, 4))
        head = np.linspace(-0.9, 1.1, 12)
        r = new.solve(
            x, head, 0.2, np.zeros(len(x)), fit=fit, error_fit=error, groups=2, capture_diagnostics=True
        )
        mapping = np.arange(4) * 2 // 4
        eg = np.column_stack([r["error_post"][:, mapping == g].max(1) for g in range(2)])
        delayed = np.zeros_like(eg)
        delayed[1:] = eg[:-1]
        history = np.zeros_like(eg)
        for b, rho in zip(error["weights"], error["rho"]):
            history += b * lfilter([1.0], [1.0, -rho], delayed, axis=0)
        expected = history[:, mapping] / (1 - eps)
        self.assertLessEqual(np.max(abs(expected - r["inherited_group_fine"])), 2e-12)
        exact = np.zeros_like(r["error_post"])
        for t in range(len(x)):
            if t:
                exact[t] = true[:t] @ r["error_post"][t - 1 :: -1]
        self.assertTrue(np.all(r["inherited_group_fine"] >= exact - 2e-12))
        # Old max bound uses ONLY past Epost, not the current reset.
        previous = np.zeros_like(r["error_post"])
        previous[1:] = np.maximum.accumulate(r["error_post"][:-1], axis=0)
        n = np.arange(len(x))
        mass = 1.0 - ((n + 1.0) ** 0.4 - n**0.4)
        self.assertLessEqual(np.max(abs(r["inherited_coarse"] - mass[:, None] * previous)), 2e-12)
        EVIDENCE["all_lag_error_bank"] = dict(
            horizon=H,
            active_modes=len(error["weights"]),
            padded_epsilon=eps,
            max_relative_residual=relative,
            group_history_max_reconstruction_error=float(np.max(abs(expected - r["inherited_group_fine"]))),
            max_true_convolution_excess=float(max(0.0, np.max(exact - r["inherited_group_fine"]))),
        )

    def test_actual_allocation_ledger(self):
        fit, error = banks()
        r = new.solve(np.zeros((2, 64)), np.zeros(192), 0.0, np.zeros(2), fit=fit, error_fit=error)
        self.assertEqual(r["active_modes"], 50)
        self.assertEqual(r["error_active_modes"], 11)
        self.assertEqual(r["numeric_bytes"], 48848)
        self.assertEqual(r["extra_numeric_bytes"], 3248)
        self.assertEqual(r["numeric_bytes"] - r["extra_numeric_bytes"], 45600)
        self.assertEqual(r["state_bytes"], 8 * sum(r["state_items"].values()))
        self.assertEqual(r["kernel_bytes"], 8 * sum(r["kernel_items"].values()))
        self.assertEqual(r["state_items"]["error_group_incoming"], 32)
        self.assertEqual(r["state_items"]["group_index_int64"], 64)
        EVIDENCE["deployment_ledger"] = {
            k: r[k]
            for k in [
                "state_items",
                "kernel_items",
                "state_bytes",
                "kernel_bytes",
                "numeric_bytes",
                "extra_numeric_bytes",
                "stream_queue_bytes",
            ]
        }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GroupedErrorTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "validation.json").write_text(
            json.dumps(
                dict(
                    passed=result.wasSuccessful(),
                    tests=result.testsRun,
                    scope="Local arithmetic/direct-reference tests only; not ECG utility evidence.",
                    evidence=EVIDENCE,
                ),
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    raise SystemExit(0 if result.wasSuccessful() else 1)

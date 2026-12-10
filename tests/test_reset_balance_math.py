from fractions import Fraction as F
import math
import unittest
import numpy as np
from check_reset_balance_results import balance_radius, mean3, reference_ema_constants, audit_file


def exact_ema_norm(weights, q, rho):
    """Infinite l1 norm for a finite probability kernel, exactly rational."""
    degree = len(weights)
    prefix = []
    for lag in range(degree):
        g = (1 - rho) * rho**lag
        value = (
            q
            * sum(
                (weights[r - 1] * (1 - rho) * rho ** (lag - r) for r in range(1, min(lag, degree) + 1)), F(0)
            )
            - g
        )
        prefix.append(abs(value))
    lag = degree
    value = (
        q * sum((weights[r - 1] * (1 - rho) * rho ** (lag - r) for r in range(1, degree + 1)), F(0))
        - (1 - rho) * rho**lag
    )
    return sum(prefix, F(0)) + abs(value) / (1 - rho)


def full_recurrence(weights, currents, q, theta):
    t, d = currents.shape
    v = np.zeros((t, d))
    u = np.zeros((t, d))
    s = np.zeros((t, d), bool)
    for n in range(t):
        for lag in range(1, min(n, len(weights)) + 1):
            v[n] += q * weights[lag - 1] * u[n - lag]
        v[n] += currents[n]
        s[n] = v[n] >= theta
        u[n] = v[n] - theta * s[n]
    return v, u, s


class ResetBalanceMathTests(unittest.TestCase):
    def test_ema_bound_exact_rational_probability_kernels(self):
        rng = np.random.default_rng(12404)
        for degree in (1, 2, 3, 6):
            for repeat in range(12):
                integers = rng.integers(1, 12, size=degree)
                total = int(sum(integers))
                weights = [F(int(a), total) for a in integers]
                q = F(int(rng.integers(1, 20)), 21)
                rho = F(int(rng.integers(1, 20)), 21)
                exact = exact_ema_norm(weights, q, rho)
                generating = sum((a * rho ** (i + 1) for i, a in enumerate(weights)), F(0))
                self.assertGreaterEqual(exact, 1 - q)
                self.assertLessEqual(exact, 1 - q + 2 * q * (1 - generating))
                # Dropping positive kernel terms can only increase safe P.
                partial = sum(
                    (a * rho ** (i + 1) for i, a in enumerate(weights[: max(1, degree // 2)])), F(0)
                )
                self.assertLessEqual(exact, 1 - q + 2 * q * (1 - partial))

    def test_ema_shift_distance_exact(self):
        for rho in (F(1, 4), F(4, 5), F(19, 20)):
            for delay in (1, 2, 7):
                before = sum(((1 - rho) * rho**i for i in range(delay)), F(0))
                after = (1 - rho) * (1 - rho**delay) / (1 - rho)
                self.assertEqual(before + after, 2 * (1 - rho**delay))

    def test_box_l1_infinite_and_finite_horizon(self):
        # Build the kernel by direct convolution, using the
        # closed positive tail beyond H to compare against the infinite norm.
        for alpha in (0.2, 0.6, 0.9):
            beta = 1 - alpha
            q = 0.87
            for width in (1, 3, 8, 23):
                for horizon in (0, 2, 17, 70):
                    a = np.array([(r + 1) ** beta - r**beta for r in range(horizon + 1)])
                    w = np.r_[0.0, a[:-1] - a[1:]]
                    box = np.ones(width) / width
                    psi = q * np.convolve(w, box)[: horizon + 1]
                    psi[: min(width, horizon + 1)] -= 1 / width
                    direct = abs(psi).sum()
                    if horizon < width - 1:
                        expected = ((horizon + 1) * (1 - q) + q * (horizon + 1) ** beta) / width
                    else:
                        tail = (
                            q
                            / width
                            * sum((horizon - j + 1) ** beta - (horizon - j) ** beta for j in range(width))
                        )
                        expected = 1 - q + 2 * q * width ** (-alpha) - tail
                    self.assertAlmostEqual(direct, expected, places=12)

    def test_reset_balance_identity_and_output_composition(self):
        rng = np.random.default_rng(704)
        q = 0.83
        theta = 0.7
        t = 37
        d = 3
        true = np.array([0.6, 0.25, 0.15])
        nominal = np.array([0.57, 0.26, 0.145])
        currents = rng.uniform(-0.15, 0.95, (t, d))
        currents[0] = theta
        vr, ur, sr = full_recurrence(true, currents, q, theta)
        vn, un, sn = full_recurrence(nominal, currents, q, theta)
        self.assertTrue(sr[0].all())
        error = ur - un
        forcing = np.zeros_like(error)
        inherited = np.zeros_like(error)
        for lag in range(1, len(true) + 1):
            forcing[lag:] += q * (true[lag - 1] - nominal[lag - 1]) * un[:-lag]
            inherited[lag:] += q * true[lag - 1] * error[:-lag]
        np.testing.assert_allclose(
            theta * (sr.astype(int) - sn.astype(int)), inherited + forcing - error, atol=5e-16
        )
        decay = np.array([0.6, 0.83, 0.95])
        head = np.array([[1.0, -2.0, 0.5], [-0.3, 0.2, 1.4], [0.6, 0.4, -0.2]])
        logits_delta = np.zeros(t)
        transfer = np.zeros(t)
        lag = np.arange(t)
        w = np.r_[0.0, true, np.zeros(t - len(true) - 1)]
        er = np.maximum.accumulate(abs(error), axis=0)
        fr = np.maximum.accumulate(abs(forcing), axis=0)
        pnorm = []
        knorm = []
        for m, rho in enumerate(decay):
            g = (1 - rho) * rho**lag
            psi = q * np.convolve(w, g)[:t] - g
            pnorm.append(abs(psi).sum())
            knorm.append(g.sum())
            for neuron in range(d):
                k = head[neuron, m] * g
                logits_delta += np.convolve(sr[:, neuron].astype(int) - sn[:, neuron].astype(int), k)[:t]
                transfer += (
                    np.convolve(error[:, neuron], head[neuron, m] * psi)[:t]
                    + np.convolve(forcing[:, neuron], k)[:t]
                ) / theta
        np.testing.assert_allclose(logits_delta, transfer, atol=2e-15)
        bound = balance_radius(head, theta, pnorm, knorm, er, fr)
        self.assertTrue(np.all(abs(logits_delta) <= bound + 3e-15))

    def test_maxima_include_current_and_grouping_is_conservative(self):
        p = np.array([0.2, 0.1])
        k = np.ones(2)
        head = np.array([1.0, -2.0, 0.5, 0.4])
        theta = 0.8
        post = np.array([[0.0, 0.0], [1.0, 0.0], [0.01, 0.02]])
        forcing = np.array([[0.0, 0.0], [0.0, 0.3], [0.01, 0.02]])
        e = np.maximum.accumulate(post, axis=0)
        f = np.maximum.accumulate(forcing, axis=0)
        full = balance_radius(head, theta, p, k, e, f)
        grouped = balance_radius(head, theta, p, k, e, np.max(f, axis=1, keepdims=True))
        self.assertEqual(full[0], 0.0)
        self.assertGreater(full[1], 0.0)
        self.assertTrue(np.all(grouped >= full))
        stale = np.r_[0.0, full[:-1]]
        self.assertLess(stale[1], full[1])

    def test_reference_only_intersection_and_candidate_alarm_match(self):
        from scipy.special import expit

        nominal = np.array([2.0, 2.0, 2.0, -2.0])
        reference = np.array([-2.0, -2.0, -2.0, -2.0])
        oldlo = reference - 0.05
        oldhi = reference + 0.05
        radius = abs(reference - nominal) + 0.1
        lo = np.maximum(oldlo, nominal - radius)
        hi = np.minimum(oldhi, nominal + radius)
        self.assertTrue(np.all(lo <= reference))
        self.assertTrue(np.all(reference <= hi))
        self.assertTrue(np.any(nominal > hi))  # A valid reference-only box need not include candidate.
        alarm = mean3(expit(nominal)) >= 0.5
        sl, su = mean3(expit(lo)), mean3(expit(hi))
        explicit = (alarm & (sl >= 0.5)) | (~alarm & (su < 0.5))
        self.assertFalse(explicit[0])
        self.assertTrue(su[0] < 0.5)  # Omitting candidate matching would wrongly certify agreement.

    def test_saved_array_checker_and_corrupted_current_max(self):
        # Synthetic saved-array contract.
        from pathlib import Path
        import tempfile
        from scipy.special import expit

        alpha = 0.6
        h = 2.0
        leak = 0.05
        theta = 1.0
        taus = np.array([8.0, 32.0])
        gh = h ** (-alpha) / math.gamma(2 - alpha)
        q = gh / (gh + leak)
        rho = np.exp(-h / taus)
        refs = reference_ema_constants(alpha, q, tuple(rho))
        p = np.array([float(row["analytic_P_upper"]) + 1e-12 for row in refs["filters"]])
        k = np.ones(2)
        z = np.linspace(-2, 2, 6)
        head = np.array([0.8, -0.4, 0.2, 0.5])
        epost = np.array([[0.01, 0.01], [0.02, 0.01], [0.01, 0.04], [0.01, 0.02], [0.03, 0.01], [0.01, 0.01]])
        forcing = np.full((6, 2), 1e-6)
        emax = np.maximum.accumulate(epost, axis=0)
        fmax = np.maximum.accumulate(forcing, axis=0)
        raw = balance_radius(head, theta, p, k, emax, fmax)
        radius = raw + 2e-12 * (1 + abs(z) + raw)
        oldlo = z - 0.8
        oldhi = z + 0.8
        lo = np.maximum(oldlo, z - radius)
        hi = np.minimum(oldhi, z + radius)
        score = mean3(expit(z))
        alarm = score >= 0.5
        sl = mean3(expit(lo))
        su = mean3(expit(hi))
        cert = (alarm & (sl >= 0.5)) | (~alarm & (su < 0.5))
        arrays = dict(
            logit=z,
            alarm=alarm,
            score=score,
            logit_lower=lo,
            logit_upper=hi,
            lower=sl,
            upper=su,
            alarm_certified=cert,
            baseline_logit_lower=oldlo,
            baseline_logit_upper=oldhi,
            balance_radius=radius,
            balance_P=p,
            balance_K=k,
            balance_q=q,
            balance_rho=rho,
            balance_alpha=alpha,
            balance_H=128,
            balance_J=128,
            error_post=epost,
            forcing_allowance=forcing,
            error_max=emax,
            forcing_group_max=fmax,
            scored_mask=np.ones(6, bool),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp = root / "model.npz"
            rp = root / "result.npz"
            np.savez(
                mp,
                alpha=alpha,
                h=h,
                leak=leak,
                threshold=theta,
                probability_threshold=0.5,
                taus=taus,
                head=head,
            )
            np.savez(rp, **arrays)
            self.assertTrue(audit_file(rp, mp)["passed"])
            bad = {**arrays, "error_max": emax.copy()}
            bad["error_max"][1, 0] = 0.0
            np.savez(rp, **bad)
            with self.assertRaises(AssertionError):
                audit_file(rp, mp)
            bad = {**arrays, "balance_P": p * 0.1}
            np.savez(rp, **bad)
            with self.assertRaises(AssertionError):
                audit_file(rp, mp)

    def test_high_precision_constant_reference(self):
        q = 0.9369945880302828
        rho = tuple(np.exp(-2 / np.array([8.0, 32.0, 128.0])))
        report = reference_ema_constants(0.6, q, rho)
        expected = [0.7624452440572044, 0.37634068782250346, 0.2000188511159927]
        for row, number in zip(report["filters"], expected):
            self.assertLess(abs(float(row["analytic_P_lower"]) - number), 2e-13)
            self.assertLess(float(row["W_tail_upper"]), 1e-27)


if __name__ == "__main__":
    unittest.main(verbosity=2)

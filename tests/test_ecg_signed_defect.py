import json, unittest
from pathlib import Path
import numpy as np
import ecg_model as model
import ecg_signed_defect as sd
import ecg_reset_envelope as old
from audit_parameter_bank import stable_kernel

ROOT = Path(__file__).resolve().parents[1]


def direct(x, q, eta, k, theta):
    T, D = x.shape
    u = np.zeros_like(x)
    v = np.zeros_like(x)
    s = np.zeros_like(x, dtype=np.uint8)
    for n in range(T):
        v[n] = q * (k[:n] @ u[n - 1 :: -1] if n else np.zeros(D)) + eta * x[n]
        s[n] = v[n] >= theta
        u[n] = v[n] - theta * s[n]
    return v, u, s


def core_run(x, kfull, b, rho, ek, dc, ed, be, re, ee, theta=1.0):
    D = x.shape[1]
    q = 0.9
    eta = 1.0
    head = np.linspace(-0.6, 0.8, D * 2)
    result = sd._core(
        x,
        q,
        eta,
        kfull[:8],
        b,
        rho,
        ek,
        dc,
        ed,
        be,
        re,
        ee,
        theta,
        np.array([0.7, 0.9]),
        head,
        0.0,
        np.zeros(len(x)),
        0.6,
        0.5,
        D,
        np.arange(D, dtype=np.int64),
        True,
        True,
    )
    v, u, s = direct(x, q, eta, kfull, theta)
    return result, v, u, s


class SignedDefectTests(unittest.TestCase):
    def test_known_opposite_spike_and_post_reset(self):
        N = 24
        k = 0.1 * 0.5 ** np.arange(N)
        b = np.array([1.25 * k[8]])
        rho = np.array([0.5])
        dc = np.array([-0.25 * k[8]])
        x = np.full((N, 1), 0.3)
        q = 0.9
        # Construct a real, separated disagreement at the first tail contribution.
        knom = k.copy()
        knom[8:] *= 1.25
        vn, un, sn = direct(x[:9], q, 1.0, knom, 1.0)
        vref, uref, sref = direct(x[:9], q, 1.0, k, 1.0)
        nomhist = q * knom[:9] @ un[8::-1, 0]
        refhist = q * k[:9] @ uref[8::-1, 0]
        x[9, 0] = 1.0 - 0.5 * (nomhist + refhist)
        r, v, u, s = core_run(x, k, b, rho, 0.25, dc, 0.0, np.array([0.1]), rho, 0.0)
        self.assertNotEqual(int(r[0][9, 0]), int(s[9, 0]))
        self.assertGreater(r[-1], 0)
        self.assertLessEqual(np.max(np.abs(v - r[13] - r[9]) - r[10]), 1e-12)
        uhat = r[13] - r[0]
        self.assertLessEqual(np.max(np.abs(u - uhat - r[11]) - r[12]), 1e-12)
        self.assertFalse(bool(r[14][9, 0]))
        self.assertTrue(np.all(r[2] <= r[1] + 1e-12) and np.all(r[1] <= r[3] + 1e-12))

    def test_forcing_and_signed_refit_controls(self):
        N = 48
        D = 2
        k = 0.1 * 0.5 ** np.arange(N)
        rho = np.array([0.5])
        b = np.array([1.25 * k[8]])
        dc = np.array([-0.25 * k[8]])
        x = np.random.default_rng(12).uniform(-0.3, 0.5, (N, D))
        head = np.array([0.5, -0.7, 0.1, 0.8])
        vref, uref, sref = direct(x, 0.9, 1.0, k, 1.0)
        results = []
        for forcing, refit in [(True, False), (False, True)]:
            r = sd._core(
                x,
                0.9,
                1.0,
                k[:8],
                b,
                rho,
                0.25,
                dc,
                0.0,
                np.array([0.1]),
                rho,
                0.0,
                1.0,
                np.array([0.7, 0.9]),
                head,
                0.0,
                np.zeros(N),
                0.6,
                0.5,
                D,
                np.arange(D, dtype=np.int64),
                False,
                True,
                forcing,
                refit,
            )
            self.assertLessEqual(np.max(np.abs(vref - r[13]) - r[10]), 1e-12)
            self.assertEqual(r[-3], 0)
            results.append(r)
        self.assertLess(np.max(abs(results[1][13] - vref)), 1e-14)
        self.assertGreater(np.max(abs(results[0][13] - vref)), 1e-7)

    def test_real_kernel_repeated_thresholds(self):
        m = json.loads((ROOT / "protocol/frozen_adaptive_v4.json").read_text())
        fit = json.loads((ROOT / "protocol/signed_defect_bank_v1.json").read_text())
        N = 160
        D = 3
        alpha = 0.6
        q, eta = model.coefficients(alpha)
        k = stable_kernel(np.arange(1, N + 1), alpha)
        target = np.empty((N, D))
        target[:, 0] = 1.0 + np.where(np.arange(N) % 2, 1.0, -1.0) * 1e-13
        target[:, 1] = 0.35 + 0.3 * np.sin(np.arange(N) * 0.3)
        target[:, 2] = -0.2 + 0.1 * np.cos(np.arange(N) * 0.2)
        u = target - (target >= 1)
        x = np.empty_like(u)
        for n in range(N):
            x[n] = (target[n] - q * (k[:n] @ u[n - 1 :: -1] if n else 0)) / eta
        common = np.zeros(N)
        head = np.array([0.5, -0.7, 1.0, -0.8, 0.2, 0.1, 0.5, -0.3, 0.2])
        kwargs = dict(
            fit=m["banks"]["64"],
            error_fit=m["error_banks"]["16"],
            defect_fit=fit,
            groups=D,
            capture_diagnostics=True,
        )
        r = sd.solve(x, head, 0.0, common, **kwargs)
        vref, uref, sref = direct(x, q, eta, k, 1.0)
        uhat = r["voltage"] - r["spikes"]
        self.assertLessEqual(np.max(np.abs(vref - r["voltage"] - r["center_pre"]) - r["radius_pre"]), 5e-11)
        self.assertLessEqual(np.max(np.abs(uref - uhat - r["center_post"]) - r["radius_post"]), 5e-11)
        self.assertGreater(r["stats"]["reference_unknown"], 0)
        base = old.solve(x, head, 0.0, common, fit=m["banks"]["64"], error_fit=m["error_banks"]["16"])
        self.assertTrue(np.array_equal(r["spikes"], base["spikes"]))
        self.assertTrue(np.array_equal(r["logit"], base["logit"]))
        ph = model.filtered_spikes(sref, np.exp(-2.0 / model.TAUS))
        z = ph @ head
        self.assertLessEqual(max(np.max(r["logit_lower"] - z), np.max(z - r["logit_upper"])), 5e-11)

    def test_signed_nonreset_convolution(self):
        N = 64
        D = 2
        k = 0.1 * 0.5 ** np.arange(N)
        b = np.array([1.25 * k[8]])
        rho = np.array([0.5])
        dc = np.array([-0.25 * k[8]])
        x = np.random.default_rng(20261203).uniform(-0.4, 0.4, (N, D))
        r, v, u, s = core_run(x, k, b, rho, 0.25, dc, 0.0, np.array([0.1]), rho, 0.0, theta=10.0)
        self.assertEqual(r[-3], 0)
        self.assertLess(np.max(np.abs(v - r[13] - r[9])), 1e-14)
        self.assertTrue(np.all(np.abs(v - r[13] - r[9]) <= r[10]))


if __name__ == "__main__":
    unittest.main()

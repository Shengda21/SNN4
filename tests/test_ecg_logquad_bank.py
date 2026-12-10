import unittest
import numpy as np
import mpmath as mp
from ecg_logquad_bank import quadrature, evaluate, kernel, high_precision_full_scan


class LogQuadratureTests(unittest.TestCase):
    def test_laplace_identity(self):
        mp.mp.dps = 55
        beta = mp.mpf(".4")
        c = beta / mp.gamma(1 - beta)
        for lag in [2, 9, 33, 65536]:
            value = c * mp.quad(
                lambda y: mp.exp(-(lag - 1) * mp.exp(y)) * (-mp.expm1(-mp.exp(y))) ** 2 * mp.exp(-beta * y),
                [-100, -20, -10, 0, 10],
            )
            exact = 2 * mp.power(lag, beta) - mp.power(lag - 1, beta) - mp.power(lag + 1, beta)
            self.assertLess(float(abs(value / exact - 1)), 1e-12)

    def test_delayed_recurrence(self):
        b, rho = quadrature(40, -21.0, 0.5)
        state = np.zeros(40)
        impulses = np.array([1.0, 0.2, 0.0, 0.3])
        for n, x in enumerate(impulses):
            expected = sum(evaluate(b, rho, [9 + n - i])[0] * impulses[i] for i in range(n + 1))
            state = rho * state + x
            self.assertAlmostEqual(float(b @ state), expected, places=14)
        self.assertTrue(np.all(b > 0))
        self.assertTrue(np.all((rho > 0) & (rho < 1)))

    def test_mp_scan_contract(self):
        b, rho = quadrature(40, -21.0, 0.5)
        bank = dict(weights=b, rho=rho, alpha=0.6, recent=8, horizon=1000, epsilon=0.1)
        result = high_precision_full_scan(bank)
        self.assertEqual(result["lags"], 992)
        self.assertTrue(result["epsilon_passed"])


if __name__ == "__main__":
    unittest.main()

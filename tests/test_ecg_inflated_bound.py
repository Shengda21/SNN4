from __future__ import annotations
from decimal import Decimal, localcontext
from pathlib import Path
import json, unittest
import numpy as np
from scipy.special import expit
import ecg_model as model
import ecg_reset_envelope as old
import ecg_inflated_bound as mixed
from test_ecg_grouped_error import direct, mean3

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = {}


def banks(L=14):
    saved = json.loads((ROOT / "protocol/reset_balance_budget_banks.json").read_text(encoding="utf-8-sig"))
    return saved["nominal_banks"]["legacy_positive_refit"], saved["error_banks"][str(L)]


class InflatedBoundTests(unittest.TestCase):
    def test_positive_history_and_query_decimal(self):
        tiny32 = float(np.nextafter(np.float32(0.0), np.float32(1.0)))
        tiny64 = np.nextafter(0.0, 1.0)
        weights = np.array([tiny64, tiny32, 0.1, 1.0, 2.0])
        rho = np.array([0.0, 0.5, 0.9, np.nextafter(1.0, 0.0), 1.0])
        constants = mixed.inflation_constants(weights, weights, 65536)
        families = {
            "zero": [0.0],
            "subnormal64": [tiny64, 0.0, tiny64 * 3],
            "subnormal32": [tiny32 / 2, tiny32, tiny32 * 2, 0.0],
            "small_normal": [1e-35, 0.0, 1e-34],
            "normal": [0.1, 0.3, 0.0, 1.0],
            "large": [1e20, 0.0, 1e10],
        }
        queries = 0
        minmargin = None
        with localcontext() as ctx:
            ctx.prec = 2500
            for family, inputs in families.items():
                state = np.zeros(5, np.float32)
                exact = [Decimal(0)] * 5
                for n in range(181):
                    dot = 0.0
                    for w, st in zip(weights, state):
                        dot += w * float(st)
                    got = float(mixed._inflation_factor(n, constants["m"]) * dot + constants["offsetA"])
                    target = sum(
                        (Decimal.from_float(float(w)) * e for w, e in zip(weights, exact)), Decimal(0)
                    )
                    margin = Decimal.from_float(got) - target
                    self.assertGreaterEqual(margin, 0, (family, n))
                    minmargin = margin if minmargin is None else min(minmargin, margin)
                    queries += 1
                    incoming = float(inputs[n % len(inputs)])
                    for k, r in enumerate(rho):
                        state[k] = mixed._nearest_update32(float(r), state[k], incoming)
                        exact[k] = Decimal.from_float(float(r)) * exact[k] + Decimal.from_float(incoming)
            # Directed denominator/factor at horizon and zero must enclose
            # the exact algebraic lower denominator (including query budget).
            us = Decimal.from_float(mixed.U_EFFECTIVE)
            u64 = Decimal.from_float(mixed.U64)
            for n in [0, 1, 17, 65536, 65537]:
                target = 1 / (1 - Decimal(n) * us - Decimal(constants["m"]) * u64)
                self.assertGreaterEqual(
                    Decimal.from_float(float(mixed._inflation_factor(n, constants["m"]))), target
                )
            W = sum((Decimal.from_float(float(w)) for w in weights), Decimal(0))
            required = Decimal.from_float(constants["max_factor"]) * (
                Decimal(65537) * Decimal.from_float(tiny32) * W
                + Decimal(constants["m"] + 2) * Decimal.from_float(tiny64)
            )
            self.assertGreaterEqual((1 - u64) * Decimal.from_float(constants["offsetA"]), required)
        self.assertEqual(float(mixed._nearest_update32(0.9, np.float32(0.0), 0.0)), 0.0)
        with self.assertRaises(OverflowError):
            mixed._nearest_update32(1.0, np.float32(np.finfo(np.float32).max), 1e38)
        EVIDENCE["positive_queries"] = dict(
            exact_decimal_queries=queries,
            precision=2500,
            families=list(families),
            horizon_factor_checks=5,
            offset_inequality=True,
            min_margin=format(minmargin, ".16E"),
            constants=constants,
        )

    def test_candidate_bitwise_and_real_state_storage(self):
        fit, error = banks()
        rng = np.random.default_rng(402)
        x = rng.normal(0.8, 0.65, (160, 4))
        head = np.linspace(-1.4, 1.7, 12)
        common = 0.1 * np.cos(np.arange(len(x)) * 0.1)
        oldr = old.solve(
            x,
            head,
            0.2,
            common,
            fit=fit,
            error_fit=error,
            policy="full_fine",
            reset_policy="tight",
            capture_diagnostics=True,
        )
        results = []
        for dotmode in ["legacy"]:
            r = mixed.solve(
                x,
                head,
                0.2,
                common,
                fit=fit,
                error_fit=error,
                positive_dot_mode=dotmode,
                capture_diagnostics=True,
            )
            for key in ["spikes", "logit", "probability", "alarm"]:
                self.assertTrue(np.array_equal(r[key], oldr[key]), key)
            self.assertEqual(r["magnitude_final"].dtype, np.float32)
            self.assertEqual(r["error_final"].dtype, np.float32)
            self.assertEqual(r["magnitude_final"].nbytes, 4 * len(fit["weights"]) * 4)
            # Final queries dominate the exact same-input recurrences.
            with localcontext() as ctx:
                ctx.prec = 5000
                mag = np.empty((len(fit["weights"]), 4), object)
                err = np.empty((len(error["weights"]), 4), object)
                mag[:] = Decimal(0)
                err[:] = Decimal(0)
                post = r["voltage"] - r["spikes"]
                for n in range(len(x)):
                    for d in range(4):
                        inc = abs(float(post[n - 8, d])) if n >= 8 else 0.0
                        for k, rho in enumerate(fit["rho"]):
                            mag[k, d] = Decimal.from_float(rho) * mag[k, d] + Decimal.from_float(inc)
                        for k, rho in enumerate(error["rho"]):
                            err[k, d] = Decimal.from_float(rho) * err[k, d] + Decimal.from_float(
                                float(r["error_post"][n, d])
                            )
                constants = r["inflation_constants"]
                factor = mixed._inflation_factor(len(x), constants["m"])
                for weights, states, exact, offset in [
                    (fit["weights"], r["magnitude_final"], mag, constants["offsetA"]),
                    (error["weights"], r["error_final"], err, constants["offsetE"]),
                ]:
                    for d in range(4):
                        dot = 0.0
                        for k, w in enumerate(weights):
                            dot += w * float(states[k, d])
                        query = float(factor * dot + offset)
                        target = sum(
                            (Decimal.from_float(w) * exact[k, d] for k, w in enumerate(weights)), Decimal(0)
                        )
                        self.assertGreaterEqual(Decimal.from_float(query), target)
            results.append(
                dict(
                    dot_mode=dotmode,
                    candidate_bitwise=True,
                    actual_final_bound_arrays="float32",
                    positive_exact_recurrence_queries_contained=True,
                )
            )
        EVIDENCE["candidate_and_actual_states"] = results

    def test_direct_reference_near_guard_and_actual_spike_forks(self):
        fit, error = banks()
        n = 150
        d = 4
        rng = np.random.default_rng(997)
        regular = rng.normal(0.8, 0.65, (n, d))
        t = np.arange(n)
        target = np.empty_like(regular)
        target[:, 0] = 1.0 + np.where(t % 2, 1.0, -1.0) * 1e-13
        target[:, 1] = 0.4 + 0.2 * np.sin(t * 0.3)
        target[:, 2] = -0.1 + 0.15 * np.cos(t * 0.2)
        target[:, 3] = 1.01 + 0.03 * np.sin(t * 0.1)
        from audit_parameter_bank import stable_kernel

        weights = stable_kernel(np.arange(1, n + 1), 0.6)
        q, eta = model.coefficients(0.6, 2.0, 0.05)
        post = target - (target >= 1.0)
        stress = np.empty_like(target)
        for i in range(n):
            stress[i] = (target[i] - q * (weights[:i] @ post[i - 1 :: -1] if i else 0.0)) / eta
        evidence = []
        for family, x in [("regular", regular), ("near_guard", stress)]:
            head = np.linspace(-1.3, 1.9, 12)
            common = 0.1 * np.sin(t * 0.1)
            refv, refu, refs = direct(x)
            refz = model.readout_features(refs) @ head + 0.1 + common
            refscore = mean3(expit(refz))
            refalarm = refscore >= 0.25
            oldr = old.solve(
                x,
                head,
                0.1,
                common,
                fit=fit,
                error_fit=error,
                policy="full_fine",
                reset_policy="tight",
                probability_threshold=0.25,
                capture_diagnostics=True,
            )
            for dotmode in ["legacy"]:
                r = mixed.solve(
                    x,
                    head,
                    0.1,
                    common,
                    fit=fit,
                    error_fit=error,
                    probability_threshold=0.25,
                    positive_dot_mode=dotmode,
                    capture_diagnostics=True,
                )
                for key in ["spikes", "logit", "probability", "alarm"]:
                    self.assertTrue(np.array_equal(r[key], oldr[key]), key)
                vexc = float(max(0.0, np.max(abs(refv - r["voltage"]) - r["error_pre"])))
                uexc = float(max(0.0, np.max(abs(refu - (r["voltage"] - r["spikes"])) - r["error_post"])))
                zexc = float(max(0.0, np.max(r["logit_lower"] - refz), np.max(refz - r["logit_upper"])))
                sexc = float(
                    max(
                        0.0,
                        np.max(r["alarm_score_lower"] - refscore),
                        np.max(refscore - r["alarm_score_upper"]),
                    )
                )
                self.assertLessEqual(max(vexc, uexc, zexc, sexc), 5e-11)
                self.assertFalse(np.any(r["certified"] & (r["spikes"] != refs)))
                wrong = int(np.sum(r["alarm_certified"] & (r["alarm"] != refalarm)))
                self.assertEqual(wrong, 0)
                evidence.append(
                    dict(
                        family=family,
                        dot_mode=dotmode,
                        wrong_certified=wrong,
                        voltage_excess=vexc,
                        post_excess=uexc,
                        logit_excess=zexc,
                        score_excess=sexc,
                        candidate_reference_spike_differences=int(np.sum(r["spikes"] != refs)),
                        unknown_events=int((~r["certified"]).sum()),
                        old_certified=int(oldr["alarm_certified"].sum()),
                        new_certified=int(r["alarm_certified"].sum()),
                    )
                )
        EVIDENCE["direct_reference"] = evidence
        self.assertTrue(any(r["candidate_reference_spike_differences"] for r in evidence))

    def test_profile_allocation(self):
        ledger = {}
        for L, expected in [(14, 47896), (16, 48440)]:
            fit, error = banks(L)
            r = mixed.solve(
                np.zeros((2, 64)),
                np.zeros(192),
                0.0,
                np.zeros(2),
                fit=fit,
                error_fit=error,
                capture_diagnostics=True,
            )
            self.assertEqual(r["numeric_bytes"], expected)
            self.assertEqual(r["saved_numeric_bytes"], 4 * (50 + L) * 64 - 24)
            self.assertEqual(r["state_bytes"], sum(r["state_item_bytes"].values()))
            self.assertEqual(r["magnitude_final"].nbytes, r["state_item_bytes"]["nominal_magnitude"])
            self.assertEqual(r["error_final"].nbytes, r["state_item_bytes"]["error_history"])
            self.assertEqual(r["equivalent_float64_numeric_bytes"], 64256 if L == 14 else 65312)
            ledger[str(L)] = {
                k: r[k]
                for k in [
                    "state_items",
                    "state_dtypes",
                    "state_item_bytes",
                    "kernel_items",
                    "state_bytes",
                    "kernel_bytes",
                    "stream_queue_bytes",
                    "numeric_bytes",
                    "saved_numeric_bytes",
                ]
            }
        self.assertEqual(mixed.storage(31, 11)["numeric_bytes"], 32184)
        EVIDENCE["ledger"] = ledger


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(InflatedBoundTests)
    )
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "validation.json").write_text(
            json.dumps(
                dict(
                    passed=result.wasSuccessful(),
                    tests=result.testsRun,
                    scope="Local arithmetic and independent full-history tests, not ECG utility/timing evidence.",
                    evidence=EVIDENCE,
                ),
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    raise SystemExit(0 if result.wasSuccessful() else 1)

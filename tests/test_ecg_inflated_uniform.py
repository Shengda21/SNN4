from decimal import Decimal, localcontext
import json
from pathlib import Path
import unittest
import numpy as np
from scipy.special import expit
import ecg_model as model
import ecg_reset_envelope as old
import ecg_inflated_uniform as new
from test_ecg_grouped_error import direct, mean3
from audit_parameter_bank import stable_kernel

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = {}


def banks():
    return json.loads((ROOT / "protocol/reset_balance_budget_banks.json").read_text())


class InflatedUniformTests(unittest.TestCase):
    def test_candidate_bitwise_and_actual_float32_storage(self):
        fit = banks()["nominal_banks"]["legacy_positive_refit"]
        rng = np.random.default_rng(701)
        x = rng.normal(0.8, 0.7, (180, 4))
        args = (x, np.linspace(-1.4, 1.7, 12), 0.2, 0.1 * np.cos(np.arange(len(x)) * 0.1))
        reports = []
        for groups in (1, 2, 4):
            kw = dict(fit=fit, groups=groups, capture_diagnostics=True, probability_threshold=0.3)
            baseline = old.fused_uniform(*args, **kw)
            r = new.solve(*args, **kw)
            for key in ("spikes", "logit", "probability", "alarm"):
                np.testing.assert_array_equal(r[key], baseline[key], err_msg=key)
            state = r["group_magnitude_final"]
            self.assertEqual(state.dtype, np.float32)
            self.assertEqual(state.shape, (50, groups))
            self.assertEqual(state.nbytes, 4 * 50 * groups)
            self.assertEqual(r["state_bytes"], sum(r["state_item_bytes"].values()))
            self.assertNotIn("offsetE", r["inflation_constants"])
            self.assertEqual(r["inflation_constants"]["m"], 104)
            self.assertEqual(r["inflation_constants"]["positive_queries"], 1)
            reports.append(
                dict(
                    groups=groups,
                    candidate_bitwise=True,
                    actual_group_dtype=str(state.dtype),
                    actual_group_bytes=state.nbytes,
                )
            )
        EVIDENCE["candidate_and_storage"] = reports

    def test_actual_group_history_query_contains_decimal_recurrence(self):
        fit = banks()["nominal_banks"]["legacy_positive_refit"]
        T = 180
        D = 4
        G = 2
        x = np.random.default_rng(102).normal(0.6, 0.9, (T, D))
        r = new.solve(x, np.zeros(12), 0.0, np.zeros(T), fit=fit, groups=G, capture_diagnostics=True)
        post = r["voltage"] - r["spikes"]
        mapping = np.arange(D) * G // D
        with localcontext() as ctx:
            ctx.prec = 2500
            exact = [[Decimal(0) for g in range(G)] for k in fit["weights"]]
            for n in range(T):
                for g in range(G):
                    inc = float(np.max(abs(post[n - 8, mapping == g]))) if n >= 8 else 0.0
                    for k, rho in enumerate(fit["rho"]):
                        exact[k][g] = Decimal.from_float(float(rho)) * exact[k][g] + Decimal.from_float(inc)
            factor = new._inflation_factor(T, r["inflation_constants"]["m"])
            offset = r["inflation_constants"]["offsetA"]
            margins = []
            for g in range(G):
                dot = 0.0
                for k, w in enumerate(fit["weights"]):
                    dot += w * float(r["group_magnitude_final"][k, g])
                query = float(factor * dot + offset)
                target = sum(
                    (Decimal.from_float(float(w)) * exact[k][g] for k, w in enumerate(fit["weights"])),
                    Decimal(0),
                )
                margin = Decimal.from_float(query) - target
                self.assertGreaterEqual(margin, 0)
                margins.append(format(margin, ".16E"))
        EVIDENCE["actual_final_queries"] = dict(
            groups=G,
            steps=T,
            decimal_precision=2500,
            margins=margins,
            offset=float(offset),
            factor=float(factor),
            same_input_exact_positive_queries_contained=True,
        )

    def test_direct_reference_near_guard_with_actual_spike_differences(self):
        fit = banks()["nominal_banks"]["legacy_positive_refit"]
        T = 150
        D = 4
        t = np.arange(T)
        target = np.empty((T, D))
        target[:, 0] = 1.0 + np.where(t % 2, 1.0, -1.0) * 1e-13
        target[:, 1] = 0.4 + 0.2 * np.sin(t * 0.3)
        target[:, 2] = -0.1 + 0.15 * np.cos(t * 0.2)
        target[:, 3] = 1.01 + 0.03 * np.sin(t * 0.1)
        weights = stable_kernel(np.arange(1, T + 1), 0.6)
        q, eta = model.coefficients(0.6, 2.0, 0.05)
        post = target - (target >= 1.0)
        stress = np.empty_like(target)
        for n in range(T):
            stress[n] = (target[n] - q * (weights[:n] @ post[n - 1 :: -1] if n else 0.0)) / eta
        regular = np.random.default_rng(404).normal(0.8, 0.65, (T, D))
        reports = []
        for family, x in [("regular", regular), ("near_guard", stress)]:
            head = np.linspace(-1.3, 1.9, 12)
            common = 0.1 * np.sin(t * 0.1)
            refv, refu, refs = direct(x)
            refz = model.readout_features(refs) @ head + 0.1 + common
            refscore = mean3(expit(refz))
            refalarm = refscore >= 0.25
            for groups in (2, 4):
                kw = dict(fit=fit, groups=groups, probability_threshold=0.25, capture_diagnostics=True)
                r = new.solve(x, head, 0.1, common, **kw)
                baseline = old.fused_uniform(x, head, 0.1, common, **kw)
                for key in ("spikes", "logit", "probability", "alarm"):
                    np.testing.assert_array_equal(r[key], baseline[key], err_msg=key)
                excess = dict(
                    pre=float(max(0.0, np.max(abs(refv - r["voltage"]) - r["error_pre"]))),
                    post=float(max(0.0, np.max(abs(refu - (r["voltage"] - r["spikes"])) - r["error_post"]))),
                    logit=float(max(0.0, np.max(r["logit_lower"] - refz), np.max(refz - r["logit_upper"]))),
                    score=float(
                        max(
                            0.0,
                            np.max(r["alarm_score_lower"] - refscore),
                            np.max(refscore - r["alarm_score_upper"]),
                        )
                    ),
                )
                self.assertLessEqual(max(excess.values()), 5e-11)
                self.assertFalse(np.any(r["certified"] & (r["spikes"] != refs)))
                wrong = int(np.sum(r["alarm_certified"] & (r["alarm"] != refalarm)))
                self.assertEqual(wrong, 0)
                reports.append(
                    dict(
                        family=family,
                        groups=groups,
                        excess=excess,
                        wrong=wrong,
                        spike_differences=int(np.sum(r["spikes"] != refs)),
                        unknown_events=int(np.sum(~r["certified"])),
                    )
                )
        self.assertTrue(any(row["spike_differences"] for row in reports))
        EVIDENCE["direct_reference"] = reports

    def test_exact_ledger_and_feasible_positive_bank(self):
        pool = banks()["nominal_banks"]
        fit = pool["legacy_positive_refit"]
        report = []
        for G, expected in [(32, 39216), (64, 46128)]:
            r = new.solve(
                np.zeros((2, 64)),
                np.zeros(192),
                0.0,
                np.zeros(2),
                fit=fit,
                groups=G,
                capture_diagnostics=True,
            )
            baseline = old.fused_uniform(
                np.zeros((2, 64)), np.zeros(192), 0.0, np.zeros(2), fit=fit, groups=G
            )
            self.assertEqual(r["numeric_bytes"], expected)
            self.assertEqual(
                r["equivalent_float64_numeric_bytes"], baseline["state_bytes"] + baseline["kernel_bytes"] + 96
            )
            self.assertEqual(r["numeric_bytes"], 5904 + 16 * G + (528 + 4 * G) * 50)
            self.assertEqual(r["saved_numeric_bytes"], 4 * 50 * G - 16)
            report.append(dict(K=50, G=G, numeric_bytes=r["numeric_bytes"], saved=r["saved_numeric_bytes"]))
        feasible = [
            (float(b["epsilon"]), len(b["weights"]), bid)
            for bid, b in pool.items()
            if new.storage(len(b["weights"]), groups=32)["numeric_bytes"] <= 32768
        ]
        eps, K, bid = min(feasible)
        self.assertEqual(K, 40)
        r = new.solve(np.zeros((2, 64)), np.zeros(192), 0.0, np.zeros(2), fit=pool[bid], groups=32)
        self.assertEqual(r["numeric_bytes"], 32656)
        report.append(dict(budget=32768, K=K, G=32, bank=bid, epsilon=eps, numeric_bytes=r["numeric_bytes"]))
        EVIDENCE["ledger_and_kernel_only_selection"] = report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(InflatedUniformTests)
    )
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "validation.json").write_text(
            json.dumps(
                dict(
                    passed=result.wasSuccessful(),
                    tests=result.testsRun,
                    scope="Local synthetic arithmetic/candidate/direct-history/ledger checks only; no ECG experiment.",
                    evidence=EVIDENCE,
                ),
                indent=2,
            )
            + "\n"
        )
    raise SystemExit(0 if result.wasSuccessful() else 1)

import json
from pathlib import Path
import unittest
import numpy as np
from check_bound_storage import audit_plan, audit_case, storage, aggregate, verify_readout, Audit
import test_check_sparse_fine as fixtures
from test_check_sparse_fine import independent_arrays


class BoundCheckerTests(unittest.TestCase):
    def setUp(self):
        self.h = fixtures.CheckerTests()
        self.h.setUp()
        self.addCleanup(self.h.tearDown)

    def test_frozen_plan_and_ledgers(self):
        root = Path(__file__).resolve().parents[1]
        plan = json.loads((root / "protocol/bound_storage_plan.json").read_text())
        banks = json.loads((root / "protocol/reset_balance_budget_banks.json").read_text())
        r = audit_plan(plan, banks, root)
        self.assertEqual(len(r["arms"]), 10)
        sizes = {x["id"]: x["numeric_bytes"] for x in r["arms"]}
        self.assertEqual(sizes["b48_mixed"], 47872)
        self.assertEqual(sizes["b32_mixed"], 32160)
        self.assertEqual(sizes["b48_grouped_error11"], 48848)
        self.assertEqual(r["quantization"]["store_rounding"], "strict")
        bad = json.loads(json.dumps(plan))
        bad["arms"][0]["bytes"] += 1
        with self.assertRaises(AssertionError):
            audit_plan(bad, banks, root)

    def fixture(self):
        h = self.h
        case = dict(dataset="synthetic", record="test", seed=321, stratum="unit_test_only")
        nominal = dict(weights=[0.01], recent=8, horizon=100)
        error = dict(weights=[0.1], recent=0, horizon=100)
        banks = dict(nominal_banks={"testbank": nominal}, error_banks={"1": error})
        arms = []
        for kind, g, q, budget, eligible in [
            ("mixed", 64, 1, 6000, True),
            ("full_fine", 64, 1, 6000, False),
            ("uniform", 32, 0, 8000, True),
            ("grouped", 32, 1, 8000, True),
        ]:
            arm = dict(id=kind, kind=kind, bank="testbank", K=1, Q=q, G=g, budget=budget, eligible=eligible)
            arm["bytes"] = storage(arm, nominal, error if q else None)["numeric_bytes"]
            arms.append(arm)
        plan = dict(arms=arms, cases=[case], timing_repeats=3)
        paths = [
            (h.root / "results/task/models/fexternal_frac_a06_s321.npz", h.model),
            (h.root / "data/features/synthetic/test.npz", h.features),
            (
                h.root / "results/comparisons/fexternal_frac_a06_s321/synthetic/test/full_reference.npz",
                h.reference,
            ),
        ]
        for path, data in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **data)
        dest = h.out / "synthetic/321/test"
        dest.mkdir(parents=True)
        rows = []
        for arm in arms:
            known = h.known.copy()
            if arm["kind"] == "full_fine":
                known[:, [1, 5]] = True
            data = independent_arrays(h.spikes, known, h.model, h.features["mask"])
            _, _, values, _ = verify_readout(data, h.c, h.reference, Audit())
            values["spike_differences"] = values.pop("actual_spike_differences")
            values["alarm_differences"] = values.pop("actual_alarm_differences")
            row = dict(**case, **arm, **values, internal_wrong=0, warm_times=[0.1, 0.2, 0.3], warm_median=0.2)
            rows.append(row)
            np.savez(dest / (arm["id"] + ".npz"), **data)
            if arm["kind"] in ("mixed", "full_fine"):
                scale = 0.11 if arm["kind"] == "mixed" else 0.1
                np.savez(
                    dest / (arm["id"] + "__bounds.npz"),
                    error_pre=np.full(h.spikes.shape, scale),
                    error_post=np.full(h.spikes.shape, scale + 0.1),
                )
        (dest / "summary.json").write_text(json.dumps(dict(complete=True, rows=rows)))
        return case, plan, banks, dest

    def test_case_stats_and_precision_control(self):
        case, plan, banks, dest = self.fixture()
        h = self.h
        report, rows = audit_case(case, 0, plan, banks, h.out, h.root)
        self.assertTrue(report["passed"])
        self.assertEqual(len(rows), 4)
        controls = report["precision_controls"]
        self.assertEqual(len(controls), 1)
        self.assertFalse(controls[0]["control_eligible"])
        self.assertEqual(controls[0]["error_pre_max_narrowing"], 0.0)
        self.assertEqual(aggregate(rows, plan)["mixed"]["pairs"], 1)

    def test_narrower_mixed_bounds_rejected(self):
        case, plan, banks, dest = self.fixture()
        h = self.h
        np.savez(
            dest / "mixed__bounds.npz",
            error_pre=np.full(h.spikes.shape, 0.09),
            error_post=np.full(h.spikes.shape, 0.21),
        )
        with self.assertRaisesRegex(AssertionError, "not narrower"):
            audit_case(case, 0, plan, banks, h.out, h.root)


if __name__ == "__main__":
    unittest.main()

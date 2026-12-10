import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy.special import expit
from check_sparse_fine import (
    Audit,
    context,
    verify_readout,
    ledger,
    packed,
    audit_case,
    aggregates,
    rank,
    mean3,
    audit_selection,
)

MODELS = Path(__file__).resolve().parents[1] / "results/task/models"


def independent_arrays(spikes, known, model, mask):
    n, d = spikes.shape
    rho = np.exp(-float(model["h"]) / model["taus"])
    head = model["head"].reshape(d, -1)
    point = np.zeros_like(head)
    low = np.zeros_like(head)
    high = np.zeros_like(head)
    z = []
    lo = []
    hi = []
    for t in range(n):
        point *= rho
        low *= rho
        high *= rho
        for j in range(d):
            for m, r in enumerate(rho):
                w = head[j, m]
                p = 1 - r
                s = float(spikes[t, j])
                sl = s if known[t, j] else 0.0
                su = s if known[t, j] else 1.0
                point[j, m] += p * w * s
                low[j, m] += p * w * (sl if w >= 0 else su)
                high[j, m] += p * w * (su if w >= 0 else sl)
        z.append(float(model["bias"]) + point.sum())
        lo.append(float(model["bias"]) + low.sum())
        hi.append(float(model["bias"]) + high.sum())
    z = np.array(z)
    lo = np.array(lo)
    hi = np.array(hi)
    threshold = float(model["probability_threshold"])
    score = mean3(expit(z))
    sl = mean3(expit(lo))
    su = mean3(expit(hi))
    return dict(
        logit=z,
        logit_lower=lo,
        logit_upper=hi,
        alarm=score >= threshold,
        alarm_score_lower=sl,
        alarm_score_upper=su,
        alarm_certified=(sl >= threshold) | (su < threshold),
        spikes_packed=np.packbits(spikes.ravel(), bitorder="little"),
        internal_certified_packed=np.packbits(known.ravel(), bitorder="little"),
        spike_shape=np.array(spikes.shape),
        scored_mask=mask,
        probability_threshold=np.array(threshold),
    )


class CheckerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="sparse_fine_checker_")
        self.base = Path(self.temp.name)
        self.root = self.base / "ecg"
        self.out = self.base / "results"
        self.n = 17
        self.d = 64
        rng = np.random.default_rng(52)
        self.model = dict(
            alpha=np.array(0.6),
            h=np.array(2.0),
            leak=np.array(0.05),
            threshold=np.array(1.0),
            probability_threshold=np.array(0.43),
            mean=np.zeros(2),
            scale=np.ones(2),
            W=np.zeros((2, 64)),
            projection_bias=np.zeros(64),
            common_weights=np.zeros(2),
            taus=np.array([8.0, 32.0, 128.0]),
            head=rng.normal(size=192) / 5,
            bias=np.array(0.27),
        )
        self.features = dict(X=np.zeros((self.n, 2)), mask=np.ones(self.n, bool), y=np.zeros(self.n))
        self.spikes = rng.random((self.n, 64)) > 0.6
        self.known = np.ones_like(self.spikes)
        self.known[3:10, [1, 5]] = False
        self.known[8:12, 12] = False
        self.reference = independent_arrays(
            self.spikes, np.ones_like(self.known), self.model, self.features["mask"]
        )
        self.data = independent_arrays(self.spikes, self.known, self.model, self.features["mask"])
        self.c = context(self.model, self.features, self.reference)

    def tearDown(self):
        self.temp.cleanup()

    def test_readout_reference_and_tampering(self):
        _, _, values, gap = verify_readout(self.data, self.c, self.reference, Audit())
        self.assertLess(gap, 1e-12)
        self.assertEqual(values["actual_spike_differences"], 0)
        broken = {**self.data, "logit_lower": self.data["logit_lower"] + 0.01}
        with self.assertRaises(AssertionError):
            verify_readout(broken, self.c, self.reference, Audit())
        broken = {**self.data, "alarm_certified": ~self.data["alarm_certified"]}
        with self.assertRaises(AssertionError):
            verify_readout(broken, self.c, self.reference, Audit())

    def test_packed_shape_and_padding(self):
        data = {**self.data, "spike_shape": np.array([17, 63])}
        with self.assertRaises(AssertionError):
            packed(data, "spikes_packed")

    def test_budget_and_rank(self):
        nominal = dict(weights=[1.0] * 50, recent=8)
        error = dict(weights=[1.0] * 11)
        self.assertEqual(ledger(nominal, error, 64, 3, 32, 35)["numeric_bytes"], 49136)
        self.assertEqual(ledger(nominal, error, 64, 3, 40, 0)["numeric_bytes"], 48928)
        self.assertEqual(rank([0.0, 1.0, 1.0], [99.0, 2.0, 3.0]), [2, 1, 0])

    def fixture_case(self):
        case = dict(dataset="synthetic", record="test", seed=321, stratum="unit_test_only")
        cfg = dict(id="testcfg", Q=1, S=2, budget=1000000, nominal_bank_id="testbank", extra_groups=33)
        plan = dict(configs=[cfg], policies=["head", "random_17"], timing_repeats=3)
        frozen = dict(selection={"321/testcfg": dict(selections={"head": [1, 5], "random_17": [5, 12]})})
        banks = dict(
            nominal_banks={"testbank": dict(weights=[0.01], recent=8)}, error_banks={"1": dict(weights=[0.1])}
        )
        paths = [
            (self.root / "results/task/models/fexternal_frac_a06_s321.npz", self.model),
            (self.root / "data/features/synthetic/test.npz", self.features),
            (
                self.root / "results/comparisons/fexternal_frac_a06_s321/synthetic/test/full_reference.npz",
                self.reference,
            ),
        ]
        for path, data in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **data)
        dest = self.out / "evaluation/synthetic/321/test"
        dest.mkdir(parents=True)
        rows = []
        for name, ids, g in [
            ("uniform_g32", [], 32),
            ("uniform_more_groups", [], 33),
            ("head", [1, 5], 32),
            ("random_17", [5, 12], 32),
        ]:
            known = self.known.copy()
            known[:, ids] = True
            data = independent_arrays(self.spikes, known, self.model, self.features["mask"])
            _, _, values, _ = verify_readout(data, self.c, self.reference, Audit())
            values.update(
                lost_from_g32=int(np.sum(self.data["alarm_certified"] & ~data["alarm_certified"])),
                gained_from_g32=int(
                    np.sum(self.features["mask"] & ~self.data["alarm_certified"] & data["alarm_certified"])
                ),
            )
            row = dict(
                **case,
                config=cfg["id"],
                policy=name,
                selected_ids=ids,
                groups=g,
                numeric_bytes=ledger(
                    banks["nominal_banks"]["testbank"], banks["error_banks"]["1"], 64, 3, g, len(ids)
                )["numeric_bytes"],
                **values,
                warm_times=[0.1, 0.2, 0.3],
                warm_median=0.2,
            )
            rows.append(row)
            np.savez(dest / f"testcfg__{name}.npz", **data)
        (dest / "summary.json").write_text(json.dumps(dict(complete=True, rows=rows)))
        return case, plan, frozen, banks, dest

    @unittest.skipUnless(
        (MODELS / "fexternal_frac_a06_s321.npz").exists(), "needs the trained readout models"
    )
    def test_selection_freeze_consistency_with_real_bank_contracts(self):
        # All-zero calibration scores with the real bank and model metadata.
        root = Path(__file__).resolve().parents[1]
        plan = json.loads((root / "protocol/sparse_fine_plan.json").read_text())
        banks = json.loads((root / "protocol/reset_balance_budget_banks.json").read_text())
        frozen = dict(
            schema="sparse_fine_selection_v1", frozen_utc="synthetic-unit-test", plan=plan, selection={}
        )
        for seed in plan["seeds"]:
            with np.load(root / f"results/task/models/fexternal_frac_a06_s{seed}.npz") as z:
                impact = abs(z["head"].reshape(64, -1)).sum(1)
            for cfg in plan["configs"]:
                scores = {
                    k: [0.0] * 64
                    for k in ["unknown_count", "reducible_count", "decision_deficit", "logit_width"]
                }
                ranks = {k: rank(v, impact) for k, v in scores.items()}
                ranks["head"] = rank(impact, impact)
                ranks["spread"] = np.argsort((np.arange(64) * 37) % 64).tolist()
                for rs in plan["random_seeds"]:
                    ranks[f"random_{rs}"] = np.random.default_rng(rs + seed).permutation(64).tolist()
                frozen["selection"][f"{seed}/{cfg['id']}"] = dict(
                    seed=seed,
                    config=cfg,
                    scores=scores,
                    rankings=ranks,
                    selections={k: sorted(v[: cfg["S"]]) for k, v in ranks.items()},
                    calibration=[
                        dict(record=r, frames=1, coarse_coverage=1.0, fine_coverage=1.0, uncertain=0)
                        for r in plan["calibration_records"]
                    ],
                )
        report = audit_selection(plan, frozen, banks, root)
        self.assertEqual(len(report["deployments"]), 6)
        frozen["selection"][f"321/{plan['configs'][0]['id']}"]["selections"]["head"] = [0, 1, 2]
        with self.assertRaises(AssertionError):
            audit_selection(plan, frozen, banks, root)

    def test_complete_case_and_frozen_selection_rejection(self):
        case, plan, frozen, banks, dest = self.fixture_case()
        report, rows = audit_case(case, plan, frozen, banks, self.out, self.root)
        self.assertTrue(report["passed"])
        self.assertEqual(len(rows), 4)
        self.assertEqual(aggregates(rows)["testcfg/head"]["pairs"], 1)
        frozen["selection"]["321/testcfg"]["selections"]["head"] = [1, 6]
        with self.assertRaises(AssertionError):
            audit_case(case, plan, frozen, banks, self.out, self.root)

    def test_unselected_mask_change_rejected(self):
        case, plan, frozen, banks, dest = self.fixture_case()
        path = dest / "testcfg__head.npz"
        with np.load(path) as z:
            data = {k: z[k].copy() for k in z.files}
        known = packed(data, "internal_certified_packed")
        known[:, 12] = True
        changed = independent_arrays(self.spikes, known, self.model, self.features["mask"])
        np.savez(path, **changed)
        with self.assertRaisesRegex(AssertionError, "Unselected neurons"):
            audit_case(case, plan, frozen, banks, self.out, self.root)


if __name__ == "__main__":
    unittest.main()

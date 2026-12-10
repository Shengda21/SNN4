import copy, json, unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import check_bound_storage as storage
import check_bound_confirmation as confirmation
from test_check_bound_storage import BoundCheckerTests
from test_check_sparse_fine import independent_arrays


def constants(nominal, error=None):
    # Fixture metadata, checked with Decimal.
    N = int(nominal["horizon"]) + 1
    m = 2 * max(len(nominal["weights"]), len(error["weights"]) if error else 0) + 4
    u64 = 2.0**-53
    us = 2.0**-24 + 2 * u64
    up = lambda x: float(np.nextafter(float(x), np.inf))
    loss = up(up(N * us) + m * u64)
    den = float(np.nextafter(1 - loss, -np.inf))
    factor = up(1 / den)
    sums = []
    offsets = []
    for bank in [nominal] + ([] if error is None else [error]):
        W = 0.0
        for w in bank["weights"]:
            W = up(W + w)
        sums.append(W)
        offsets.append(
            up(up(factor * up(up(N * 2.0**-149 * W) + up((m + 2) * np.nextafter(0.0, 1.0)))) / (1 - u64))
        )
    out = dict(
        horizon=N - 1,
        N=N,
        m=m,
        u32=2.0**-24,
        u64=u64,
        u_effective=us,
        tiny32=2.0**-149,
        tiny64=float(np.nextafter(0.0, 1.0)),
        max_factor=factor,
        offsetA=offsets[0],
    )
    if error:
        out.update(weight_sums_upper=sums, offsetE=offsets[1])
    else:
        out.update(weight_sum_upper=sums[0], positive_queries=1)
    return out


class ConfirmationCheckerTests(unittest.TestCase):
    def setUp(self):
        self.fixture = BoundCheckerTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def make_untimed(self):
        f = self.fixture
        case, oldplan, banks, dest = f.fixture()
        h = f.h
        arms = []
        rows = []
        for kind, q, g in [("inflated", 1, 64), ("full_fine", 1, 64), ("inflated_uniform", 0, 32)]:
            arm = dict(id=kind, kind=kind, bank="testbank", K=1, Q=q, G=g, budget=8000, eligible=True)
            nominal = banks["nominal_banks"]["testbank"]
            error = banks["error_banks"]["1"] if q else None
            cost = storage.storage(arm, nominal, error)
            arm["bytes"] = cost["numeric_bytes"]
            arms.append(arm)
            data = independent_arrays(h.spikes, h.known, h.model, h.features["mask"])
            _, _, values, _ = storage.verify_readout(data, h.c, h.reference, storage.Audit())
            values["spike_differences"] = values.pop("actual_spike_differences")
            values["alarm_differences"] = values.pop("actual_alarm_differences")
            row = dict(**case, **arm, **values, internal_wrong=0, candidate_equal=True)
            rows.append(row)
            compressed = kind != "full_fine"
            data.update(
                runtime_state_dtype=np.array("float32" if compressed else "float64"),
                store_rounding=np.array("nearest_inflated" if compressed else "float64_nearest"),
                numeric_bytes=np.array(cost["numeric_bytes"]),
                positive_dot_mode=np.array("legacy"),
            )
            if kind == "inflated":
                dtypes = dict(
                    inflation_factor="float64",
                    nominal_signed="float64",
                    nominal_recent="float64",
                    individual_emax="float64",
                    aggregate_readout="float64",
                    nominal_magnitude="float32",
                    error_history="float32",
                )
                finals = dict(magnitude_final="float32", error_final="float32")
            elif kind == "inflated_uniform":
                dtypes = dict(
                    inflation_factor="float64",
                    nominal_signed="float64",
                    nominal_recent="float64",
                    nominal_group_history="float32",
                    nominal_group_incoming="float64",
                    nominal_group_tail="float64",
                    individual_umax="float64",
                    individual_emax="float64",
                    aggregate_readout="float64",
                    group_index_int64="int64",
                )
                finals = dict(group_magnitude_final="float32")
            else:
                dtypes = None
                finals = {}
            data["runtime_positive_array_dtypes_json"] = np.array(json.dumps(finals))
            if compressed:
                data["state_dtypes_json"] = np.array(json.dumps(dtypes))
                data["inflation_constants_json"] = np.array(json.dumps(constants(nominal, error)))
                data["provider_schema"] = np.array(
                    "inflated_positive_bound_v1" if kind == "inflated" else "inflated_uniform_v1"
                )
            np.savez(dest / (kind + ".npz"), **data)
        plan = dict(schema="bound_storage_inflated_v1", cases=[case], arms=arms)
        (dest / "summary.json").write_text(json.dumps(dict(complete=True, rows=rows)))
        return case, plan, banks, dest

    def test_untimed_case_metadata_and_aggregates(self):
        case, plan, banks, dest = self.make_untimed()
        h = self.fixture.h
        report, rows = storage.audit_case(
            case, 0, plan, banks, h.out, h.root, timed=False, require_bounds=False, require_metadata=True
        )
        self.assertEqual(len(report["arms"]), 3)
        for r in report["arms"]:
            self.assertTrue(r["runtime_metadata"]["required_runtime_fields_present"])
        summary = confirmation.aggregate_untimed(rows, plan)
        self.assertTrue(
            all("warm_sum" not in x and x["candidate_equal_pairs"] == 1 for x in summary.values())
        )
        confirmation.check_aggregate(summary, summary, storage.Audit(), "fixture")

    def test_bad_offset_and_dtype_rejected(self):
        case, plan, banks, dest = self.make_untimed()
        h = self.fixture.h
        with np.load(dest / "inflated.npz") as z:
            data = {k: z[k] for k in z.files}
        meta = json.loads(str(data["inflation_constants_json"]))
        meta["offsetA"] = 0.0
        data["inflation_constants_json"] = np.array(json.dumps(meta))
        np.savez(dest / "inflated.npz", **data)
        with self.assertRaisesRegex(AssertionError, "offset"):
            storage.audit_case(
                case, 0, plan, banks, h.out, h.root, timed=False, require_bounds=False, require_metadata=True
            )
        data["inflation_constants_json"] = np.array(
            json.dumps(constants(banks["nominal_banks"]["testbank"], banks["error_banks"]["1"]))
        )
        data["runtime_positive_array_dtypes_json"] = np.array(
            json.dumps(dict(magnitude_final="float64", error_final="float32"))
        )
        np.savez(dest / "inflated.npz", **data)
        with self.assertRaisesRegex(AssertionError, "dtype"):
            storage.audit_case(
                case, 0, plan, banks, h.out, h.root, timed=False, require_bounds=False, require_metadata=True
            )

    def test_untimed_rejects_timing_and_missing_metadata(self):
        case, plan, banks, dest = self.make_untimed()
        h = self.fixture.h
        saved = json.loads((dest / "summary.json").read_text())
        saved["rows"][0]["warm_median"] = 0.1
        (dest / "summary.json").write_text(json.dumps(saved))
        with self.assertRaisesRegex(AssertionError, "timing"):
            storage.audit_case(
                case, 0, plan, banks, h.out, h.root, timed=False, require_bounds=False, require_metadata=True
            )
        del saved["rows"][0]["warm_median"]
        (dest / "summary.json").write_text(json.dumps(saved))
        with np.load(dest / "inflated.npz") as z:
            data = {k: z[k] for k in z.files if k != "runtime_state_dtype"}
        np.savez(dest / "inflated.npz", **data)
        with self.assertRaisesRegex(AssertionError, "Required saved"):
            storage.audit_case(
                case, 0, plan, banks, h.out, h.root, timed=False, require_bounds=False, require_metadata=True
            )

    def test_partial_never_complete(self):
        root = Path(__file__).resolve().parents[1]
        plan = json.loads((root / "protocol/bound_storage_confirmation_reservation.json").read_text())
        case = plan["cases"][0]
        rows = [
            dict(
                **case,
                **arm,
                frames=10,
                scored_frames=10,
                certified_scored=9,
                coverage=0.9,
                uncertain=3,
                wrong=0,
                internal_wrong=0,
                max_excess=0.0,
                spike_differences=0,
                alarm_differences=0,
                candidate_equal=True,
            )
            for arm in plan["arms"]
        ]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "run_plan.json").write_text(json.dumps(plan))
            (out / "run_manifest.json").write_text("{}")
            dest = out / case["dataset"] / str(case["seed"]) / case["record"]
            dest.mkdir(parents=True)
            (dest / "summary.json").write_text("{}")
            # Only orchestration and partial completion are tested here.
            with (
                patch.object(confirmation, "launch_gate", return_value={"passed": True}),
                patch.object(confirmation, "audit_manifest", return_value={}),
                patch.object(confirmation, "audit_case", return_value=({"passed": True}, rows)),
            ):
                result = confirmation.audit_directory(out, out, root, allow_partial=True)
                self.assertTrue(result["passed"])
                self.assertFalse(result["complete"])
                self.assertEqual(result["cases_checked"], 1)
                self.assertEqual(result["rows_checked"], 3)
                self.assertEqual(len(result["missing_cases"]), 518)
                result = confirmation.audit_directory(out, out, root, allow_partial=False)
                self.assertFalse(result["passed"])
                self.assertFalse(result["complete"])

    def test_partial_flag_and_gate(self):
        root = Path(__file__).resolve().parents[1]
        primary = json.loads((root / "protocol/bound_storage_inflated_plan.json").read_text())
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = []
            for case in primary["cases"]:
                for arm in primary["arms"]:
                    rows.append(
                        dict(
                            **case,
                            **arm,
                            scored_frames=100,
                            certified_scored=51 if arm["id"] == "b48_inflated" else 50,
                        )
                    )
            counts = {
                aid: dict(scored_frames=2700, certified_scored=1377 if aid == "b48_inflated" else 1350)
                for aid in ["b48_inflated", "b48_inflated_uniform_g64"]
            }
            (out / "summary.json").write_text(
                json.dumps(dict(complete=True, plan=primary, rows=rows, summary=counts))
            )
            audit = dict(
                passed=True, complete=True, cases_checked=27, rows_checked=270, errors=[], aggregates=counts
            )
            (out / "independent_check.json").write_text(json.dumps(audit))
            self.assertTrue(confirmation.launch_gate(out, primary)["passed"])
            audit["complete"] = False
            (out / "independent_check.json").write_text(json.dumps(audit))
            with self.assertRaises(AssertionError):
                confirmation.launch_gate(out, primary)


if __name__ == "__main__":
    unittest.main()

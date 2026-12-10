import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import run_bound_confirmation as runner
import test_check_sparse_fine as fixtures


class ConfirmationRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="confirmation_runner_")
        self.base = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.plan = json.loads(
            (runner.ROOT / "protocol/bound_storage_confirmation_reservation.json").read_text()
        )
        self.banks = json.loads((runner.ROOT / "protocol/reset_balance_budget_banks.json").read_text())

    def test_exact_reservation_and_ledger(self):
        nominal, error = runner.validate_reservation(self.plan, self.banks)
        self.assertEqual(set(nominal), {"legacy_positive_refit"})
        self.assertEqual(set(error), {"14"})
        self.assertEqual(len(self.plan["cases"]), 519)
        broken = json.loads(json.dumps(self.plan))
        broken["arms"][0]["bytes"] += 8
        with self.assertRaises(ValueError):
            runner.validate_reservation(broken, self.banks)

    def make_primary(self, method_cert=90, control_cert=80):
        out = self.base / "primary"
        out.mkdir(exist_ok=True)
        cases = [dict(dataset="synthetic", record=str(i), seed=321) for i in range(27)]
        rows = []
        summary = {}
        for aid, cert in [("b48_inflated", method_cert), ("b48_inflated_uniform_g64", control_cert)]:
            rr = [
                dict(
                    **c,
                    id=aid,
                    scored_frames=100,
                    certified_scored=cert,
                    coverage=0.0,
                    wrong=0,
                    internal_wrong=0,
                    max_excess=0.0,
                )
                for c in cases
            ]
            rows += rr
            summary[aid] = dict(pairs=27, scored_frames=2700, certified_scored=27 * cert)
        runner.atomic_json(
            out / "summary.json", dict(complete=True, plan=dict(cases=cases), rows=rows, summary=summary)
        )
        runner.atomic_json(
            out / "independent_check.json",
            dict(passed=True, complete=True, cases_checked=27, aggregates=summary),
        )
        return out, cases

    def test_launch_gate_uses_integers_and_rejects_overlap(self):
        out, cases = self.make_primary()
        gate = runner.launch_gate(out)
        self.assertEqual(gate["gain_certified_frames"], 270)
        with self.assertRaisesRegex(ValueError, "overlap"):
            runner.launch_gate(out, cases[:1])
        out, _ = self.make_primary(90, 90)
        with self.assertRaisesRegex(ValueError, "strict certified"):
            runner.launch_gate(out)
        out, _ = self.make_primary()
        a = json.loads((out / "independent_check.json").read_text())
        a["aggregates"]["b48_inflated"]["certified_scored"] -= 1
        runner.atomic_json(out / "independent_check.json", a)
        with self.assertRaisesRegex(ValueError, "aggregate"):
            runner.launch_gate(out)

    def test_case_atomic_save_resume_and_no_timing_aggregate(self):
        h = fixtures.CheckerTests()
        h.setUp()
        self.addCleanup(h.tearDown)
        case = dict(dataset="synthetic", record="test", seed=321, stratum="unit_test_only")
        plan = dict(self.plan, cases=[case])
        nominal, error = runner.validate_reservation(self.plan, self.banks)
        runner._STATE.update(out=self.base / "out", plan=plan, nominal=nominal, error=error)
        kw = dict(
            alpha=0.6,
            h=2.0,
            leak=0.05,
            theta=1.0,
            taus=h.model["taus"],
            probability_threshold=float(h.model["probability_threshold"]),
        )
        base = (np.zeros((h.n, h.d)), h.model["head"], float(h.model["bias"]), np.zeros(h.n))
        reference = h.reference

        def fake_provider(cfg, *args):
            result = {
                key: value.copy() if isinstance(value, np.ndarray) else value
                for key, value in reference.items()
            }
            result.update(
                spikes=h.spikes.copy(),
                certified=np.ones_like(h.spikes),
                state_bytes=cfg["bytes"] - 196,
                kernel_bytes=100,
                probability=np.zeros(h.n),
                schema="synthetic_fixture_only",
                bound_state_dtype="float64" if cfg["kind"] == "full_fine" else "float32",
                store_rounding="float64_nearest" if cfg["kind"] == "full_fine" else "nearest_inflated",
                positive_dot_mode="legacy",
            )
            return result

        with (
            patch.object(runner, "load_case", return_value=(h.model, base, kw, h.features["mask"])),
            patch.object(
                runner, "read_reference", return_value=(reference["logit"], reference["alarm"], h.spikes)
            ),
            patch.object(runner, "run_provider", side_effect=fake_provider),
        ):
            result = runner.run_case(case)
        self.assertTrue(result["complete"])
        self.assertEqual(len(result["rows"]), 3)
        prior = runner.completed_case(case, plan, runner._STATE["out"])
        self.assertEqual(prior, result)
        summary = runner.snapshot(plan, {runner.case_key(case): result})
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["candidate_equality"], dict(total_cases=1, passed_cases=1, failed_cases=0))
        for item in summary["summary"].values():
            self.assertEqual(item["full_pairs"], 1)
            self.assertEqual(item["candidate_equal_pairs"], 1)
            self.assertNotIn("warm_sum", item)
        self.assertEqual(set(summary["by_dataset"]), {"synthetic"})
        dest = runner._STATE["out"] / "synthetic/321/test"
        # A missing output invalidates completion, allowing a clean case rerun.
        (dest / (plan["arms"][0]["id"] + ".npz")).unlink()
        self.assertIsNone(runner.completed_case(case, plan, runner._STATE["out"]))


if __name__ == "__main__":
    unittest.main()

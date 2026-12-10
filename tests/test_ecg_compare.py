import json, tempfile, unittest
from pathlib import Path
import numpy as np
from ecg_compare import evaluate_record


class RecordComparisonTests(unittest.TestCase):
    def test_frozen_model_comparison_bound_checks_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            T, P, D = 193, 4, 3
            rng = np.random.default_rng(610)
            features = root / "record.npz"
            model = root / "model_seed610.npz"
            mask = np.ones(T, bool)
            mask[:15] = False
            y = np.zeros(T)
            y[40:80] = 1
            y[120:170] = 1
            y[90] = -1
            mask[90] = False
            np.savez_compressed(
                features,
                X=rng.normal(size=(T, P)),
                y=y,
                t=(np.arange(T) + 1) * 2.0,
                mask=mask,
                metadata=np.array(json.dumps(dict(dataset="synthetic", record="record"))),
            )
            np.savez_compressed(
                model,
                mean=np.zeros(P),
                scale=np.ones(P),
                W=rng.normal(size=(P, D)) * 0.2,
                projection_bias=np.zeros(D),
                alpha=0.6,
                h=2.0,
                leak=0.05,
                threshold=1.0,
                head=rng.normal(size=D * 3) * 0.3,
                bias=0.1,
                common_weights=rng.normal(size=P) * 0.1,
                probability_threshold=0.5,
            )
            got = evaluate_record(features, model, root / "results", solverranks=(8, 16), trace_ranks=(8,))
            self.assertEqual(len(got["rows"]), 5)
            self.assertTrue(all(row["status"] == "ok" for row in got["rows"]))
            for row in got["rows"][1:]:
                self.assertEqual(row["task"]["valid_frame_count"], int(mask.sum()))
                if row["method"] == "certified_soe":
                    self.assertEqual(row["certified_internal_wrong_spikes"], 0)
                    self.assertEqual(row["certified_alarm_disagreements"], 0)
                    for key in (
                        "pre_bound_check",
                        "post_bound_check",
                        "logit_bound_check",
                        "probability_bound_check",
                    ):
                        self.assertEqual(row[key]["violation_count_beyond_diagnostic_slack"], 0)
            folder = root / "results" / "model_seed610" / "synthetic" / "record"
            with np.load(folder / "full_reference.npz") as saved:
                self.assertNotIn("pre", saved.files)
                unpacked = np.unpackbits(saved["spikes_packed"], bitorder="little")[: T * D].reshape(
                    tuple(saved["spike_shape"])
                )
                self.assertEqual(unpacked.shape, (T, D))
                self.assertTrue(np.all(saved["prediction_valid"]))
            with np.load(folder / "certified_soe_8.npz") as saved:
                self.assertEqual(len(saved["alarm_certified"]), T)
            resumed = evaluate_record(features, model, root / "results", solverranks=(8, 16))
            self.assertEqual(resumed["rows"], got["rows"])
            with self.assertRaises(ValueError):
                evaluate_record(features, model, root / "results", solverranks=(8,))


if __name__ == "__main__":
    unittest.main(verbosity=2)

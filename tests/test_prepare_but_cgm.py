import io, unittest, json, tempfile
from pathlib import Path
from dataclasses import asdict
from prepare_but_cgm import reuse_existing, ecg_data, DATASET, VERSION
import numpy as np
from prepare_but_cgm import adapt, h5_schema


class AdapterTest(unittest.TestCase):
    def test_missing_second_channel_and_unit_scale(self):
        out = adapt(np.array([[1000.0], [np.nan], [-250.0]]), 0.001)
        np.testing.assert_allclose(out[:, 0], [1.0, np.nan, -0.25], equal_nan=True)
        self.assertTrue(np.isnan(out[:, 1]).all())

    def test_shape_flatten_preserves_order(self):
        np.testing.assert_array_equal(adapt([[1, 2, 3]], 1)[:, 0], [1, 2, 3])

    def test_released_hdf5_schema_and_unknown_unit(self):
        import h5py

        with h5py.File(io.BytesIO(), "w") as h:
            h.create_dataset("ECG", data=np.zeros((1000, 1), np.float32))
            h.create_dataset("sampling_freq", data=np.array([[1000]], np.float32))
            h.create_dataset("duration_hours", data=np.array([[1]], np.float32))
            h.create_dataset("num_samples", data=np.array([[1000]], np.int64))
            h.attrs["units"] = "uV"
            data, fs, unit, factor, attrs = h5_schema(h)
            self.assertEqual((data.shape, fs, unit, factor), ((1000, 1), 1000.0, "uV", 0.001))
            del h.attrs["units"]
            with self.assertRaisesRegex(ValueError, "physical unit"):
                h5_schema(h)

    def test_resume_valid_and_conflicting_config(self):
        cfg = ecg_data.FeatureConfig()
        row = dict(
            record="101001", url="https://physionet-open.s3.amazonaws.com/but-cgm/1.0.0/fixture.h5", bytes=123
        )
        fs = 1000.0
        total = 4000
        attrs = {"units": "uV", "sampling_freq_dataset": fs}
        ends = np.array([2000, 4000], np.int64)
        meta = dict(
            schema=ecg_data.VERSION,
            dataset=DATASET,
            record=row["record"],
            dataset_version=VERSION,
            source=row["url"],
            source_bytes=row["bytes"],
            config=asdict(cfg),
            feature_names=ecg_data.FEATURE_NAMES,
            fs=fs,
            sample_count=total,
            processed_samples=total,
            duration_seconds=4.0,
            source_units=["uV", None],
            hdf5_attributes=attrs,
            channels=["ECG", "unavailable"],
            license="CC-BY-4.0",
            label_rule="all y=-1,label_mask=false; no AF ground truth",
            mask_rule="completed-block signal available and endpoint>=30s; numerical evaluation only",
            qrs_source="frozen causal detector on raw waveform; released HR/QRS files unused",
            single_lead_adapter="source lead in channel0; channel1 NaN",
            gap_policy="all calendar endpoints retained; engine state persists across NaN gaps",
            normalization="none; frozen training normalization applied downstream",
            known_label_rows=0,
            rhythms=[],
            signal_valid_rows=2,
            valid_rows=0,
            valid_channel_rows=[2, 0],
        )
        arrays = dict(
            X=np.zeros((2, len(ecg_data.FEATURE_NAMES))),
            end_samples=ends,
            t=ends / fs,
            y=np.full(2, -1, np.int8),
            label_mask=np.zeros(2, bool),
            signal_mask=np.ones(2, bool),
            warmup_mask=np.zeros(2, bool),
            mask=np.zeros(2, bool),
            channel_valid=np.array([[True, False], [True, False]]),
        )
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "fixture.npz"

            def save():
                np.savez_compressed(out, **arrays, metadata=np.array(json.dumps(meta)))

            save()
            before = out.read_bytes()
            self.assertEqual(reuse_existing(out, row, cfg, fs, total, "uV", attrs), meta)
            self.assertEqual(out.read_bytes(), before)
            meta["config"]["threshold_mad"] = 999
            save()
            with self.assertRaisesRegex(ValueError, "metadata config"):
                reuse_existing(out, row, cfg, fs, total, "uV", attrs)
            meta["config"] = asdict(cfg)
            arrays["mask"][0] = True
            save()
            with self.assertRaisesRegex(ValueError, "numerical mask"):
                reuse_existing(out, row, cfg, fs, total, "uV", attrs)
            arrays["mask"][0] = False
            arrays["X"][0, 0] = np.nan
            save()
            with self.assertRaisesRegex(ValueError, "finite floating X"):
                reuse_existing(out, row, cfg, fs, total, "uV", attrs)


if __name__ == "__main__":
    unittest.main()

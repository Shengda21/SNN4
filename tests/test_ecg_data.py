import io, json, tempfile, unittest, urllib.error
from pathlib import Path
from unittest.mock import patch
import numpy as np
from ecg_data import (
    CausalFeatures,
    FeatureConfig,
    FEATURE_NAMES,
    ZeroRuns,
    rhythm_intervals,
    endpoint_labels,
    download_file,
    extract_record,
)


def synthetic(fs, seconds):
    t = np.arange(int(fs * seconds)) / fs
    phase = t % 1
    pulse = np.exp(-(((phase - 0.3) / 0.018) ** 2))
    return np.column_stack(
        (pulse + 0.03 * np.sin(2 * np.pi * 0.7 * t), -0.8 * pulse + 0.02 * np.sin(2 * np.pi * 0.6 * t))
    )


def features(x, fs):
    e = CausalFeatures(fs)
    out = []
    for a in range(0, len(x) - e.step + 1, e.step):
        out.append(e.update(x[a : a + e.step])[0])
    return np.asarray(out)


class TestECG(unittest.TestCase):
    def test_prefix_causality_and_rate(self):
        fs = 128
        x = synthetic(fs, 60)
        a = features(x, fs)
        changed = x.copy()
        changed[40 * fs :] = np.random.default_rng(1).normal(0, 50, changed[40 * fs :].shape)
        b = features(changed, fs)
        np.testing.assert_array_equal(a[:20], b[:20])
        self.assertEqual(a.shape, (30, 27))
        self.assertEqual(len(FEATURE_NAMES), 27)
        self.assertLess(abs(a[19, 0] - 60), 12)
        self.assertLess(abs(a[19, 1] - 1), 0.05)
        self.assertTrue(np.isfinite(a).all())

    def test_annotation_endpoint_and_unknown(self):
        spans = rhythm_intervals([0, 256, 512, 768, 1024], ["(N", "(AFIB", "(MYSTERY", "N", "(AFL"], 1280)
        y, m = endpoint_labels([256, 257, 512, 513, 1024, 1025], spans)
        np.testing.assert_array_equal(y, [0, 1, 1, -1, -1, 0])
        np.testing.assert_array_equal(m, y >= 0)
        # Beat label 'N' is not a rhythm change and must not turn unknown negative.
        self.assertEqual(spans[2]["end_sample"], 1024)

    def test_noise_and_detector_failure_count_but_missing_does_not(self):
        e = CausalFeatures(128)
        # Flat but non-zero actual signal/detector failure is retained.
        f, usable, _, _ = e.update(np.ones((256, 2)))
        self.assertTrue(usable)
        self.assertEqual(f[25], 0)
        _, usable, _, _ = e.update(np.zeros((256, 2)))
        self.assertFalse(usable)
        _, usable, _, _ = e.update(np.full((256, 2), np.nan))
        self.assertFalse(usable)

    def test_zero_runs_cross_chunks(self):
        tracker = ZeroRuns(10, 1)
        z = np.zeros((30, 2), bool)
        z[3:24, 0] = True
        z[18:, 1] = True
        tracker.update(z[:12])
        tracker.update(z[12:20])
        tracker.update(z[20:])
        self.assertEqual(tracker.finish(), [[[3, 24]], [[18, 30]]])

    def test_download_resume_and_no_duplicate_append(self):
        class Response(io.BytesIO):
            status = 206
            headers = {"Content-Length": "3", "Content-Range": "bytes 3-5/6"}

            def geturl(self):
                return "https://physionet.org/files/afdb/1.0.0/1.dat"

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "1.dat"
            path.with_name("1.dat.part").write_bytes(b"abc")
            with patch("urllib.request.urlopen", return_value=Response(b"def")) as request:
                download_file("https://physionet.org/files/afdb/1.0.0/1.dat", path)
                self.assertEqual(request.call_args[0][0].get_header("Range"), "bytes=3-")
            self.assertEqual(path.read_bytes(), b"abcdef")
            with patch("urllib.request.urlopen") as request:
                download_file("https://physionet.org/files/afdb/1.0.0/1.dat", path)
                request.assert_not_called()
            with self.assertRaises(ValueError):
                download_file("https://example.com/file", path)

    def test_official_s3_and_redirect_allowlist(self):
        class Response(io.BytesIO):
            status = 200
            headers = {"Content-Length": "3"}

            def geturl(self):
                return "https://physionet-open.s3.amazonaws.com/afdb/1.0.0/1.dat"

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "1.dat"
            with patch("urllib.request.urlopen", return_value=Response(b"abc")):
                download_file("https://physionet-open.s3.amazonaws.com/afdb/1.0.0/1.dat", path)
            self.assertEqual(path.read_bytes(), b"abc")
            with self.assertRaises(ValueError):
                download_file("https://physionet-open.s3.amazonaws.com.evil.org/file", path)
            response = Response(b"abc")
            response.geturl = lambda: "https://example.com/file"
            with patch("urllib.request.urlopen", return_value=response), self.assertRaises(ValueError):
                download_file("https://physionet-open.s3.amazonaws.com/afdb/1.0.0/2.dat", Path(d) / "2.dat")

    def test_record_npz_and_label_isolation_with_mock_wfdb(self):
        from types import SimpleNamespace

        fs = 128
        n = 60 * fs
        digital = np.round(synthetic(fs, 60) * 200).astype(int)
        header = SimpleNamespace(
            fs=fs,
            sig_len=n,
            n_sig=2,
            baseline=[0, 0],
            adc_gain=[200.0, 200.0],
            units=["mV", "mV"],
            sig_name=["ECG1", "ECG2"],
            fmt=["212", "212"],
        )
        notes = SimpleNamespace(sample=[0, 30 * fs], aux_note=["(N", "(AFIB"])
        module = SimpleNamespace(
            __version__="mock",
            rdheader=lambda name: header,
            rdann=lambda *args: notes,
            rdrecord=lambda name, sampfrom, sampto, physical: SimpleNamespace(
                d_signal=digital[sampfrom:sampto]
            ),
        )
        with tempfile.TemporaryDirectory() as d, patch.dict("sys.modules", wfdb=module):
            extract_record("afdb", "04015", d, d)
            file = Path(d) / "afdb/04015.npz"
            with np.load(file, allow_pickle=False) as z:
                a = z["X"].copy()
                self.assertEqual(z["t"][-1], 60)
                self.assertFalse(z["warmup_mask"][13])
                self.assertTrue(z["warmup_mask"][14])
                self.assertEqual(z["y"][14], 0)
                self.assertEqual(z["y"][15], 1)
                self.assertEqual(
                    json.loads(str(z["metadata"]))["qrs_source"],
                    "raw causal filtered energy; no annotation beat positions used",
                )
            notes.aux_note = ["(AFIB", "(N"]
            extract_record("afdb", "04015", d, d, overwrite=True)
            with np.load(file, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["X"], a)


if __name__ == "__main__":
    unittest.main()

import importlib.util
from pathlib import Path
import unittest
import numpy as np
from ecg_reference import full_history

_spec = importlib.util.spec_from_file_location(
    "_test_reference_baselines", Path(__file__).resolve().parents[1] / "code" / "baselines.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


class FullHistoryTests(unittest.TestCase):
    def test_odd_and_power_of_two_lengths_with_signed_currents(self):
        rng = np.random.default_rng(691)
        for T in (1, 3, 63, 64, 65, 127, 130, 256, 513):
            x = rng.uniform(-1.0, 9.0, size=(T, 4))
            for alpha in (0.3, 0.6, 0.9):
                direct = _base.run_full(x, alpha, 0.05, 0.4, 1.0)
                got = full_history(x, alpha, 0.05, 0.4)
                np.testing.assert_allclose(got["pre"], direct["pre"], atol=3e-13, rtol=3e-13)
                np.testing.assert_allclose(got["post"], direct["post"], atol=3e-13, rtol=3e-13)
                np.testing.assert_array_equal(got["spikes"], direct["spikes"].astype(bool))

    def test_cross_block_resets_and_small_leaf_sizes(self):
        T = 257
        t = np.arange(T)
        x = np.column_stack((5.0 + 3.0 * np.sin(t * 0.07), 3.0 + 2.0 * np.cos(t * 0.13)))
        reference = _base.run_full(x, 0.6, 0.05, 0.4, 0.7)
        self.assertGreater(np.count_nonzero(reference["spikes"][60:70]), 0)
        for block in (1, 7, 32, 64, 1024):
            got = full_history(x, 0.6, 0.05, 0.4, 0.7, block_size=block)
            np.testing.assert_allclose(got["pre"], reference["pre"], atol=3e-13, rtol=3e-13)
            np.testing.assert_array_equal(got["spikes"], reference["spikes"].astype(bool))

    def test_empty_and_noncontiguous_inputs_and_storage(self):
        empty = full_history(np.zeros((0, 2)), 0.6, 0.05, 0.4)
        self.assertEqual(empty["statebytes"], 0)
        x = np.arange(80.0).reshape(20, 4)[:, ::2] * 0.1
        got = full_history(x, 0.6, 0.05, 0.4, block_size=3)
        reference = _base.run_full(x, 0.6, 0.05, 0.4, 1.0)
        np.testing.assert_allclose(got["pre"], reference["pre"], atol=3e-13, rtol=3e-13)
        self.assertEqual(got["algorithm_state_bytes"], 2 * x.nbytes)
        self.assertGreater(got["kernel_fft_cache_entries"], 0)

    def test_threshold_tie_uses_same_greater_equal_convention(self):
        x = np.zeros((65, 1))
        _, _, eta, _ = _base._prepare(x, 0.6, 0.05, 0.4, 1.0, None)
        x[0] = 1.0 / eta
        got = full_history(x, 0.6, 0.05, 0.4)
        self.assertTrue(got["spikes"][0, 0])
        np.testing.assert_array_equal(
            got["spikes"], _base.run_full(x, 0.6, 0.05, 0.4, 1.0)["spikes"].astype(bool)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

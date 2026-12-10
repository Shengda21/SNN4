import unittest
import numpy as np
from scipy.special import expit
import ecg_model as model
from ecg_timing import timed_call
from ecg_reference import full_history
from ecg_metrics import causal_alarm


class TestTiming(unittest.TestCase):
    def test_frozen_outputs_match_independent_reference_readout(self):
        T, D = 48, 3
        n = np.arange(T)
        currents = np.column_stack([0.3 + 0.05 * np.sin(n * 0.23 + j) for j in range(D)])
        frozen = dict(
            alpha=0.6,
            h=2.0,
            leak=0.05,
            threshold=1.0,
            taus=model.TAUS,
            head=np.linspace(-0.5, 0.7, D * 3),
            bias=-0.1,
            common=0.05 * np.cos(n * 0.1),
            probability_threshold=0.5,
        )
        reference = full_history(currents, 0.6, 2.0, 0.05)
        expected = expit(
            model.readout_features(reference["spikes"]) @ frozen["head"] + frozen["bias"] + frozen["common"]
        )
        _, alarm, _ = causal_alarm(expected, None, 0.5, 3)
        for method, rank in [("full_history", None), ("plain_soe", 64), ("certified_soe", 64)]:
            row, got = timed_call(currents, frozen, method, rank, return_output=True)
            np.testing.assert_array_equal(got["spikes"], reference["spikes"])
            np.testing.assert_allclose(got["probability"], expected, rtol=1e-13, atol=1e-13)
            np.testing.assert_array_equal(got["alarm"], alarm)
            self.assertGreaterEqual(
                row["inference_elapsed"], row["solver_call_elapsed"] + row["readout_alarm_elapsed"]
            )
            self.assertGreater(row["state_bytes"], 0)


if __name__ == "__main__":
    unittest.main()

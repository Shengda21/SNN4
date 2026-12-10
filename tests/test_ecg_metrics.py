import unittest
import numpy as np
from ecg_metrics import causal_alarm, compute_stream_metrics, _match


class StreamMetricTests(unittest.TestCase):
    def test_weighted_confusion_and_ranking(self):
        y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        p = np.array([0.1, 0.7, 0.8, 0.3, 0.2, 0.9, 0.6, 0.4])
        m = compute_stream_metrics(np.arange(1, 9) * 2, y, p, trailing_frames=1)["frame"]
        for key in ("sensitivity", "specificity", "precision", "f1", "balanced_accuracy"):
            self.assertEqual(m[key], 0.5)
        self.assertEqual(m["tp_seconds"], 4.0)
        self.assertEqual(m["valid_seconds"], 16.0)
        self.assertAlmostEqual(m["auroc"], 0.75)
        self.assertAlmostEqual(m["auprc_average_precision"], 49 / 60)

    def test_tied_ranking_and_absent_positive_class(self):
        m = compute_stream_metrics([1, 2, 3, 4], [0, 1, 0, 1], [0.5] * 4)["frame"]
        self.assertEqual(m["auroc"], 0.5)
        self.assertEqual(m["auprc_average_precision"], 0.5)
        n = compute_stream_metrics([1, 2, 3, 4], [0] * 4, [0.9, 0.9, 0.1, 0.1], trailing_frames=1)
        self.assertIsNone(n["frame"]["auroc"])
        self.assertIsNone(n["frame"]["sensitivity"])
        self.assertEqual(n["episodes_30s"]["false_alarm_count"], 1)
        self.assertEqual(n["episodes_30s"]["event_precision"], 0.0)
        self.assertIsNone(n["episodes_30s"]["episode_sensitivity"])

    def test_unknown_truth_does_not_change_alarm_generation(self):
        m = compute_stream_metrics([1, 2, 3, 4], [0, 1, -1, 0], [1.0, 1.0, 0.0, 0.0], threshold=0.25)
        self.assertEqual(m["valid_frame_count"], 3)
        self.assertEqual(m["alarm_frame"]["fp_seconds"], 2.0)
        self.assertEqual(m["unknown_label_frame_count"], 1)
        self.assertEqual(len(m["predicted_alarm_episodes"]), 2)
        self.assertTrue(m["predicted_alarm_episodes"][1]["left_truncated"])
        score, alarm, _ = causal_alarm([1.0, 1.0, np.nan, 0.0], threshold=0.25)
        self.assertEqual(score[3], 0.0)
        self.assertFalse(alarm[3])

    def test_short_truth_and_short_false_alarms_remain_visible(self):
        y = np.zeros(100)
        y[20:50] = 1
        y[70:75] = 1
        p = np.zeros(100)
        p[22:30] = 1
        p[72:73] = 1
        p[90:91] = 1
        m = compute_stream_metrics(np.arange(1, 101), y, p, trailing_frames=1)
        self.assertEqual(m["episodes_all_af"]["truth_episode_count"], 2)
        self.assertEqual(m["episodes_30s"]["truth_episode_count"], 1)
        self.assertEqual(m["episodes_30s"]["predicted_alarm_count"], 3)
        self.assertEqual(m["episodes_30s"]["matched_episode_count"], 1)
        self.assertEqual(m["episodes_30s"]["false_alarm_count"], 2)
        self.assertEqual(m["episodes_30s"]["detection_delays_seconds"], [3.0])
        self.assertEqual(m["episodes_30s"]["false_alarms_per_monitoring_hour"], 72.0)

    def test_long_merged_alarm_cannot_detect_two_episodes(self):
        y = np.zeros(100)
        y[10:40] = 1
        y[50:80] = 1
        p = np.zeros(100)
        p[15:75] = 1
        m = compute_stream_metrics(np.arange(1, 101), y, p, trailing_frames=1)
        self.assertEqual(m["episodes_30s"]["matched_episode_count"], 1)
        self.assertEqual(m["episodes_30s"]["episode_sensitivity"], 0.5)

    def test_duplicate_alarms_do_not_inflate_sensitivity(self):
        y = np.zeros(100)
        y[10:80] = 1
        p = np.zeros(100)
        p[20:25] = 1
        p[30:35] = 1
        m = compute_stream_metrics(np.arange(1, 101), y, p, trailing_frames=1)
        self.assertEqual(m["episodes_30s"]["matched_episode_count"], 1)
        self.assertEqual(m["episodes_30s"]["event_precision"], 0.5)
        self.assertEqual(m["episodes_30s"]["false_alarm_count"], 1)

    def test_initial_ongoing_and_unknown_edge_onsets_excluded_only_from_delay(self):
        y = np.r_[np.ones(40), [-1], np.ones(35), np.zeros(5)]
        p = np.ones(len(y))
        m = compute_stream_metrics(np.arange(1, len(y) + 1), y, p, trailing_frames=1)
        ep = m["episodes_30s"]
        self.assertEqual(ep["truth_episode_count"], 2)
        self.assertEqual(ep["matched_episode_count"], 2)
        self.assertEqual(ep["left_truncated_truth_count"], 2)
        self.assertEqual(ep["detected_unknown_onset_excluded_from_delay"], 2)
        self.assertEqual(ep["detection_delays_seconds"], [])
        self.assertIsNone(ep["detection_delay_mean_seconds"])

    def test_reference_alarm_changes_count_boundaries_and_overlap(self):
        y = np.zeros(10)
        p = np.zeros(10)
        p[2:5] = 1
        reference = np.zeros(10)
        reference[3:6] = 1
        m = compute_stream_metrics(np.arange(1, 11), y, p, trailing_frames=1, reference_alarm=reference)[
            "stream_reference"
        ]
        self.assertEqual(m["changed_alarm_frames"], 2)
        self.assertEqual(m["alarm_agreement"], 0.8)
        self.assertEqual(m["overlap_matched_alarm_episodes"], 1)
        self.assertEqual(m["added_alarm_episodes"], 0)
        self.assertEqual(m["exactly_unchanged_alarm_episodes"], 0)
        self.assertEqual(m["changed_or_added_alarm_episodes"], 1)

    def test_matching_augments_instead_of_greedy_double_counting(self):
        def ep(a, b):
            return dict(start_seconds=a, end_seconds=b)

        self.assertEqual(len(_match([ep(0, 2), ep(3, 5)], [ep(0, 5), ep(1, 2)])), 2)

    def test_uniform_time_and_probability_validation(self):
        with self.assertRaises(ValueError):
            compute_stream_metrics([1, 2, 4], [0, 1, 0], [0.2, 0.8, 0.1])
        with self.assertRaises(ValueError):
            compute_stream_metrics([1, 2], [0, 1], [0.2, 1.5])


if __name__ == "__main__":
    unittest.main(verbosity=2)

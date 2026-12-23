import unittest

from scripts.analyze_expected_regret_quality import (
    action_from_traffic,
    binary_auc,
    build_run_suffix,
    summarize_records,
)


class ExpectedRegretQualityTests(unittest.TestCase):
    def test_action_from_traffic_uses_queue_pressure(self):
        row = {
            "north_queue": "8",
            "south_queue": "4",
            "east_queue": "3",
            "west_queue": "2",
        }
        action, gap = action_from_traffic(row)
        self.assertEqual(action, "NS_GREEN")
        self.assertEqual(gap, 7.0)

    def test_action_from_traffic_excludes_exact_pressure_ties(self):
        row = {
            "north_queue": "4",
            "south_queue": "3",
            "east_queue": "5",
            "west_queue": "2",
        }
        action, gap = action_from_traffic(row)
        self.assertIsNone(action)
        self.assertEqual(gap, 0.0)

    def test_binary_auc_handles_tied_scores(self):
        labels = [0, 1, 0, 1]
        scores = [0.1, 0.8, 0.4, 0.8]
        self.assertAlmostEqual(binary_auc(labels, scores), 1.0)

    def test_selection_summary_separates_forced_and_score_ranked(self):
        base = {
            "seed": 1,
            "time": 1.0,
            "predicted_flip_probability": 0.25,
            "actual_future_flip": 1,
            "predicted_expected_regret": 1.0,
            "current_action_mismatch": 0,
            "current_pressure_gap": 0.0,
        }
        records = [
            {**base, "acquired": True, "forced_refresh": True,
             "actual_future_regret": 4.0},
            {**base, "acquired": True, "forced_refresh": False,
             "actual_future_regret": 3.0},
            {**base, "acquired": False, "forced_refresh": False,
             "actual_future_regret": 2.0},
            {**base, "acquired": False, "forced_refresh": True,
             "actual_future_regret": 1.0},
        ]

        summary = summarize_records(records)

        self.assertEqual(summary["forced_selected_count"], 1)
        self.assertEqual(summary["ranked_selected_count"], 1)
        self.assertEqual(summary["forced_but_not_selected_count"], 1)
        self.assertEqual(summary["ordinary_skipped_count"], 1)
        self.assertEqual(summary["forced_selected_future_loss_mean"], 4.0)
        self.assertEqual(summary["ranked_selected_future_loss_mean"], 3.0)
        self.assertEqual(summary["ordinary_skipped_future_loss_mean"], 2.0)

    def test_build_run_suffix_matches_v2_age_cap_folder(self):
        suffix = build_run_suffix(
            run_tag="v2",
            budget=2,
            topk_max_belief_age=10,
        )
        self.assertEqual(suffix, "__v2__agecap10")


if __name__ == "__main__":
    unittest.main()

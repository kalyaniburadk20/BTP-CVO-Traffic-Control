import unittest

from scripts.analyze_expected_regret_quality import (
    action_from_traffic,
    binary_auc,
    build_run_suffix,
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

    def test_build_run_suffix_matches_v2_age_cap_folder(self):
        suffix = build_run_suffix(
            run_tag="v2",
            budget=2,
            topk_max_belief_age=10,
        )
        self.assertEqual(suffix, "__v2__agecap10")


if __name__ == "__main__":
    unittest.main()

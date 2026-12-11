import unittest

from src.experiments.network_runner import (
    create_network_run_id,
)


class PredictiveNetworkRunIdTests(unittest.TestCase):

    def test_original_run_id_is_unchanged_by_default(self):
        self.assertEqual(
            create_network_run_id("high", "cvo", 4),
            "network__high__cvo__seed04",
        )

    def test_predictive_control_run_has_separate_directory_name(self):
        self.assertEqual(
            create_network_run_id(
                "high",
                "cvo",
                4,
                belief_correction_mode="predictive_control",
            ),
            "network__high__cvo__predictive_control__seed04",
        )


    def test_rounded_predictive_control_has_separate_directory_name(self):
        self.assertEqual(
            create_network_run_id(
                "high",
                "cvo",
                4,
                belief_correction_mode="predictive_control_rounded",
            ),
            "network__high__cvo__predictive_control_rounded__seed04",
        )


    def test_invalid_belief_correction_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            create_network_run_id(
                "high",
                "cvo",
                4,
                belief_correction_mode="unknown",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)

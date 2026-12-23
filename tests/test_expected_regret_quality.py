import csv
import math
import tempfile
import unittest
from pathlib import Path

from scripts.analyze_expected_regret_quality import (
    action_from_traffic,
    binary_auc,
    build_run_suffix,
    directional_forecast_summary,
    intersection_flip_summary,
    summarize_records,
)
from src.cvo.network_decision_logger import NetworkDecisionLogger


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

    def test_all_window_summary_keeps_future_ties_in_regret_metrics(self):
        base = {
            "seed": 7,
            "time": 70.0,
            "predicted_flip_probability": 0.4,
            "predicted_expected_regret": 1.0,
            "current_action_mismatch": 0,
            "current_pressure_gap": 0.0,
            "acquired": False,
            "forced_refresh": False,
        }
        records = [
            {
                **base,
                "actual_future_flip": 1,
                "actual_future_regret": 4.0,
                "future_zero_queue_tie": False,
                "predicted_north_queue": 2.0,
                "actual_future_north_queue": 3.0,
                "predicted_south_queue": 1.0,
                "actual_future_south_queue": 1.0,
                "predicted_east_queue": 0.0,
                "actual_future_east_queue": 0.0,
                "predicted_west_queue": 0.0,
                "actual_future_west_queue": 0.0,
            },
            {
                **base,
                "time": 71.0,
                "actual_future_flip": None,
                "actual_future_regret": 0.0,
                "future_pressure_tie": True,
                "future_zero_queue_tie": True,
                "predicted_north_queue": 0.0,
                "actual_future_north_queue": 0.0,
                "predicted_south_queue": 0.0,
                "actual_future_south_queue": 0.0,
                "predicted_east_queue": 0.0,
                "actual_future_east_queue": 0.0,
                "predicted_west_queue": 0.0,
                "actual_future_west_queue": 0.0,
            },
        ]

        summary = summarize_records(records)

        self.assertEqual(summary["rows"], 2)
        self.assertEqual(summary["flip_evaluable_rows"], 1)
        self.assertEqual(summary["future_tie_count"], 1)
        self.assertEqual(summary["future_zero_queue_ties"], 1)
        self.assertEqual(summary["actual_future_regret_mean"], 2.0)
        self.assertEqual(summary["expected_regret_mae"], 2.0)
        self.assertEqual(summary["queue_forecast_rows"], 2)
        self.assertEqual(summary["north_queue_mae"], 0.5)

    def test_directional_summary_separates_nonzero_and_zero_actual_queues(self):
        records = [
            {
                "intersection_id": "J5",
                "predicted_north_queue": 0.5,
                "actual_future_north_queue": 0.0,
            },
            {
                "intersection_id": "J5",
                "predicted_north_queue": 2.0,
                "actual_future_north_queue": 3.0,
            },
        ]

        summary = directional_forecast_summary(records)
        north = next(
            row for row in summary
            if row["intersection_id"] == "J5" and row["direction"] == "north"
        )

        self.assertEqual(north["records"], 2)
        self.assertEqual(north["actual_positive_count"], 1)
        self.assertEqual(north["actual_zero_count"], 1)
        self.assertEqual(north["actual_positive_pct"], 50.0)
        self.assertEqual(north["all_window_mae"], 0.75)
        self.assertEqual(north["positive_queue_mae"], 1.0)
        self.assertEqual(north["positive_queue_bias"], -1.0)
        self.assertEqual(north["zero_queue_mean_predicted"], 0.5)

    def test_intersection_flip_summary_reports_junction_discrimination_and_rank_lift(self):
        base = {
            "predicted_flip_probability": 0.2,
            "actual_future_flip": 1,
            "acquired": False,
            "forced_refresh": False,
            "actual_future_regret": 2.0,
        }
        records = [
            {
                **base,
                "intersection_id": "J5",
                "predicted_flip_probability": 0.1,
                "actual_future_flip": 1,
                "acquired": True,
                "actual_future_regret": 4.0,
                "current_action": "NS_GREEN",
                "predicted_north_queue": 1.0,
                "predicted_south_queue": 0.0,
                "predicted_east_queue": 4.0,
                "predicted_west_queue": 0.0,
            },
            {
                **base,
                "intersection_id": "J5",
                "predicted_flip_probability": 0.9,
                "actual_future_flip": 0,
                "acquired": False,
                "actual_future_regret": 2.0,
                "current_action": "NS_GREEN",
                "predicted_north_queue": 3.0,
                "predicted_south_queue": 0.0,
                "predicted_east_queue": 1.0,
                "predicted_west_queue": 0.0,
            },
            {
                **base,
                "intersection_id": "J5",
                "predicted_flip_probability": 0.2,
                "actual_future_flip": None,
                "acquired": False,
                "actual_future_regret": 0.0,
            },
        ]

        records.append({
            **base,
            "intersection_id": "J4",
            "actual_future_flip": 1,
        })
        summary = intersection_flip_summary(records)
        j5 = next(row for row in summary if row["intersection_id"] == "J5")
        j4 = next(row for row in summary if row["intersection_id"] == "J4")

        self.assertEqual(j4["flip_evaluable_records"], 1)
        self.assertEqual(j4["point_forecast_rows"], 0)
        self.assertTrue(math.isnan(j4["point_margin_roc_auc"]))

        self.assertEqual(j5["all_window_records"], 3)
        self.assertEqual(j5["flip_evaluable_records"], 2)
        self.assertEqual(j5["score_ranked_acquisitions"], 1)
        self.assertEqual(j5["score_ranked_selected_loss_mean"], 4.0)
        self.assertEqual(j5["ordinary_skipped_loss_mean"], 1.0)
        self.assertEqual(j5["score_ranked_selection_lift"], 4.0)
        self.assertEqual(j5["point_margin_roc_auc"], 1.0)
        self.assertEqual(j5["point_action_flip_rate_pct"], 50.0)
        self.assertEqual(j5["point_action_accuracy"], 1.0)
        self.assertEqual(j5["point_action_precision"], 1.0)
        self.assertEqual(j5["point_action_recall"], 1.0)
        self.assertEqual(j5["point_margin_sampler_probability_corr"], -1.0)

    def test_decision_logger_writes_directional_queue_forecasts(self):
        cost_result = {
            "raw_compute": 1.0,
            "raw_communication": 2.0,
            "raw_latency": 3.0,
            "normalized_compute": 0.1,
            "normalized_communication": 0.2,
            "normalized_latency": 0.3,
            "compute_weight": 1.0 / 3.0,
            "communication_weight": 1.0 / 3.0,
            "latency_weight": 1.0 / 3.0,
            "total_cost": 2.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "decision.csv"
            logger = NetworkDecisionLogger(str(output))
            logger.log(
                time=70.0,
                intersection_id="J5",
                current_action="EW_GREEN",
                hypothetical_action="",
                cvo=None,
                cost_result=cost_result,
                decision=True,
                planner_strategy="expected_regret",
                expected_regret=0.5,
                flip_probability=0.25,
                mean_regret_if_flip=2.0,
                scenario_count=32,
                predicted_queues={
                    "north": 1.25,
                    "south": 2.5,
                    "east": 0.75,
                    "west": 0.0,
                },
            )
            with output.open("r", newline="", encoding="utf-8") as handle:
                row = next(csv.DictReader(handle))

        self.assertEqual(float(row["predicted_north_queue"]), 1.25)
        self.assertEqual(float(row["predicted_south_queue"]), 2.5)
        self.assertEqual(float(row["predicted_east_queue"]), 0.75)
        self.assertEqual(float(row["predicted_west_queue"]), 0.0)


    def test_network_edge_mapping_validator_checks_inbound_targets(self):
        from scripts.audit_network_edge_mapping import (
            validate_edge_orientations,
            validate_edge_targets,
        )

        mapping = {
            "J5": {"west": "J4_to_J5", "east": "E5_to_J5"},
        }
        self.assertEqual(
            validate_edge_targets(
                mapping,
                {"J4_to_J5": "J5", "E5_to_J5": "J4"},
            ),
            ["J5.east: edge E5_to_J5 targets J4, expected J5"],
        )
        self.assertEqual(
            validate_edge_targets(
                {"J5": {"west": "J4_to_J5"}},
                {"J4_to_J5": "J5"},
            ),
            [],
        )
        self.assertEqual(
            validate_edge_orientations(
                {
                    "J5": {
                        "north": "J2_to_J5",
                        "east": "E5_to_J5",
                        "south": "S5_to_J5",
                        "west": "J4_to_J5",
                    }
                },
                {
                    "J2_to_J5": ("J2", "J5"),
                    "E5_to_J5": ("E5", "J5"),
                    "S5_to_J5": ("S5", "J5"),
                    "J4_to_J5": ("J4", "J5"),
                },
                {
                    "J5": (200.0, 100.0),
                    "J2": (200.0, 300.0),
                    "E5": (400.0, 100.0),
                    "S5": (200.0, -100.0),
                    "J4": (0.0, 100.0),
                },
            ),
            [],
        )


    def test_build_run_suffix_matches_v2_age_cap_folder(self):
        suffix = build_run_suffix(
            run_tag="v2",
            budget=2,
            topk_max_belief_age=10,
        )
        self.assertEqual(suffix, "__v2__agecap10")


if __name__ == "__main__":
    unittest.main()

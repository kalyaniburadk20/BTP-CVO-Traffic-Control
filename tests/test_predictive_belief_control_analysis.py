import unittest

from scripts.analyze_predictive_belief_control_ablation import (
    calculate_prediction_metrics,
    calculate_traffic_metrics,
)


class PredictiveBeliefControlAnalysisTests(unittest.TestCase):
    def test_throughput_counts_network_arrivals_once_per_timestep(self):
        acquisition_rows = [
            {"decision": "ACQUIRE"},
            {"decision": "SKIP"},
        ]
        traffic_rows = [
            {
                "time": "60.0",
                "intersection_id": "J1",
                "north_queue": "1",
                "south_queue": "0",
                "east_queue": "0",
                "west_queue": "0",
                "north_waiting": "2",
                "south_waiting": "0",
                "east_waiting": "0",
                "west_waiting": "0",
                "arrived_this_step": "3",
            },
            {
                "time": "60.0",
                "intersection_id": "J2",
                "north_queue": "0",
                "south_queue": "2",
                "east_queue": "0",
                "west_queue": "0",
                "north_waiting": "0",
                "south_waiting": "4",
                "east_waiting": "0",
                "west_waiting": "0",
                "arrived_this_step": "3",
            },
        ]

        metrics = calculate_traffic_metrics(acquisition_rows, traffic_rows)

        self.assertEqual(metrics["AcquisitionPct"], 50.0)
        self.assertEqual(metrics["AverageQueue"], 1.5)
        self.assertEqual(metrics["AverageWaiting"], 3.0)
        self.assertEqual(metrics["Throughput"], 3.0)

    def test_prediction_accuracy_uses_only_rows_where_prediction_was_used(self):
        traffic_index = {
            (60.0, "J1"): {
                "north_queue": "0",
                "south_queue": "0",
                "east_queue": "0",
                "west_queue": "0",
            },
            (61.0, "J1"): {
                "north_queue": "0",
                "south_queue": "0",
                "east_queue": "0",
                "west_queue": "0",
            },
        }
        diagnostic_rows = [
            {
                "time": "60.0",
                "intersection_id": "J1",
                "prediction_used": "1",
                "action_changed": "1",
                "observation_age": "2.0",
                "actual_north_queue": "2",
                "actual_south_queue": "0",
                "actual_east_queue": "0",
                "actual_west_queue": "0",
                "predictive_north_queue": "1",
                "predictive_south_queue": "0",
                "predictive_east_queue": "0",
                "predictive_west_queue": "0",
            },
            {
                "time": "61.0",
                "intersection_id": "J1",
                "prediction_used": "0",
                "action_changed": "0",
                "observation_age": "0.0",
                "actual_north_queue": "99",
                "actual_south_queue": "0",
                "actual_east_queue": "0",
                "actual_west_queue": "0",
                "predictive_north_queue": "99",
                "predictive_south_queue": "0",
                "predictive_east_queue": "0",
                "predictive_west_queue": "0",
            },
        ]

        metrics, age_rows = calculate_prediction_metrics(
            diagnostic_rows,
            traffic_index,
            scenario="low",
            seed=4,
            mode="predictive_control",
        )

        self.assertEqual(metrics["PredictionUsedRows"], 1)
        self.assertEqual(metrics["PredictionUsedPct"], 50.0)
        self.assertEqual(metrics["ActionChangedPctWhenPredictionUsed"], 100.0)
        self.assertEqual(metrics["StaleBeliefQueueMAE"], 0.5)
        self.assertEqual(metrics["CorrectedBeliefQueueMAE"], 0.25)
        self.assertEqual(len(age_rows), 1)
        self.assertEqual(age_rows[0]["ObservationAge"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

import unittest
from types import SimpleNamespace

from src.ml.temporal_feature_history import TemporalObservationHistory


def state(north, south, east, west, waiting_scale=2):
    return SimpleNamespace(
        north_queue=north, south_queue=south, east_queue=east, west_queue=west,
        north_waiting=north * waiting_scale,
        south_waiting=south * waiting_scale,
        east_waiting=east * waiting_scale,
        west_waiting=west * waiting_scale,
        current_phase=0, vehicle_count=north + south + east + west,
    )


class TemporalFeatureHistoryTests(unittest.TestCase):
    def test_first_observation_has_zero_deltas(self):
        history = TemporalObservationHistory()
        observed = state(2, 1, 0, 3)
        history.record_observation("J1", observed, 10)
        belief = SimpleNamespace(state=observed, last_observation_time=10)
        row = history.build_features(belief, 12, "medium", "J1")
        self.assertEqual(row["observation_age"], 2)
        self.assertEqual(row["has_previous_observation"], 0)
        self.assertEqual(row["queue_change_north_per_second"], 0.0)

    def test_deltas_use_last_two_acquired_observations(self):
        history = TemporalObservationHistory()
        history.record_observation("J1", state(1, 1, 1, 1), 10)
        latest = state(5, 1, 3, 1)
        history.record_observation("J1", latest, 15)
        belief = SimpleNamespace(state=latest, last_observation_time=15)
        row = history.build_features(
            belief, 18, "high", "J1", reference_strategy="cvo"
        )
        self.assertEqual(row["observation_age"], 3)
        self.assertEqual(row["previous_observation_interval"], 5)
        self.assertEqual(row["has_previous_observation"], 1)
        self.assertAlmostEqual(row["queue_change_north_per_second"], 0.8)

    def test_non_increasing_timestamp_is_rejected(self):
        history = TemporalObservationHistory()
        history.record_observation("J1", state(1, 1, 1, 1), 10)
        with self.assertRaises(ValueError):
            history.record_observation("J1", state(2, 1, 1, 1), 10)


if __name__ == "__main__":
    unittest.main()

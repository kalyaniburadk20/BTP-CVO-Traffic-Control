"""Unit tests for the isolated stale-belief correction component."""

from __future__ import annotations

import unittest

import numpy as np

from src.ml.belief_corrector import (
    EXPECTED_FEATURES,
    StaleBeliefCorrector,
)


class FakeTrafficState:
    def __init__(
        self,
        north_queue=0,
        south_queue=0,
        east_queue=0,
        west_queue=0,
        north_waiting=0.0,
        south_waiting=0.0,
        east_waiting=0.0,
        west_waiting=0.0,
        current_phase=0,
        vehicle_count=0,
    ):
        self.north_queue = north_queue
        self.south_queue = south_queue
        self.east_queue = east_queue
        self.west_queue = west_queue
        self.north_waiting = north_waiting
        self.south_waiting = south_waiting
        self.east_waiting = east_waiting
        self.west_waiting = west_waiting
        self.current_phase = current_phase
        self.vehicle_count = vehicle_count


class FakeModel:
    def __init__(self, predictions=None):
        self.predictions = (
            np.asarray(predictions, dtype=float)
            if predictions is not None
            else np.asarray([[1.25, 2.5, 0.0, 4.75]], dtype=float)
        )
        self.last_frame = None
        self.calls = 0

    def predict(self, frame):
        self.last_frame = frame.copy()
        self.calls += 1
        return self.predictions


def make_artifact(model=None):
    return {
        "model": model or FakeModel(),
        "features": list(EXPECTED_FEATURES),
        "targets": [
            "target_north_queue",
            "target_south_queue",
            "target_east_queue",
            "target_west_queue",
        ],
        "training_seeds": [1, 2, 3],
    }


class StaleBeliefCorrectorTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.corrector = StaleBeliefCorrector(
            artifact=make_artifact(self.model)
        )

    @staticmethod
    def state(
        north=1,
        south=2,
        east=3,
        west=4,
        north_wait=10,
        south_wait=20,
        east_wait=30,
        west_wait=40,
        phase=2,
        vehicles=17,
    ):
        return FakeTrafficState(
            north_queue=north,
            south_queue=south,
            east_queue=east,
            west_queue=west,
            north_waiting=north_wait,
            south_waiting=south_wait,
            east_waiting=east_wait,
            west_waiting=west_wait,
            current_phase=phase,
            vehicle_count=vehicles,
        )

    def test_first_observation_builds_zero_delta_features(self):
        self.corrector.record_observation("J1", self.state(), 10)

        features = self.corrector.build_features("J1", "low", 12)

        self.assertEqual(features["observation_age"], 2.0)
        self.assertEqual(features["previous_observation_interval"], 0.0)
        self.assertEqual(features["has_previous_observation"], 0)
        self.assertEqual(features["queue_change_north_per_second"], 0.0)
        self.assertEqual(features["waiting_change_north_per_second"], 0.0)
        self.assertEqual(features["scenario"], "low")
        self.assertEqual(features["intersection_id"], "J1")

    def test_second_actual_observation_builds_rates_from_actual_history(self):
        first = self.state(north=1, north_wait=10)
        second = self.state(north=5, north_wait=22)
        self.corrector.record_observation("J1", first, 10)
        self.corrector.record_observation("J1", second, 14)

        features = self.corrector.build_features("J1", "medium", 17)

        self.assertEqual(features["observation_age"], 3.0)
        self.assertEqual(features["previous_observation_interval"], 4.0)
        self.assertEqual(features["has_previous_observation"], 1)
        self.assertEqual(features["queue_change_north_per_second"], 1.0)
        self.assertEqual(features["waiting_change_north_per_second"], 3.0)

    def test_prediction_does_not_advance_actual_observation_timestamp(self):
        self.corrector.record_observation("J1", self.state(), 10)

        first = self.corrector.predict_queue_values("J1", "high", 14)
        age_after_first_prediction = self.corrector.get_observation_age("J1", 15)
        second = self.corrector.predict_queue_values("J1", "high", 15)
        age_after_second_prediction = self.corrector.get_observation_age("J1", 15)

        self.assertEqual(first["north"], 1.25)
        self.assertEqual(second["west"], 4.75)
        self.assertEqual(age_after_first_prediction, 5.0)
        self.assertEqual(age_after_second_prediction, 5.0)
        self.assertEqual(self.model.calls, 2)

    def test_predictions_are_clipped_at_zero(self):
        model = FakeModel([[-1.0, 2.0, -0.5, 3.0]])
        corrector = StaleBeliefCorrector(artifact=make_artifact(model))
        corrector.record_observation("J1", self.state(), 10)

        result = corrector.predict_queue_values("J1", "low", 11)

        self.assertEqual(result, {
            "north": 0.0,
            "south": 2.0,
            "east": 0.0,
            "west": 3.0,
        })

    def test_age_zero_and_age_ten_fall_back_without_prediction(self):
        self.corrector.record_observation("J1", self.state(), 10)

        self.assertIsNone(
            self.corrector.predict_queue_values("J1", "low", 10)
        )
        self.assertIsNone(
            self.corrector.predict_queue_values("J1", "low", 20)
        )
        self.assertEqual(self.model.calls, 0)

    def test_non_integer_age_falls_back(self):
        self.corrector.record_observation("J1", self.state(), 10)

        self.assertIsNone(
            self.corrector.predict_queue_values("J1", "low", 11.5)
        )
        self.assertEqual(self.model.calls, 0)

    def test_prediction_without_observation_falls_back(self):
        self.assertIsNone(
            self.corrector.predict_queue_values("J1", "low", 11)
        )
        self.assertFalse(self.corrector.has_observation("J1"))

    def test_actual_observation_timestamps_must_increase(self):
        self.corrector.record_observation("J1", self.state(), 10)

        with self.assertRaises(ValueError):
            self.corrector.record_observation("J1", self.state(), 10)

        with self.assertRaises(ValueError):
            self.corrector.record_observation("J1", self.state(), 9)

    def test_different_intersections_keep_independent_history(self):
        self.corrector.record_observation("J1", self.state(north=2), 10)
        self.corrector.record_observation("J2", self.state(north=7), 20)

        j1 = self.corrector.build_features("J1", "low", 12)
        j2 = self.corrector.build_features("J2", "low", 22)

        self.assertEqual(j1["observed_north_queue"], 2.0)
        self.assertEqual(j2["observed_north_queue"], 7.0)
        self.assertEqual(j1["intersection_id"], "J1")
        self.assertEqual(j2["intersection_id"], "J2")

    def test_model_receives_the_training_feature_order(self):
        self.corrector.record_observation("J1", self.state(), 10)
        self.corrector.predict_queue_values("J1", "high", 11)

        self.assertEqual(
            list(self.model.last_frame.columns),
            list(EXPECTED_FEATURES),
        )

    def test_invalid_scenario_is_rejected(self):
        self.corrector.record_observation("J1", self.state(), 10)

        with self.assertRaises(ValueError):
            self.corrector.build_features("J1", "unknown", 11)

    def test_model_artifact_with_unexpected_training_seeds_is_rejected(self):
        artifact = make_artifact()
        artifact["training_seeds"] = [1, 2, 3, 4]

        with self.assertRaises(ValueError):
            StaleBeliefCorrector(artifact=artifact)

    def test_model_output_shape_is_validated(self):
        model = FakeModel([[1.0, 2.0, 3.0]])
        corrector = StaleBeliefCorrector(artifact=make_artifact(model))
        corrector.record_observation("J1", self.state(), 10)

        with self.assertRaises(ValueError):
            corrector.predict_queue_values("J1", "low", 11)


if __name__ == "__main__":
    unittest.main(verbosity=2)

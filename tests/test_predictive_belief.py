import unittest

from src.perception.belief import Belief
from src.control.predictive_belief import (
    build_predictive_control_belief,
)


class FakeTrafficState:
    def __init__(self, north=1, south=2, east=3, west=4):
        self.north_queue = north
        self.south_queue = south
        self.east_queue = east
        self.west_queue = west


class FakeCorrector:
    def __init__(self, predicted_state):
        self.predicted_state = predicted_state
        self.calls = []

    def predict_state(self, **kwargs):
        self.calls.append(kwargs)
        return self.predicted_state


class PredictiveBeliefTests(unittest.TestCase):

    def setUp(self):
        self.actual_state = FakeTrafficState()
        self.predicted_state = FakeTrafficState(
            north=5,
            south=6,
            east=7,
            west=8,
        )
        self.actual_belief = Belief(
            state=self.actual_state,
            last_observation_time=10.0,
        )

    def test_predicted_belief_uses_predicted_state(self):
        corrector = FakeCorrector(self.predicted_state)

        result = build_predictive_control_belief(
            self.actual_belief,
            corrector,
            "J1",
            "low",
            12.0,
        )

        self.assertIsNot(result, self.actual_belief)
        self.assertIs(result.state, self.predicted_state)


    def test_default_predictions_remain_fractional(self):
        fractional_state = FakeTrafficState(
            north=0.2,
            south=1.4,
            east=1.6,
            west=2.8,
        )
        corrector = FakeCorrector(fractional_state)

        result = build_predictive_control_belief(
            self.actual_belief,
            corrector,
            "J1",
            "low",
            12.0,
        )

        self.assertEqual(
            [
                result.state.north_queue,
                result.state.south_queue,
                result.state.east_queue,
                result.state.west_queue,
            ],
            [0.2, 1.4, 1.6, 2.8],
        )

    def test_rounded_predictions_are_integer_and_do_not_mutate_model_state(self):
        fractional_state = FakeTrafficState(
            north=0.2,
            south=1.4,
            east=1.6,
            west=2.8,
        )
        corrector = FakeCorrector(fractional_state)

        result = build_predictive_control_belief(
            self.actual_belief,
            corrector,
            "J1",
            "low",
            12.0,
            round_queues=True,
        )

        self.assertEqual(
            [
                result.state.north_queue,
                result.state.south_queue,
                result.state.east_queue,
                result.state.west_queue,
            ],
            [0, 1, 2, 3],
        )
        self.assertIsNot(result.state, fractional_state)
        self.assertEqual(
            [
                fractional_state.north_queue,
                fractional_state.south_queue,
                fractional_state.east_queue,
                fractional_state.west_queue,
            ],
            [0.2, 1.4, 1.6, 2.8],
        )
        self.assertEqual(result.last_observation_time, 10.0)


    def test_original_timestamp_is_preserved(self):
        corrector = FakeCorrector(self.predicted_state)

        result = build_predictive_control_belief(
            self.actual_belief,
            corrector,
            "J1",
            "low",
            12.0,
        )

        self.assertEqual(
            result.last_observation_time,
            10.0,
        )
        self.assertEqual(
            self.actual_belief.last_observation_time,
            10.0,
        )

    def test_original_belief_is_not_modified(self):
        corrector = FakeCorrector(self.predicted_state)

        build_predictive_control_belief(
            self.actual_belief,
            corrector,
            "J1",
            "low",
            12.0,
        )

        self.assertIs(
            self.actual_belief.state,
            self.actual_state,
        )

        self.assertEqual(
            self.actual_belief.last_observation_time,
            10.0,
        )

    def test_corrector_receives_expected_context(self):
        corrector = FakeCorrector(self.predicted_state)

        build_predictive_control_belief(
            self.actual_belief,
            corrector,
            "J2",
            "high",
            15.0,
        )

        self.assertEqual(
            corrector.calls,
            [{
                "intersection_id": "J2",
                "scenario": "high",
                "current_time": 15.0,
            }],
        )

    def test_missing_corrector_returns_original_belief(self):
        result = build_predictive_control_belief(
            self.actual_belief,
            None,
            "J1",
            "low",
            12.0,
        )

        self.assertIs(result, self.actual_belief)

    def test_missing_actual_state_returns_original_belief(self):
        empty_belief = Belief()

        result = build_predictive_control_belief(
            empty_belief,
            FakeCorrector(self.predicted_state),
            "J1",
            "low",
            12.0,
        )

        self.assertIs(result, empty_belief)

    def test_missing_timestamp_returns_original_belief(self):
        belief = Belief(state=self.actual_state)

        result = build_predictive_control_belief(
            belief,
            FakeCorrector(self.predicted_state),
            "J1",
            "low",
            12.0,
        )

        self.assertIs(result, belief)

    def test_unavailable_prediction_falls_back_to_actual_belief(self):
        corrector = FakeCorrector(None)

        result = build_predictive_control_belief(
            self.actual_belief,
            corrector,
            "J1",
            "low",
            12.0,
        )

        self.assertIs(result, self.actual_belief)

    def test_none_actual_belief_is_rejected(self):
        with self.assertRaises(ValueError):
            build_predictive_control_belief(
                None,
                None,
                "J1",
                "low",
                12.0,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)

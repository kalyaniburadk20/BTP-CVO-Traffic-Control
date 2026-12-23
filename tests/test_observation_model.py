import unittest
from types import SimpleNamespace

from src.perception.observation_model import SensorObservationModel


def make_state():
    return SimpleNamespace(
        north_queue=3, south_queue=2, east_queue=1, west_queue=0,
        north_waiting=4.0, south_waiting=3.0,
        east_waiting=1.0, west_waiting=0.0,
        current_phase=0, vehicle_count=10,
    )


class SensorObservationModelTests(unittest.TestCase):
    def test_zero_noise_preserves_values_and_returns_copy(self):
        source = make_state()
        model = SensorObservationModel(seed=7)
        observed = model.apply(source, "J1", 10)
        self.assertIsNot(source, observed)
        self.assertEqual(observed.north_queue, source.north_queue)
        self.assertEqual(observed.east_waiting, source.east_waiting)

    def test_noise_is_reproducible_for_same_measurement_coordinate(self):
        source = make_state()
        model = SensorObservationModel(
            seed=77, queue_noise_std=1.0, waiting_noise_std=0.5
        )
        first = model.apply(source, "J2", 22)
        second = model.apply(source, "J2", 22)
        self.assertEqual(
            [first.north_queue, first.south_queue, first.east_queue, first.west_queue],
            [second.north_queue, second.south_queue, second.east_queue, second.west_queue],
        )
        self.assertEqual(first.north_waiting, second.north_waiting)

    def test_noise_does_not_mutate_ground_truth(self):
        source = make_state()
        model = SensorObservationModel(seed=2, queue_noise_std=2.0)
        model.apply(source, "J1", 4)
        self.assertEqual(source.north_queue, 3)
        self.assertEqual(source.east_queue, 1)

    def test_invalid_noise_is_rejected(self):
        with self.assertRaises(ValueError):
            SensorObservationModel(queue_noise_std=-0.1)

    def test_measurement_is_clipped_to_non_negative(self):
        source = make_state()
        model = SensorObservationModel(seed=0, queue_noise_std=0.0)
        observed = model.apply(source, "J4", 1)
        self.assertGreaterEqual(observed.west_queue, 0)


if __name__ == "__main__":
    unittest.main()

import unittest
from types import SimpleNamespace

from src.acquisition.network_state_change import NetworkStateChangePolicy


class NetworkStateChangePolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = NetworkStateChangePolicy(threshold=10)
        self.policy.record_acquisition({
            "north": 2, "south": 0, "east": 1, "west": 0
        })

    @staticmethod
    def belief(north, south, east, west):
        return SimpleNamespace(state={
            "north": north,
            "south": south,
            "east": east,
            "west": west,
        })

    def test_small_occupancy_change_is_skipped(self):
        self.assertFalse(
            self.policy.should_acquire(
                1, self.belief(3, 0, 1, 0), []
            )
        )

    def test_large_occupancy_change_requests_observation(self):
        self.assertTrue(
            self.policy.should_acquire(
                1, self.belief(20, 0, 1, 0), []
            )
        )

    def test_request_does_not_advance_reference(self):
        candidate = self.belief(20, 0, 1, 0)
        self.assertTrue(self.policy.should_acquire(1, candidate, []))
        self.assertTrue(self.policy.should_acquire(2, candidate, []))

    def test_successful_acquisition_advances_reference(self):
        acquired = {"north": 20, "south": 0, "east": 1, "west": 0}
        self.policy.record_acquisition(acquired)
        self.assertFalse(
            self.policy.should_acquire(
                2, self.belief(20, 0, 1, 0), []
            )
        )

    def test_missing_direction_is_rejected(self):
        with self.assertRaises(ValueError):
            self.policy.record_acquisition({"north": 1, "south": 1})


if __name__ == "__main__":
    unittest.main()

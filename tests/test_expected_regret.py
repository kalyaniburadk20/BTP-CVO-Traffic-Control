import unittest
from types import SimpleNamespace

from src.cvo.expected_regret import calculate_expected_regret
from src.cvo.traffic_scenario_sampler import ResidualBootstrapScenarioSampler


class QueuePressureController:
    NS_GREEN = "NS_GREEN"
    EW_GREEN = "EW_GREEN"

    def choose_action(self, belief):
        state = belief.state
        ns = state.north_queue + state.south_queue
        ew = state.east_queue + state.west_queue
        if ns > ew:
            return self.NS_GREEN
        if ew > ns:
            return self.EW_GREEN
        return self.NS_GREEN


def make_belief():
    state = SimpleNamespace(
        north_queue=4, south_queue=1, east_queue=1, west_queue=1,
        current_phase=0,
    )
    return SimpleNamespace(state=state, last_observation_time=12.0)


class ExpectedRegretTests(unittest.TestCase):
    def setUp(self):
        self.controller = QueuePressureController()
        self.belief = make_belief()

    def test_expected_regret_probability_times_conditional_loss(self):
        scenarios = [
            {"north_queue": 2, "south_queue": 1, "east_queue": 5, "west_queue": 2},
            {"north_queue": 3, "south_queue": 1, "east_queue": 2, "west_queue": 1},
        ]
        result = calculate_expected_regret(self.belief, scenarios, self.controller)
        self.assertEqual(result["flip_count"], 1)
        self.assertAlmostEqual(result["flip_probability"], 0.5)
        self.assertAlmostEqual(result["mean_regret_if_flip"], 4.0)
        self.assertAlmostEqual(result["expected_regret"], 2.0)
        self.assertAlmostEqual(
            result["expected_regret"],
            result["flip_probability"] * result["mean_regret_if_flip"],
        )

    def test_no_action_flip_has_zero_regret(self):
        result = calculate_expected_regret(
            self.belief,
            [{"north": 5, "south": 1, "east": 1, "west": 1}],
            self.controller,
        )
        self.assertEqual(result["flip_count"], 0)
        self.assertEqual(result["expected_regret"], 0.0)

    def test_empty_scenarios_are_rejected(self):
        with self.assertRaises(ValueError):
            calculate_expected_regret(self.belief, [], self.controller)

    def test_negative_queue_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_expected_regret(
                self.belief,
                [{"north": -1, "south": 1, "east": 1, "west": 1}],
                self.controller,
            )

    def test_residual_sampler_is_reproducible(self):
        residuals = [
            {"north": 1, "south": 0, "east": -1, "west": 0},
            {"north": -1, "south": 0, "east": 1, "west": 0},
        ]
        first = ResidualBootstrapScenarioSampler(residuals, random_seed=7)
        second = ResidualBootstrapScenarioSampler(residuals, random_seed=7)
        forecast = {"north": 3, "south": 1, "east": 2, "west": 1}
        self.assertEqual(first.sample(forecast, 10), second.sample(forecast, 10))

    def test_sampler_filters_residuals_by_strategy(self):
        import csv
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "residuals.csv"
            fields = [
                "scenario", "intersection_id", "strategy",
                "residual_north_queue", "residual_south_queue",
                "residual_east_queue", "residual_west_queue",
            ]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "scenario": "high", "intersection_id": "J1",
                    "strategy": "always", "residual_north_queue": 8,
                    "residual_south_queue": 0, "residual_east_queue": 0,
                    "residual_west_queue": 0,
                })
                writer.writerow({
                    "scenario": "high", "intersection_id": "J1",
                    "strategy": "cvo", "residual_north_queue": -2,
                    "residual_south_queue": 0, "residual_east_queue": 0,
                    "residual_west_queue": 0,
                })

            sampler = ResidualBootstrapScenarioSampler.from_csv(
                str(path), "high", "J1", random_seed=3, strategy="cvo"
            )
            scenarios = sampler.sample(
                {"north": 3, "south": 0, "east": 0, "west": 0},
                n_samples=3,
            )
            expected = {
                "north_queue": 1, "south_queue": 0,
                "east_queue": 0, "west_queue": 0,
            }
            self.assertEqual(scenarios, [expected] * 3)

    def test_sampler_rejects_strategy_filter_on_legacy_residual_file(self):
        import csv
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.csv"
            fields = [
                "scenario", "intersection_id",
                "residual_north_queue", "residual_south_queue",
                "residual_east_queue", "residual_west_queue",
            ]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "scenario": "high", "intersection_id": "J1",
                    "residual_north_queue": 0, "residual_south_queue": 0,
                    "residual_east_queue": 0, "residual_west_queue": 0,
                })
            with self.assertRaisesRegex(ValueError, "strategy column"):
                ResidualBootstrapScenarioSampler.from_csv(
                    str(path), "high", "J1", strategy="cvo"
                )

    def test_sampler_clips_negative_queues(self):
        sampler = ResidualBootstrapScenarioSampler(
            [{"north": -5, "south": 0, "east": 0, "west": 0}],
            random_seed=0,
        )
        scenarios = sampler.sample(
            {"north": 1, "south": 1, "east": 1, "west": 1},
            n_samples=1,
        )
        self.assertGreaterEqual(scenarios[0]["north_queue"], 0)


if __name__ == "__main__":
    unittest.main()

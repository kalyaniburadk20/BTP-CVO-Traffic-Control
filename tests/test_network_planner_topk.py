import unittest

from src.acquisition.network_planner import NetworkObservationPlanner


class NetworkPlannerTopKTests(unittest.TestCase):
    def test_age_only_scores_select_the_oldest_top_k(self):
        ids = ["J1", "J2", "J3", "J4", "J5"]
        ages = {"J1": 9.0, "J2": 8.0, "J3": 6.0, "J4": 4.0, "J5": 2.0}
        scores = {key: max(value / 10.0, 1e-9) for key, value in ages.items()}
        planner = NetworkObservationPlanner(
            observation_budget=2,
            max_belief_age=10,
        )
        selected = planner.select_intersections(
            cvo_values=scores,
            cost_values={key: 0.0 for key in ids},
            decision_margins={key: 0.0 for key in ids},
            belief_ages=ages,
        )
        self.assertEqual(selected, ["J1", "J2"])
        self.assertEqual(len(selected), 2)

    def test_ranking_only_planner_does_not_force_stale_intersections(self):
        ids = ["J1", "J2", "J3", "J4", "J5"]
        ages = {"J1": 20.0, "J2": 18.0, "J3": 15.0, "J4": 12.0, "J5": 11.0}
        # Expected-regret has the highest scores at J3 and J4. Even though
        # J1/J2 are older than the former 10-second threshold, they must not
        # override the strategy ranking when stale-refresh is disabled.
        scores = {"J1": 0.1, "J2": 0.2, "J3": 0.9, "J4": 0.8, "J5": 0.3}
        planner = NetworkObservationPlanner(
            observation_budget=2,
            max_belief_age=None,
            age_priority_on_ties=True,
        )
        selected = planner.select_intersections(
            cvo_values=scores,
            cost_values={key: 0.0 for key in ids},
            decision_margins={key: 0.0 for key in ids},
            belief_ages=ages,
        )
        self.assertEqual(selected, ["J3", "J4"])

    def test_expected_regret_scores_select_top_k_even_when_some_are_zero(self):
        ids = ["J1", "J2", "J3", "J4", "J5"]
        raw_scores = {"J1": 0.0, "J2": 4.0, "J3": 2.0, "J4": 0.0, "J5": 1.0}
        denominator = max(max(raw_scores.values()), 1e-9)
        scores = {
            key: max(value / denominator, 1e-9)
            for key, value in raw_scores.items()
        }
        ages = {key: 1.0 for key in ids}
        planner = NetworkObservationPlanner(
            observation_budget=2,
            max_belief_age=10,
        )
        selected = planner.select_intersections(
            cvo_values=scores,
            cost_values={key: 0.0 for key in ids},
            decision_margins={key: 0.0 for key in ids},
            belief_ages=ages,
        )
        self.assertEqual(selected, ["J2", "J3"])
        self.assertEqual(len(selected), 2)


if __name__ == "__main__":
    unittest.main()

import csv
import os


class NetworkDecisionLogger:
    """Write the actual planner inputs and final decision for each intersection.

    ``total_cost`` remains the measured observation-cost diagnostic. The
    ``planner_threshold`` column records the threshold actually used by the
    active strategy: observation cost for CVO, regret threshold for regret.
    """

    def __init__(self, output_file):
        self.output_file = output_file

        parent_dir = os.path.dirname(output_file)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        self.fieldnames = [
            "time",
            "intersection_id",
            "current_action",
            "hypothetical_action",
            "cvo",
            "raw_compute",
            "raw_communication",
            "raw_latency",
            "normalized_compute",
            "normalized_communication",
            "normalized_latency",
            "compute_weight",
            "communication_weight",
            "latency_weight",
            "total_cost",
            "planner_strategy",
            "planner_score",
            "planner_threshold",
            "belief_age",
            "forced_refresh",
            "eligible_before_budget",
            "expected_regret",
            "flip_probability",
            "mean_regret_if_flip",
            "scenario_count",
            "predicted_north_queue",
            "predicted_south_queue",
            "predicted_east_queue",
            "predicted_west_queue",
            "decision",
        ]

        with open(
            self.output_file,
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=self.fieldnames)
            writer.writeheader()

    def log(
        self,
        time,
        intersection_id,
        current_action,
        hypothetical_action,
        cvo,
        cost_result,
        decision,
        planner_strategy="cvo",
        planner_score=None,
        planner_threshold=None,
        belief_age=None,
        forced_refresh=None,
        eligible_before_budget=None,
        expected_regret=None,
        flip_probability=None,
        mean_regret_if_flip=None,
        scenario_count=None,
        predicted_queues=None,
    ):
        """Save one decision plus the exact score/threshold used by the planner.

        The optional metadata preserves compatibility with the short CVO pilot
        call. Full network experiments pass all metadata explicitly.
        """
        if planner_score is None:
            planner_score = cvo
        if planner_threshold is None:
            planner_threshold = cost_result.get("total_cost")

        decision_text = "ACQUIRE" if decision else "SKIP"

        row = {
            "time": time,
            "intersection_id": intersection_id,
            "current_action": current_action,
            "hypothetical_action": hypothetical_action,
            "cvo": cvo,
            "raw_compute": cost_result["raw_compute"],
            "raw_communication": cost_result["raw_communication"],
            "raw_latency": cost_result["raw_latency"],
            "normalized_compute": cost_result["normalized_compute"],
            "normalized_communication": cost_result["normalized_communication"],
            "normalized_latency": cost_result["normalized_latency"],
            "compute_weight": cost_result["compute_weight"],
            "communication_weight": cost_result["communication_weight"],
            "latency_weight": cost_result["latency_weight"],
            "total_cost": cost_result["total_cost"],
            "planner_strategy": planner_strategy,
            "planner_score": planner_score,
            "planner_threshold": planner_threshold,
            "belief_age": "" if belief_age is None else belief_age,
            "forced_refresh": "" if forced_refresh is None else forced_refresh,
            "eligible_before_budget": (
                "" if eligible_before_budget is None else eligible_before_budget
            ),
            "expected_regret": (
                "" if expected_regret is None else expected_regret
            ),
            "flip_probability": (
                "" if flip_probability is None else flip_probability
            ),
            "mean_regret_if_flip": (
                "" if mean_regret_if_flip is None else mean_regret_if_flip
            ),
            "scenario_count": (
                "" if scenario_count is None else scenario_count
            ),
            "predicted_north_queue": (
                "" if not predicted_queues or predicted_queues.get("north") is None
                else predicted_queues["north"]
            ),
            "predicted_south_queue": (
                "" if not predicted_queues or predicted_queues.get("south") is None
                else predicted_queues["south"]
            ),
            "predicted_east_queue": (
                "" if not predicted_queues or predicted_queues.get("east") is None
                else predicted_queues["east"]
            ),
            "predicted_west_queue": (
                "" if not predicted_queues or predicted_queues.get("west") is None
                else predicted_queues["west"]
            ),
            "decision": decision_text,
        }

        with open(
            self.output_file,
            "a",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=self.fieldnames)
            writer.writerow(row)

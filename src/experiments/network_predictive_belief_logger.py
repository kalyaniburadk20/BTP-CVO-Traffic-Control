"""Diagnostics for predictive-belief signal-control ablations."""

import csv
import os


class NetworkPredictiveBeliefLogger:
    """Log actual-versus-predicted controller inputs and actions."""

    DIRECTIONS = ("north", "south", "east", "west")

    def __init__(self, output_file):
        self.output_file = output_file
        parent_dir = os.path.dirname(output_file)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        self.fieldnames = [
            "time",
            "intersection_id",
            "observation_age",
            "prediction_used",
            "actual_action",
            "predictive_action",
            "action_changed",
            *[f"actual_{direction}_queue" for direction in self.DIRECTIONS],
            *[f"predictive_{direction}_queue" for direction in self.DIRECTIONS],
        ]

        with open(self.output_file, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=self.fieldnames)
            writer.writeheader()

    def log(
        self,
        time,
        intersection_id,
        observation_age,
        prediction_used,
        actual_state,
        predictive_state,
        actual_action,
        predictive_action,
    ):
        row = {
            "time": time,
            "intersection_id": intersection_id,
            "observation_age": observation_age,
            "prediction_used": int(bool(prediction_used)),
            "actual_action": actual_action,
            "predictive_action": predictive_action,
            "action_changed": int(actual_action != predictive_action),
        }

        for direction in self.DIRECTIONS:
            row[f"actual_{direction}_queue"] = getattr(
                actual_state, f"{direction}_queue"
            )
            row[f"predictive_{direction}_queue"] = getattr(
                predictive_state, f"{direction}_queue"
            )

        with open(self.output_file, "a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=self.fieldnames)
            writer.writerow(row)

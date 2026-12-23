import csv
import os


class NetworkAcquisitionLogger:
    """Save observation decisions and any lightweight trigger-probe overhead."""

    def __init__(self, output_file):
        self.output_file = output_file
        parent_dir = os.path.dirname(output_file)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        self.fieldnames = [
            "time",
            "intersection_id",
            "policy",
            "decision",
            "trigger_probe_calls",
            "trigger_probe_ms",
            "observation_delay_seconds",
        ]

        with open(self.output_file, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=self.fieldnames)
            writer.writeheader()

    def log(
        self,
        time,
        intersection_id,
        policy,
        decision,
        trigger_probe_calls=0,
        trigger_probe_ms=0.0,
        observation_delay_seconds=0.0,
    ):
        """Log one acquisition decision.

        trigger_probe_calls/ms account for cheap State-Change edge-count reads;
        they are separate from a full ACQUIRE observation.
        """
        decision_text = "ACQUIRE" if decision else "SKIP"
        with open(self.output_file, "a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=self.fieldnames)
            writer.writerow({
                "time": time,
                "intersection_id": intersection_id,
                "policy": policy,
                "decision": decision_text,
                "trigger_probe_calls": int(trigger_probe_calls),
                "trigger_probe_ms": round(float(trigger_probe_ms), 6),
                "observation_delay_seconds": round(float(observation_delay_seconds), 6),
            })

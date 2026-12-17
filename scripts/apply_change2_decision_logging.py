from __future__ import annotations

import csv
import py_compile
import shutil
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = PROJECT_ROOT / "src" / "experiments" / "network_runner.py"
LOGGER_PATH = PROJECT_ROOT / "src" / "cvo" / "network_decision_logger.py"


LOGGER_SOURCE = '''import csv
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
'''


REGRET_BLOCK_OLD = '''                if strategy == "regret":
                    regret_threshold = config.get(
                        "regret", {}
                    ).get("threshold", 0.0)
                    cost_values = {
                        i: regret_threshold
                        for i in INTERSECTIONS
                    }

                selected = (
'''

REGRET_BLOCK_NEW = '''                if strategy == "regret":
                    regret_threshold = config.get(
                        "regret", {}
                    ).get("threshold", 0.0)
                    cost_values = {
                        i: regret_threshold
                        for i in INTERSECTIONS
                    }

                # Capture ages before acquisitions update the beliefs. These
                # values are identical to the ages previously passed inline.
                belief_ages = {
                    i: run_state["beliefs"][i].get_age(current_time)
                    for i in INTERSECTIONS
                }
                forced_refresh_flags = {
                    i: belief_ages[i] >= config["network"]["max_belief_age"]
                    for i in INTERSECTIONS
                }

                selected = (
'''

AGES_BLOCK_OLD = '''                        belief_ages={
                            i: run_state[
                                "beliefs"
                            ][i].get_age(
                                current_time
                            )
                            for i in INTERSECTIONS
                        }
'''

AGES_BLOCK_NEW = '''                        belief_ages=belief_ages
'''

DECISION_LOG_BLOCK_OLD = '''                        cvo=binary_cvo_values[
                            intersection_id
                        ],
                        cost_result=cost_results[
                            intersection_id
                        ],
                        decision=(
'''

DECISION_LOG_BLOCK_NEW = '''                        cvo=binary_cvo_values[
                            intersection_id
                        ],
                        cost_result=cost_results[
                            intersection_id
                        ],
                        planner_strategy=strategy,
                        planner_score=cvo_values[intersection_id],
                        planner_threshold=cost_values[intersection_id],
                        belief_age=belief_ages[intersection_id],
                        forced_refresh=forced_refresh_flags[intersection_id],
                        eligible_before_budget=(
                            forced_refresh_flags[intersection_id]
                            or cvo_values[intersection_id] > cost_values[intersection_id]
                        ),
                        decision=(
'''


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one match for {label}, found {count}. "
            "No files have been changed."
        )
    return source.replace(old, new, 1)


def smoke_test_logger(project_root: Path) -> None:
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.cvo.network_decision_logger import NetworkDecisionLogger

    cost_result = {
        "raw_compute": 40,
        "raw_communication": 2,
        "raw_latency": 80,
        "normalized_compute": 0.4,
        "normalized_communication": 0.4,
        "normalized_latency": 0.4,
        "compute_weight": 1 / 3,
        "communication_weight": 1 / 3,
        "latency_weight": 1 / 3,
        "total_cost": 0.4,
    }

    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / "decision.csv"
        logger = NetworkDecisionLogger(str(output_path))
        logger.log(
            time=10,
            intersection_id="J1",
            current_action="NS_GREEN",
            hypothetical_action="EW_GREEN",
            cvo=0.0,
            cost_result=cost_result,
            decision=True,
            planner_strategy="regret",
            planner_score=0.62,
            planner_threshold=0.0,
            belief_age=12.0,
            forced_refresh=True,
            eligible_before_budget=True,
        )
        # Also verify that the old pilot-style call remains compatible.
        logger.log(
            time=11,
            intersection_id="J2",
            current_action="NS_GREEN",
            hypothetical_action="NS_GREEN",
            cvo=1.0,
            cost_result=cost_result,
            decision=True,
        )

        with output_path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        assert len(rows) == 2
        regret_row = rows[0]
        assert regret_row["planner_strategy"] == "regret"
        assert float(regret_row["planner_score"]) == 0.62
        assert float(regret_row["planner_threshold"]) == 0.0
        assert float(regret_row["total_cost"]) == 0.4
        assert regret_row["forced_refresh"] == "True"
        assert regret_row["eligible_before_budget"] == "True"
        assert regret_row["decision"] == "ACQUIRE"

        pilot_row = rows[1]
        assert pilot_row["planner_strategy"] == "cvo"
        assert float(pilot_row["planner_score"]) == 1.0
        assert float(pilot_row["planner_threshold"]) == 0.4


def main() -> int:
    if not RUNNER_PATH.is_file() or not LOGGER_PATH.is_file():
        print("ERROR: Run this script from the project's scripts/ folder.")
        return 1

    runner_original = RUNNER_PATH.read_text(encoding="utf-8")
    logger_original = LOGGER_PATH.read_text(encoding="utf-8")

    if "binary_cvo_values = {}" not in runner_original:
        print("ERROR: Change 1 (binary CVO / planner-score separation) was not found.")
        print("No files have been changed.")
        return 1

    try:
        runner_updated = replace_once(
            runner_original, REGRET_BLOCK_OLD, REGRET_BLOCK_NEW,
            "pre-acquisition belief-age capture",
        )
        runner_updated = replace_once(
            runner_updated, AGES_BLOCK_OLD, AGES_BLOCK_NEW,
            "planner belief_ages argument",
        )
        runner_updated = replace_once(
            runner_updated, DECISION_LOG_BLOCK_OLD, DECISION_LOG_BLOCK_NEW,
            "full-experiment decision logger call",
        )

        compile(runner_updated, str(RUNNER_PATH), "exec")
        compile(LOGGER_SOURCE, str(LOGGER_PATH), "exec")
    except Exception as exc:
        print(f"ERROR: {exc}")
        print("No files have been changed.")
        return 1

    runner_backup = RUNNER_PATH.with_name(RUNNER_PATH.name + ".bak_before_change2")
    logger_backup = LOGGER_PATH.with_name(LOGGER_PATH.name + ".bak_before_change2")
    if runner_backup.exists() or logger_backup.exists():
        print("ERROR: A Change 2 backup already exists. No files have been changed.")
        return 1

    shutil.copy2(RUNNER_PATH, runner_backup)
    shutil.copy2(LOGGER_PATH, logger_backup)

    try:
        RUNNER_PATH.write_text(runner_updated, encoding="utf-8")
        LOGGER_PATH.write_text(LOGGER_SOURCE, encoding="utf-8")

        py_compile.compile(str(RUNNER_PATH), doraise=True)
        py_compile.compile(str(LOGGER_PATH), doraise=True)
        smoke_test_logger(PROJECT_ROOT)
    except Exception as exc:
        shutil.copy2(runner_backup, RUNNER_PATH)
        shutil.copy2(logger_backup, LOGGER_PATH)
        print(f"ERROR: Validation failed; original files restored. Details: {exc}")
        return 1

    print("CHANGE 2 APPLIED AND VERIFIED.")
    print("Updated only:")
    print(f"  {RUNNER_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  {LOGGER_PATH.relative_to(PROJECT_ROOT)}")
    print("Backups created next to both files with suffix .bak_before_change2")
    print("No simulations were run and no results files were changed.")
    print("The scheduling policy and selected observations are unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Analyze baseline, raw, and rounded predictive-control SUMO ablations.

Reads the 27 completed runs under results/raw and writes four isolated CSV
artifacts under results/processed/predictive_belief_control_ablation.
No simulations are started and no existing result files are modified.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "results" / "raw"
OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "processed"
    / "predictive_belief_control_ablation"
)

SCENARIOS = ("low", "medium", "high")
SEEDS = (4, 5, 6)
DIRECTIONS = ("north", "south", "east", "west")
MODES = (
    ("baseline_cvo", None),
    ("predictive_control", "predictive_control"),
    ("predictive_control_rounded", "predictive_control_rounded"),
)

MEASUREMENT_START = 60.0
MEASUREMENT_END = 600.0
EXPECTED_ROWS = 2700
EXPECTED_INTERSECTIONS = 5
EXPECTED_TIMESTEPS = 540

BASELINE_LOGS = ("acquisition.csv", "traffic.csv")
PREDICTIVE_LOGS = BASELINE_LOGS + ("belief_correction.csv",)

TRAFFIC_METRICS = (
    "AcquisitionPct",
    "AverageQueue",
    "AverageWaiting",
    "Throughput",
)
DIAGNOSTIC_METRICS = (
    "PredictionUsedPct",
    "ActionChangedPctWhenPredictionUsed",
    "StaleBeliefQueueMAE",
    "CorrectedBeliefQueueMAE",
    "StaleBeliefQueueRMSE",
    "CorrectedBeliefQueueRMSE",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def filter_measurement_rows(
    rows: Iterable[dict[str, str]],
) -> list[dict[str, str]]:
    return [
        row
        for row in rows
        if MEASUREMENT_START <= float(row["time"]) < MEASUREMENT_END
    ]


def row_key(row: dict[str, str]) -> tuple[float, str]:
    return float(row["time"]), row["intersection_id"]


def index_unique_rows(
    rows: list[dict[str, str]],
    label: str,
) -> dict[tuple[float, str], dict[str, str]]:
    indexed: dict[tuple[float, str], dict[str, str]] = {}
    for row in rows:
        key = row_key(row)
        if key in indexed:
            raise ValueError(f"{label}: duplicate time/intersection row {key}")
        indexed[key] = row
    return indexed


def validate_measurement_rows(
    run_id: str,
    acquisition_rows: list[dict[str, str]],
    traffic_rows: list[dict[str, str]],
    diagnostic_rows: list[dict[str, str]] | None,
) -> tuple[
    dict[tuple[float, str], dict[str, str]],
    dict[tuple[float, str], dict[str, str]] | None,
]:
    for label, rows in (
        ("acquisition.csv", acquisition_rows),
        ("traffic.csv", traffic_rows),
    ):
        if len(rows) != EXPECTED_ROWS:
            raise ValueError(
                f"{run_id}/{label}: expected {EXPECTED_ROWS} measurement "
                f"rows, found {len(rows)}"
            )

    acquisition_index = index_unique_rows(
        acquisition_rows, f"{run_id}/acquisition.csv"
    )
    traffic_index = index_unique_rows(
        traffic_rows, f"{run_id}/traffic.csv"
    )
    if acquisition_index.keys() != traffic_index.keys():
        raise ValueError(
            f"{run_id}: acquisition and traffic time/intersection keys differ"
        )

    time_counts = Counter(time for time, _ in traffic_index)
    if len(time_counts) != EXPECTED_TIMESTEPS:
        raise ValueError(
            f"{run_id}: expected {EXPECTED_TIMESTEPS} measurement timesteps, "
            f"found {len(time_counts)}"
        )
    invalid_counts = {
        time: count
        for time, count in time_counts.items()
        if count != EXPECTED_INTERSECTIONS
    }
    if invalid_counts:
        raise ValueError(
            f"{run_id}: expected {EXPECTED_INTERSECTIONS} intersections per "
            f"timestep; examples: {list(invalid_counts.items())[:3]}"
        )

    diagnostic_index = None
    if diagnostic_rows is not None:
        if len(diagnostic_rows) != EXPECTED_ROWS:
            raise ValueError(
                f"{run_id}/belief_correction.csv: expected {EXPECTED_ROWS} "
                f"measurement rows, found {len(diagnostic_rows)}"
            )
        diagnostic_index = index_unique_rows(
            diagnostic_rows, f"{run_id}/belief_correction.csv"
        )
        if diagnostic_index.keys() != traffic_index.keys():
            raise ValueError(
                f"{run_id}: diagnostic and traffic time/intersection keys differ"
            )

    return traffic_index, diagnostic_index


def calculate_traffic_metrics(
    acquisition_rows: list[dict[str, str]],
    traffic_rows: list[dict[str, str]],
) -> dict[str, float]:
    decisions = {row["decision"] for row in acquisition_rows}
    if not decisions.issubset({"ACQUIRE", "SKIP"}):
        raise ValueError(f"Unexpected acquisition decisions: {decisions}")

    acquired = sum(row["decision"] == "ACQUIRE" for row in acquisition_rows)
    acquisition_pct = 100.0 * acquired / len(acquisition_rows)

    queue_values = [
        sum(float(row[f"{direction}_queue"]) for direction in DIRECTIONS)
        for row in traffic_rows
    ]
    waiting_values = [
        sum(float(row[f"{direction}_waiting"]) for direction in DIRECTIONS)
        for row in traffic_rows
    ]

    # arrived_this_step is the network-wide arrival count repeated in each
    # intersection row. Validate the repetitions and count it once per time.
    arrivals_by_time: dict[float, float] = {}
    for row in traffic_rows:
        time = float(row["time"])
        arrivals = float(row["arrived_this_step"])
        previous = arrivals_by_time.setdefault(time, arrivals)
        if not math.isclose(previous, arrivals, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                f"Inconsistent arrived_this_step values at time {time}: "
                f"{previous} vs {arrivals}"
            )

    return {
        "AcquisitionPct": acquisition_pct,
        "AverageQueue": statistics.mean(queue_values),
        "AverageWaiting": statistics.mean(waiting_values),
        "Throughput": sum(arrivals_by_time.values()),
    }


def _mae(errors: list[float]) -> float:
    return statistics.mean(abs(error) for error in errors)


def _rmse(errors: list[float]) -> float:
    return math.sqrt(statistics.mean(error * error for error in errors))


def calculate_prediction_metrics(
    diagnostic_rows: list[dict[str, str]],
    traffic_index: dict[tuple[float, str], dict[str, str]],
    *,
    scenario: str,
    seed: int,
    mode: str,
) -> tuple[dict[str, float | int], list[dict[str, float | int | str]]]:
    used_rows = []
    action_changed_rows = 0

    for row in diagnostic_rows:
        used = int(row["prediction_used"])
        changed = int(row["action_changed"])
        if used not in (0, 1) or changed not in (0, 1):
            raise ValueError("prediction_used and action_changed must be 0 or 1")
        if not used and changed:
            raise ValueError(
                "A controller action changed even though prediction_used=0"
            )
        if used:
            used_rows.append(row)
            action_changed_rows += changed

    if not used_rows:
        raise ValueError(
            f"{scenario}/seed{seed:02d}/{mode}: no rows used a prediction"
        )

    stale_errors: list[float] = []
    corrected_errors: list[float] = []
    age_errors: dict[int, dict[str, list[float] | int]] = defaultdict(
        lambda: {
            "stale": [],
            "corrected": [],
            "diagnostic_rows": 0,
        }
    )

    for row in used_rows:
        key = row_key(row)
        truth = traffic_index[key]
        age_float = float(row["observation_age"])
        age = int(age_float)
        if not math.isclose(age_float, age, abs_tol=1e-9):
            raise ValueError(f"Non-integer observation age: {age_float}")

        bucket = age_errors[age]
        bucket["diagnostic_rows"] = int(bucket["diagnostic_rows"]) + 1

        for direction in DIRECTIONS:
            ground_truth = float(truth[f"{direction}_queue"])
            stale = float(row[f"actual_{direction}_queue"])
            corrected = float(row[f"predictive_{direction}_queue"])

            stale_error = stale - ground_truth
            corrected_error = corrected - ground_truth

            stale_errors.append(stale_error)
            corrected_errors.append(corrected_error)
            stale_bucket = bucket["stale"]
            corrected_bucket = bucket["corrected"]
            assert isinstance(stale_bucket, list)
            assert isinstance(corrected_bucket, list)
            stale_bucket.append(stale_error)
            corrected_bucket.append(corrected_error)

    prediction_used_pct = 100.0 * len(used_rows) / len(diagnostic_rows)
    action_changed_pct = 100.0 * action_changed_rows / len(used_rows)

    metrics: dict[str, float | int] = {
        "DiagnosticRows": len(diagnostic_rows),
        "PredictionUsedRows": len(used_rows),
        "PredictionUsedPct": prediction_used_pct,
        "ActionChangedRowsWhenPredictionUsed": action_changed_rows,
        "ActionChangedPctWhenPredictionUsed": action_changed_pct,
        "ActionChangedPctAllRows": (
            100.0 * action_changed_rows / len(diagnostic_rows)
        ),
        "QueueTargetsEvaluated": len(stale_errors),
        "StaleBeliefQueueMAE": _mae(stale_errors),
        "CorrectedBeliefQueueMAE": _mae(corrected_errors),
        "StaleBeliefQueueRMSE": _rmse(stale_errors),
        "CorrectedBeliefQueueRMSE": _rmse(corrected_errors),
    }

    age_rows: list[dict[str, float | int | str]] = []
    for age, bucket in sorted(age_errors.items()):
        stale_bucket = bucket["stale"]
        corrected_bucket = bucket["corrected"]
        assert isinstance(stale_bucket, list)
        assert isinstance(corrected_bucket, list)
        diagnostic_count = int(bucket["diagnostic_rows"])
        age_rows.append(
            {
                "Scenario": scenario,
                "Seed": seed,
                "Mode": mode,
                "ObservationAge": age,
                "DiagnosticRows": diagnostic_count,
                "QueueTargetsEvaluated": len(stale_bucket),
                "StaleBeliefQueueMAE": _mae(stale_bucket),
                "CorrectedBeliefQueueMAE": _mae(corrected_bucket),
                "StaleBeliefQueueRMSE": _rmse(stale_bucket),
                "CorrectedBeliefQueueRMSE": _rmse(corrected_bucket),
            }
        )

    return metrics, age_rows


def run_id(scenario: str, seed: int, mode_suffix: str | None) -> str:
    suffix = f"__{mode_suffix}" if mode_suffix else ""
    return f"network__{scenario}__cvo{suffix}__seed{seed:02d}"


def analyze_run(
    scenario: str,
    seed: int,
    mode_label: str,
    mode_suffix: str | None,
) -> tuple[dict[str, float | int | str], list[dict[str, float | int | str]]]:
    identifier = run_id(scenario, seed, mode_suffix)
    run_dir = RAW_DIR / identifier

    required_logs = PREDICTIVE_LOGS if mode_suffix else BASELINE_LOGS
    missing = [name for name in required_logs if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{identifier}: missing required logs: {', '.join(missing)}"
        )

    acquisition_rows = filter_measurement_rows(
        read_csv(run_dir / "acquisition.csv")
    )
    traffic_rows = filter_measurement_rows(read_csv(run_dir / "traffic.csv"))
    diagnostic_rows = (
        filter_measurement_rows(read_csv(run_dir / "belief_correction.csv"))
        if mode_suffix
        else None
    )

    traffic_index, diagnostic_index = validate_measurement_rows(
        identifier,
        acquisition_rows,
        traffic_rows,
        diagnostic_rows,
    )

    row: dict[str, float | int | str] = {
        "Scenario": scenario,
        "Seed": seed,
        "Mode": mode_label,
        "RunId": identifier,
    }
    row.update(calculate_traffic_metrics(acquisition_rows, traffic_rows))

    age_rows: list[dict[str, float | int | str]] = []
    if diagnostic_index is not None:
        prediction_metrics, age_rows = calculate_prediction_metrics(
            list(diagnostic_index.values()),
            traffic_index,
            scenario=scenario,
            seed=seed,
            mode=mode_label,
        )
        row.update(prediction_metrics)
    else:
        row.update({metric: "" for metric in DIAGNOSTIC_METRICS})
        row.update(
            {
                "DiagnosticRows": "",
                "PredictionUsedRows": "",
                "ActionChangedRowsWhenPredictionUsed": "",
                "ActionChangedPctAllRows": "",
                "QueueTargetsEvaluated": "",
            }
        )

    return row, age_rows


def mean_sd(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def build_scenario_mode_summary(
    run_rows: list[dict[str, float | int | str]],
) -> list[dict[str, float | int | str]]:
    summary = []
    all_metrics = TRAFFIC_METRICS + DIAGNOSTIC_METRICS

    for scenario in SCENARIOS:
        for mode_label, _ in MODES:
            group = [
                row
                for row in run_rows
                if row["Scenario"] == scenario and row["Mode"] == mode_label
            ]
            output: dict[str, float | int | str] = {
                "Scenario": scenario,
                "Mode": mode_label,
                "Runs": len(group),
            }
            for metric in all_metrics:
                values = [
                    float(row[metric])
                    for row in group
                    if row.get(metric, "") != ""
                ]
                mean, sd = mean_sd(values)
                output[f"{metric}Mean"] = (
                    round(mean, 6) if values else ""
                )
                output[f"{metric}SD"] = round(sd, 6) if values else ""
            summary.append(output)
    return summary


def build_paired_traffic_summary(
    run_rows: list[dict[str, float | int | str]],
) -> list[dict[str, float | int | str]]:
    by_key = {
        (str(row["Scenario"]), int(row["Seed"]), str(row["Mode"])): row
        for row in run_rows
    }
    summary = []

    for scenario in SCENARIOS:
        for mode_label, mode_suffix in MODES:
            if mode_suffix is None:
                continue
            for metric in TRAFFIC_METRICS:
                baseline_values = []
                candidate_values = []
                paired_deltas = []
                for seed in SEEDS:
                    baseline = by_key[(scenario, seed, "baseline_cvo")]
                    candidate = by_key[(scenario, seed, mode_label)]
                    baseline_value = float(baseline[metric])
                    candidate_value = float(candidate[metric])
                    baseline_values.append(baseline_value)
                    candidate_values.append(candidate_value)
                    paired_deltas.append(candidate_value - baseline_value)

                baseline_mean = statistics.mean(baseline_values)
                candidate_mean = statistics.mean(candidate_values)
                delta_mean, delta_sd = mean_sd(paired_deltas)
                delta_pct = (
                    100.0 * delta_mean / baseline_mean
                    if baseline_mean != 0
                    else ""
                )
                summary.append(
                    {
                        "Scenario": scenario,
                        "Mode": mode_label,
                        "Metric": metric,
                        "Pairs": len(paired_deltas),
                        "BaselineMean": round(baseline_mean, 6),
                        "PredictiveMean": round(candidate_mean, 6),
                        "MeanPairedDelta": round(delta_mean, 6),
                        "SDPairedDelta": round(delta_sd, 6),
                        "DeltaPctOfBaseline": (
                            round(delta_pct, 6) if delta_pct != "" else ""
                        ),
                    }
                )
    return summary


def build_prediction_accuracy_summary(
    run_rows: list[dict[str, float | int | str]],
) -> list[dict[str, float | int | str]]:
    summary = []
    for scenario in SCENARIOS:
        for mode_label, mode_suffix in MODES:
            if mode_suffix is None:
                continue
            group = [
                row
                for row in run_rows
                if row["Scenario"] == scenario and row["Mode"] == mode_label
            ]
            output: dict[str, float | int | str] = {
                "Scenario": scenario,
                "Mode": mode_label,
                "Runs": len(group),
            }
            for metric in DIAGNOSTIC_METRICS:
                values = [float(row[metric]) for row in group]
                mean, sd = mean_sd(values)
                output[f"{metric}Mean"] = round(mean, 6)
                output[f"{metric}SD"] = round(sd, 6)

            paired_mae_deltas = [
                float(row["CorrectedBeliefQueueMAE"])
                - float(row["StaleBeliefQueueMAE"])
                for row in group
            ]
            delta_mean, delta_sd = mean_sd(paired_mae_deltas)
            output["CorrectedMinusStaleMAEMean"] = round(delta_mean, 6)
            output["CorrectedMinusStaleMAESD"] = round(delta_sd, 6)
            summary.append(output)
    return summary


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty analysis file: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze the completed CVO baseline, raw predictive, and rounded "
            "predictive-control runs. No SUMO simulations are started."
        )
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only this analysis tool's four output CSV files.",
    )
    args = parser.parse_args()

    run_rows = []
    age_rows = []
    for scenario in SCENARIOS:
        for mode_label, mode_suffix in MODES:
            for seed in SEEDS:
                run_row, run_age_rows = analyze_run(
                    scenario,
                    seed,
                    mode_label,
                    mode_suffix,
                )
                run_rows.append(run_row)
                age_rows.extend(run_age_rows)

    if len(run_rows) != 27:
        raise RuntimeError(
            f"Expected 27 analyzed runs, found {len(run_rows)}"
        )

    output_files = {
        "run_metrics.csv": run_rows,
        "scenario_mode_summary.csv": build_scenario_mode_summary(run_rows),
        "paired_traffic_comparison.csv": build_paired_traffic_summary(run_rows),
        "prediction_accuracy_summary.csv": build_prediction_accuracy_summary(
            run_rows
        ),
        "prediction_age_metrics.csv": age_rows,
    }

    existing = [OUTPUT_DIR / name for name in output_files if (OUTPUT_DIR / name).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Analysis outputs already exist; refusing to overwrite them. "
            "Use --overwrite only when replacement is intended: "
            + ", ".join(str(path) for path in existing)
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, rows in output_files.items():
        write_csv(OUTPUT_DIR / filename, rows)

    print("=" * 72)
    print("PREDICTIVE-BELIEF CONTROL ABLATION ANALYSIS COMPLETE")
    print("=" * 72)
    print("Runs analyzed:", len(run_rows))
    print("Scenarios:", ", ".join(SCENARIOS))
    print("Seeds:", ", ".join(str(seed) for seed in SEEDS))
    print("Modes: baseline_cvo, predictive_control, predictive_control_rounded")
    print("Measurement window: 60 <= time < 600")
    print("Paired comparisons per scenario and predictive mode: 3")
    print("Prediction MAE: prediction_used=1 rows only; four queue directions")
    print("Throughput: network arrivals counted once per timestep")
    print("Output directory:", OUTPUT_DIR)
    for filename, rows in output_files.items():
        print(f"  {filename}: {len(rows)} rows")


if __name__ == "__main__":
    main()

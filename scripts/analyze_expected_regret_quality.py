"""Diagnose Expected-Regret forecast calibration and decision usefulness.

Run after the V2 high-demand age-cap experiments have completed:

    python scripts/analyze_expected_regret_quality.py \
        --scenario high --seeds 7 8 9 10 11 12 13 14 15 16 \
        --run-tag v2 --topk-max-belief-age 10

The script reads existing results only; it does not run or modify SUMO.
It evaluates:
1. 10-second forecast calibration: predicted flip probability vs the
   controller action implied by the actual traffic queues at t + 10.
2. Expected-regret accuracy: predicted pressure-gap loss vs realized
   pressure-gap loss at t + 10.
3. Selection quality: whether selected intersections subsequently show
   greater realized 10-second action-loss opportunities than skipped ones.
4. Immediate action mismatch: whether the pre-acquisition belief action
   disagreed with the current ground-truth queue-pressure action, and whether
   an immediate zero-delay acquisition could correct it.

Selection comparisons are descriptive associations, not causal estimates:
the future traffic trajectory is generated under the policy being evaluated.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "results" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "results" / "processed"
DIRECTIONS = ("north", "south", "east", "west")
MEASUREMENT_START = 60.0
MEASUREMENT_END = 600.0
FORECAST_HORIZON_SECONDS = 10.0
INTERSECTIONS = ("J1", "J2", "J3", "J4", "J5")


def build_run_suffix(
    run_tag: str | None = "v2",
    budget: int = 2,
    queue_noise_std: float = 0.0,
    waiting_noise_std: float = 0.0,
    observation_delay_seconds: float = 0.0,
    topk_max_belief_age: float | None = 10.0,
) -> str:
    """Mirror the result-folder suffix logic in run_regret_experiment.py."""
    suffix = f"__{run_tag}" if run_tag else ""
    if budget != 2:
        suffix += f"__k{budget}"
    if queue_noise_std > 0:
        suffix += f"__qn{queue_noise_std:g}".replace(".", "p")
    if waiting_noise_std > 0:
        suffix += f"__wn{waiting_noise_std:g}".replace(".", "p")
    if observation_delay_seconds > 0:
        suffix += f"__d{observation_delay_seconds:g}".replace(".", "p")
    if topk_max_belief_age is not None:
        suffix += f"__agecap{topk_max_belief_age:g}".replace(".", "p")
    return suffix


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def time_key(value: str | float) -> float:
    return round(float(value), 6)


def queue_pressures(row: dict[str, str]) -> tuple[float, float]:
    ns = float(row["north_queue"]) + float(row["south_queue"])
    ew = float(row["east_queue"]) + float(row["west_queue"])
    return ns, ew


def action_from_traffic(row: dict[str, str]) -> tuple[str | None, float]:
    """Return queue-pressure action and absolute pressure gap.

    Exact ties are excluded because the controller resolves them using the
    signal phase. traffic.csv is logged after action execution, so its phase
    is not a safe proxy for the pre-action phase in a tie.
    """
    ns, ew = queue_pressures(row)
    gap = abs(ns - ew)
    if math.isclose(ns, ew, abs_tol=1e-9):
        return None, 0.0
    return ("NS_GREEN" if ns > ew else "EW_GREEN"), gap


def is_acquire(value: str | None) -> bool:
    return str(value or "").strip().upper() in {"ACQUIRE", "TRUE", "1", "YES"}


def mean_or_nan(values: list[float]) -> float:
    return statistics.mean(values) if values else float("nan")


def pearson_or_nan(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    if max(xs) == min(xs) or max(ys) == min(ys):
        return float("nan")
    return statistics.correlation(xs, ys)


def binary_auc(labels: list[int], scores: list[float]) -> float:
    """Mann-Whitney ROC-AUC with average ranks for tied scores."""
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    ordered = sorted(zip(scores, labels), key=lambda pair: pair[0])
    rank_sum_positive = 0.0
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        average_rank = ((i + 1) + j) / 2.0
        rank_sum_positive += average_rank * sum(
            label for _, label in ordered[i:j]
        )
        i = j
    return (
        rank_sum_positive - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def load_traffic_index(path: Path) -> dict[tuple[str, float], dict[str, str]]:
    indexed: dict[tuple[str, float], dict[str, str]] = {}
    for row in read_csv(path):
        key = (row["intersection_id"], time_key(row["time"]))
        if key in indexed:
            raise ValueError(f"Duplicate traffic row in {path}: {key}")
        indexed[key] = row
    return indexed


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize all candidate windows while keeping flip metrics tie-conditional."""
    flip_records = [
        r for r in records
        if r.get("actual_future_flip") is not None
        and r.get("actual_future_flip") != ""
    ]
    probabilities = [
        float(r["predicted_flip_probability"]) for r in flip_records
    ]
    all_probabilities = [
        float(r["predicted_flip_probability"]) for r in records
    ]
    labels = [int(r["actual_future_flip"]) for r in flip_records]
    predicted_losses = [
        float(r["predicted_expected_regret"]) for r in records
    ]
    actual_losses = [
        float(r["actual_future_regret"]) for r in records
    ]

    flip_rate = mean_or_nan([float(x) for x in labels])
    predicted_flip_rate = mean_or_nan(probabilities)
    brier = mean_or_nan([
        (probability - label) ** 2
        for probability, label in zip(probabilities, labels)
    ])
    climatology_brier = (
        flip_rate * (1.0 - flip_rate) if flip_records else float("nan")
    )

    acquired = [r for r in records if r["acquired"]]
    skipped = [r for r in records if not r["acquired"]]
    forced_selected = [
        r for r in acquired if r["forced_refresh"]
    ]
    ranked_selected = [
        r for r in acquired if not r["forced_refresh"]
    ]
    forced_skipped = [
        r for r in skipped if r["forced_refresh"]
    ]
    ordinary_skipped = [
        r for r in skipped if not r["forced_refresh"]
    ]
    selected_loss = [float(r["actual_future_regret"]) for r in acquired]
    skipped_loss = [float(r["actual_future_regret"]) for r in skipped]

    # Per-timestep capture of the two largest realized 10-second losses.
    by_time: dict[tuple[int, float], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = (int(record["seed"]), float(record["time"]))
        by_time[key].append(record)
    capture_values = []
    for timestep_rows in by_time.values():
        ordered = sorted(
            timestep_rows,
            key=lambda row: float(row["actual_future_regret"]),
            reverse=True,
        )
        actual_top2 = sum(
            float(row["actual_future_regret"]) for row in ordered[:2]
        )
        if actual_top2 <= 0:
            continue
        selected_loss_this_step = sum(
            float(row["actual_future_regret"])
            for row in timestep_rows if row["acquired"]
        )
        capture_values.append(
            min(1.0, selected_loss_this_step / actual_top2)
        )

    current_evaluable = [
        r for r in records if r["current_action_mismatch"] is not None
    ]
    acquired_current = [r for r in current_evaluable if r["acquired"]]
    skipped_current = [r for r in current_evaluable if not r["acquired"]]
    corrections = [
        r for r in acquired_current if r["current_action_mismatch"]
    ]
    skipped_mismatches = [
        r for r in skipped_current if r["current_action_mismatch"]
    ]

    directions = ("north", "south", "east", "west")
    forecast_rows = [
        r for r in records
        if all(
            r.get(f"predicted_{direction}_queue") is not None
            and r.get(f"actual_future_{direction}_queue") is not None
            for direction in directions
        )
    ]
    result = {
        "rows": len(records),
        "flip_evaluable_rows": len(flip_records),
        "future_tie_count": sum(
            bool(r.get("future_pressure_tie", False)) for r in records
        ),
        "future_tie_rate": (
            sum(bool(r.get("future_pressure_tie", False)) for r in records) / len(records)
            if records else float("nan")
        ),
        "future_zero_queue_ties": sum(
            bool(r.get("future_zero_queue_tie", False)) for r in records
        ),
        "future_nonzero_pressure_ties": sum(
            bool(r.get("future_nonzero_pressure_tie", False)) for r in records
        ),
        "predicted_flip_probability_mean": predicted_flip_rate,
        "predicted_flip_probability_mean_all_windows": mean_or_nan(
            all_probabilities
        ),
        "actual_future_flip_rate": flip_rate,
        "predicted_expected_regret_mean": mean_or_nan(predicted_losses),
        "actual_future_regret_mean": mean_or_nan(actual_losses),
        "mean_future_pressure_gap": mean_or_nan([
            float(r.get("future_pressure_gap", 0.0)) for r in records
        ]),
        "brier_score": brier,
        "brier_climatology": climatology_brier,
        "brier_skill_vs_climatology": (
            1.0 - brier / climatology_brier
            if math.isfinite(climatology_brier) and climatology_brier > 0
            else float("nan")
        ),
        "roc_auc": binary_auc(labels, probabilities),
        "expected_regret_mae": mean_or_nan([
            abs(pred - actual)
            for pred, actual in zip(predicted_losses, actual_losses)
        ]),
        "expected_regret_pearson_r": pearson_or_nan(
            predicted_losses, actual_losses
        ),
        "selected_actual_future_regret_mean": mean_or_nan(selected_loss),
        "skipped_actual_future_regret_mean": mean_or_nan(skipped_loss),
        "forced_selected_count": len(forced_selected),
        "forced_selected_future_loss_mean": mean_or_nan([
            float(r["actual_future_regret"]) for r in forced_selected
        ]),
        "ranked_selected_count": len(ranked_selected),
        "ranked_selected_future_loss_mean": mean_or_nan([
            float(r["actual_future_regret"]) for r in ranked_selected
        ]),
        "forced_but_not_selected_count": len(forced_skipped),
        "forced_but_not_selected_future_loss_mean": mean_or_nan([
            float(r["actual_future_regret"]) for r in forced_skipped
        ]),
        "ordinary_skipped_count": len(ordinary_skipped),
        "ordinary_skipped_future_loss_mean": mean_or_nan([
            float(r["actual_future_regret"]) for r in ordinary_skipped
        ]),
        "selected_to_skipped_future_loss_lift": (
            mean_or_nan(selected_loss) / mean_or_nan(skipped_loss)
            if skipped_loss and mean_or_nan(skipped_loss) > 0
            else float("nan")
        ),
        "mean_top2_realized_loss_capture": mean_or_nan(capture_values),
        "queue_forecast_rows": len(forecast_rows),
        "current_action_mismatch_rate_pre_acquisition": mean_or_nan([
            float(r["current_action_mismatch"])
            for r in current_evaluable
        ]),
        "selected_current_action_correction_rate": (
            len(corrections) / len(acquired_current)
            if acquired_current else float("nan")
        ),
        "skipped_current_action_mismatch_rate": mean_or_nan([
            float(r["current_action_mismatch"])
            for r in skipped_current
        ]),
        "selected_current_mismatches_correctable": len(corrections),
        "skipped_current_mismatches_not_corrected": len(skipped_mismatches),
        "immediate_queue_pressure_gap_avoided_sum": sum(
            float(r["current_pressure_gap"])
            for r in corrections
        ),
    }

    for direction in directions:
        pairs = [
            (
                float(r[f"predicted_{direction}_queue"]),
                float(r[f"actual_future_{direction}_queue"]),
            )
            for r in records
            if r.get(f"predicted_{direction}_queue") is not None
            and r.get(f"actual_future_{direction}_queue") is not None
        ]
        result[f"{direction}_queue_mae"] = mean_or_nan([
            abs(predicted - actual) for predicted, actual in pairs
        ])
        result[f"{direction}_queue_rmse"] = (
            math.sqrt(mean_or_nan([
                (predicted - actual) ** 2
                for predicted, actual in pairs
            ])) if pairs else float("nan")
        )
        result[f"{direction}_queue_bias"] = mean_or_nan([
            predicted - actual for predicted, actual in pairs
        ])
    return result


def directional_forecast_summary(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize point-forecast errors by junction and direction.

    Reports all-window metrics plus separate actual-positive and actual-zero
    subsets so a large number of empty queues cannot hide active-queue errors.
    """
    output = []
    for intersection_id in INTERSECTIONS:
        intersection_rows = [
            row for row in records
            if row["intersection_id"] == intersection_id
        ]
        for direction in DIRECTIONS:
            pairs = [
                (
                    float(row[f"predicted_{direction}_queue"]),
                    float(row[f"actual_future_{direction}_queue"]),
                )
                for row in intersection_rows
                if row.get(f"predicted_{direction}_queue") is not None
                and row.get(f"actual_future_{direction}_queue") is not None
            ]
            if not pairs:
                continue
            active = [
                (predicted, actual)
                for predicted, actual in pairs if actual > 0.0
            ]
            empty = [
                (predicted, actual)
                for predicted, actual in pairs if actual == 0.0
            ]

            def metrics(subset):
                errors = [predicted - actual for predicted, actual in subset]
                return {
                    "mae": mean_or_nan([abs(error) for error in errors]),
                    "rmse": (
                        math.sqrt(mean_or_nan([error ** 2 for error in errors]))
                        if errors else float("nan")
                    ),
                    "bias": mean_or_nan(errors),
                    "mean_predicted": mean_or_nan([
                        predicted for predicted, _ in subset
                    ]),
                    "mean_actual": mean_or_nan([
                        actual for _, actual in subset
                    ]),
                }

            all_metrics = metrics(pairs)
            active_metrics = metrics(active)
            empty_metrics = metrics(empty)
            output.append({
                "intersection_id": intersection_id,
                "direction": direction,
                "records": len(pairs),
                "actual_positive_count": len(active),
                "actual_positive_pct": 100.0 * len(active) / len(pairs),
                "actual_zero_count": len(empty),
                "all_window_mae": all_metrics["mae"],
                "all_window_rmse": all_metrics["rmse"],
                "all_window_bias": all_metrics["bias"],
                "all_window_mean_predicted": all_metrics["mean_predicted"],
                "all_window_mean_actual": all_metrics["mean_actual"],
                "positive_queue_mae": active_metrics["mae"],
                "positive_queue_rmse": active_metrics["rmse"],
                "positive_queue_bias": active_metrics["bias"],
                "positive_queue_mean_predicted": active_metrics["mean_predicted"],
                "positive_queue_mean_actual": active_metrics["mean_actual"],
                "zero_queue_mae": empty_metrics["mae"],
                "zero_queue_mean_predicted": empty_metrics["mean_predicted"],
            })
    return output


def intersection_flip_summary(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute junction-level flip discrimination and score-only selection lift."""
    output = []
    for intersection_id in INTERSECTIONS:
        subset = [
            row for row in records
            if row["intersection_id"] == intersection_id
        ]
        flip_rows = [
            row for row in subset if row["actual_future_flip"] is not None
        ]
        labels = [int(row["actual_future_flip"]) for row in flip_rows]
        probabilities = [
            float(row["predicted_flip_probability"]) for row in flip_rows
        ]
        point_rows = [
            row for row in flip_rows
            if all(
                row.get(f"predicted_{direction}_queue") is not None
                and row.get(f"predicted_{direction}_queue") != ""
                for direction in DIRECTIONS
            )
        ]
        point_labels = [
            int(row["actual_future_flip"]) for row in point_rows
        ]
        point_probabilities = [
            float(row["predicted_flip_probability"]) for row in point_rows
        ]
        point_flip_scores = []
        for row in point_rows:
            predicted_ns = (
                float(row["predicted_north_queue"])
                + float(row["predicted_south_queue"])
            )
            predicted_ew = (
                float(row["predicted_east_queue"])
                + float(row["predicted_west_queue"])
            )
            if row["current_action"] == "NS_GREEN":
                point_flip_scores.append(predicted_ew - predicted_ns)
            elif row["current_action"] == "EW_GREEN":
                point_flip_scores.append(predicted_ns - predicted_ew)
            else:
                point_flip_scores.append(0.0)
        point_flip_predictions = [
            int(score > 0.0) for score in point_flip_scores
        ]
        observed = mean_or_nan([float(label) for label in labels])
        predicted = mean_or_nan(probabilities)
        brier = mean_or_nan([
            (probability - label) ** 2
            for probability, label in zip(probabilities, labels)
        ])
        baseline = (
            observed * (1.0 - observed) if flip_rows else float("nan")
        )
        acquired = [row for row in subset if row["acquired"]]
        ranked = [
            row for row in acquired if not row["forced_refresh"]
        ]
        ordinary_skipped = [
            row for row in subset
            if not row["acquired"] and not row["forced_refresh"]
        ]
        ranked_losses = [
            float(row["actual_future_regret"]) for row in ranked
        ]
        skipped_losses = [
            float(row["actual_future_regret"]) for row in ordinary_skipped
        ]
        ranked_mean = mean_or_nan(ranked_losses)
        skipped_mean = mean_or_nan(skipped_losses)
        output.append({
            "intersection_id": intersection_id,
            "all_window_records": len(subset),
            "flip_evaluable_records": len(flip_rows),
            "predicted_flip_probability": predicted,
            "observed_flip_rate": observed,
            "flip_underprediction_pp": (
                100.0 * (observed - predicted)
                if flip_rows else float("nan")
            ),
            "flip_brier": brier,
            "flip_brier_skill_vs_local_climatology": (
                1.0 - brier / baseline
                if math.isfinite(baseline) and baseline > 0
                else float("nan")
            ),
            "flip_roc_auc": binary_auc(labels, probabilities),
            "point_forecast_rows": len(point_rows),
            "point_margin_roc_auc": binary_auc(point_labels, point_flip_scores),
            "point_action_flip_rate_pct": (
                100.0 * mean_or_nan([float(value) for value in point_flip_predictions])
                if point_flip_predictions else float("nan")
            ),
            "point_action_accuracy": (
                mean_or_nan([
                    float(prediction == label)
                    for prediction, label in zip(point_flip_predictions, point_labels)
                ]) if point_labels else float("nan")
            ),
            "point_action_precision": (
                sum(
                    prediction == 1 and label == 1
                    for prediction, label in zip(point_flip_predictions, point_labels)
                ) / sum(point_flip_predictions)
                if sum(point_flip_predictions) else float("nan")
            ),
            "point_action_recall": (
                sum(
                    prediction == 1 and label == 1
                    for prediction, label in zip(point_flip_predictions, point_labels)
                ) / sum(point_labels)
                if sum(point_labels) else float("nan")
            ),
            "point_margin_sampler_probability_corr": pearson_or_nan(
                point_flip_scores, point_probabilities
            ),
            "total_acquisition_rate_pct": (
                100.0 * len(acquired) / len(subset) if subset else float("nan")
            ),
            "score_ranked_acquisitions": len(ranked),
            "score_ranked_selected_loss_mean": ranked_mean,
            "ordinary_skipped_loss_mean": skipped_mean,
            "score_ranked_selection_lift": (
                ranked_mean / skipped_mean
                if skipped_mean > 0 else float("nan")
            ),
        })
    return output


def calibration_bins(records: list[dict[str, Any]], seed_label: str) -> list[dict[str, Any]]:
    records = [
        record for record in records
        if record.get("actual_future_flip") is not None
        and record.get("actual_future_flip") != ""
    ]
    output = []
    for lower in (0.0, 0.2, 0.4, 0.6, 0.8):
        upper = lower + 0.2
        bucket = [
            r for r in records
            if lower <= float(r["predicted_flip_probability"])
            and (
                float(r["predicted_flip_probability"]) < upper
                or (upper >= 1.0 and float(r["predicted_flip_probability"]) <= 1.0)
            )
        ]
        if not bucket:
            continue
        output.append({
            "seed": seed_label,
            "probability_bin": f"[{lower:.1f}, {upper:.1f}{']' if upper >= 1.0 else ')'}",
            "count": len(bucket),
            "mean_predicted_probability": mean_or_nan([
                float(r["predicted_flip_probability"]) for r in bucket
            ]),
            "observed_flip_rate": mean_or_nan([
                float(r["actual_future_flip"]) for r in bucket
            ]),
        })
    return output


def analyze_run(
    scenario: str,
    strategy: str,
    seed: int,
    suffix: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    run_id = f"network__{scenario}__{strategy}__seed{seed:02d}{suffix}"
    run_dir = RAW_DIR / run_id
    decision_path = run_dir / "decision.csv"
    acquisition_path = run_dir / "acquisition.csv"
    traffic_path = run_dir / "traffic.csv"

    for path in (decision_path, acquisition_path, traffic_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. This analysis requires decision.csv, "
                "acquisition.csv, and traffic.csv for every seed."
            )

    decision_rows = read_csv(decision_path)
    acquisition_rows = read_csv(acquisition_path)
    traffic = load_traffic_index(traffic_path)

    decision_index = {
        (row["intersection_id"], time_key(row["time"])): row
        for row in acquisition_rows
    }
    if len(decision_index) != len(acquisition_rows):
        raise ValueError(f"Duplicate acquisition keys in {acquisition_path}")

    # Verify acquisition decisions match the decision log.
    for row in decision_rows:
        key = (row["intersection_id"], time_key(row["time"]))
        logged_acquisition = decision_index.get(key)
        if logged_acquisition is None:
            raise ValueError(f"Missing matching acquisition row in {run_id}: {key}")
        if is_acquire(row.get("decision")) != is_acquire(logged_acquisition.get("decision")):
            raise ValueError(f"Decision/acquisition mismatch in {run_id}: {key}")

    delay_values = {
        float(row.get("observation_delay_seconds") or 0.0)
        for row in acquisition_rows
    }
    immediate_mode = delay_values == {0.0}

    records: list[dict[str, Any]] = []
    missing_horizon = 0
    current_ties = 0
    future_ties = 0
    future_zero_queue_ties = 0
    future_nonzero_pressure_ties = 0
    candidate_window_rows = 0
    missing_prediction_rows = 0
    missing_queue_forecast_rows = 0

    for row in decision_rows:
        t = time_key(row["time"])
        if not (MEASUREMENT_START <= t < MEASUREMENT_END - FORECAST_HORIZON_SECONDS):
            continue
        candidate_window_rows += 1

        intersection_id = row["intersection_id"]
        current_truth = traffic.get((intersection_id, t))
        future_truth = traffic.get((
            intersection_id,
            time_key(t + FORECAST_HORIZON_SECONDS),
        ))
        if current_truth is None or future_truth is None:
            missing_horizon += 1
            continue

        # Future ties remain in the all-window regret evaluation with zero
        # queue-pressure loss. They are excluded only from binary flip metrics,
        # because the post-action signal phase cannot resolve a pre-action tie.
        future_action, future_gap = action_from_traffic(future_truth)
        future_tie = future_action is None
        future_ns, future_ew = queue_pressures(future_truth)
        zero_queue_tie = future_tie and math.isclose(
            future_ns, 0.0, abs_tol=1e-9
        ) and math.isclose(future_ew, 0.0, abs_tol=1e-9)
        if future_tie:
            future_ties += 1
            if zero_queue_tie:
                future_zero_queue_ties += 1
            else:
                future_nonzero_pressure_ties += 1

        predicted_probability = row.get("flip_probability", "")
        predicted_regret = row.get("expected_regret", "")
        if predicted_probability == "" or predicted_regret == "":
            missing_prediction_rows += 1
            continue

        predicted_probability = float(predicted_probability)
        predicted_regret = float(predicted_regret)
        if not 0.0 <= predicted_probability <= 1.0:
            raise ValueError(
                f"flip_probability outside [0,1] in {run_id}: {predicted_probability}"
            )
        belief_action = row["current_action"]
        actual_future_flip = (
            int(future_action != belief_action) if not future_tie else None
        )
        actual_future_regret = (
            future_gap if actual_future_flip else 0.0
        )

        predicted_queue_values = {}
        queue_values_complete = True
        for direction in DIRECTIONS:
            value = row.get(f"predicted_{direction}_queue", "")
            if value is None or value == "":
                predicted_queue_values[direction] = None
                queue_values_complete = False
            else:
                predicted_queue_values[direction] = float(value)
        if not queue_values_complete:
            missing_queue_forecast_rows += 1

        # Current-time oracle comparison diagnoses immediate observation value.
        current_action, current_gap = action_from_traffic(current_truth)
        if current_action is None:
            current_ties += 1
            current_mismatch = None
            current_gap_value = 0.0
        else:
            current_mismatch = belief_action != current_action
            current_gap_value = current_gap

        acquired = is_acquire(row.get("decision"))
        record = {
            "scenario": scenario,
            "strategy": strategy,
            "seed": seed,
            "time": t,
            "intersection_id": intersection_id,
            "acquired": acquired,
            "forced_refresh": str(row.get("forced_refresh", "")).lower() == "true",
            "belief_age": float(row.get("belief_age") or 0.0),
            "current_action": belief_action,
            "current_ground_truth_action": current_action or "",
            "current_action_mismatch": (
                int(current_mismatch) if current_mismatch is not None else None
            ),
            "current_pressure_gap": current_gap_value,
            "future_ground_truth_action": future_action or "",
            "future_pressure_gap": future_gap,
            "future_pressure_tie": future_tie,
            "future_zero_queue_tie": zero_queue_tie,
            "future_nonzero_pressure_tie": (
                future_tie and not zero_queue_tie
            ),
            "predicted_flip_probability": predicted_probability,
            "actual_future_flip": actual_future_flip,
            "predicted_expected_regret": predicted_regret,
            "actual_future_regret": actual_future_regret,
            "scenario_count": int(float(row.get("scenario_count") or 0)),
        }
        for direction in DIRECTIONS:
            record[f"predicted_{direction}_queue"] = predicted_queue_values[direction]
            record[f"actual_future_{direction}_queue"] = float(
                future_truth[f"{direction}_queue"]
            )
        records.append(record)

    if not records:
        raise ValueError(
            f"No candidate records in {run_id}; missing future traffic rows={missing_horizon}."
        )

    summary = summarize_records(records)
    summary.update({
        "scenario": scenario,
        "strategy": strategy,
        "seed": seed,
        "run_id": run_id,
        "zero_delay_assumption_for_current_correction": immediate_mode,
        "candidate_window_rows": candidate_window_rows,
        "missing_horizon_pairs": missing_horizon,
        "missing_prediction_rows": missing_prediction_rows,
        "current_pressure_ties_excluded": current_ties,
        "future_pressure_ties_excluded": future_ties,
        "future_zero_queue_ties": future_zero_queue_ties,
        "future_nonzero_pressure_ties": future_nonzero_pressure_ties,
        "missing_queue_forecast_rows": missing_queue_forecast_rows,
        "acquisition_rows": len(acquisition_rows),
        "decision_rows": len(decision_rows),
        "traffic_rows": len(traffic),
    })
    return records, summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any, digits: int = 4) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return f"{numeric:.{digits}f}" if math.isfinite(numeric) else "n/a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="high")
    parser.add_argument("--strategy", default="expected_regret")
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=list(range(7, 17)))
    parser.add_argument("--run-tag", default="v2")
    parser.add_argument("--budget", type=int, default=2)
    parser.add_argument("--queue-noise-std", type=float, default=0.0)
    parser.add_argument("--waiting-noise-std", type=float, default=0.0)
    parser.add_argument("--observation-delay-seconds", type=float, default=0.0)
    parser.add_argument("--topk-max-belief-age", type=float, default=10.0)
    parser.add_argument("--out-dir", default="results/processed")
    args = parser.parse_args()

    suffix = build_run_suffix(
        run_tag=args.run_tag,
        budget=args.budget,
        queue_noise_std=args.queue_noise_std,
        waiting_noise_std=args.waiting_noise_std,
        observation_delay_seconds=args.observation_delay_seconds,
        topk_max_belief_age=args.topk_max_belief_age,
    )

    all_records: list[dict[str, Any]] = []
    seed_summaries: list[dict[str, Any]] = []
    for seed in args.seeds:
        records, summary = analyze_run(
            args.scenario, args.strategy, seed, suffix
        )
        all_records.extend(records)
        seed_summaries.append(summary)

    overall = summarize_records(all_records)
    overall.update({
        "scenario": args.scenario,
        "strategy": args.strategy,
        "seed": "ALL",
        "run_id": f"{args.scenario}:{args.strategy}:{suffix}",
        "zero_delay_assumption_for_current_correction": all(
            row["zero_delay_assumption_for_current_correction"]
            for row in seed_summaries
        ),
        "missing_horizon_pairs": sum(
            int(row["missing_horizon_pairs"]) for row in seed_summaries
        ),
        "current_pressure_ties_excluded": sum(
            int(row["current_pressure_ties_excluded"]) for row in seed_summaries
        ),
        "candidate_window_rows": sum(
            int(row["candidate_window_rows"]) for row in seed_summaries
        ),
        "missing_prediction_rows": sum(
            int(row["missing_prediction_rows"]) for row in seed_summaries
        ),
        "future_pressure_ties_excluded": sum(
            int(row["future_pressure_ties_excluded"]) for row in seed_summaries
        ),
        "future_zero_queue_ties": sum(
            int(row["future_zero_queue_ties"]) for row in seed_summaries
        ),
        "future_nonzero_pressure_ties": sum(
            int(row["future_nonzero_pressure_ties"]) for row in seed_summaries
        ),
        "missing_queue_forecast_rows": sum(
            int(row["missing_queue_forecast_rows"]) for row in seed_summaries
        ),
        "acquisition_rows": sum(int(row["acquisition_rows"]) for row in seed_summaries),
        "decision_rows": sum(int(row["decision_rows"]) for row in seed_summaries),
        "traffic_rows": sum(int(row["traffic_rows"]) for row in seed_summaries),
    })

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    stem = f"{args.scenario}_{args.strategy}_{args.run_tag}_agecap{args.topk_max_belief_age:g}"
    summary_path = out_dir / f"{stem}_quality_summary.csv"
    records_path = out_dir / f"{stem}_quality_records.csv"
    calibration_path = out_dir / f"{stem}_calibration_bins.csv"
    intersection_path = out_dir / f"{stem}_intersection_summary.csv"
    directional_path = out_dir / f"{stem}_directional_forecast_summary.csv"
    flip_intersection_path = out_dir / f"{stem}_intersection_flip_summary.csv"

    write_csv(summary_path, seed_summaries + [overall])
    write_csv(records_path, all_records)

    intersection_rows = []
    for intersection_id in INTERSECTIONS:
        subset = [
            row for row in all_records
            if row["intersection_id"] == intersection_id
        ]
        if not subset:
            continue
        picked = [row for row in subset if row["acquired"]]
        skipped = [row for row in subset if not row["acquired"]]
        intersection_rows.append({
            "intersection_id": intersection_id,
            "records": len(subset),
            "acquisition_rate_pct": 100.0 * len(picked) / len(subset),
            "mean_belief_age_seconds": mean_or_nan([
                float(row["belief_age"]) for row in subset
            ]),
            "future_tie_rate_pct": 100.0 * sum(
                bool(row["future_pressure_tie"]) for row in subset
            ) / len(subset),
            "flip_evaluable_records": sum(
                row["actual_future_flip"] is not None for row in subset
            ),
            "mean_predicted_flip_probability": mean_or_nan([
                float(row["predicted_flip_probability"]) for row in subset
            ]),
            "actual_future_flip_rate": mean_or_nan([
                float(row["actual_future_flip"]) for row in subset
                if row["actual_future_flip"] is not None
            ]),
            "mean_predicted_expected_regret": mean_or_nan([
                float(row["predicted_expected_regret"]) for row in subset
            ]),
            "mean_actual_future_regret": mean_or_nan([
                float(row["actual_future_regret"]) for row in subset
            ]),
            "mean_realized_future_loss_selected": mean_or_nan([
                float(row["actual_future_regret"]) for row in picked
            ]),
            "mean_realized_future_loss_skipped": mean_or_nan([
                float(row["actual_future_regret"]) for row in skipped
            ]),
            "forced_refresh_acquisitions": sum(
                bool(row["forced_refresh"]) for row in picked
            ),
        })
    write_csv(intersection_path, intersection_rows)

    directional_rows = directional_forecast_summary(all_records)
    if directional_rows:
        write_csv(directional_path, directional_rows)

    intersection_flip_rows = intersection_flip_summary(all_records)
    write_csv(flip_intersection_path, intersection_flip_rows)

    calibration_rows = calibration_bins(all_records, "ALL")
    for seed in args.seeds:
        calibration_rows.extend(
            calibration_bins(
                [row for row in all_records if int(row["seed"]) == seed],
                str(seed),
            )
        )
    if calibration_rows:
        write_csv(calibration_path, calibration_rows)

    print("=" * 92)
    print("EXPECTED-REGRET FORECAST & DECISION-QUALITY DIAGNOSTICS")
    print("=" * 92)
    print(f"Scenario={args.scenario} | Seeds={args.seeds} | Folder suffix={suffix}")
    print(f"Forecast horizon={FORECAST_HORIZON_SECONDS:g}s")
    print(f"All-window records={len(all_records)}")
    print(
        f"Coverage: candidates={overall['candidate_window_rows']}, "
        f"flip-evaluable={overall['flip_evaluable_rows']}, "
        f"future ties={overall['future_tie_count']} "
        f"(zero-queue={overall['future_zero_queue_ties']}, "
        f"nonzero-equal-pressure={overall['future_nonzero_pressure_ties']}), "
        f"missing horizons={overall['missing_horizon_pairs']}, "
        f"missing regret predictions={overall['missing_prediction_rows']}, "
        f"missing directional forecasts={overall['missing_queue_forecast_rows']}"
    )
    print(
        "Selection attribution: "
        f"forced-selected={overall['forced_selected_count']} "
        f"(mean future loss={fmt(overall['forced_selected_future_loss_mean'])}), "
        f"score-ranked-selected={overall['ranked_selected_count']} "
        f"(mean future loss={fmt(overall['ranked_selected_future_loss_mean'])}), "
        f"ordinary-skipped={overall['ordinary_skipped_count']} "
        f"(mean future loss={fmt(overall['ordinary_skipped_future_loss_mean'])}), "
        f"forced-but-not-selected={overall['forced_but_not_selected_count']}"
    )
    print()
    print(
        f"{'seed':<7}{'n':>7}{'flip Brier':>13}{'Brier skill':>13}"
        f"{'AUC':>9}{'ER MAE':>11}{'ER corr':>10}"
        f"{'selected L':>13}{'skipped L':>12}{'lift':>9}"
    )
    for row in seed_summaries:
        print(
            f"{row['seed']:<7}{row['rows']:>7}"
            f"{fmt(row['brier_score']):>13}"
            f"{fmt(row['brier_skill_vs_climatology']):>13}"
            f"{fmt(row['roc_auc']):>9}"
            f"{fmt(row['expected_regret_mae']):>11}"
            f"{fmt(row['expected_regret_pearson_r']):>10}"
            f"{fmt(row['selected_actual_future_regret_mean']):>13}"
            f"{fmt(row['skipped_actual_future_regret_mean']):>12}"
            f"{fmt(row['selected_to_skipped_future_loss_lift']):>9}"
        )

    print("-" * 92)
    print("POOLED (descriptive; timestep observations are not independent)")
    print(f"Flip-evaluable rows             : {overall['flip_evaluable_rows']}")
    print(f"Predicted flip probability mean : {fmt(overall['predicted_flip_probability_mean'])} (non-ties only)")
    print(f"Observed 10s action-flip rate   : {fmt(overall['actual_future_flip_rate'])} (non-ties only)")
    print(f"Brier score / climatology      : {fmt(overall['brier_score'])} / {fmt(overall['brier_climatology'])}")
    print(f"Brier skill vs climatology     : {fmt(overall['brier_skill_vs_climatology'])}")
    print(f"ROC-AUC                        : {fmt(overall['roc_auc'])}")
    print(f"All-window predicted ER mean   : {fmt(overall['predicted_expected_regret_mean'])}")
    print(f"All-window realized ER mean    : {fmt(overall['actual_future_regret_mean'])}")
    print(f"All-window expected-regret MAE : {fmt(overall['expected_regret_mae'])}")
    print(f"All-window expected-regret r   : {fmt(overall['expected_regret_pearson_r'])}")
    print(f"Selected vs skipped future loss: {fmt(overall['selected_actual_future_regret_mean'])} / {fmt(overall['skipped_actual_future_regret_mean'])}")
    print(f"Selection future-loss lift      : {fmt(overall['selected_to_skipped_future_loss_lift'])}")
    print(f"Mean top-2 realized-loss capture: {fmt(overall['mean_top2_realized_loss_capture'])}")
    print()

    print("POOLED FLIP-PROBABILITY CALIBRATION BINS")
    print(f"{'bin':<14}{'n':>8}{'predicted':>14}{'observed':>14}")
    for row in calibration_rows:
        if row["seed"] == "ALL":
            print(
                f"{row['probability_bin']:<14}{row['count']:>8}"
                f"{fmt(row['mean_predicted_probability']):>14}"
                f"{fmt(row['observed_flip_rate']):>14}"
            )
    print()

    print("POINT FORECAST VS RESIDUAL-SAMPLER FLIP DISCRIMINATION")
    print(f"{'id':<6}{'flip n':>8}{'sampler AUC':>13}{'point AUC':>12}"
          f"{'point acc':>12}{'point flip %':>14}{'score corr':>12}")
    for row in intersection_flip_rows:
        print(
            f"{row['intersection_id']:<6}"
            f"{row['flip_evaluable_records']:>8}"
            f"{fmt(row['flip_roc_auc']):>13}"
            f"{fmt(row['point_margin_roc_auc']):>12}"
            f"{fmt(row['point_action_accuracy']):>12}"
            f"{fmt(row['point_action_flip_rate_pct']):>14.1f}"
            f"{fmt(row['point_margin_sampler_probability_corr']):>12}"
        )
    print()
    print("DIRECTIONAL QUEUE FORECAST ERRORS (all windows; point RF forecast vs actual t+10)")
    print(f"{'direction':<12}{'MAE':>10}{'RMSE':>10}{'bias':>10}")
    for direction in DIRECTIONS:
        print(
            f"{direction:<12}"
            f"{fmt(overall[f'{direction}_queue_mae']):>10}"
            f"{fmt(overall[f'{direction}_queue_rmse']):>10}"
            f"{fmt(overall[f'{direction}_queue_bias']):>10}"
        )
    print()
    print("INTERSECTION-LEVEL SUMMARY (acquisition and regret use all windows)")
    print(f"{'id':<6}{'n':>7}{'acq %':>9}{'tie %':>9}{'flip n':>8}"
          f"{'pred flip':>12}{'actual flip':>13}{'selected loss':>15}"
          f"{'skipped loss':>14}")
    for row in intersection_rows:
        print(
            f"{row['intersection_id']:<6}{row['records']:>7}"
            f"{fmt(row['acquisition_rate_pct'], 1):>9}"
            f"{fmt(row['future_tie_rate_pct'], 1):>9}"
            f"{row['flip_evaluable_records']:>8}"
            f"{fmt(row['mean_predicted_flip_probability']):>12}"
            f"{fmt(row['actual_future_flip_rate']):>13}"
            f"{fmt(row['mean_realized_future_loss_selected']):>15}"
            f"{fmt(row['mean_realized_future_loss_skipped']):>14}"
        )
    print()

    print("IMMEDIATE ACTION-MISMATCH DIAGNOSTIC")
    print(f"Pre-acquisition mismatch rate   : {fmt(overall['current_action_mismatch_rate_pre_acquisition'])}")
    print(f"Correction rate among acquisitions: {fmt(overall['selected_current_action_correction_rate'])}")
    print(f"Mismatch rate among skipped     : {fmt(overall['skipped_current_action_mismatch_rate'])}")
    print(f"Acquired mismatches correctable : {overall['selected_current_mismatches_correctable']}")
    print(f"Skipped mismatches uncorrected  : {overall['skipped_current_mismatches_not_corrected']}")
    if not overall["zero_delay_assumption_for_current_correction"]:
        print("WARNING: some runs used nonzero observation delay; immediate correction metric is not directly comparable.")
    print()
    print(f"Saved summary : {summary_path}")
    print(f"Saved records : {records_path}")
    print(f"Saved bins    : {calibration_path}")
    print(f"Saved intersections: {intersection_path}")
    print(f"Saved junction-direction forecast errors: {directional_path}")
    print(f"Saved junction flip/selection diagnostics: {flip_intersection_path}")
    if overall["queue_forecast_rows"] == 0:
        print("NOTE: existing decision.csv files predate directional forecast logging.")
        print("      New Expected-Regret runs will include predicted queue columns.")


if __name__ == "__main__":
    main()

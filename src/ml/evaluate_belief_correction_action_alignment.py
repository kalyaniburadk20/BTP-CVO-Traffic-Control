"""Evaluate controller action agreement using independent stale-belief predictions.

The network controller chooses NS_GREEN when north+south queue pressure is
higher, EW_GREEN when east+west pressure is higher, and uses signal phase for
ties. The stale-belief dataset intentionally excludes signal phase because
the traffic logger records it after signal execution. Therefore this evaluator
uses only validation rows with an unambiguous ground-truth pressure decision,
reports prediction coverage, and counts a predicted tie as non-decisive.

This is an offline decision-alignment metric. It does not measure closed-loop
traffic performance or replace a SUMO experiment. The frozen model is not
retrained, and the Hybrid-4 threshold is not changed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.train_belief_correction import DIRECTIONS, ML_DIR  # noqa: E402


DATASET_FILE = ML_DIR / "belief_correction_validation_dataset_seed04_06.csv"
MODEL_FILE = ML_DIR / "belief_correction_random_forest_v2.joblib"
METRICS_FILE = ML_DIR / "belief_correction_action_agreement_seed04_06_v2.csv"

EXPECTED_TRAINING_SEEDS = {1, 2, 3}
EXPECTED_VALIDATION_SEEDS = {4, 5, 6}
HYBRID_AGE_THRESHOLD_SECONDS = 4
TIE_TOLERANCE = 1e-9


def _pressure_margin(values: np.ndarray) -> np.ndarray:
    """Return NS pressure minus EW pressure for an Nx4 queue matrix."""
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError(f"Expected an Nx4 queue matrix, found {values.shape}.")
    north, south, east, west = values.T
    return (north + south) - (east + west)


def _action_sign(margin: np.ndarray) -> np.ndarray:
    """Encode NS as +1, EW as -1, and ties as 0."""
    sign = np.zeros(len(margin), dtype=np.int8)
    sign[margin > TIE_TOLERANCE] = 1
    sign[margin < -TIE_TOLERANCE] = -1
    return sign


def _metrics_for_group(
    subset: pd.DataFrame,
    group_type: str,
    group_value: str,
) -> list[dict[str, object]]:
    actual = subset[
        [f"target_{direction}_queue" for direction in DIRECTIONS]
    ].to_numpy(dtype=float)
    true_sign_all = _action_sign(_pressure_margin(actual))
    oracle_mask = true_sign_all != 0

    oracle_count = int(oracle_mask.sum())
    all_count = len(subset)
    oracle_tie_percent = (
        float((~oracle_mask).mean() * 100.0) if all_count else float("nan")
    )

    if oracle_count == 0:
        raise ValueError(
            f"No unambiguous ground-truth pressure decisions in {group_type}={group_value}."
        )

    rows: list[dict[str, object]] = []
    for policy in ("persistence", "random_forest", "hybrid_4"):
        predicted = subset[
            [f"pred_{policy}_{direction}" for direction in DIRECTIONS]
        ].to_numpy(dtype=float)
        predicted_sign = _action_sign(_pressure_margin(predicted))[oracle_mask]
        true_sign = true_sign_all[oracle_mask]

        decisive = predicted_sign != 0
        correct = predicted_sign == true_sign
        covered = int(decisive.sum())
        correct_count = int(correct.sum())

        ns_mask = true_sign == 1
        ew_mask = true_sign == -1
        ns_recall = (
            float((predicted_sign[ns_mask] == 1).mean())
            if ns_mask.any()
            else float("nan")
        )
        ew_recall = (
            float((predicted_sign[ew_mask] == -1).mean())
            if ew_mask.any()
            else float("nan")
        )
        balanced_accuracy = (
            float((ns_recall + ew_recall) / 2.0)
            if np.isfinite(ns_recall) and np.isfinite(ew_recall)
            else float("nan")
        )

        row: dict[str, object] = {
            "group_type": group_type,
            "group": group_value,
            "policy": policy,
            "samples_total": all_count,
            "oracle_decision_samples": oracle_count,
            "oracle_tie_percent_all_samples": oracle_tie_percent,
            "prediction_coverage_percent": (
                float(covered / oracle_count * 100.0)
            ),
            "action_accuracy_all_oracle_samples": (
                float(correct_count / oracle_count)
            ),
            "action_accuracy_when_decisive": (
                float(correct_count / covered) if covered else float("nan")
            ),
            "balanced_action_accuracy": balanced_accuracy,
            "north_south_recall": ns_recall,
            "east_west_recall": ew_recall,
            "predicted_tie_percent_oracle_samples": (
                float((~decisive).mean() * 100.0)
            ),
        }
        rows.append(row)

    return rows


def main() -> None:
    if METRICS_FILE.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing action metrics: {METRICS_FILE}"
        )
    if not DATASET_FILE.is_file():
        raise FileNotFoundError(
            f"Independent validation dataset not found: {DATASET_FILE}"
        )
    if not MODEL_FILE.is_file():
        raise FileNotFoundError(f"Frozen model not found: {MODEL_FILE}")

    artifact = joblib.load(MODEL_FILE)
    training_seeds = {
        int(seed) for seed in artifact.get("training_seeds", [])
    }
    if training_seeds != EXPECTED_TRAINING_SEEDS:
        raise ValueError(
            "Expected the frozen model trained on seeds 1-3; "
            f"found {sorted(training_seeds)}."
        )

    frame = pd.read_csv(DATASET_FILE)
    if frame.empty:
        raise ValueError("Independent validation dataset is empty.")
    validation_seeds = {int(seed) for seed in frame["seed"].unique()}
    if validation_seeds != EXPECTED_VALIDATION_SEEDS:
        raise ValueError(
            f"Expected validation seeds 4-6; found {sorted(validation_seeds)}."
        )
    if frame.duplicated(["run_id", "intersection_id", "time"]).any():
        raise ValueError("Duplicate validation samples detected.")

    features = list(artifact["features"])
    required = features + [
        "seed",
        "scenario",
        "intersection_id",
        "observation_age",
    ] + [f"target_{direction}_queue" for direction in DIRECTIONS]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Validation dataset missing required columns: {missing}")
    if frame[required].isna().any().any():
        raise ValueError("Validation dataset contains missing feature/target values.")

    forest = np.maximum(
        np.asarray(artifact["model"].predict(frame[features]), dtype=float),
        0.0,
    )
    expected_shape = (len(frame), len(DIRECTIONS))
    if forest.shape != expected_shape or not np.isfinite(forest).all():
        raise ValueError(
            f"Frozen model returned invalid predictions: {forest.shape}; "
            f"expected {expected_shape}."
        )

    persistence = frame[
        [f"observed_{direction}_queue" for direction in DIRECTIONS]
    ].to_numpy(dtype=float)
    ages = frame["observation_age"].to_numpy(dtype=float)
    hybrid = np.where(
        (ages >= HYBRID_AGE_THRESHOLD_SECONDS)[:, None],
        forest,
        persistence,
    )

    evaluated = frame.copy()
    for index, direction in enumerate(DIRECTIONS):
        evaluated[f"pred_persistence_{direction}"] = persistence[:, index]
        evaluated[f"pred_random_forest_{direction}"] = forest[:, index]
        evaluated[f"pred_hybrid_4_{direction}"] = hybrid[:, index]

    groups: list[tuple[str, str, pd.DataFrame]] = [
        ("overall", "all", evaluated)
    ]
    for column, group_type in (
        ("seed", "validation_seed"),
        ("scenario", "scenario"),
        ("intersection_id", "intersection"),
        ("observation_age", "observation_age"),
    ):
        for value, subset in evaluated.groupby(column, sort=True):
            groups.append((group_type, str(value), subset))

    rows: list[dict[str, object]] = []
    for group_type, group_value, subset in groups:
        rows.extend(_metrics_for_group(subset, group_type, group_value))

    metrics = pd.DataFrame(rows)
    ML_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_FILE, index=False)

    display_columns = [
        "group",
        "policy",
        "samples_total",
        "oracle_decision_samples",
        "oracle_tie_percent_all_samples",
        "prediction_coverage_percent",
        "action_accuracy_all_oracle_samples",
        "action_accuracy_when_decisive",
        "balanced_action_accuracy",
    ]

    print("=" * 72)
    print("INDEPENDENT CONTROLLER-ACTION ALIGNMENT")
    print("=" * 72)
    print("Frozen model training seeds:", sorted(training_seeds))
    print("Unseen validation seeds:", sorted(validation_seeds))
    print("Hybrid threshold:", HYBRID_AGE_THRESHOLD_SECONDS, "seconds")
    print("Ground-truth tie rows are excluded from action accuracy.")
    print("Predicted ties count as non-decisive and reduce coverage.")
    print("No model retraining or threshold tuning was performed.")

    overall = metrics.loc[metrics["group_type"] == "overall"]
    print("\nOVERALL ACTION-ALIGNMENT RESULTS")
    print(
        overall[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    by_seed = metrics.loc[metrics["group_type"] == "validation_seed"]
    print("\nACTION ALIGNMENT BY UNSEEN SEED")
    print(
        by_seed.sort_values(["group", "policy"])[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved action-alignment metrics:", METRICS_FILE)
    print(
        "These are offline decision-alignment metrics, not closed-loop "
        "traffic-performance results."
    )
    print("Original models, datasets, logs, and live controller were not modified.")


if __name__ == "__main__":
    main()

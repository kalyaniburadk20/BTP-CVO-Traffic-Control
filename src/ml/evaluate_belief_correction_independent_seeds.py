"""Evaluate the frozen seed-1..3 model on independent SUMO seeds 4..6.

Primary comparison:
- persistence baseline
- frozen Random Forest trained on the original seed-1..3 dataset
- preselected Hybrid 4 (persistence below age 4, Random Forest at/above age 4)

The independent validation dataset must be built from run folders for seeds
4, 5, and 6. This script does not retrain the model, tune the threshold, or
modify existing models, datasets, raw logs, or live controller code.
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

from src.ml.train_belief_correction import (  # noqa: E402
    DIRECTIONS,
    ML_DIR,
    calculate_metrics,
)


DATASET_FILE = ML_DIR / "belief_correction_validation_dataset_seed04_06.csv"
MODEL_FILE = ML_DIR / "belief_correction_random_forest_v2.joblib"
METRICS_FILE = ML_DIR / "belief_correction_independent_seed_validation_metrics_v2.csv"

EXPECTED_SEEDS = {4, 5, 6}
HYBRID_AGE_THRESHOLD_SECONDS = 4
POLICIES = ("persistence", "random_forest", "hybrid_4")


def _add_predictions(frame: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Add persistence, frozen-RF, and preselected Hybrid-4 predictions."""
    features = list(artifact["features"])
    targets = list(artifact["targets"])
    required = set(features + targets + [
        "seed",
        "run_id",
        "scenario",
        "intersection_id",
        "observation_age",
    ])
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Validation dataset is missing columns: {missing}")

    if len(targets) != len(DIRECTIONS):
        raise ValueError(f"Expected four model targets, found {targets}.")

    model = artifact["model"]
    forest = np.maximum(
        np.asarray(model.predict(frame[features]), dtype=float),
        0.0,
    )
    persistence = frame[
        [f"observed_{direction}_queue" for direction in DIRECTIONS]
    ].to_numpy(dtype=float)
    if forest.shape != (len(frame), len(DIRECTIONS)):
        raise ValueError(
            f"Model returned shape {forest.shape}; "
            f"expected {(len(frame), len(DIRECTIONS))}."
        )
    if not np.isfinite(forest).all() or not np.isfinite(persistence).all():
        raise ValueError("Predictions contain non-finite values.")

    age = frame["observation_age"].to_numpy(dtype=float)
    hybrid = np.where(
        (age >= HYBRID_AGE_THRESHOLD_SECONDS)[:, None],
        forest,
        persistence,
    )

    output = frame.copy()
    for index, direction in enumerate(DIRECTIONS):
        output[f"pred_persistence_{direction}"] = persistence[:, index]
        output[f"pred_random_forest_{direction}"] = forest[:, index]
        output[f"pred_hybrid_4_{direction}"] = hybrid[:, index]
    return output


def _group_metrics(
    frame: pd.DataFrame,
    group_type: str,
    group_value: str,
) -> list[dict[str, object]]:
    """Calculate the three fixed-policy metrics for one evaluation group."""
    actual = np.concatenate(
        [
            frame[f"target_{direction}_queue"].to_numpy(dtype=float)
            for direction in DIRECTIONS
        ]
    )
    rows: list[dict[str, object]] = []

    for policy in POLICIES:
        predicted = np.concatenate(
            [
                frame[f"pred_{policy}_{direction}"].to_numpy(dtype=float)
                for direction in DIRECTIONS
            ]
        )
        row: dict[str, object] = {
            "group_type": group_type,
            "group": group_value,
            "policy": policy,
        }
        row.update(calculate_metrics(actual, predicted))
        rows.append(row)

    return rows


def main() -> None:
    if METRICS_FILE.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing validation metrics: {METRICS_FILE}"
        )
    if not DATASET_FILE.is_file():
        raise FileNotFoundError(
            f"Independent validation dataset not found: {DATASET_FILE}"
        )
    if not MODEL_FILE.is_file():
        raise FileNotFoundError(
            f"Frozen training model not found: {MODEL_FILE}"
        )

    artifact = joblib.load(MODEL_FILE)
    training_seeds = set(int(seed) for seed in artifact.get("training_seeds", []))
    if training_seeds != {1, 2, 3}:
        raise ValueError(
            "Expected the frozen model trained on seeds 1, 2, and 3; "
            f"artifact reports {sorted(training_seeds)}."
        )

    frame = pd.read_csv(DATASET_FILE)
    if frame.empty:
        raise ValueError("Independent validation dataset is empty.")
    found_seeds = set(int(seed) for seed in frame["seed"].unique())
    if found_seeds != EXPECTED_SEEDS:
        raise ValueError(
            f"Expected only validation seeds {sorted(EXPECTED_SEEDS)}, "
            f"found {sorted(found_seeds)}."
        )
    if frame["run_id"].nunique() != 45:
        raise ValueError(
            f"Expected 45 independent validation run IDs, found "
            f"{frame['run_id'].nunique()}."
        )
    if frame.duplicated(["run_id", "intersection_id", "time"]).any():
        raise ValueError("Duplicate validation samples detected.")
    if frame.isna().any().any():
        raise ValueError("Validation dataset contains missing values.")

    evaluated = _add_predictions(frame, artifact)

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
        rows.extend(_group_metrics(subset, group_type, group_value))

    metrics = pd.DataFrame(rows)
    ML_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_FILE, index=False)

    display_columns = [
        "policy",
        "samples",
        "zero_target_percent",
        "mae",
        "rmse",
        "nonzero_target_mae",
        "positive_precision",
        "positive_recall",
        "positive_f1",
    ]

    print("=" * 72)
    print("INDEPENDENT STALE-BELIEF MODEL VALIDATION")
    print("=" * 72)
    print("Frozen model training seeds:", sorted(training_seeds))
    print("Unseen validation seeds:", sorted(found_seeds))
    print("Validation run IDs:", frame["run_id"].nunique())
    print("Validation dataset rows:", len(frame))
    print("Model retrained:", False)
    print("Hybrid threshold changed:", False)

    overall = metrics.loc[metrics["group_type"] == "overall"]
    print("\nOVERALL INDEPENDENT VALIDATION RESULTS")
    print(
        overall[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    seed_results = metrics.loc[metrics["group_type"] == "validation_seed"]
    print("\nRESULTS BY UNSEEN SEED")
    print(
        seed_results.sort_values(["group", "policy"])[
            ["group"] + display_columns
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved independent validation metrics:", METRICS_FILE)
    print(
        "The model was trained only on seeds 1-3 and evaluated without retraining "
        "or threshold tuning on seeds 4-6."
    )
    print("No original model, dataset, raw log, or live controller was modified.")


if __name__ == "__main__":
    main()

"""Train and evaluate a model for correcting stale traffic beliefs.

Evaluation uses leave-one-seed-out folds. Each dataset row is predicted exactly
once by a model that was not trained on that simulation seed.

Baselines:
- Zero: predict no queue in every direction.
- Persistence: retain the last actually observed queue.
- Linear trend: extrapolate the last observed queue-change rate to the current
  simulation time.
- Random Forest: learn the current queue from stale observations and context.

The acquisition strategy label is intentionally not used as a feature. The
model should estimate traffic state, not learn which acquisition policy
generated a sample.

The final artifact is retrained on all three seeds only after out-of-fold
metrics have been computed. This script does not modify existing models,
datasets, raw experiment logs, or the live controller.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = PROJECT_ROOT / "results" / "processed" / "ml"

DATASET_FILE = ML_DIR / "belief_correction_dataset_v2.csv"
MODEL_FILE = ML_DIR / "belief_correction_random_forest_v2.joblib"
METRICS_FILE = ML_DIR / "belief_correction_rf_metrics_v2.csv"

DIRECTIONS = ["north", "south", "east", "west"]

NUMERIC_FEATURES = (
    [f"observed_{d}_queue" for d in DIRECTIONS]
    + [f"observed_{d}_waiting" for d in DIRECTIONS]
    + ["observed_vehicle_count"]
    + [f"queue_change_{d}_per_second" for d in DIRECTIONS]
    + [f"waiting_change_{d}_per_second" for d in DIRECTIONS]
    + [
        "observation_age",
        "previous_observation_interval",
        "has_previous_observation",
    ]
)

CATEGORICAL_FEATURES = ["scenario", "intersection_id"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGETS = [f"target_{d}_queue" for d in DIRECTIONS]
SEEDS = [1, 2, 3]

MODEL_PARAMETERS = {
    "n_estimators": 100,
    "max_depth": 16,
    "min_samples_leaf": 5,
    "random_state": 42,
    "n_jobs": -1,
}


def build_model() -> Pipeline:
    """Build the multi-output Random Forest pipeline."""
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    regressor = RandomForestRegressor(**MODEL_PARAMETERS)
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("regressor", regressor),
        ]
    )


def predict_baselines(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Produce non-ML reference predictions from available observations."""
    persistence_columns = [
        f"observed_{d}_queue" for d in DIRECTIONS
    ]
    persistence = frame[persistence_columns].to_numpy(dtype=float)

    age = frame["observation_age"].to_numpy(dtype=float).reshape(-1, 1)
    rates = frame[
        [f"queue_change_{d}_per_second" for d in DIRECTIONS]
    ].to_numpy(dtype=float)

    trend = np.maximum(persistence + rates * age, 0.0)
    zero = np.zeros_like(persistence)

    return {
        "zero": zero,
        "persistence": persistence,
        "linear_trend": trend,
    }


def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    """Calculate regression and nonzero-queue detection metrics."""
    actual = np.asarray(actual, dtype=float).reshape(-1)
    predicted = np.maximum(
        np.asarray(predicted, dtype=float).reshape(-1),
        0.0,
    )

    if actual.size == 0 or actual.shape != predicted.shape:
        raise ValueError("Actual and predicted arrays must be nonempty and aligned.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metrics received non-finite values.")

    nonzero = actual > 0.0
    predicted_nonzero = predicted >= 0.5

    nonzero_mae = (
        mean_absolute_error(actual[nonzero], predicted[nonzero])
        if nonzero.any()
        else float("nan")
    )

    return {
        "samples": int(actual.size),
        "zero_target_percent": float((~nonzero).mean() * 100.0),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "nonzero_target_mae": float(nonzero_mae),
        "positive_precision": float(
            precision_score(nonzero, predicted_nonzero, zero_division=0)
        ),
        "positive_recall": float(
            recall_score(nonzero, predicted_nonzero, zero_division=0)
        ),
        "positive_f1": float(
            f1_score(nonzero, predicted_nonzero, zero_division=0)
        ),
    }


def validate_dataset(frame: pd.DataFrame) -> None:
    required = (
        FEATURES
        + TARGETS
        + ["run_id", "seed", "scenario", "strategy", "intersection_id", "time"]
    )
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Dataset is empty.")
    if frame[required].isna().any().any():
        raise ValueError("Dataset contains missing values in required columns.")
    if set(frame["seed"].unique()) != set(SEEDS):
        raise ValueError(
            f"Expected exactly seeds {SEEDS}, found {sorted(frame['seed'].unique())}"
        )
    if not set(frame["observation_age"].unique()).issubset(set(range(1, 10))):
        raise ValueError("Unexpected observation ages; expected integer ages 1 through 9.")


def add_fold_predictions(
    test: pd.DataFrame,
    predictions: dict[str, np.ndarray],
) -> pd.DataFrame:
    result_columns = [
        "run_id",
        "seed",
        "scenario",
        "intersection_id",
        "time",
    ] + TARGETS
    result = test[result_columns].copy().reset_index(drop=True)

    for method, values in predictions.items():
        values = np.maximum(np.asarray(values, dtype=float), 0.0)
        if values.shape != (len(result), len(DIRECTIONS)):
            raise ValueError(
                f"{method} produced shape {values.shape}; "
                f"expected {(len(result), len(DIRECTIONS))}."
            )
        for index, direction in enumerate(DIRECTIONS):
            result[f"pred_{method}_{direction}"] = values[:, index]

    return result


def build_metrics(oof: pd.DataFrame) -> pd.DataFrame:
    methods = ["zero", "persistence", "linear_trend", "random_forest"]
    groups: list[tuple[str, str, pd.DataFrame]] = [
        ("overall", "all", oof),
    ]

    for scenario, subset in oof.groupby("scenario", sort=True):
        groups.append(("scenario", str(scenario), subset))

    for intersection, subset in oof.groupby("intersection_id", sort=True):
        groups.append(("intersection", str(intersection), subset))

    rows: list[dict[str, Any]] = []
    for group_type, group_value, subset in groups:
        for method in methods:
            actual = np.concatenate(
                [
                    subset[f"target_{d}_queue"].to_numpy(dtype=float)
                    for d in DIRECTIONS
                ]
            )
            predicted = np.concatenate(
                [
                    subset[f"pred_{method}_{d}"].to_numpy(dtype=float)
                    for d in DIRECTIONS
                ]
            )
            row: dict[str, Any] = {
                "group_type": group_type,
                "group": group_value,
                "model": method,
            }
            row.update(calculate_metrics(actual, predicted))
            rows.append(row)

    for scenario, scenario_subset in oof.groupby("scenario", sort=True):
        for direction in DIRECTIONS:
            actual = scenario_subset[
                f"target_{direction}_queue"
            ].to_numpy(dtype=float)
            for method in methods:
                predicted = scenario_subset[
                    f"pred_{method}_{direction}"
                ].to_numpy(dtype=float)
                row = {
                    "group_type": "scenario_direction",
                    "group": f"{scenario}_{direction}",
                    "model": method,
                }
                row.update(calculate_metrics(actual, predicted))
                rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    for output_path in (MODEL_FILE, METRICS_FILE):
        if output_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing output: {output_path}"
            )
    if not DATASET_FILE.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATASET_FILE}")

    frame = pd.read_csv(DATASET_FILE)
    validate_dataset(frame)

    oof_frames: list[pd.DataFrame] = []

    print("=" * 72)
    print("STALE-BELIEF CORRECTION: LEAVE-ONE-SEED-OUT EVALUATION")
    print("=" * 72)
    print(f"Dataset rows: {len(frame)}")
    print(f"Numeric features: {len(NUMERIC_FEATURES)}")
    print(f"Categorical context features: {len(CATEGORICAL_FEATURES)}")
    print(f"Targets: {len(TARGETS)}")
    print("Acquisition strategy is metadata, not a model feature.")
    print()

    for held_out_seed in SEEDS:
        train = frame.loc[frame["seed"] != held_out_seed].copy()
        test = frame.loc[frame["seed"] == held_out_seed].copy()

        train_runs = set(train["run_id"].unique())
        test_runs = set(test["run_id"].unique())
        if train_runs.intersection(test_runs):
            raise RuntimeError(
                f"Run leakage detected in held-out seed {held_out_seed}."
            )
        if train.empty or test.empty:
            raise RuntimeError(
                f"Empty train/test split for held-out seed {held_out_seed}."
            )

        model = build_model()
        model.fit(train[FEATURES], train[TARGETS])

        rf_predictions = np.maximum(
            model.predict(test[FEATURES]),
            0.0,
        )
        predictions = predict_baselines(test)
        predictions["random_forest"] = rf_predictions

        oof_frames.append(add_fold_predictions(test, predictions))

        print(
            f"Held-out seed {held_out_seed}: "
            f"train={len(train):,} rows / {len(train_runs)} runs; "
            f"test={len(test):,} rows / {len(test_runs)} runs"
        )

    oof = pd.concat(oof_frames, ignore_index=True)
    if len(oof) != len(frame):
        raise RuntimeError(
            f"Out-of-fold predictions cover {len(oof)} rows; expected {len(frame)}."
        )
    if oof.duplicated(["run_id", "intersection_id", "time"]).any():
        raise RuntimeError("Duplicate out-of-fold predictions detected.")

    metrics = build_metrics(oof)

    # Train the final reusable artifact only after out-of-fold evaluation.
    final_model = build_model()
    final_model.fit(frame[FEATURES], frame[TARGETS])

    artifact = {
        "model": final_model,
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "targets": TARGETS,
        "training_seeds": SEEDS,
        "dataset": DATASET_FILE.name,
        "prediction_task": "current_queue_from_stale_observations",
        "model_parameters": MODEL_PARAMETERS,
        "excluded_feature": "strategy (kept as metadata to reduce policy-specific learning)",
        "evaluation": "leave-one-seed-out out-of-fold predictions",
    }

    ML_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_FILE, index=False)
    joblib.dump(artifact, MODEL_FILE)

    overall = metrics.loc[metrics["group_type"] == "overall"].copy()
    print("\nOVERALL OUT-OF-FOLD RESULTS (all four directions pooled)")
    print(overall[
        [
            "model",
            "samples",
            "zero_target_percent",
            "mae",
            "rmse",
            "nonzero_target_mae",
            "positive_precision",
            "positive_recall",
            "positive_f1",
        ]
    ].to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print("\nSaved model:", MODEL_FILE)
    print("Saved metrics:", METRICS_FILE)
    print("Evaluation predictions cover every dataset row exactly once.")
    print("Existing models, datasets, raw logs, and live controller were not modified.")


if __name__ == "__main__":
    main()

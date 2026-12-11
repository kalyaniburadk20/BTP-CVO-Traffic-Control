"""Evaluate stale-belief correction performance by observation age.

This repeats the same leave-one-seed-out protocol and model configuration used
by train_belief_correction.py. It creates age-wise out-of-fold metrics only;
it does not overwrite the trained model, the original metrics, datasets, logs,
or the live controller.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from train_belief_correction import (
    DATASET_FILE,
    DIRECTIONS,
    FEATURES,
    ML_DIR,
    SEEDS,
    TARGETS,
    build_model,
    calculate_metrics,
    predict_baselines,
    validate_dataset,
)


METRICS_FILE = ML_DIR / "belief_correction_age_metrics_v2.csv"
METHODS = ["zero", "persistence", "linear_trend", "random_forest"]
AGES = list(range(1, 10))


def build_age_metrics(oof: pd.DataFrame) -> pd.DataFrame:
    """Calculate pooled four-direction metrics separately for each age."""
    rows: list[dict[str, object]] = []

    for age in AGES:
        subset = oof.loc[oof["observation_age"] == age]
        if subset.empty:
            raise ValueError(f"No out-of-fold samples found for observation age {age}.")

        actual = np.concatenate(
            [
                subset[f"target_{direction}_queue"].to_numpy(dtype=float)
                for direction in DIRECTIONS
            ]
        )

        for method in METHODS:
            predicted = np.concatenate(
                [
                    subset[f"pred_{method}_{direction}"].to_numpy(dtype=float)
                    for direction in DIRECTIONS
                ]
            )
            row: dict[str, object] = {
                "group_type": "observation_age",
                "observation_age": age,
                "model": method,
            }
            row.update(calculate_metrics(actual, predicted))
            rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    if METRICS_FILE.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {METRICS_FILE}"
        )
    if not DATASET_FILE.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATASET_FILE}")

    frame = pd.read_csv(DATASET_FILE)
    validate_dataset(frame)

    oof_frames: list[pd.DataFrame] = []

    print("=" * 72)
    print("STALE-BELIEF CORRECTION: OBSERVATION-AGE EVALUATION")
    print("=" * 72)
    print(f"Dataset rows: {len(frame):,}")
    print("Evaluation: leave-one-seed-out out-of-fold predictions")
    print("Age groups: 1 through 9 seconds")
    print("Metrics are pooled across all four queue directions.")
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

        predictions = predict_baselines(test)
        predictions["random_forest"] = np.maximum(
            model.predict(test[FEATURES]),
            0.0,
        )

        result_columns = [
            "run_id",
            "seed",
            "scenario",
            "intersection_id",
            "time",
            "observation_age",
        ] + TARGETS
        result = test[result_columns].copy().reset_index(drop=True)

        for method, values in predictions.items():
            values = np.maximum(np.asarray(values, dtype=float), 0.0)
            expected_shape = (len(result), len(DIRECTIONS))
            if values.shape != expected_shape:
                raise ValueError(
                    f"{method} produced shape {values.shape}; "
                    f"expected {expected_shape}."
                )
            for index, direction in enumerate(DIRECTIONS):
                result[f"pred_{method}_{direction}"] = values[:, index]

        oof_frames.append(result)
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
    if set(oof["observation_age"].unique()) != set(AGES):
        raise RuntimeError("Out-of-fold data does not contain all age groups 1 through 9.")

    metrics = build_age_metrics(oof)
    ML_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_FILE, index=False)

    comparison = metrics.loc[
        metrics["model"].isin(["persistence", "random_forest"]),
        [
            "observation_age",
            "model",
            "samples",
            "zero_target_percent",
            "mae",
            "rmse",
            "nonzero_target_mae",
            "positive_precision",
            "positive_recall",
            "positive_f1",
        ],
    ]
    print("\nAGE-WISE OUT-OF-FOLD RESULTS")
    print(
        comparison.sort_values(["observation_age", "model"]).to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    print("\nSaved age-wise metrics:", METRICS_FILE)
    print("Every dataset row was evaluated exactly once.")
    print("No model, dataset, raw log, original metric file, or live controller was modified.")


if __name__ == "__main__":
    main()

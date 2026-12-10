"""Compare persistence/Random-Forest hybrids across stale-belief age thresholds.

For threshold T, the hybrid uses persistence when observation_age < T and
Random Forest when observation_age >= T. Thresholds 1..10 cover RF-at-all-ages
through persistence-at-all-ages for the dataset's age range 1..9.

Predictions use the same leave-one-seed-out protocol as the stale-belief model
evaluation. Threshold results are exploratory: choosing the best threshold on
these out-of-fold results is model selection, so the selected threshold needs
independent validation before deployment.

This script does not modify models, datasets, original metrics, raw logs,
or the live controller.
"""

from __future__ import annotations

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


METRICS_FILE = ML_DIR / "belief_correction_hybrid_threshold_metrics_v2.csv"
THRESHOLDS = list(range(1, 11))


def evaluate_thresholds(oof: pd.DataFrame) -> pd.DataFrame:
    """Calculate pooled four-direction metrics by group and hybrid threshold."""
    groups: list[tuple[str, str, pd.DataFrame]] = [("overall", "all", oof)]

    for scenario, subset in oof.groupby("scenario", sort=True):
        groups.append(("scenario", str(scenario), subset))

    for intersection, subset in oof.groupby("intersection_id", sort=True):
        groups.append(("intersection", str(intersection), subset))

    rows: list[dict[str, object]] = []
    for group_type, group_value, subset in groups:
        persistence = np.column_stack(
            [
                subset[f"pred_persistence_{direction}"].to_numpy(dtype=float)
                for direction in DIRECTIONS
            ]
        )
        random_forest = np.column_stack(
            [
                subset[f"pred_random_forest_{direction}"].to_numpy(dtype=float)
                for direction in DIRECTIONS
            ]
        )
        actual = np.concatenate(
            [
                subset[f"target_{direction}_queue"].to_numpy(dtype=float)
                for direction in DIRECTIONS
            ]
        )

        for method, prediction in (
            ("persistence", persistence),
            ("random_forest", random_forest),
        ):
            row: dict[str, object] = {
                "group_type": group_type,
                "group": group_value,
                "policy": method,
                "age_threshold_seconds": np.nan,
            }
            row.update(calculate_metrics(actual, prediction.T.reshape(-1)))
            rows.append(row)

        ages = subset["observation_age"].to_numpy(dtype=int)
        for threshold in THRESHOLDS:
            use_random_forest = ages >= threshold
            hybrid = np.where(
                use_random_forest[:, None],
                random_forest,
                persistence,
            )
            row = {
                "group_type": group_type,
                "group": group_value,
                "policy": f"hybrid_{threshold}",
                "age_threshold_seconds": threshold,
            }
            row.update(calculate_metrics(actual, hybrid.T.reshape(-1)))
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
    print("STALE-BELIEF CORRECTION: HYBRID AGE-THRESHOLD EVALUATION")
    print("=" * 72)
    print(f"Dataset rows: {len(frame):,}")
    print("Evaluation: leave-one-seed-out out-of-fold predictions")
    print("Policy: persistence below threshold; Random Forest at/above threshold")
    print("Thresholds: 1 through 10 seconds")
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
    if set(oof["observation_age"].unique()) != set(range(1, 10)):
        raise RuntimeError("Out-of-fold data does not contain all ages 1 through 9.")

    metrics = evaluate_thresholds(oof)
    ML_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_FILE, index=False)

    overall = metrics.loc[metrics["group_type"] == "overall"].copy()
    display_columns = [
        "policy",
        "age_threshold_seconds",
        "samples",
        "mae",
        "rmse",
        "nonzero_target_mae",
        "positive_precision",
        "positive_recall",
        "positive_f1",
    ]
    print("\nOVERALL OUT-OF-FOLD POLICY COMPARISON")
    print(
        overall[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    print("\nSaved hybrid threshold metrics:", METRICS_FILE)
    print("Every dataset row was evaluated exactly once per policy.")
    print("Threshold selection is exploratory and requires independent validation.")
    print("No model, dataset, original metric file, raw log, or live controller was modified.")


if __name__ == "__main__":
    main()

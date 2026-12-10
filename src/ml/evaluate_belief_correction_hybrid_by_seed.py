"""Evaluate hybrid stale-belief policies separately on each held-out seed.

This repeats the existing leave-one-seed-out evaluation and reports metrics
for each outer test seed. It is a consistency check, not a fully independent
test of a threshold selected from the same three seeds. Independent validation
requires new simulation seeds not used during threshold selection.

The script does not modify models, datasets, existing metric files, raw logs,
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


METRICS_FILE = ML_DIR / "belief_correction_hybrid_seed_metrics_v2.csv"
THRESHOLDS = list(range(1, 11))


def metrics_for_group(subset: pd.DataFrame) -> list[dict[str, object]]:
    """Return baseline and hybrid metrics for one held-out seed."""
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

    rows: list[dict[str, object]] = []
    for policy, prediction in (
        ("persistence", persistence),
        ("random_forest", random_forest),
    ):
        row: dict[str, object] = {"policy": policy, "age_threshold_seconds": np.nan}
        row.update(calculate_metrics(actual, prediction.T.reshape(-1)))
        rows.append(row)

    ages = subset["observation_age"].to_numpy(dtype=int)
    for threshold in THRESHOLDS:
        hybrid = np.where(
            (ages >= threshold)[:, None],
            random_forest,
            persistence,
        )
        row = {
            "policy": f"hybrid_{threshold}",
            "age_threshold_seconds": threshold,
        }
        row.update(calculate_metrics(actual, hybrid.T.reshape(-1)))
        rows.append(row)

    return rows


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
    print("STALE-BELIEF CORRECTION: HELD-OUT-SEED HYBRID EVALUATION")
    print("=" * 72)
    print(f"Dataset rows: {len(frame):,}")
    print("Evaluation: leave-one-seed-out out-of-fold predictions")
    print("Reporting: separate results for each held-out seed")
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
    if set(oof["seed"].unique()) != set(SEEDS):
        raise RuntimeError("Out-of-fold results do not contain all expected seeds.")

    rows: list[dict[str, object]] = []
    for seed, subset in oof.groupby("seed", sort=True):
        for metrics in metrics_for_group(subset):
            rows.append(
                {
                    "group_type": "held_out_seed",
                    "group": int(seed),
                    **metrics,
                }
            )

    metrics = pd.DataFrame(rows)
    ML_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_FILE, index=False)

    selected = metrics.loc[
        metrics["policy"].isin(
            ["persistence", "random_forest", "hybrid_2", "hybrid_4", "hybrid_7"]
        ),
        [
            "group",
            "policy",
            "samples",
            "mae",
            "rmse",
            "nonzero_target_mae",
            "positive_precision",
            "positive_recall",
            "positive_f1",
        ],
    ]
    print("\nHELD-OUT-SEED RESULTS")
    print(
        selected.sort_values(["group", "policy"]).to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    print("\nSaved seed-wise metrics:", METRICS_FILE)
    print("Every dataset row was evaluated exactly once.")
    print(
        "These seed-wise results are a consistency check; "
        "new simulation seeds are required for independent threshold validation."
    )
    print("No model, dataset, existing metric file, raw log, or live controller was modified.")


if __name__ == "__main__":
    main()

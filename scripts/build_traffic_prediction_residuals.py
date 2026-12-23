"""Build empirical residual vectors for stochastic traffic queue scenarios.

The temporal Random Forest is trained on seeds 1 and 2. This script uses seed
3 only to estimate out-of-sample prediction residuals. The output is consumed
by ResidualBootstrapScenarioSampler.

Run from the repository root:
    python scripts/build_traffic_prediction_residuals.py

The script refuses to overwrite an existing output file.
"""
from __future__ import annotations

import csv
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_DIR = PROJECT_ROOT / "results" / "processed" / "ml"
DATASET_PATH = ML_DIR / "traffic_prediction_dataset_temporal_v2.csv"
MODEL_PATH = ML_DIR / "traffic_prediction_temporal_rf.joblib"
OUTPUT_PATH = ML_DIR / "traffic_prediction_residuals_seed3_by_strategy.csv"
CALIBRATION_SEED = 3
DIRECTIONS = ("north", "south", "east", "west")


def main() -> None:
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing residual file: {OUTPUT_PATH}"
        )
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(DATASET_PATH)
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    artifact = joblib.load(MODEL_PATH)
    if not {"model", "features", "targets"}.issubset(artifact):
        raise ValueError("Temporal model artifact is missing required metadata.")
    training_seeds = set(artifact.get("training_seeds", []))
    if CALIBRATION_SEED in training_seeds:
        raise ValueError(
            "Calibration seed overlaps training data; use an independent seed."
        )

    data = pd.read_csv(DATASET_PATH)
    if "seed" not in data.columns:
        raise ValueError("Temporal dataset is missing the seed column.")
    calibration = data.loc[data["seed"] == CALIBRATION_SEED].copy()
    if calibration.empty:
        raise ValueError(f"No rows found for calibration seed {CALIBRATION_SEED}.")

    features = list(artifact["features"])
    targets = list(artifact["targets"])
    required = features + targets + [
        "run_id", "scenario", "intersection_id", "seed", "strategy"
    ]
    missing = sorted(set(required) - set(calibration.columns))
    if missing:
        raise ValueError(f"Calibration dataset is missing columns: {missing}")

    predictions = np.asarray(
        artifact["model"].predict(calibration[features]), dtype=float
    )
    actual = calibration[targets].to_numpy(dtype=float)
    if predictions.shape != actual.shape:
        raise ValueError(
            f"Prediction shape {predictions.shape} does not match targets {actual.shape}."
        )
    if not np.isfinite(predictions).all() or not np.isfinite(actual).all():
        raise ValueError("Calibration predictions or targets contain non-finite values.")

    target_indices = {}
    for direction in DIRECTIONS:
        name = f"target_{direction}_queue"
        if name not in targets:
            raise ValueError(f"Model targets do not contain {name}.")
        target_indices[direction] = targets.index(name)

    rows = []
    for position, (_, source) in enumerate(calibration.iterrows()):
        row = {
            "run_id": source["run_id"],
            "scenario": source["scenario"],
            "intersection_id": source["intersection_id"],
            "seed": int(source["seed"]),
            "strategy": str(source["strategy"]),
        }
        for direction, target_index in target_indices.items():
            row[f"residual_{direction}_queue"] = (
                float(actual[position, target_index])
                - float(predictions[position, target_index])
            )
        rows.append(row)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_id", "scenario", "intersection_id", "seed", "strategy",
        *[f"residual_{direction}_queue" for direction in DIRECTIONS],
    ]
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("TRAFFIC PREDICTION RESIDUAL CALIBRATION COMPLETE")
    print(f"Calibration seed: {CALIBRATION_SEED}")
    print(f"Rows written: {len(rows)}")
    print(f"Residual file: {OUTPUT_PATH}")
    print(
        "Seed 3 is used only for residual calibration. Keep final evaluation "
        "seeds separate from model training and calibration."
    )


if __name__ == "__main__":
    main()

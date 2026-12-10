"""Smoke-test the real stale-belief model artifact against validation samples.

This verifies that the saved joblib pipeline loads, that features rebuilt from
actual-observation history match the independent validation dataset, and that
the component returns a valid TrafficState without refreshing observation age.

The validation dataset is used only to reconstruct the last actual observations
for this smoke test. No model is retrained and no files are overwritten.
"""

from __future__ import annotations

from pathlib import Path

import sys

import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.belief_corrector import (
    DEFAULT_MODEL_PATH,
    StaleBeliefCorrector,
)
from src.perception.traffic_state import TrafficState


ML_DIR = DEFAULT_MODEL_PATH.parent
VALIDATION_DATASET = (
    ML_DIR / "belief_correction_validation_dataset_seed04_06.csv"
)
DIRECTIONS = ("north", "south", "east", "west")


def make_state(
    row: pd.Series,
    *,
    previous: bool = False,
) -> TrafficState:
    """Reconstruct a TrafficState from stored actual-observation features."""
    interval = float(row["previous_observation_interval"])
    safe_interval = max(interval, 1.0)

    queues: dict[str, float] = {}
    waiting: dict[str, float] = {}

    for direction in DIRECTIONS:
        observed_queue = float(row[f"observed_{direction}_queue"])
        observed_waiting = float(row[f"observed_{direction}_waiting"])

        if previous:
            queue_rate = float(row[f"queue_change_{direction}_per_second"])
            waiting_rate = float(row[f"waiting_change_{direction}_per_second"])
            queues[direction] = max(
                observed_queue - queue_rate * safe_interval,
                0.0,
            )
            waiting[direction] = max(
                observed_waiting - waiting_rate * safe_interval,
                0.0,
            )
        else:
            queues[direction] = observed_queue
            waiting[direction] = observed_waiting

    return TrafficState(
        north_queue=queues["north"],
        south_queue=queues["south"],
        east_queue=queues["east"],
        west_queue=queues["west"],
        north_waiting=waiting["north"],
        south_waiting=waiting["south"],
        east_waiting=waiting["east"],
        west_waiting=waiting["west"],
        current_phase=0,  # Phase is deliberately excluded from this ML dataset.
        vehicle_count=float(row["observed_vehicle_count"]),
    )


def run_sample(row: pd.Series, artifact: dict, label: str) -> None:
    """Recreate actual-observation history and compare rebuilt model features."""
    corrector = StaleBeliefCorrector(artifact=artifact)
    intersection_id = str(row["intersection_id"])
    last_time = float(row["last_observation_time"])
    current_time = float(row["time"])
    has_previous = int(row["has_previous_observation"]) == 1

    if has_previous:
        interval = float(row["previous_observation_interval"])
        if interval <= 0.0:
            raise AssertionError("Previous-observation flag set with nonpositive interval.")
        previous_state = make_state(row, previous=True)
        corrector.record_observation(
            intersection_id,
            previous_state,
            last_time - interval,
        )

    last_state = make_state(row)
    corrector.record_observation(intersection_id, last_state, last_time)

    rebuilt = corrector.build_features(
        intersection_id,
        str(row["scenario"]),
        current_time,
    )
    if rebuilt is None:
        raise AssertionError("Corrector unexpectedly declined a supported validation age.")

    for feature in artifact["features"]:
        expected = row[feature]
        actual = rebuilt[feature]
        if isinstance(expected, (int, float, np.integer, np.floating)):
            if not np.isclose(float(actual), float(expected), rtol=1e-6, atol=1e-6):
                raise AssertionError(
                    f"{label}: feature mismatch for {feature}: "
                    f"rebuilt={actual!r}, dataset={expected!r}"
                )
        elif str(actual) != str(expected):
            raise AssertionError(
                f"{label}: feature mismatch for {feature}: "
                f"rebuilt={actual!r}, dataset={expected!r}"
            )

    predicted_state = corrector.predict_state(
        intersection_id,
        str(row["scenario"]),
        current_time,
    )
    if predicted_state is None:
        raise AssertionError("Corrector returned no state for supported age.")

    predicted_queues = [
        float(getattr(predicted_state, f"{direction}_queue"))
        for direction in DIRECTIONS
    ]
    if not np.isfinite(predicted_queues).all() or any(
        queue < 0.0 for queue in predicted_queues
    ):
        raise AssertionError(f"{label}: invalid predicted queues {predicted_queues}")

    expected_age = current_time - last_time
    actual_age = corrector.get_observation_age(intersection_id, current_time)
    if not np.isclose(actual_age, expected_age):
        raise AssertionError(
            f"{label}: prediction changed observation age: "
            f"expected={expected_age}, actual={actual_age}"
        )

    print(
        f"{label}: PASS | run={row['run_id']} | {intersection_id} | "
        f"age={expected_age:.0f}s | previous_actual={int(has_previous)} | "
        f"predicted_queues={predicted_queues}"
    )


def main() -> None:
    if not DEFAULT_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Frozen model artifact not found: {DEFAULT_MODEL_PATH}")
    if not VALIDATION_DATASET.is_file():
        raise FileNotFoundError(
            f"Independent validation dataset not found: {VALIDATION_DATASET}"
        )

    artifact = joblib.load(DEFAULT_MODEL_PATH)
    frame = pd.read_csv(VALIDATION_DATASET)

    required_seeds = {4, 5, 6}
    found_seeds = {int(seed) for seed in frame["seed"].unique()}
    if found_seeds != required_seeds:
        raise ValueError(
            f"Expected independent validation seeds {sorted(required_seeds)}, "
            f"found {sorted(found_seeds)}."
        )

    with_history = frame.loc[
        (frame["has_previous_observation"] == 1)
        & frame["observation_age"].between(1, 9)
    ]
    without_history = frame.loc[
        (frame["has_previous_observation"] == 0)
        & frame["observation_age"].between(1, 9)
    ]
    if with_history.empty or without_history.empty:
        raise ValueError(
            "Validation dataset must contain samples both with and without "
            "a previous actual observation."
        )

    print("=" * 72)
    print("REAL ARTIFACT STALE-BELIEF CORRECTOR SMOKE TEST")
    print("=" * 72)
    print("Model:", DEFAULT_MODEL_PATH)
    print("Validation dataset rows:", len(frame))
    print("Model training seeds:", artifact.get("training_seeds"))
    print("Validation seeds:", sorted(found_seeds))
    print()

    run_sample(without_history.iloc[0], artifact, "First actual observation only")
    run_sample(with_history.iloc[0], artifact, "Two actual observations")

    print()
    print("SMOKE TEST PASSED")
    print("Rebuilt features match the independent validation dataset.")
    print("The real model produced finite, nonnegative queue predictions.")
    print("Prediction did not refresh the actual-observation timestamp.")
    print("No models, datasets, logs, or live controller files were modified.")


if __name__ == "__main__":
    main()

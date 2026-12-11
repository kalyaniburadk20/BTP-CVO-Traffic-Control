"""Smoke-test real stale-belief inference across the validation domain.

Checks one independent validation sample for every combination of:
- 3 traffic scenarios
- 5 intersections
- 9 supported observation ages

Where possible, each representative sample uses two actual observations so
queue-change features are reconstructed and checked. Also checks at least one
sample with only a single actual observation.

No model is retrained and no files are overwritten.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.belief_corrector import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    StaleBeliefCorrector,
)
from src.perception.traffic_state import TrafficState  # noqa: E402


ML_DIR = DEFAULT_MODEL_PATH.parent
VALIDATION_DATASET = ML_DIR / "belief_correction_validation_dataset_seed04_06.csv"
DIRECTIONS = ("north", "south", "east", "west")
SCENARIOS = ("low", "medium", "high")
INTERSECTIONS = ("J1", "J2", "J3", "J4", "J5")
AGES = tuple(range(1, 10))
EXPECTED_VALIDATION_SEEDS = {4, 5, 6}


def make_state(row: pd.Series, *, previous: bool = False) -> TrafficState:
    """Reconstruct an actual TrafficState from validation features."""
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
        current_phase=0,  # Signal phase is intentionally absent from this dataset.
        vehicle_count=float(row["observed_vehicle_count"]),
    )


def check_sample(row: pd.Series, artifact: dict) -> dict[str, object]:
    """Rebuild features, run the real model and verify timestamp preservation."""
    corrector = StaleBeliefCorrector(artifact=artifact)
    intersection_id = str(row["intersection_id"])
    last_time = float(row["last_observation_time"])
    current_time = float(row["time"])
    has_previous = int(row["has_previous_observation"]) == 1

    if has_previous:
        interval = float(row["previous_observation_interval"])
        if interval <= 0.0:
            raise AssertionError("Previous-observation flag set with nonpositive interval.")
        corrector.record_observation(
            intersection_id,
            make_state(row, previous=True),
            last_time - interval,
        )

    corrector.record_observation(
        intersection_id,
        make_state(row),
        last_time,
    )

    rebuilt = corrector.build_features(
        intersection_id,
        str(row["scenario"]),
        current_time,
    )
    if rebuilt is None:
        raise AssertionError(
            f"Corrector declined supported age {row['observation_age']}."
        )

    for feature in artifact["features"]:
        expected = row[feature]
        actual = rebuilt[feature]
        if isinstance(expected, (int, float, np.integer, np.floating)):
            if not np.isclose(float(actual), float(expected), rtol=1e-6, atol=1e-6):
                raise AssertionError(
                    f"{row['scenario']}/{intersection_id}/age{row['observation_age']}: "
                    f"feature {feature} mismatch: rebuilt={actual!r}, "
                    f"dataset={expected!r}"
                )
        elif str(actual) != str(expected):
            raise AssertionError(
                f"{row['scenario']}/{intersection_id}/age{row['observation_age']}: "
                f"feature {feature} mismatch: rebuilt={actual!r}, "
                f"dataset={expected!r}"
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
        raise AssertionError(f"Invalid predicted queues: {predicted_queues}")

    expected_age = current_time - last_time
    actual_age = corrector.get_observation_age(intersection_id, current_time)
    if not np.isclose(actual_age, expected_age):
        raise AssertionError(
            f"Prediction changed observation age: expected={expected_age}, "
            f"actual={actual_age}"
        )

    return {
        "scenario": str(row["scenario"]),
        "intersection_id": intersection_id,
        "observation_age": int(row["observation_age"]),
        "has_previous_observation": has_previous,
        "seed": int(row["seed"]),
        "run_id": str(row["run_id"]),
        "predicted_queues": predicted_queues,
    }


def select_representative_samples(frame: pd.DataFrame) -> pd.DataFrame:
    """Select one row for all 135 scenario/intersection/age combinations."""
    samples: list[pd.Series] = []

    for scenario in SCENARIOS:
        for intersection in INTERSECTIONS:
            for age in AGES:
                subset = frame.loc[
                    (frame["scenario"] == scenario)
                    & (frame["intersection_id"] == intersection)
                    & (frame["observation_age"] == age)
                ]
                if subset.empty:
                    raise ValueError(
                        f"No validation sample for {scenario}/{intersection}/age{age}."
                    )

                with_history = subset.loc[
                    subset["has_previous_observation"] == 1
                ]
                if not with_history.empty:
                    selected = with_history.sort_values(
                        ["seed", "run_id", "time"]
                    ).iloc[0]
                else:
                    selected = subset.sort_values(
                        ["seed", "run_id", "time"]
                    ).iloc[0]
                samples.append(selected)

    return pd.DataFrame(samples).reset_index(drop=True)


def main() -> None:
    if not DEFAULT_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Frozen model artifact not found: {DEFAULT_MODEL_PATH}")
    if not VALIDATION_DATASET.is_file():
        raise FileNotFoundError(
            f"Independent validation dataset not found: {VALIDATION_DATASET}"
        )

    artifact = joblib.load(DEFAULT_MODEL_PATH)
    frame = pd.read_csv(VALIDATION_DATASET)

    found_seeds = {int(seed) for seed in frame["seed"].unique()}
    if found_seeds != EXPECTED_VALIDATION_SEEDS:
        raise ValueError(
            f"Expected validation seeds {sorted(EXPECTED_VALIDATION_SEEDS)}, "
            f"found {sorted(found_seeds)}."
        )
    if set(int(seed) for seed in artifact.get("training_seeds", [])) != {1, 2, 3}:
        raise ValueError("Expected the frozen model trained on seeds 1, 2, and 3.")

    samples = select_representative_samples(frame)
    results = [
        check_sample(row, artifact)
        for _, row in samples.iterrows()
    ]
    results_frame = pd.DataFrame(results)

    no_history = frame.loc[frame["has_previous_observation"] == 0]
    if no_history.empty:
        raise ValueError("No validation samples without previous-observation history.")
    first_only_result = check_sample(
        no_history.sort_values(["seed", "run_id", "time"]).iloc[0],
        artifact,
    )

    expected_combinations = len(SCENARIOS) * len(INTERSECTIONS) * len(AGES)
    if len(results_frame) != expected_combinations:
        raise AssertionError(
            f"Checked {len(results_frame)} combinations; expected {expected_combinations}."
        )
    if results_frame.duplicated(
        ["scenario", "intersection_id", "observation_age"]
    ).any():
        raise AssertionError("Representative validation combinations contain duplicates.")

    print("=" * 72)
    print("REAL ARTIFACT STALE-BELIEF CORRECTOR: DOMAIN SMOKE TEST")
    print("=" * 72)
    print("Model training seeds:", artifact.get("training_seeds"))
    print("Unseen validation seeds:", sorted(found_seeds))
    print("Independent validation rows:", len(frame))
    print("Scenario/intersection/age combinations checked:", len(results_frame))
    print("  Scenarios:", len(SCENARIOS))
    print("  Intersections:", len(INTERSECTIONS))
    print("  Observation ages:", len(AGES))
    print(
        "Samples with previous actual observation:",
        int(results_frame["has_previous_observation"].sum()),
    )
    print(
        "Samples without previous actual observation:",
        int((~results_frame["has_previous_observation"]).sum()),
    )
    print("Separate first-observation-only check: PASS")
    print(
        "First-only sample:",
        f"{first_only_result['scenario']}/{first_only_result['intersection_id']}",
        f"age={first_only_result['observation_age']}s",
    )
    print()
    print("RESULTS BY OBSERVATION AGE")
    print(
        results_frame.groupby("observation_age").size().rename("checks").to_string()
    )
    print()
    print("DOMAIN SMOKE TEST PASSED")
    print("All rebuilt model features matched the independent validation dataset.")
    print("The real model returned finite, nonnegative queues in all 135 combinations.")
    print("Prediction never refreshed the actual-observation timestamp.")
    print("No models, datasets, raw logs, or live controller files were modified.")


if __name__ == "__main__":
    main()

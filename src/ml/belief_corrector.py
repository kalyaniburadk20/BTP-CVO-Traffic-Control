"""Predict current traffic queues from the latest actual observations.

Predictions returned by this component are estimates, not observations.
Calling predict_state never changes observation history or belief timestamps.
Only record_observation may advance the actual-observation history.

The component supports the model's validated observation ages 1..9 seconds.
At age zero, without history, or outside that range it returns None so the
caller can fall back to the actual stored belief and preserve forced-refresh
behavior. Waiting times, signal phase, and vehicle count remain from the last
actual observation; only the four directional queues are predicted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / "results"
    / "processed"
    / "ml"
    / "belief_correction_random_forest_v2.joblib"
)

DIRECTIONS = ("north", "south", "east", "west")
SUPPORTED_AGES = range(1, 10)

NUMERIC_FEATURES = (
    [f"observed_{direction}_queue" for direction in DIRECTIONS]
    + [f"observed_{direction}_waiting" for direction in DIRECTIONS]
    + ["observed_vehicle_count"]
    + [f"queue_change_{direction}_per_second" for direction in DIRECTIONS]
    + [f"waiting_change_{direction}_per_second" for direction in DIRECTIONS]
    + [
        "observation_age",
        "previous_observation_interval",
        "has_previous_observation",
    ]
)
EXPECTED_FEATURES = NUMERIC_FEATURES + ["scenario", "intersection_id"]
EXPECTED_TARGETS = [f"target_{direction}_queue" for direction in DIRECTIONS]
EXPECTED_TRAINING_SEEDS = {1, 2, 3}


@dataclass(frozen=True)
class _ObservationSnapshot:
    """Immutable scalar copy of one actual SUMO observation."""

    timestamp: float
    queues: Mapping[str, float]
    waiting: Mapping[str, float]
    vehicle_count: float
    current_phase: int


class StaleBeliefCorrector:
    """Frozen Random-Forest queue estimator with actual-observation history."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        artifact: dict[str, Any] | None = None,
    ) -> None:
        if artifact is None:
            path = Path(model_path)
            if not path.is_file():
                raise FileNotFoundError(f"Belief-correction model not found: {path}")
            artifact = joblib.load(path)

        required_keys = {"model", "features", "targets", "training_seeds"}
        missing = required_keys - set(artifact)
        if missing:
            raise ValueError(
                f"Belief-correction artifact missing keys: {sorted(missing)}"
            )

        training_seeds = {int(seed) for seed in artifact["training_seeds"]}
        if training_seeds != EXPECTED_TRAINING_SEEDS:
            raise ValueError(
                "Expected the frozen model trained on seeds 1, 2, and 3; "
                f"artifact reports {sorted(training_seeds)}."
            )

        features = list(artifact["features"])
        targets = list(artifact["targets"])
        if features != EXPECTED_FEATURES:
            raise ValueError(
                "Belief-correction model feature order/schema does not match "
                "the validated dataset builder."
            )
        if targets != EXPECTED_TARGETS:
            raise ValueError(
                f"Unexpected belief-correction targets: {targets}."
            )

        self._model = artifact["model"]
        self._features = features
        self._history: dict[
            str,
            tuple[_ObservationSnapshot | None, _ObservationSnapshot],
        ] = {}

    @staticmethod
    def _snapshot(state: Any, timestamp: float) -> _ObservationSnapshot:
        """Copy fields needed by the model from an actual TrafficState."""
        numeric_time = float(timestamp)
        if not np.isfinite(numeric_time):
            raise ValueError("Observation timestamp must be finite.")

        queues = {
            direction: float(getattr(state, f"{direction}_queue"))
            for direction in DIRECTIONS
        }
        waiting = {
            direction: float(getattr(state, f"{direction}_waiting"))
            for direction in DIRECTIONS
        }
        vehicle_count = float(state.vehicle_count)
        current_phase = int(state.current_phase)

        values = list(queues.values()) + list(waiting.values()) + [vehicle_count]
        if not np.isfinite(values).all():
            raise ValueError("Actual observation contains non-finite traffic values.")
        if any(value < 0 for value in queues.values()):
            raise ValueError("Actual queue lengths cannot be negative.")
        if any(value < 0 for value in waiting.values()) or vehicle_count < 0:
            raise ValueError("Waiting times and vehicle count cannot be negative.")

        return _ObservationSnapshot(
            timestamp=numeric_time,
            queues=queues,
            waiting=waiting,
            vehicle_count=vehicle_count,
            current_phase=current_phase,
        )

    def record_observation(
        self,
        intersection_id: str,
        state: Any,
        timestamp: float,
    ) -> None:
        """Record a newly acquired actual observation; never call for predictions."""
        if not intersection_id:
            raise ValueError("intersection_id must be nonempty.")

        current = self._snapshot(state, timestamp)
        previous_pair = self._history.get(intersection_id)

        if previous_pair is None:
            self._history[intersection_id] = (None, current)
            return

        _, last = previous_pair
        if current.timestamp <= last.timestamp:
            raise ValueError(
                f"Actual observations for {intersection_id} must have "
                "strictly increasing timestamps."
            )

        self._history[intersection_id] = (last, current)

    def has_observation(self, intersection_id: str) -> bool:
        """Return whether at least one actual observation is recorded."""
        return intersection_id in self._history

    def get_observation_age(
        self,
        intersection_id: str,
        current_time: float,
    ) -> float | None:
        """Return age from the most recent actual observation."""
        history = self._history.get(intersection_id)
        if history is None:
            return None
        _, last = history
        return float(current_time) - last.timestamp

    def build_features(
        self,
        intersection_id: str,
        scenario: str,
        current_time: float,
    ) -> dict[str, Any] | None:
        """Build the exact training feature row from actual-observation history."""
        if scenario not in {"low", "medium", "high"}:
            raise ValueError(f"Unknown traffic scenario: {scenario}")

        history = self._history.get(intersection_id)
        if history is None:
            return None

        previous, last = history
        age = float(current_time) - last.timestamp

        # The model was trained only on integer ages 1..9. Do not extrapolate.
        rounded_age = round(age)
        if (
            rounded_age not in SUPPORTED_AGES
            or not np.isclose(age, rounded_age, atol=1e-6)
        ):
            return None

        has_previous = previous is not None
        interval = (
            last.timestamp - previous.timestamp
            if previous is not None
            else 0.0
        )
        safe_interval = max(interval, 1.0)

        features: dict[str, Any] = {
            "observed_vehicle_count": last.vehicle_count,
            "observation_age": float(age),
            "previous_observation_interval": float(interval),
            "has_previous_observation": int(has_previous),
            "scenario": scenario,
            "intersection_id": intersection_id,
        }

        for direction in DIRECTIONS:
            features[f"observed_{direction}_queue"] = last.queues[direction]
            features[f"observed_{direction}_waiting"] = last.waiting[direction]

            if previous is None:
                queue_rate = 0.0
                waiting_rate = 0.0
            else:
                queue_rate = (
                    last.queues[direction] - previous.queues[direction]
                ) / safe_interval
                waiting_rate = (
                    last.waiting[direction] - previous.waiting[direction]
                ) / safe_interval

            features[f"queue_change_{direction}_per_second"] = queue_rate
            features[f"waiting_change_{direction}_per_second"] = waiting_rate

        missing = [name for name in self._features if name not in features]
        if missing:
            raise RuntimeError(f"Feature builder did not produce: {missing}")
        return features

    def predict_queue_values(
        self,
        intersection_id: str,
        scenario: str,
        current_time: float,
    ) -> dict[str, float] | None:
        """Predict four queues without changing stored actual observations."""
        features = self.build_features(intersection_id, scenario, current_time)
        if features is None:
            return None

        frame = pd.DataFrame([features], columns=self._features)
        if frame.isna().any().any():
            raise ValueError("Constructed belief-correction features contain missing values.")

        predictions = np.asarray(self._model.predict(frame), dtype=float)
        if predictions.shape != (1, len(DIRECTIONS)):
            raise ValueError(
                f"Belief-correction model returned shape {predictions.shape}; "
                f"expected {(1, len(DIRECTIONS))}."
            )
        if not np.isfinite(predictions).all():
            raise ValueError("Belief-correction model returned non-finite predictions.")

        predictions = np.maximum(predictions[0], 0.0)
        return {
            direction: float(predictions[index])
            for index, direction in enumerate(DIRECTIONS)
        }

    def predict_state(
        self,
        intersection_id: str,
        scenario: str,
        current_time: float,
    ) -> Any | None:
        """Return a predicted TrafficState, or None outside validated ages.

        The returned state uses predicted queues and carries forward the latest
        actual waiting times, current signal phase, and vehicle count. The caller
        must keep the original Belief and last_observation_time unchanged.
        """
        predictions = self.predict_queue_values(
            intersection_id=intersection_id,
            scenario=scenario,
            current_time=current_time,
        )
        if predictions is None:
            return None

        history = self._history[intersection_id]
        _, last = history

        from src.perception.traffic_state import TrafficState

        return TrafficState(
            north_queue=predictions["north"],
            south_queue=predictions["south"],
            east_queue=predictions["east"],
            west_queue=predictions["west"],
            north_waiting=last.waiting["north"],
            south_waiting=last.waiting["south"],
            east_waiting=last.waiting["east"],
            west_waiting=last.waiting["west"],
            current_phase=last.current_phase,
            vehicle_count=last.vehicle_count,
        )

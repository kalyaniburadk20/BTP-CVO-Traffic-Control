"""Construct feature rows for the 10-second temporal queue model."""
from __future__ import annotations

from math import isfinite
from typing import Any


DIRECTIONS = ("north", "south", "east", "west")


class TemporalObservationHistory:
    """Keep the latest two acquired observations for each intersection."""

    def __init__(self):
        self._latest = {}
        self._previous = {}

    def record_observation(self, intersection_id: str, state: Any, timestamp: float) -> None:
        if not intersection_id:
            raise ValueError("intersection_id must be non-empty.")
        timestamp = float(timestamp)
        if not isfinite(timestamp):
            raise ValueError("Observation timestamp must be finite.")
        previous = self._latest.get(intersection_id)
        if previous is not None and timestamp <= previous[1]:
            raise ValueError("Observation timestamps must increase.")
        self._previous[intersection_id] = previous
        self._latest[intersection_id] = (state, timestamp)

    @staticmethod
    def _value(state: Any, name: str) -> float:
        value = getattr(state, name, None)
        if value is None:
            raise ValueError(f"Traffic state is missing {name}.")
        value = float(value)
        if not isfinite(value):
            raise ValueError(f"Traffic state field {name} is non-finite.")
        return value

    def build_features(
        self,
        belief: Any,
        current_time: float,
        scenario: str,
        intersection_id: str,
        reference_strategy: str = "cvo",
    ) -> dict[str, Any]:
        """Build the exact input columns expected by the saved temporal model.

        The model was trained on the original strategy categories. For the
        new expected-regret strategy, reference_strategy defaults to "cvo" as
        the closest existing adaptive-observation category; treat this as a
        modeling assumption to validate, not a new training label.
        """
        if belief is None or belief.state is None:
            raise ValueError("belief must contain a traffic state.")
        if not scenario or not intersection_id or not reference_strategy:
            raise ValueError("scenario, intersection_id, and reference_strategy are required.")

        state = belief.state
        current_time = float(current_time)
        last_time = float(belief.last_observation_time)
        age = current_time - last_time
        if not isfinite(age) or age < 0:
            raise ValueError("current_time cannot precede the last observation.")

        latest = self._latest.get(intersection_id)
        previous = self._previous.get(intersection_id)
        if latest is not None and abs(latest[1] - last_time) > 1e-6:
            raise ValueError("Belief timestamp does not match observation history.")

        previous_state = previous[0] if previous is not None else None
        previous_time = previous[1] if previous is not None else None
        interval = (last_time - previous_time) if previous_time is not None else 0.0
        if previous_state is not None and interval <= 0:
            raise ValueError("Previous observation interval must be positive.")

        features = {
            "observed_signal_phase": self._value(state, "current_phase"),
            "observed_vehicle_count": self._value(state, "vehicle_count"),
            "observation_age": age,
            "previous_observation_interval": interval,
            "has_previous_observation": int(previous_state is not None),
            "scenario": scenario,
            "strategy": reference_strategy,
            "intersection_id": intersection_id,
        }

        for direction in DIRECTIONS:
            current_queue = self._value(state, f"{direction}_queue")
            current_waiting = self._value(state, f"{direction}_waiting")
            if previous_state is None:
                queue_delta = 0.0
                waiting_delta = 0.0
            else:
                queue_delta = (
                    current_queue - self._value(previous_state, f"{direction}_queue")
                ) / interval
                waiting_delta = (
                    current_waiting - self._value(previous_state, f"{direction}_waiting")
                ) / interval

            features[f"observed_{direction}_queue"] = current_queue
            features[f"observed_{direction}_waiting"] = current_waiting
            features[f"queue_change_{direction}_per_second"] = queue_delta
            features[f"waiting_change_{direction}_per_second"] = waiting_delta

        return features

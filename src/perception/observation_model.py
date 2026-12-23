"""Deterministic sensor-noise model for SUMO traffic observations.

Noise is keyed by run seed, intersection, measurement time, and field so
paired strategies receive the same perturbation for the same observation
coordinate even when their acquisition counts differ.
"""
from __future__ import annotations

import hashlib
import random
from copy import copy
from math import isfinite
from typing import Any


DIRECTIONS = ("north", "south", "east", "west")


class SensorObservationModel:
    def __init__(
        self,
        seed: int = 0,
        queue_noise_std: float = 0.0,
        waiting_noise_std: float = 0.0,
    ) -> None:
        self.seed = int(seed)
        self.queue_noise_std = float(queue_noise_std)
        self.waiting_noise_std = float(waiting_noise_std)

        for name, value in (
            ("queue_noise_std", self.queue_noise_std),
            ("waiting_noise_std", self.waiting_noise_std),
        ):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")

    def _noise(self, intersection_id: str, timestamp: float, field: str, std: float) -> float:
        if std == 0:
            return 0.0
        key = (
            f"{self.seed}|{intersection_id}|{float(timestamp):.6f}|{field}"
        ).encode("utf-8")
        digest = hashlib.sha256(key).digest()
        local_seed = int.from_bytes(digest[:8], byteorder="big", signed=False)
        return random.Random(local_seed).gauss(0.0, std)

    def apply(
        self,
        true_state: Any,
        intersection_id: str,
        timestamp: float,
    ) -> Any:
        """Return a noisy copy; never mutate the SUMO ground-truth state."""
        if true_state is None:
            raise ValueError("true_state cannot be None.")
        if not intersection_id:
            raise ValueError("intersection_id must be non-empty.")
        timestamp = float(timestamp)
        if not isfinite(timestamp):
            raise ValueError("timestamp must be finite.")

        observed = copy(true_state)
        for direction in DIRECTIONS:
            queue_field = f"{direction}_queue"
            waiting_field = f"{direction}_waiting"

            queue = float(getattr(true_state, queue_field))
            waiting = float(getattr(true_state, waiting_field))
            if not isfinite(queue) or queue < 0:
                raise ValueError(f"{queue_field} must be finite and non-negative.")
            if not isfinite(waiting) or waiting < 0:
                raise ValueError(f"{waiting_field} must be finite and non-negative.")

            queue_noise = self._noise(
                intersection_id, timestamp, queue_field, self.queue_noise_std
            )
            waiting_noise = self._noise(
                intersection_id, timestamp, waiting_field, self.waiting_noise_std
            )
            setattr(observed, queue_field, max(0, int(round(queue + queue_noise))))
            setattr(observed, waiting_field, max(0.0, waiting + waiting_noise))

        return observed

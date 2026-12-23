"""Empirical residual bootstrap for future directional queue scenarios.

The sampler takes a point forecast and four-direction residual vectors
produced by scripts/build_traffic_prediction_residuals.py. Whole residual
vectors are sampled together to preserve cross-direction error patterns.
"""
from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Any

DIRECTIONS = ("north", "south", "east", "west")


class ResidualBootstrapScenarioSampler:
    """Sample non-negative integer queue vectors from empirical residuals."""

    def __init__(
        self,
        residual_rows: Sequence[Mapping[str, Any]],
        random_seed: int = 0,
    ) -> None:
        if not residual_rows:
            raise ValueError("At least one residual vector is required.")
        self._residuals = []
        for index, row in enumerate(residual_rows):
            vector = []
            for direction in DIRECTIONS:
                key = f"residual_{direction}_queue"
                value = row.get(key, row.get(direction))
                if value is None:
                    raise ValueError(f"Residual row {index} is missing {key}.")
                numeric = float(value)
                if not isfinite(numeric):
                    raise ValueError(f"Residual row {index} has non-finite {key}.")
                vector.append(numeric)
            self._residuals.append(tuple(vector))
        self._rng = random.Random(random_seed)

    @classmethod
    def from_csv(
        cls,
        csv_path: str,
        scenario: str,
        intersection_id: str,
        random_seed: int = 0,
        strategy: str | None = None,
    ) -> "ResidualBootstrapScenarioSampler":
        import csv
        rows = []
        with open(csv_path, "r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if strategy is not None and "strategy" not in (reader.fieldnames or []):
                raise ValueError(
                    "Strategy-filtered residual calibration requires a strategy "
                    "column. Rebuild the residual file with "
                    "scripts/build_traffic_prediction_residuals.py."
                )
            for row in reader:
                if (
                    row.get("scenario") == scenario
                    and row.get("intersection_id") == intersection_id
                    and (strategy is None or row.get("strategy") == strategy)
                ):
                    rows.append(row)
        if not rows:
            raise ValueError(
                "No calibration residuals found for "
                f"scenario={scenario!r}, intersection_id={intersection_id!r}, "
                f"strategy={strategy!r}."
            )
        return cls(rows, random_seed=random_seed)

    def sample(
        self,
        predicted_queues: Mapping[str, float],
        n_samples: int = 32,
    ) -> list[dict[str, int]]:
        """Add sampled residual vectors to one 10-second queue forecast."""
        if n_samples <= 0:
            raise ValueError("n_samples must be positive.")
        forecast = []
        for direction in DIRECTIONS:
            value = predicted_queues.get(
                f"predicted_{direction}_queue",
                predicted_queues.get(direction),
            )
            if value is None:
                raise ValueError(f"Forecast is missing {direction} queue.")
            numeric = float(value)
            if not isfinite(numeric) or numeric < 0:
                raise ValueError(f"Predicted {direction} queue must be finite and non-negative.")
            forecast.append(numeric)

        scenarios = []
        for _ in range(n_samples):
            residual = self._rng.choice(self._residuals)
            scenarios.append({
                f"{direction}_queue": max(0, int(round(forecast[i] + residual[i])))
                for i, direction in enumerate(DIRECTIONS)
            })
        return scenarios

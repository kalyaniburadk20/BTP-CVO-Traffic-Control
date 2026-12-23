"""Scenario-based expected-regret scoring for adaptive observation.

The initial loss is a queue-pressure-gap proxy: if a future scenario would
make the controller prefer a different signal action than the action selected
from the available belief, its loss is the absolute NS/EW pressure gap in that
scenario. This is not yet a simulated delay or travel-time counterfactual.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy
from math import isfinite
from types import SimpleNamespace
from typing import Any

DIRECTIONS = ("north", "south", "east", "west")


def _queue_value(state: Any, direction: str) -> float:
    if isinstance(state, Mapping):
        value = state.get(f"{direction}_queue", state.get(direction))
    else:
        value = getattr(state, f"{direction}_queue", None)
    if value is None:
        raise ValueError(f"Scenario is missing {direction} queue.")
    value = float(value)
    if not isfinite(value) or value < 0:
        raise ValueError(f"{direction} queue must be finite and non-negative.")
    return value


def _future_belief(current_belief: Any, scenario: Any) -> Any:
    if current_belief is None or current_belief.state is None:
        raise ValueError("current_belief must contain a traffic state.")
    future_state = copy(current_belief.state)
    for direction in DIRECTIONS:
        setattr(future_state, f"{direction}_queue",
                _queue_value(scenario, direction))
    return SimpleNamespace(
        state=future_state,
        last_observation_time=getattr(current_belief, "last_observation_time", None),
    )


def calculate_expected_regret(
    current_belief: Any,
    future_queue_scenarios: Sequence[Any],
    controller: Any,
) -> dict[str, Any]:
    """Estimate expected queue-pressure regret over sampled future queues.

    The expected value is mean(loss(s)) across all scenarios, equivalently
    P(action flip) * E[pressure gap | action flip]. The score is measured in
    queue-pressure-gap units, not seconds or measured traffic delay.
    """
    if current_belief is None or current_belief.state is None:
        raise ValueError("current_belief must contain a traffic state.")
    if future_queue_scenarios is None or len(future_queue_scenarios) == 0:
        raise ValueError("At least one future queue scenario is required.")
    if controller is None or not callable(getattr(controller, "choose_action", None)):
        raise ValueError("controller must provide choose_action(belief).")

    current_action = controller.choose_action(current_belief)
    scenario_regrets = []
    flip_count = 0
    total_flip_loss = 0.0

    for scenario in future_queue_scenarios:
        future_belief = _future_belief(current_belief, scenario)
        future_action = controller.choose_action(future_belief)
        ns_pressure = _queue_value(scenario, "north") + _queue_value(scenario, "south")
        ew_pressure = _queue_value(scenario, "east") + _queue_value(scenario, "west")

        if future_action != current_action:
            loss = abs(ns_pressure - ew_pressure)
            flip_count += 1
            total_flip_loss += loss
        else:
            loss = 0.0
        scenario_regrets.append(float(loss))

    scenario_count = len(scenario_regrets)
    flip_probability = flip_count / scenario_count
    mean_regret_if_flip = total_flip_loss / flip_count if flip_count else 0.0
    expected_regret = sum(scenario_regrets) / scenario_count

    return {
        "current_action": current_action,
        "scenario_count": scenario_count,
        "flip_count": flip_count,
        "flip_probability": float(flip_probability),
        "mean_regret_if_flip": float(mean_regret_if_flip),
        "expected_regret": float(expected_regret),
        "scenario_regrets": scenario_regrets,
        "regret_units": "queue_pressure_gap_vehicles",
    }

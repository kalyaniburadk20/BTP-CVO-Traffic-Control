"""Build temporary predictive beliefs for signal control."""

from typing import Any

from src.perception.belief import Belief


def build_predictive_control_belief(
    actual_belief: Belief,
    corrector: Any | None,
    intersection_id: str,
    scenario: str,
    current_time: float,
) -> Belief:
    """
    Build a temporary belief using predicted queues.

    The original belief is never modified.
    Predictions never advance the actual-observation timestamp.
    """

    if actual_belief is None:
        raise ValueError("actual_belief cannot be None.")

    if (
        corrector is None
        or actual_belief.state is None
        or actual_belief.last_observation_time is None
    ):
        return actual_belief

    predicted_state = corrector.predict_state(
        intersection_id=intersection_id,
        scenario=scenario,
        current_time=current_time,
    )

    if predicted_state is None:
        return actual_belief

    return Belief(
        state=predicted_state,
        last_observation_time=(
            actual_belief.last_observation_time
        ),
    )

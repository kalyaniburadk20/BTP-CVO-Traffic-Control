from collections.abc import Mapping

from src.acquisition.base_policy import AcquisitionPolicy


class NetworkStateChangePolicy(AcquisitionPolicy):
    """Trigger a full observation when cheap edge counts change enough.

    The policy compares four directional edge-occupancy counts with the
    counts recorded at the previous successful full observation. A trigger
    request never advances that reference; only record_acquisition() does.
    """

    DIRECTIONS = ("north", "south", "east", "west")

    def __init__(self, threshold=10):
        if threshold < 0:
            raise ValueError("Threshold must be non-negative.")
        self.threshold = threshold
        self.last_acquired_state = None

    @classmethod
    def _get_queue_state(cls, state):
        """Read directional values from a mapping or TrafficState-like object."""
        values = []
        for direction in cls.DIRECTIONS:
            if isinstance(state, Mapping):
                if direction in state:
                    value = state[direction]
                else:
                    value = state.get(f"{direction}_queue")
            else:
                value = getattr(state, f"{direction}_queue", None)
            if value is None:
                raise ValueError(
                    f"Missing directional state value for {direction}."
                )
            values.append(float(value))
        return tuple(values)

    @classmethod
    def _calculate_distance(cls, current_state, last_state):
        current = cls._get_queue_state(current_state)
        previous = cls._get_queue_state(last_state)
        return sum(abs(now - before) for now, before in zip(current, previous))

    def should_acquire(self, current_time, belief, observation_history):
        if belief is None or belief.state is None:
            return False
        current_state = belief.state
        if self.last_acquired_state is None:
            return True
        return (
            self._calculate_distance(
                current_state, self.last_acquired_state
            ) > self.threshold
        )

    def record_acquisition(self, state):
        if state is None:
            raise ValueError("state cannot be None.")
        # Accept only the lightweight directional probe values. This keeps
        # the trigger reference in the same measurement space.
        self._get_queue_state(state)
        self.last_acquired_state = {
            direction: value
            for direction, value in zip(
                self.DIRECTIONS, self._get_queue_state(state)
            )
        }

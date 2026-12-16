"""Observation times shared by the regional and fast window solvers."""

from collections.abc import Iterable
from numbers import Real


def validate_observation_steps(indices: Iterable[int], n_steps: int) -> None:
    """Reject an observation that would be skipped or taken at another time."""
    for step in indices:
        if not isinstance(step, Real) or not 0 <= step <= n_steps or int(step) != step:
            raise ValueError(
                f"observation step {step!r} must be an integer from 0 to {n_steps}"
            )


def regional_slot_steps(minutes: list[int], dt_s: float, n_steps: int) -> list[int]:
    """The regional solvers store only one observation group per step."""
    steps = [int(round(m * 60.0 / dt_s)) for m in minutes]
    validate_observation_steps(steps, n_steps)
    if len(set(steps)) != len(steps):
        raise ValueError("multiple observation slots round to the same regional step")
    return steps

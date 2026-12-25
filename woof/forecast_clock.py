"""The forecast hour a run has reached and how long is left, in words.

``woof go`` repeated "go: forecast (13m 02s)" for the whole forecast: a
stopwatch, with no forecast hour and no end in sight, although every step
reports the model time it reached.
"""

from __future__ import annotations

from collections import deque
import time

#: The pace is read over the last few minutes, so a slow first step (a cold
#: run compiles its kernels there) and an earlier output hour do not set it.
PACE_WINDOW_SECONDS = 180.0
_SAMPLE_SECONDS = 2.0
_LEAST_PACE_SECONDS = 10.0


def left_words(seconds: float) -> str:
    """``about 9 min left``: a wait as a person reads it."""

    if seconds < 60.0:
        return "under a minute left"
    minutes = int(seconds / 60.0 + 0.5)
    if minutes < 90:
        return f"about {minutes} min left"
    return f"about {minutes // 60} h {minutes % 60:02d} min left"


def reached_words(model_seconds: float, run_seconds: float) -> str:
    """``hour 4.2 of 12``, or minutes for a run under two hours."""

    model_seconds = min(max(0.0, float(model_seconds)), float(run_seconds))
    if run_seconds < 7200.0:
        return f"minute {model_seconds / 60.0:.0f} of {run_seconds / 60.0:g}"
    return f"hour {model_seconds / 3600.0:.1f} of {run_seconds / 3600.0:g}"


class ForecastClock:
    """One forecast's progress, fed each step and read at each status line."""

    def __init__(self, run_seconds: float | None, *, clock=time.monotonic):
        self.run_seconds = float(run_seconds) if run_seconds else 0.0
        self._clock = clock
        self._samples: deque = deque()
        self._model: float | None = None

    def at(self, model_seconds) -> None:
        """The forecast has reached ``model_seconds`` of model time."""

        try:
            model = float(model_seconds)
        except (TypeError, ValueError):
            return
        now = self._clock()
        if self._model is not None and model < self._model:
            self._samples.clear()        # a restart went back to a checkpoint
        self._model = model
        if not self._samples or now - self._samples[-1][0] >= _SAMPLE_SECONDS:
            self._samples.append((now, model))
        while len(self._samples) > 2 and now - self._samples[1][0] >= PACE_WINDOW_SECONDS:
            self._samples.popleft()

    def seconds_left(self) -> float | None:
        """Wall seconds to the end of the forecast at the recent pace."""

        if self._model is None or self.run_seconds <= 0.0 or not self._samples:
            return None
        started, model = self._samples[0]
        # Read to now, not to the last step: a long output write or a wait
        # for data is part of the pace.
        wall, advanced = self._clock() - started, self._model - model
        if wall < _LEAST_PACE_SECONDS or advanced <= 0.0:
            return None
        return max(0.0, self.run_seconds - self._model) * wall / advanced

    def words(self) -> str:
        """``, hour 4.2 of 12, about 9 min left``, or ``""`` before a step."""

        if self._model is None or self.run_seconds <= 0.0:
            return ""
        if self._model >= self.run_seconds:
            return f", {reached_words(self._model, self.run_seconds)}, finishing its files"
        left = self.seconds_left()
        return (f", {reached_words(self._model, self.run_seconds)}"
                + ("" if left is None else f", {left_words(left)}"))


def config_run_seconds(path) -> float | None:
    """``[experiment] run_seconds`` of a config, or ``None`` when unread."""

    import tomllib

    try:
        with open(path, "rb") as stream:
            value = tomllib.load(stream)["experiment"]["run_seconds"]
        return float(value)
    except (OSError, KeyError, TypeError, ValueError):
        return None

"""The cost of one RUC host column against the number of columns.

Both RUC cost tests read it here.  The clock is the processor time of this
process and not the wall: time that other programs hold the cores is not a
cost of RUC.  The statistic is the fitted trend across the widths and not
max/min over the points, which one slow point moves by the whole delay.
On a 24-core node at load 37 (10 concurrent copies, 40 readings) the wall
clock's max/min reached 2.17 and passed 1.5 eight times with no trend in the
code; the trend of the processor time stayed under 1.27, and a fixed cost per
call read 16 or more.
"""

from __future__ import annotations

import time

import numpy as np

#: A 16x range.  Wide enough that a per-call fixed cost would show, short
#: enough that the gate is seconds rather than the ten minutes the published
#: sweep to 24,576 columns takes.
COST_COUNTS = (48, 96, 192, 384, 768)

#: The largest trend that still reads as flat, and the smallest that a fixed
#: cost per call (16 over this range) has to show.
FLAT, NOT_FLAT = 1.5, 8.0


def _processor_seconds(work, n: int, invocations: int) -> float:
    start = time.process_time()
    for _ in range(invocations):
        work(n)
    return time.process_time() - start


def ms_per_column(work, counts=COST_COUNTS, repeats: int = 5) -> list[float]:
    """Best-of-``repeats`` processor time per column after equal column work.

    Every sample processes ``max(counts)`` requested columns, and the five
    default rounds rotate the counts so each occupies every timing position
    once.  Best-of rather than mean: a shared core or a cold cache only adds
    time, so the smallest sample is the nearest to the cost.
    """
    counts = tuple(counts)
    sample_columns = max(counts)
    if any(sample_columns % n for n in counts):
        raise ValueError(
            "RUC cost counts must divide the equal-work sample exactly")

    for n in counts:                                  # warm every array size
        work(n)

    samples = {n: [] for n in counts}
    for repeat in range(repeats):
        offset = repeat % len(counts)
        for n in counts[offset:] + counts[:offset]:
            invocations = sample_columns // n
            seconds = _processor_seconds(work, n, invocations)
            samples[n].append(seconds / (n * invocations) * 1e3)
    return [min(samples[n]) for n in counts]


def width_trend(costs, counts=COST_COUNTS) -> float:
    """Fitted per-column cost ratio across ``counts`` (>= 1, either direction).

    Least-squares slope of log(cost) against log(n), carried across the whole
    width range: 1.0 is flat, 16.0 is a fixed per-call cost amortized over
    48 -> 768 columns.  This is what the projection to production width
    depends on.
    """
    x = np.log(np.asarray(counts, dtype=float))
    y = np.log(np.asarray(costs, dtype=float))
    slope = float(np.polyfit(x, y, 1)[0])
    return float(np.exp(abs(slope) * (x[-1] - x[0])))


def report(costs, counts=COST_COUNTS) -> str:
    return ", ".join(f"{n}: {cost:.3f}" for n, cost in zip(counts, costs))

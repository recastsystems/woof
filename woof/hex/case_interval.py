# SPDX-License-Identifier: Apache-2.0
"""The width of a bootstrap range over a handful of forecast cases.

Percentiles of resampled means are too narrow for few cases, for two reasons: resampling n cases spreads the mean by the
variance over n, not over n - 1, and it takes no account of the spread being estimated from those same n cases
(Student's t against the normal; Hesterberg 2015, The American Statistician 69(4), "What teachers should
know about the bootstrap"). A range called 90 % then holds the true mean 62 % of the time with 3 cases and
86 % with 20, and a range called 95 % holds it 80 % of the time with 4. ``widen`` puts both back.
"""

from __future__ import annotations

import math


def widening(n_cases: int, confidence: float) -> float:
    """What the distance of each end from the estimate is multiplied by (above 1, going to 1 with many cases)."""
    from scipy.stats import norm, t

    upper = 0.5 + 0.5 * confidence
    return float(t.ppf(upper, n_cases - 1) / norm.ppf(upper)) * math.sqrt(n_cases / (n_cases - 1))


def widen(estimate: float, lower: float, upper: float, n_cases: int, confidence: float) -> tuple[float, float]:
    """The percentile range [lower, upper] about ``estimate``, at the width its stated confidence needs."""
    k = widening(n_cases, confidence)
    return estimate + k * (lower - estimate), estimate + k * (upper - estimate)

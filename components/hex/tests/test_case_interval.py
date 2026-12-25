# SPDX-License-Identifier: Apache-2.0
"""A range printed with a confidence has to hold the true mean that often, with the few cases these tools are run on."""

import numpy as np
import pytest

from woof.hex.hillclimb.climb import paired_delta
from woof.hex.obs_referee.bootstrap import paired_case_interval, raw_case_interval


def _receipt(values):
    return {"composite": float(np.mean(values)), "per_case": {f"c{i:02d}": {"composite": float(v)}
                                                              for i, v in enumerate(values)}}


@pytest.mark.parametrize("n", [4, 8])
def test_the_referee_range_holds_the_truth_as_often_as_it_says(n):
    # No true difference. Percentiles alone hold zero in 80 % (4 cases) and 88 % (8 cases) of these draws, not 95 %.
    rng, trials, held, raw = np.random.default_rng(5), 1500, 0, 0
    for k in range(trials):
        x = {f"c{i}": float(v) for i, v in enumerate(rng.standard_normal(n))}
        kw = dict(replicates=400, confidence=0.95, minimum_cases=4, seed=k)
        a = paired_case_interval(x, dict.fromkeys(x, 0.0), direction="higher", **kw)
        b = raw_case_interval(x, **kw)
        held += a.lower <= 0.0 <= a.upper
        raw += b.lower <= 0.0 <= b.upper
    assert held / trials == pytest.approx(0.95, abs=0.03)
    assert raw / trials == pytest.approx(0.95, abs=0.03)


def test_a_climb_calls_a_gain_that_is_not_there_about_one_time_in_twenty():
    # Three common cases and no true gain: percentiles alone are above zero in 19 % of the draws.
    rng, trials = np.random.default_rng(6), 1200
    above = sum(paired_delta(_receipt(rng.standard_normal(3)), _receipt(np.zeros(3)), resamples=200)["ci90"][0] > 0.0
                for _ in range(trials))
    assert above / trials < 0.10


def test_the_widening_is_students_t_and_goes_to_one():
    from woof.hex.case_interval import widening

    # t(0.975, 3) = 3.182446, z(0.975) = 1.959964, sqrt(4/3) = 1.154701
    assert widening(4, 0.95) == pytest.approx(3.182446 / 1.959964 * 1.154701, rel=1e-6)
    assert widening(2000, 0.95) == pytest.approx(1.0, abs=2e-3)

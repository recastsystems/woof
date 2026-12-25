"""A flood down 100 km of steep river (20 reaches of 5 km, one 300 s step), against a full Saint-Venant solution (HLL, 50 m cells).

THE BREAKAGE THIS PREVENTS: a piece of river passes nothing on in less than half a step, so with pieces of 500 m a flood in a
river faster than about 2.2 m/s came 5 h late over 100 km, and a flash flood into a nearly dry river left as one crest a
step long, 370 m3/s where 76 are right.
"""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
from woof.hydro.troute_mc import MuskingumCunge
from woof.numerics import is_strict

DT, N, STEPS = 300.0, 20, 48 * 12
# slope, drainage km2, flood peak in m3/s, hours of rise; right peak (m3/s) and its time (h) 100 km downstream
CASES = ((.01, 1000, 40, 6, 36.9, 24.20), (.02, 1000, 60, 6, 60.0, 19.66), (.03, 1000, 60, 6, 60.0, 18.42),
         (.05, 500, 30, 6, 30.0, 18.42), (.02, 5000, 150, 6, 149.9, 17.96), (.01, 1000, 1000, 3, 531.7, 19.92),
         (.015, 1000, 400, 3, 75.9, None))


@pytest.mark.skipif(is_strict(), reason="strict keeps t-route's own step")
@pytest.mark.parametrize("slope,area,peak,rise,right,hour", CASES)
def test_a_flood_in_a_steep_river_arrives_in_time_and_as_one_wave(slope, area, peak, rise, right, hour):
    top, base = 2.44 * area ** .34, .0005 * area
    x = np.maximum(0, (np.arange(STEPS + 1) * DT - 21600) / (rise * 3600))
    q = base + (peak - base) * (x * np.exp(1 - x)) ** 4
    state = np.zeros((N, 3), "f4")
    state[:, 0] = base
    reach = [5000., .6 * top, top, 3 * top, .055, .11, .584 * area ** -.1, slope]
    river = MuskingumCunge(
        dt_seconds=DT, parameters=cp.asarray([reach] * N, cp.float32), state=cp.asarray(state),
        lateral=cp.zeros(N, cp.float32), upstream_offsets=cp.asarray([0, *range(N)], cp.int32),
        upstream_indices=cp.arange(N - 1, dtype=cp.int32), ordered_nodes=cp.arange(N, dtype=cp.int32),
        level_offsets=list(range(N + 1)), boundary_previous=cp.zeros(N, cp.float32), boundary_current=cp.zeros(N, cp.float32),
        identity=dict.fromkeys(("network_sha256", "parameters_sha256", "ordering_sha256", "time_origin"), "river"))
    out = [base]
    for k in range(1, STEPS + 1):
        river.arrays["boundary_previous"][0], river.arrays["boundary_current"][0] = float(q[k - 1]), float(q[k])
        river.launch(DT)
        out.append(float(river.arrays["state"][N - 1, 0]))
    out = np.array(out)
    assert out.max() == pytest.approx(right, rel=.12)
    if hour:
        assert out.argmax() / 12 == pytest.approx(hour, abs=.6)

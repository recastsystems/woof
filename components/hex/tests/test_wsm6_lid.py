"""WB13: WSM6's fall keeps the water of the layers under the lid of the model (woof.hex.mpasphys.wsm6_v842).

THE BREAKAGE THIS PREVENTS: mp_wsm6.F90 looks for the fallen layer that holds a model layer's top only below the lid
(:1932-1940, :2202-2210). With snow in the top layers nothing is found for the layer under the lid and the one that takes
from it, both are left empty, and their water is neither in the column nor on the ground. The scheme a run compiles is
built for the processor here and given columns of that kind.
"""
import shutil

import numpy as np
import pytest

from woof.hex.mpasphys import wsm6_v842 as wsm

pytest.importorskip("netCDF4")
from check_wsm6_columns import kernel  # noqa: E402
from wsm6_oracle.replay import CONSTANTS  # noqa: E402

LEVELS, DT = 24, 120.0


@pytest.fixture(scope="module")
def schemes(tmp_path_factory):
    if shutil.which("c++") is None:
        pytest.skip("needs a C++ compiler")
    folder = tmp_path_factory.mktemp("wsm6")
    return {mode: kernel(folder, LEVELS, mode) for mode in ("exact", "correct")}


def _columns(top: int):
    """Two cold columns of 500 m layers with snow, graupel and ice in the ``top`` highest layers (0: in the middle ones)."""
    data = np.zeros((10, LEVELS, 2), "f")
    pressure = 60000.0 * np.exp(-np.arange(LEVELS) * 500.0 / 7000.0)
    data[0], data[1] = 235.0, (0.622 * 14.0 / pressure)[:, None]             # saturated over ice: nothing sublimates
    where = slice(LEVELS - top, None) if top else slice(8, 12)
    data[4][where], data[5][where], data[6][where] = 2.0e-5, 5.0e-4, 5.0e-4
    data[6][:, 1] = 0.0
    data[8] = pressure[:, None]
    data[7] = data[8] / (CONSTANTS[3] * data[0])
    data[9] = 500.0
    return data


def _run(call, data):
    v, s, r = data.copy(), np.zeros((7, 2), "f"), np.zeros((3, LEVELS, 2), "f")
    exner, status = np.ones((LEVELS, 2), "f"), np.zeros(2, "i")
    call(LEVELS, 2, DT, *(a.ctypes.data for a in (CONSTANTS, v, s, r, exner, status)))
    assert not status.any()
    mass = data[7].astype("d") * data[9]
    water = [(mass * a[1:7].astype("d").sum(axis=0)).sum(axis=0) for a in (data, v)]
    return v, water[1] + s[0] - water[0], water[0]


@pytest.mark.parametrize("top", (1, 2, 5))
def test_the_layers_under_the_lid_keep_their_water(schemes, top):
    data = _columns(top)
    after, lost, held = _run(schemes["correct"], data)
    assert np.all(abs(lost) < 3e-6 * held)
    assert np.all(after[4:7, -1].sum(axis=0) > 0.1 * data[4:7, -1].sum(axis=0))    # it falls about 100 m of 500 m
    after, lost, _ = _run(schemes["exact"], data)
    layer = (data[4:7, -1].sum(axis=0).astype("d") * data[7, -1] * 500.0)
    assert np.all(lost < -0.5 * layer) and not after[5:7, -1].any()


def test_snow_that_does_not_reach_the_lid_falls_as_before(schemes):
    data = _columns(0)
    one, two = (_run(schemes[mode], data)[0] for mode in ("exact", "correct"))
    assert np.array_equal(one, two)


@pytest.mark.parametrize("numerics", ("fast", "strict"))
def test_both_searches_of_both_forms_look_at_the_lid(numerics):
    header = ("__device__ float mp_exp(float x) {return thompson_aa_expf(x);}\n"
              "__device__ float mp_log(float x) {return thompson_aa_logf(x);}\n"
              "__device__ float mp_log10(float x) {return ubm_log10f(x);}\n"
              "__device__ float mp_pow(float x,float y) {return tc_pow(x,y);}\n")
    exact, correct = (wsm.cuda_source(header, max_levels=55, numerics=numerics, corrections=c) for c in ((), ("WB13",)))
    times = 2 if wsm.coop_columns(numerics) else 1                 # the one-warp-per-column copy carries it too
    assert correct.count("(WB13 correct mode)") == 6 * times and "WB13" not in exact
    pairs = [(a, b) for a, b in zip(exact.splitlines(), correct.splitlines()) if a != b]
    assert len(pairs) == 6 * times and len(exact.splitlines()) == len(correct.splitlines())

"""The RRFS tables correct MPAS-A's own land, surface layer and sea ice as the MPAS suites do, and part ice under RUC too.

THE BREAKAGE THIS PREVENTS.  rrfs_mesoscale_reference and rrfs_convection_permitting ran Noah and the MYNN surface layer
without RP10, RP11 and RP12, and every RRFS suite, hrrrv5 among them, handed ice that covers part of a cell the mean skin
temperature of ice and water (RP3)."""
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys.driver_v842 import CORRECTIONS_V842
from woof.hex.mpasphys.rrfs import driver_rrfs, part_ice_skin
from woof.hex.mpasphys.rrfs.driver_rrfs import route_namelist

TABLES = ("mpasphys_rrfs", "mpasphys_rrfs_44c0849")
SURFACE = ("RP3", "RP10", "RP11", "RP12")
SUITES = {"rrfs_convection_permitting": {"RP3", "RP10", "RP11", "RP12"}, "rrfs_mesoscale_reference": {"RP3", "RP10", "RP12"},
          "hrrrv5": {"RP3"}}


def _run(suite, table, mode="correct", extra="", **kw):
    return route_namelist(f"&physics config_physics_suite='{suite}' {extra} /", physics_mode=mode,
                          table_key=table, **kw)


def _shared(run):
    return set(run.corrections) & set(SURFACE)


@pytest.mark.parametrize("table", TABLES)
@pytest.mark.parametrize("suite", sorted(SUITES))
def test_a_plain_run_has_what_the_mpas_suites_have(suite, table):
    assert _shared(_run(suite, table)) == SUITES[suite]
    assert not _run(suite, table, mode="exact").corrections
    assert _shared(_run(suite, table, correct_skip=["RP3"])) == SUITES[suite] - {"RP3"}
    assert "RP3" not in _run(suite, table, extra="config_frac_seaice=.false.").corrections


def test_only_the_calls_that_name_it_separate_the_ice():
    call = lambda names, frac: SimpleNamespace(corrections=names, options={"config_frac_seaice": frac})
    assert part_ice_skin.applies(call(("RP3",), True))
    assert not part_ice_skin.applies(call((), True)) and not part_ice_skin.applies(call(("RP3",), False))


@pytest.mark.parametrize("table", TABLES)
def test_an_interval_that_would_repeat_the_land_step_is_refused(table):
    run = _run("hrrrv5", table, extra="config_pbl_interval='00:05:00'")
    with pytest.raises(ValueError, match="config_pbl_interval"):
        driver_rrfs.PhysicsManager(run, 20.0)
    driver_rrfs.PhysicsManager(_run("hrrrv5", table, extra="config_pbl_interval='00:00:20'"), 20.0)
    # Exact mode does what NOAA's code does: mpas_atmphys_manager.F:560-576 makes the alarm and takes the interval as the
    # schemes' step, and no line of the physics asks whether the alarm rings, so they run at every step.
    manager = driver_rrfs.PhysicsManager(_run("hrrrv5", table, mode="exact", extra="config_pbl_interval='00:05:00'"), 20.0)
    calls = []
    for step in range(30):
        manager.advance(20.0 * step)
        calls.append(manager.pbl_due)
    assert calls == [True] * 30 and float(manager.scheme_dt["pbl"]) == 300.0


# mean, sst, ice -> the ice's own, the water's (threshold 0.02): half ice at 250 K beside water; warm water; the two floors at
# low cover; the floor at 221.4 K; whole ice, open water and no ice stay.
CELLS = np.array([(260.7, 271.4, 0.5, 250.0, 271.4), (265.0, 274.0, 0.25, 238.0, 274.0), (250.0, 271.4, 0.15, 253.15, 271.4),
                  (262.0, 271.4, 0.05, 263.15, 271.4), (240.0, 280.0, 0.5, 221.4, 280.0), (250.0, 271.4, 1.0, 250.0, -1.0),
                  (285.0, 285.0, 0.0, 285.0, -1.0), (270.0, 270.0, 0.01, 270.0, -1.0)], np.float32).T


def _on_the_processor(mean, sst, ice, threshold, tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("no host C++ compiler")
    source = """#include <cmath>
#define __global__
struct Index { int x; } blockIdx, blockDim, threadIdx;
static float __fdiv_rn(float a, float b) { return a / b; }
static float __fsub_rn(float a, float b) { return a - b; }
static float __fmul_rn(float a, float b) { return a * b; }
""" + part_ice_skin.CUDA_SOURCE.replace("fmaxf", "std::fmax").replace("fminf", "std::fmin") + """
extern "C" void run(const float *m, const float *s, const float *c, float *own, float *sea, float t, int n) {
    blockDim.x = 1; for (int i = 0; i < n; ++i) { blockIdx.x = i; rrfs_part_ice_skin(m, s, c, own, sea, t, n); }
}
"""
    import ctypes
    (tmp_path / "skin.cpp").write_text(source)
    subprocess.run([compiler, "-O1", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(tmp_path / "skin.so"),
                    str(tmp_path / "skin.cpp")], check=True)
    run = ctypes.CDLL(str(tmp_path / "skin.so")).run
    run.argtypes, run.restype = [ctypes.c_void_p] * 5 + [ctypes.c_float, ctypes.c_int], None
    own, sea = mean.copy(), np.full_like(mean, -1)
    run(*(a.ctypes.data for a in (mean, sst, ice, own, sea)), threshold, mean.size)
    return own, sea


def test_the_ice_gets_back_its_own_temperature(tmp_path):
    mean, sst, ice, own, sea = (row.copy() for row in CELLS)
    got = _on_the_processor(mean, sst, ice, 0.02, tmp_path)
    np.testing.assert_allclose(got[0], own, atol=1e-4)
    np.testing.assert_array_equal(got[1], sea)


def _cells(n=20000):
    draw = np.random.default_rng(1221)
    ice = np.where(draw.random(n) < 0.2, draw.choice([0.0, 0.01, 1.0], n), draw.random(n))
    return tuple(a.astype(np.float32) for a in (draw.uniform(225, 274, n), draw.uniform(268, 276, n), ice))


@pytest.fixture
def cp():
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("no card")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no card")
    return cp


def test_card_equals_the_mpas_suites_own_step(cp, tmp_path):
    """The same words as the RP3 lines of the MPAS suites' MYNN surface layer, and as the processor."""
    from woof.hex.mpasphys import sf_mynn_v842 as mynn
    mean, sst, ice = _cells()
    n, threshold = mean.size, np.float32(0.02)
    own, sea = cp.asarray(mean), cp.full(n, -1, cp.float32)
    part_ice_skin.separate(own, cp.asarray(sst), cp.asarray(ice), threshold, own=own, water=sea)
    host = _on_the_processor(mean, sst, ice, 0.02, tmp_path)
    np.testing.assert_array_equal(own.get().view("u4"), host[0].view("u4"))
    np.testing.assert_array_equal(sea.get(), host[1])
    packed = cp.zeros((len(mynn.FIELDS), n), cp.float32)
    packed[mynn.FIELDS.index("tsk")] = cp.asarray(mean)
    water = cp.empty_like(packed)
    mynn._module(frozenset({"RP3"})).get_function("sf_mynn_from_mpas")(((n + 63) // 64,), (64,), (
        packed, water, cp.ones(n, cp.float32), cp.asarray(sst), cp.asarray(ice), np.float32(3000), threshold, np.int32(1), np.int32(n)))
    part = (ice >= threshold) & (ice < 1)
    np.testing.assert_array_equal(packed[mynn.FIELDS.index("tsk")].get()[part], own.get()[part])
    np.testing.assert_array_equal(water[mynn.FIELDS.index("tsk")].get()[part], sea.get()[part])

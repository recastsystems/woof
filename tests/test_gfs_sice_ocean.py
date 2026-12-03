"""GFS v17 sfc_sice / sfc_ocean (woof.core.gfs_sice_ocean) against the pinned Fortran.

The fixture holds 96 real columns of the 60 km case (GFS 2024-05-21 00Z start, hour 1; 16 of each class:
land, open sea, Arctic sea ice incl. 8 snow-melting columns, tropical deep convection, Antarctic
polar-night ice, high terrain) and the outputs of ccpp-physics 8b1a00854f sfc_ocean_run + sfc_sice_run
built with the UFS flags (-O2 -fdefault-real-8 -fdefault-double-8 -ffp-contract=off), after one 360 s
step and after 240 steps with the ice state carried (thsfc_loc true, lseaspray true: GFS v17).
Driver, column builder and the full 4,096-column grading: tools/gfsv17_sice_ocean_check.py, and the
module's own docstring (woof.core.gfs_sice_ocean).
"""
from pathlib import Path

import numpy as np
import pytest

from woof.core import gfs_sice_ocean as G

FIX = Path(__file__).parent / "data" / "gfs_sice_ocean" / "sub96.npz"

SICE_FIELDS = ["hice", "tice", "weasd_ice", "tsfc_wat", "tprcp_ice", "tiice1", "tiice2", "ep1d_ice",
               "snowd_ice", "qss_ice", "qss_wat", "snowmt", "gflx_ice", "cmm_ice", "chh_ice", "evap_ice",
               "evap_wat", "hflx_ice", "hflx_wat"]
OCEAN_FIELDS = ["qsurf_wat", "cmm_wat", "chh_wat", "gflx_wat", "evap_wat", "hflx_wat", "ep1d_wat"]


def test_fpvs_table_is_funcphys():
    tb, c1, c2 = G.fpvs_table_host()
    assert tb.shape == (7501,) and tb.dtype == np.float64
    assert c2 == 1.0 / ((330.0 - 180.0) / 7500)
    # fpvs at the table nodes returns the node, and the table is monotone
    t = 180.0 + np.arange(0, 7501, 250) * ((330.0 - 180.0) / 7500)
    assert np.all(np.diff(tb) > 0)
    assert np.allclose(G.fpvs_host(t), tb[::250], rtol=1e-13, atol=0)


def test_initial_ice_state():
    s = G.initial_ice_state(np.array([0.0, 0.1, 0.9, 1.0]), np.array([np.nan, 2.0, 0.0, 3.0]),
                            np.array([250.0, 250.0, 280.0, np.nan]), np.array([5.0, 5.0, -1.0, 10.0]))
    assert s["fice"].tolist() == [0.0, 0.0, 0.9, 1.0]
    assert s["hice"].tolist() == [0.0, 0.0, 1.0, 3.0]
    assert s["tice"][2] == G.CON_T0C and s["tice"][3] == G.CON_TICE
    assert s["weasd"].tolist() == [0.0, 0.0, 0.0, 10.0]
    tfw = G.CON_T0C - 1.8
    assert s["tiice1"][3] == pytest.approx(G.CON_TICE + 0.25 * (tfw - G.CON_TICE))


def _gpu_run(X0, dtype, steps):
    pytest.importorskip("cupy")
    import cupy as cp
    from tools.gfsv17_sice_ocean_check import run_gpu
    return run_gpu(X0, dtype, True, steps)


@pytest.fixture(scope="module")
def fixture():
    z = np.load(FIX)
    names = [str(n) for n in z["names"]]
    unpack = lambda a: {k: a[i].copy() for i, k in enumerate(names)}
    return unpack(z["inp"]), unpack(z["ref1"]), unpack(z["ref2"]), unpack(z["ref240"])


def _ulp(a, b):
    ai, bi = a.view(np.int64), b.view(np.int64)
    ai = np.where(ai < 0, np.int64(-0x8000000000000000) - ai, ai)
    bi = np.where(bi < 0, np.int64(-0x8000000000000000) - bi, bi)
    return np.abs(ai - bi)


def test_strict_one_step_matches_fortran(fixture):
    X0, _, ref2, _ = fixture
    got = _gpu_run(X0, np.float64, 1)
    for k in SICE_FIELDS:
        if k in ("evap_wat", "hflx_wat"):
            continue
        assert np.array_equal(got[k], ref2[k]), k            # sfc_sice: every word
    for k in OCEAN_FIELDS:   # sea spray goes through pow/log: CUDA libm vs glibc
        assert _ulp(got[k], ref2[k]).max() <= 16, k
    for k in X0:            # columns the schemes do not own stay exactly as handed in
        if k not in SICE_FIELDS + OCEAN_FIELDS:
            assert np.array_equal(got[k], ref2[k]), k


def test_strict_24h_ice_state_matches_fortran(fixture):
    X0, _, _, ref240 = fixture
    got = _gpu_run(X0, np.float64, 240)
    for k in ("hice", "tice", "tiice1", "tiice2", "weasd_ice", "snowd_ice", "snowmt", "gflx_ice"):
        assert np.array_equal(got[k], ref240[k]), k


def test_fast_24h_within_float_tolerance(fixture):
    X0, _, _, ref240 = fixture
    got = _gpu_run(X0, np.float32, 240)
    icy = X0["islmsk_cice"] == 2
    assert np.abs(got["hice"] - ref240["hice"])[icy].max() < 5e-4          # m
    assert np.abs(got["tice"] - ref240["tice"])[icy].max() < 1e-2          # K
    assert np.abs(got["tiice1"] - ref240["tiice1"])[icy].max() < 2e-2      # K
    assert np.abs(got["weasd_ice"] - ref240["weasd_ice"])[icy].max() < 5e-2  # mm


def test_restart_state_is_complete(fixture):
    """120 steps, write the prognostic ice state to the host (as a restart does), start again from it for
    120 more: the same words as 240 straight steps, so SICE_PROGNOSTIC is the whole state to carry."""
    X0, _, _, ref240 = fixture
    half = _gpu_run(X0, np.float64, 120)
    X1 = {k: v.copy() for k, v in X0.items()}
    for g, k in (("hice", "hice"), ("fice", "fice"), ("tice", "tice"), ("weasd", "weasd_ice"),
                 ("tiice1", "tiice1"), ("tiice2", "tiice2")):
        assert g in G.SICE_PROGNOSTIC
        X1[k] = half[k].copy()
    got = _gpu_run(X1, np.float64, 120)
    for k in ("hice", "tice", "tiice1", "tiice2", "weasd_ice", "snowd_ice", "gflx_ice", "hflx_ice", "evap_ice"):
        assert np.array_equal(got[k], ref240[k]), k

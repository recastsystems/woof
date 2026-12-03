# SPDX-License-Identifier: Apache-2.0
"""The GFS v17 surface twins (woof.ad.gfsv17.surface): forward pins, derivative build, and on a card
the dot test and the tangent against finite differences of the forward kernels."""
from __future__ import annotations

import os

import numpy as np
import pytest

from woof.ad.gfsv17 import surface as T


def test_forward_sources_are_the_pinned_ones():
    # A forward edit of a surface kernel (or the AD header) turns this red: re-prove the twins with
    # tools/ad/gfsv17/surface_gates.py on real columns, then move FORWARD_SHA256.
    assert T.forward_changes() == {}


def test_derivative_build_rewrites_apply_exactly():
    src = T.surface_source()
    assert "GS_ENTRIES(GFSAD_DT, tl)" in src and "gfs_sfc_diff_ad" in src
    assert "using gfsad_w = decltype(T() + 0.0);" in src
    n = T.nsst_source()
    assert "nsst_point_twin" in n and "gfs_nsst_ad" in n
    for mode in ("tl", "ad"):
        s = T.sice_source(mode)
        assert "gfsad_sice_body" in s and 'extern "C" __global__ void gfs_sfc_sice(' not in s


def test_a_changed_forward_text_refuses():
    with pytest.raises(T.ForwardChanged):
        T._replace("abc", "x", "y", 1)


def _cupy():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    return cp


def _sice_columns(cp, n=64, seed=3):
    """Plausible sea-ice columns (polar winter and melting spring), every column iced."""
    from woof.core import gfs_sice_ocean as so
    rng = np.random.default_rng(seed)
    rows = {
        "ps": rng.uniform(97000, 103000, n), "t1": rng.uniform(235, 274, n), "q1": rng.uniform(2e-4, 3.5e-3, n),
        "sfcemis": np.full(n, 0.97), "dlwflx": rng.uniform(150, 320, n), "sfcnsw": rng.uniform(0, 250, n),
        "sfcdsw": rng.uniform(0, 350, n), "srflag": (rng.uniform(size=n) > 0.5).astype(float),
        "cm": rng.uniform(1e-3, 3e-3, n), "ch": rng.uniform(1e-3, 3e-3, n),
        "prsl1": None, "prslki": None, "prsik1": None, "prslk1": None, "wind": rng.uniform(1, 15, n),
        "hice": rng.uniform(0.3, 3.0, n), "fice": rng.uniform(0.2, 1.0, n), "tice": rng.uniform(240, 271, n),
        "weasd": rng.uniform(0, 80, n), "tsfc_wat": np.full(n, 271.2), "tprcp": rng.uniform(0, 1e-4, n),
        "tiice1": rng.uniform(250, 270, n), "tiice2": rng.uniform(255, 271, n), "ep": np.zeros(n),
        "snwdph": rng.uniform(0, 500, n), "qss_i": np.zeros(n), "qss_w": np.zeros(n), "snowmt": np.zeros(n),
        "gflux": np.zeros(n), "cmm": np.zeros(n), "chh": np.zeros(n), "evapi": np.zeros(n), "evapw": np.zeros(n),
        "hflxi": np.zeros(n), "hflxw": np.zeros(n)}
    rows["prsl1"] = rows["ps"] * 0.995
    rows["prslki"] = (rows["ps"] / rows["prsl1"]) ** 0.2857
    rows["prsik1"] = (rows["ps"] / 1e5) ** 0.2857
    rows["prslk1"] = (rows["prsl1"] / 1e5) ** 0.2857
    X = cp.asarray(np.stack([rows[k] for k in so.SICE_IN + so.SICE_INOUT]))
    return X


def test_sea_ice_twin_dot_and_taylor_on_a_card():
    cp = _cupy()
    from woof.core import gfs_sice_ocean as so
    n = 64
    X = _sice_columns(cp, n)
    tw = T.SiceTwin(n)
    one = cp.ones(n)
    scal = tw.scalars(one, cp.zeros(n), 2 * one, delt=360.0)
    rng = cp.random.default_rng(1)
    dX = rng.standard_normal(X.shape) * cp.abs(X) * 1e-4
    dX[so.SICE_IN.index("srflag")] = 0
    Y, dY = tw.tl(X, dX, scal)
    W = rng.standard_normal(dY.shape)
    Ya, Xb = tw.ad(X, W, scal)
    assert bool(cp.all(Y == Ya))
    lhs, rhs = float(cp.sum(dY * W)), float(cp.sum(dX * Xb))
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs))

    def F(Z):
        arrays = {k: Z[i].copy() for i, k in enumerate(so.SICE_IN + so.SICE_INOUT)}
        arrays.update(flag_iter=one.astype(cp.uint8), use_lake_model=cp.zeros(n, cp.int32), islmsk=2 * cp.ones(n, cp.int32))
        so.sfc_sice(arrays, delt=360.0, thsfc_loc=True)
        return cp.stack([arrays[k] for k in so.SICE_INOUT])
    assert bool(cp.all(F(X) == Y))
    h = 1e-3
    fd = (F(X + h * dX) - F(X - h * dX)) / (2 * h)
    # columns off every switch: finite differences at h and h/10 agree to the linear rate
    fd10 = (F(X + 0.1 * h * dX) - F(X - 0.1 * h * dX)) / (0.2 * h)
    ok = cp.all(cp.abs(fd - fd10) <= 1e-5 * cp.abs(fd) + 1e-9, axis=0)
    assert int(cp.count_nonzero(ok)) >= n // 2
    num, den = float(cp.sum((fd * dY)[:, ok])), float(cp.sum((dY * dY)[:, ok]))
    assert abs(num / den - 1.0) <= 1e-6


@pytest.mark.skipif(not os.environ.get("WOOF_GFSV17_REF_DUMPS"), reason="needs the GFS v17 reference pool (WOOF_GFSV17_REF_DUMPS)")
def test_surface_group_twins_on_the_reference_columns(tmp_path):
    _cupy()
    import json
    import subprocess
    import sys
    out = tmp_path / "receipt.json"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, os.path.join(root, "tools", "ad", "gfsv17", "surface_gates.py"),
                    "--dumps", os.environ["WOOF_GFSV17_REF_DUMPS"], "--out", str(out)], check=True)
    rec = json.loads(out.read_text())
    for c in rec["calls"]:
        assert c["g1_tl_words_differing"] == 0 and c["g1_ad_words_differing"] == 0, c["scheme"]
        assert c["dot_squares"]["rel"] <= 1e-12, c["scheme"]

# SPDX-License-Identifier: Apache-2.0
"""The GFS v17 sea ice's binary128 probe (woof.ad.gfsv17.sice_host_probe).

THE BREAKAGE THIS PREVENTS: on real 60 km columns nearly every ice column has exactly no snow, so the forward has a
kink at the state along the snow depth, and its trace in the 270 K ice-layer temperature is a few parts in 1e12: a
binary64 difference could neither show the switch nor judge the tangent there, and the door failed the slot on one
word.  The probe evaluates the same kernel source in binary128, where the two sides are two clean slopes: the
tangent must be the slope of the side the state is on, a tangent that is neither fails, and off the kink a tangent
off by one part in 1e4 fails.

Needs a C++ compiler with libquadmath (skips with the reason otherwise); the twin test needs a card as well.
"""
from __future__ import annotations

import numpy as np
import pytest

from woof.ad.gfs_v17 import hp_judge as J
from woof.core import gfs_sice_ocean as so

NAMES = so.SICE_IN + so.SICE_INOUT
DELT = 360.0


def _probe_or_skip(precision="binary128"):
    from woof.ad.gfsv17 import sice_host_probe as SP
    from woof.ad.gfsv17_drag_photochem.host_probe import HostProbeUnavailable
    try:
        SP.library(precision)
    except HostProbeUnavailable as e:
        pytest.skip(str(e)[:200])
    return SP.SiceHostProbe()


def _columns(n=64, seed=0):
    """Winter pack ice with no snow on it: 35 rows (SICE_IN, SICE_INOUT) of n columns, and the three flags."""
    rng = np.random.default_rng(seed)

    def r(a, s):
        return a + s * rng.standard_normal(n)
    d = dict(ps=r(1.0e5, 300.0), t1=r(262.0, 2.0), q1=np.abs(r(1.2e-3, 1e-4)), sfcemis=np.full(n, 0.98),
             dlwflx=r(220.0, 5.0), sfcnsw=np.abs(r(50.0, 5.0)), sfcdsw=np.abs(r(90.0, 5.0)), srflag=np.zeros(n),
             cm=np.full(n, 1.5e-3), ch=np.full(n, 1.4e-3), prsl1=r(9.9e4, 300.0), prslki=np.full(n, 1.0029),
             prsik1=np.full(n, 1.0), prslk1=np.full(n, 0.9971), wind=np.abs(r(6.0, 1.0)), hice=np.abs(r(1.5, 0.2)),
             fice=np.clip(r(0.9, 0.05), 0.2, 0.999), tice=r(265.0, 2.0), weasd=np.zeros(n),
             tsfc_wat=np.full(n, 271.2), tprcp=np.zeros(n), tiice1=r(266.5, 1.0), tiice2=r(269.0, 0.5),
             ep=np.zeros(n), snwdph=np.zeros(n))
    X = np.stack([d.get(k, np.zeros(n)) for k in NAMES])
    flags = (np.ones(n, np.uint8), np.zeros(n, np.int32), np.full(n, 2, np.int32))
    return X, flags, rng


def _direction(X, rng, rows, size=1e-3):
    dX = np.zeros_like(X)
    for k in rows:
        j = NAMES.index(k)
        dX[j] = (np.abs(X[j]) + size) * size * rng.standard_normal(X.shape[1])
    return dX


def test_binary64_host_build_is_binary128_to_rounding():
    probe = _probe_or_skip()
    _probe_or_skip("binary64")
    X, flags, _ = _columns()
    y64 = probe.values(X, flags, delt=DELT, precision="binary64")
    y128 = probe.values(X, flags, delt=DELT)
    assert np.all(np.isfinite(y64)) and np.max(np.abs(y64[so.SICE_INOUT.index("tice")] - X[NAMES.index("tice")])) > 0.1
    assert np.max(np.abs(y64 - y128) / np.maximum(np.abs(y128), 1e-300) * (y128 != 0)) < 1e-9


def test_a_bound_the_state_sits_on_is_a_kink_and_the_judge_asks_for_one_side():
    probe = _probe_or_skip()
    X, flags, rng = _columns(seed=1)
    X[NAMES.index("hice")] = 8.0                                         # the scheme's largest thickness: its clamp
    dX = _direction(X, rng, ("hice",))
    a = probe.difference(X, flags, dX, 1e-6, delt=DELT)
    b = probe.difference(X, flags, dX, 1e-8, delt=DELT)
    fwd = probe.difference(X, flags, dX, 1e-8, delt=DELT, side=1)
    bwd = probe.difference(X, flags, dX, 1e-8, delt=DELT, side=-1)
    j = so.SICE_INOUT.index("tiice1")
    assert np.all(np.abs(a[j] - b[j]) <= 1e-6 * np.abs(b[j])) and np.all(b[j] != 0)
    thinner = dX[NAMES.index("hice")] < 0                                # the side the clamp does not hold
    live, flat = np.where(thinner, fwd[j], bwd[j]), np.where(thinner, bwd[j], fwd[j])
    assert np.all(flat == 0) and np.all(np.abs(live - 2 * b[j]) <= 1e-6 * np.abs(live))
    r = J.judge_pair(flat, b[j], a[j], fwd[j], bwd[j])                   # the clamp's side: the branch at the state
    assert r["pass"] and r["held_side_at_the_state"] == flat.size and r["wrong"] == 0
    r = J.judge_pair(live, b[j], a[j], fwd[j], bwd[j])                   # the other side's slope is a side too
    assert r["pass"] and r["held_side_at_the_state"] == flat.size
    r = J.judge_pair(0.75 * live, b[j], a[j], fwd[j], bwd[j])            # neither side, off any tie: fails
    assert not r["pass"] and r["corner_off_a_tie"] == flat.size
    r = J.judge_pair(0.75 * live, b[j], a[j], fwd[j], bwd[j], np.ones(flat.size, dtype=bool))
    assert r["pass"] and r["corner_on_a_zero_or_tie"] == flat.size       # excused only where the gate reads a tie


def test_off_the_kink_the_judge_fails_one_part_in_1e4():
    probe = _probe_or_skip()
    X, flags, rng = _columns(seed=2)
    dX = _direction(X, rng, ("t1", "q1", "dlwflx", "wind", "tice", "tiice1", "tiice2", "hice"), size=1e-4)
    a = probe.difference(X, flags, dX, 1e-6, delt=DELT)
    b = probe.difference(X, flags, dX, 3e-7, delt=DELT)
    c = probe.difference(X, flags, dX, 1e-8, delt=DELT)
    fwd = probe.difference(X, flags, dX, 1e-8, delt=DELT, side=1)
    bwd = probe.difference(X, flags, dX, 1e-8, delt=DELT, side=-1)
    for k in ("tice", "tiice1", "tiice2", "hice", "gflux", "hflxi", "evapi"):
        j = so.SICE_INOUT.index(k)
        r = J.judge_pair(b[j], c[j], a[j], fwd[j], bwd[j])               # the derivative read at another size
        assert r["pass"] and r["wrong"] == 0 and r["agree"] > 0.8 * b[j].size, (k, r)
        r = J.judge_pair(b[j] * (1 + 1e-4), c[j], a[j], fwd[j], bwd[j])
        assert not r["pass"], (k, r)


def test_the_twin_tangent_is_the_binary128_forward_and_a_spoiled_one_fails():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.Device(0).compute_capability
    except Exception:
        pytest.skip("no card")
    probe = _probe_or_skip()
    from woof.ad.gfsv17.surface import SiceTwin
    X, flags, rng = _columns(n=256, seed=3)
    tw = SiceTwin(X.shape[1])
    scal = tw.scalars(cp.asarray(flags[0]), cp.asarray(flags[1]), cp.asarray(flags[2]), delt=DELT, thsfc_loc=True)
    for rows in (("t1", "q1", "dlwflx", "sfcnsw", "wind", "tice", "tiice1", "tiice2", "hice", "fice"), ("weasd",)):
        dX = _direction(X, rng, rows, size=1e-4 if "weasd" not in rows else 1e-3)
        _, dY = tw.tl(cp.asarray(X), cp.asarray(dX), scal)
        dY = cp.asnumpy(dY)
        a = probe.difference(X, flags, dX, 1e-6, delt=DELT)
        c = probe.difference(X, flags, dX, 1e-8, delt=DELT)
        fwd = probe.difference(X, flags, dX, 1e-8, delt=DELT, side=1)
        bwd = probe.difference(X, flags, dX, 1e-8, delt=DELT, side=-1)
        floor = J.tangent_floor(dY)
        tie = X[NAMES.index("weasd")] == 0 if "weasd" in rows else None
        for j, k in enumerate(so.SICE_INOUT):
            r = J.judge_pair(dY[j], c[j], a[j], fwd[j], bwd[j], tie, floor=floor)
            assert r["pass"] and r["wrong"] == 0 and r["corner_off_a_tie"] == 0, (rows, k, r)
        if "weasd" not in rows:                                          # off the snow's bound: one part in 1e4 fails
            j = so.SICE_INOUT.index("tiice1")
            r = J.judge_pair(dY[j] * (1 + 1e-4), c[j], a[j], fwd[j], bwd[j], floor=floor)
            assert not r["pass"], (rows, r)

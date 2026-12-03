# SPDX-License-Identifier: Apache-2.0
"""The GFS v17 convection chain's binary128 probe (woof.ad.samf_host_probe).

THE BREAKAGE THIS PREVENTS: the chain updates the wind in place (u + dt du beside a 30 m/s word), so a binary64
difference of the wind after convection resolves a pair at one probe size at most, where the centred difference's
own truncation is over the gate's bar: on real 60 km columns the door read a right tangent as 1.38e-06 along the
temperature (bar 1e-6) or could not judge it, while the same derivative read as the tendency passed.  The probe
evaluates the chain's own kernel sources in binary128, where the pair's ratio over its smooth words is 1 to 1e-9
and every word is placed; a tangent off by two parts in 1e6 fails there.

The probe tests need a C++ compiler with libquadmath; the pool tests read WOOF_GFSV17_AD_POOL (a reference pool
of real columns) and need a card.  Each skips with the reason otherwise.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from woof.core import samf_ccpp as S

POOL = os.environ.get("WOOF_GFSV17_AD_POOL")


def _probe_or_skip(precision="binary128"):
    from woof.ad import samf_host_probe as SP
    from woof.ad.gfsv17_drag_photochem.host_probe import HostProbeUnavailable
    try:
        SP.library(precision)
    except HostProbeUnavailable as e:
        pytest.skip(str(e)[:200])
    return SP


# ------------------------------------------------------------------------------ the launch lines (no compiler)
@pytest.mark.parametrize("name", ["deep", "shal"])
def test_every_kernel_parameter_is_given_from_the_sidecar(name):
    from woof.ad import samf_host_probe as SP
    side = json.load(open(os.path.join(S.KERNEL_DIR, f"samf_{name}_ccpp.json"), encoding="utf-8"))
    args, sd, si, ex = SP._launch_plan(side)
    assert len(args.split(", ")) == len(side["params"])
    real = {n for n, _ in SP.REAL}
    for p in side["params"]:
        if p["array"]:
            assert p["name"] in SP.INTS or SP.ALIAS.get(p["name"], p["name"]) in real, p["name"]
    scal = S.SamfGfsV17._scalars(type("X", (), {"s": S.SamfSettings(), "tr": S.GFSV17_TEMPO, "km": 55})(), name == "deep",
                                 360.0, False, False)
    assert set(sd) | set(si) <= set(scal)                               # every scalar is one the launcher passes
    assert len(sd) + len(si) + len(ex) + sum(1 for p in side["params"] if p["array"]) == len(side["params"])


def test_the_chain_s_state_names_are_the_launcher_s():
    from woof.ad import samf_host_probe as SP
    state = {n for n, _ in SP.STATE}
    for k in S.STANDARD_NAMES:
        if k not in S._INT_KEYS:
            assert ("st_cldwrk" if k == "cldwrk" else k) in state, k


# ------------------------------------------------------------------------------------- a column with no convection
def _calm(n=8, km=40):
    """A cold, dry, stable column: neither scheme triggers, so the chain leaves the state as it found it."""
    tr = S.GFSV17_TEMPO
    sig_i = np.linspace(1.0, 0.02, km + 1)[:, None] ** 1.5
    prsi = 1.0e5 * sig_i * np.ones((1, n))
    prsl = 0.5 * (prsi[1:] + prsi[:-1])
    t = np.maximum(250.0 + 0.0 * prsl, 215.0) + np.linspace(0.0, 40.0, km)[:, None]      # warming upward: stable
    phil = np.cumsum(287.05 * t * np.log(prsi[:-1] / prsi[1:]), axis=0)
    gq0 = np.zeros((tr.ntrac, km, n))
    gq0[0] = 1.0e-6
    gq0[tr.ntke - 1] = 1.0e-4
    st = {"gt0": t, "gu0": 5.0 + 0.0 * t, "gv0": 0.0 * t, "gq0": gq0, "clw": np.zeros((tr.nn, km, n)),
          "prsl": prsl, "delp": prsi[:-1] - prsi[1:], "phil": phil, "dot": 0.0 * t, "q": gq0[0].copy(),
          "prevsq": gq0[0].copy(), "tkeh": np.full((km + 1, n), 1.0e-4), "tmf": np.zeros((tr.ntrac, km, n)),
          "psp": prsi[0].copy(), "garea": np.full(n, 3.6e9), "hpbl": np.full(n, 300.0)}
    kints = {"islimsk": np.zeros(n, np.int32), "kcnv": np.zeros(n, np.int32)}
    return st, kints, km, n


@pytest.mark.parametrize("precision", ["binary64", "binary128"])
def test_a_column_with_no_convection_comes_back_unchanged(precision):
    SP = _probe_or_skip(precision)
    st, kints, km, n = _calm()
    y = SP.SamfHostProbe(km, n).values(st, kints, delt=360.0, precision=precision)
    for k in ("gt0", "gu0", "gv0", "gq0"):
        assert np.array_equal(y[k], st[k]), k
    for k in ("ten_t", "ten_u", "ten_v", "rn", "deep_rn", "rainc"):
        assert not np.any(y[k]), k
    assert not np.any(y["kcnv"])
    d = SP.SamfHostProbe(km, n).difference(st, kints, {"gt0": 1e-3 * st["gt0"]}, 1e-6, delt=360.0)
    assert np.allclose(d["gt0"], 1e-3 * st["gt0"], rtol=1e-12) and not np.any(d["gu0"])   # the identity, and no more


# ------------------------------------------------------------------------- real columns (a card and the pool)
def _pool_slot():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    if not POOL or not os.path.isfile(POOL):
        pytest.skip("WOOF_GFSV17_AD_POOL not set")
    _probe_or_skip()
    from woof.ad.gfs_v17 import columns as C
    from woof.ad.gfs_v17 import step as St
    from woof.ad.gfs_v17.check import _dir, deep_copy
    from woof.ad.gfs_v17.pool import DerivPool, pool_shapes, snapshot
    from woof.core import gfs_group as G
    from woof.core import gfs_v17_bind as B
    from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
    from woof.core.gfs_state import GfsState
    pool = C.load_pool(POOL)
    t = pool["physics_timestep_initial_air_temperature"]
    bind = B.GfsV17Bindings(int(t.shape[1]), int(t.shape[0]), numerics="strict",
                            radiation_data=os.environ.get("WOOF_GFS_RADIATION_DATA") or ensure_radiation_data_dir(),
                            drag_overrides={}).bindings()
    ctx = G.StepContext(dt=float(pool["timestep_for_physics"]), kdt=int(pool.get("index_of_timestep", 1)),
                        extra={"dtf": float(pool["timestep_for_dynamics"])})
    state = GfsState(fields=pool)
    for scheme, it in G.physics_schedule():
        if scheme == "samfdeepcnv":
            break
        ctx.iteration = it
        bind[scheme](state, ctx)
        cp.cuda.Device().synchronize()
    twin = St.registered_twins(check_pins=True)["samfdeepcnv"]()
    pre, post = deep_copy(pool), deep_copy(pool)
    ctx.iteration = 0
    bind["samfdeepcnv"](GfsState(fields=post), ctx)
    shapes, lay = pool_shapes(pre), pool_shapes(post)
    own = shapes.pop("__own__") | lay.pop("__own__")
    shapes.update(lay)
    shapes["__own__"] = own
    snap = snapshot(pre, twin.reads)
    x = B.get(pre, "air_temperature")
    v = cp.random.default_rng(37).standard_normal(x.shape) * _dir(x)
    d = DerivPool(shapes)
    d("air_temperature")[...] = v
    twin.tl(snap, d)
    return cp, twin, snap, v, d


def test_the_wind_after_convection_has_the_binary128_derivative_along_the_temperature():
    cp, twin, snap, v, d = _pool_slot()
    from woof.ad.gfs_v17 import hp_judge as J
    coarse, fine = J.JUDGE_SIZES
    fd = twin.forward_difference_hp(snap, "air_temperature", v, (coarse, fine))
    fwd = twin.forward_difference_hp(snap, "air_temperature", v, (fine,), side=1)[fine]
    bwd = twin.forward_difference_hp(snap, "air_temperature", v, (fine,), side=-1)[fine]
    for o in ("x_wind", "y_wind", "tendency_of_x_wind", "tendency_of_y_wind", "air_temperature"):
        tl = cp.asnumpy(d(o))
        j = J.judge_pair(tl, fd[fine][o], fd[coarse][o], fwd[o], bwd[o])
        assert j["pass"] and j["corner_off_a_tie"] == 0 and j["wrong"] <= 1e-5 * j["words"], (o, j)
        assert abs(j["ratio_over_smooth_words"] - 1) < 1e-7, (o, j)
        assert j["agree"] > 0.99 * j["words"], (o, j)
        spoiled = J.judge_pair(tl * (1 + 2e-6), fd[fine][o], fd[coarse][o], fwd[o], bwd[o])
        assert not spoiled["pass"], (o, spoiled)                         # two parts in 1e6: over the ratio bar

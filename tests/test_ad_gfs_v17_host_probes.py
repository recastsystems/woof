# SPDX-License-Identifier: Apache-2.0
"""The binary128 probes of GFS v17 photochemistry and SA-TKE-EDMF, and the word judge they feed.

THE BREAKAGE THIS PREVENTS: ``GFS_photochemistry`` returns ten = (new - old) / dt and ``satmedmfvdifq`` forms its
temperature tendency as (f1 - t1) * rdt, so the binary64 forward keeps ulp(state) / dt of such a word.  A finite
difference of that forward read a correct tangent as wrong on real 60 km columns (the door failed both schemes) and
could as well read a wrong one as right.  The probes evaluate the same kernel sources in binary128, where a
difference resolves every word; hp_judge fails a tangent that misses a term there and counts, by name, the words no
difference can judge.

The probe tests need a C++ compiler with libquadmath and skip, with the reason, where there is none.
"""
from __future__ import annotations

import numpy as np
import pytest

from woof.ad.gfs_v17 import hp_judge as J

EPS = np.finfo(np.float64).eps


# ------------------------------------------------------------------------------------------ the judge (no compiler)
def _words(seed=3, shape=(6, 40)):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape) * 10.0 ** rng.uniform(-18, -6, shape)        # words over twelve decades


def test_a_right_tangent_agrees_at_every_word():
    t = _words()
    j = J.judge_pair(t, t * (1 + 1e-9), t * (1 + 1e-8))
    assert j["pass"] and j["agree"] == t.size and j["wrong"] == 0 and abs(j["ratio"] - 1) < 1e-8


def test_a_factor_of_one_part_in_1e4_fails():
    t = _words()
    fd = t / (1 + 1e-4)
    j = J.judge_pair(t, fd, fd, fd, fd, floor=0.0)
    assert not j["pass"] and j["wrong"] == t.size and j["ratio_shift"] > 1e-6
    # with the tangent's own rounding floor the words sixteen decades under the pair are not judged, the rest are
    j = J.judge_pair(t, fd, fd, fd, fd)
    assert not j["pass"] and j["wrong"] > 0.5 * t.size


def test_a_missing_term_fails_however_small_its_words_and_rounding_sized_gaps_are_counted():
    t = _words()
    small = np.abs(t) < 1e-12 * np.max(np.abs(t))
    assert small.sum() > 10
    missing = np.where(small, 0.0, t)                       # the tangent has no term at the small words
    j = J.judge_pair(missing, t, t, t, t, floor=0.0)
    assert j["wrong"] == int(small.sum())
    share = float(np.sqrt(np.sum(t[small] ** 2) / np.sum(t ** 2)))
    assert j["pass"] == (share < J.WRONG_WORD_SHARE)        # the slot gate's rule: below the share they are counted
    # a term that is the whole pair
    j = J.judge_pair(np.zeros_like(t), t, t, t, t)
    assert not j["pass"] and j["wrong"] == t.size
    # parts in 1e3 of words far under their pair (the tangent's own rounding of a (d new - d old) / dt word): counted
    noisy = np.where(small, t * (1 + 7e-4), t)
    j = J.judge_pair(noisy, t, t, t, t, floor=0.0)
    assert j["pass"] and j["wrong"] == int(small.sum()) and j["worst_relative_gap"] < J.WRONG_WORD_BAND


def test_a_kink_at_the_state_is_a_held_side_only_when_the_tangent_is_one_side():
    t = np.ones((3, 8))
    fwd, bwd = np.ones((3, 8)), np.full((3, 8), 3.0)        # a clamp the state sits on: slope 1 one side, 3 the other
    cen = 0.5 * (fwd + bwd)
    j = J.judge_pair(t, cen, cen, fwd, bwd)
    assert j["pass"] and j["held_side_at_the_state"] == t.size and j["wrong"] == 0
    tie = np.zeros(8, dtype=bool)
    tie[:3] = True
    j = J.judge_pair(2.5 * t, cen, cen, fwd, bwd, tie)      # neither side: a corner, excused on a tie alone
    assert not j["pass"] and j["corner_on_a_zero_or_tie"] == 9 and j["corner_off_a_tie"] == 15
    j = J.judge_pair(2.5 * t, cen, cen, fwd, bwd, np.ones(8, dtype=bool))
    assert j["pass"] and j["corner_on_a_zero_or_tie"] == t.size


def test_a_switch_inside_the_step_is_counted_and_never_agreement():
    t = np.ones((2, 5))
    j = J.judge_pair(t, 4.0 * t, 9.0 * t)
    assert j["pass"] and j["agree"] == 0 and j["switch_inside_the_larger_step"] == t.size


def test_smooth_along_the_direction_is_excused_on_a_tie_and_wrong_off_it():
    t = np.ones((2, 6))
    fd = -t                                                 # odd along the direction: both slopes equal, not the tangent
    tie = np.array([True, True, False, False, False, False])
    j = J.judge_pair(t, fd, fd, fd, fd, tie)
    assert j["smooth_along_the_direction_on_a_tie"] == 4 and j["wrong"] == 8 and not j["pass"]
    assert J.judge_pair(t, fd, fd, fd, fd, np.ones(6, dtype=bool))["pass"]


def test_live_words_leave_zeros_and_level_ties_alone():
    x = np.array([[0.0, 1e-3, 2.0, 1.0], [0.0, 1e-3, 3.0, 0.5], [5.0, 1e-3, 4.0, 0.25]])     # (level, column)
    live = J.live_words(x, 1.0)
    assert live.astype(int).tolist() == [[0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 1, 1]]
    q = np.zeros((2, 3, 2))                                                               # (tracer, level, column)
    q[0] = [[1.5, 2.0], [2.0, 2.0], [3.0, 2.5]]
    q[1] = 1e5 * q[0]
    scale = np.array([1.0, 1e5])[:, None, None]
    assert J.live_words(q, scale)[0].astype(int).tolist() == [[1, 0], [1, 0], [1, 1]]
    assert (J.live_words(q, scale)[0] == J.live_words(q, scale)[1]).all()


# ------------------------------------------------------------------------------------------------- photochemistry
def _probe_or_skip(module, precision="binary128"):
    from woof.ad.gfsv17_drag_photochem.host_probe import HostProbeUnavailable
    try:
        module.library(precision)
    except HostProbeUnavailable as e:
        pytest.skip(str(e)[:200])


def _photo(ncol=12, nlev=40, seed=0):
    """Columns and forcing tables of the right shape and size: ozone 3e-8 to 8e-6 kg/kg, a six-coefficient ozone
    table with a negative loss term and an overhead-column coefficient, and the vapour table."""
    from woof.ad.gfsv17_drag_photochem import photochem_host_probe as PH
    rng = np.random.default_rng(seed)
    sig = np.linspace(0.995, 0.003, nlev)[:, None]
    ps = 1.0e5 + 2.0e3 * rng.standard_normal(ncol)
    p = sig * ps
    dp = np.abs(np.gradient(p, axis=0))
    t = 215.0 + 75.0 * sig ** 0.8 + rng.standard_normal((nlev, ncol))
    oz = 3.0e-8 + 8.0e-6 * np.exp(-((np.log(p) - np.log(1.0e3)) / 1.2) ** 2) * (1 + 0.1 * rng.random((nlev, ncol)))
    q = 2.0e-6 + 1.0e-2 * sig ** 3 * (1 + 0.1 * rng.random((nlev, ncol)))
    nlat, nlf, ncf, ntime = 9, 30, 6, 2
    plog = np.log(np.geomspace(1.05e5, 10.0, nlf))                      # decreasing, as the file's
    data = np.zeros((ntime, ncf, nlf, nlat))                            # memory order = Fortran (nlat, nlev, ncf, ntime)
    data[:, 0] = 1e-13 * (1 + rng.random((ntime, nlf, nlat)))           # production
    data[:, 1] = -1e-7 * (1 + rng.random((ntime, nlf, nlat)))           # loss frequency (negative)
    data[:, 2] = 1e-14 * rng.standard_normal((ntime, nlf, nlat))        # temperature term
    data[:, 3] = 1e-16 * (1 + rng.random((ntime, nlf, nlat)))           # overhead-column term
    data[:, 4] = 230.0 + 5.0 * rng.random((ntime, nlf, nlat))           # reference temperature
    data[:, 5] = 4e-6 * (1 + rng.random((ntime, nlf, nlat)))            # reference ozone
    hnlf = 20
    hplog = np.log(np.geomspace(1.0e4, 10.0, hnlf))
    hdata = np.zeros((ntime, 3, hnlf, nlat))
    hdata[:, 0] = 1e-14 * rng.random((ntime, hnlf, nlat))
    hdata[:, 1] = 1e8 * (1 + rng.random((ntime, hnlf, nlat)))           # relaxation time, s
    hdata[:, 2] = 3e-6 * (1 + rng.random((ntime, hnlf, nlat)))
    lats = np.linspace(-80.0, 80.0, nlat)
    tables = {"lat": np.linspace(-70.0, 70.0, ncol), "oz_lat": lats, "oz_plog": plog, "oz_data": data,
              "h_lat": lats, "h_plog": hplog, "h_data": hdata}
    probe = PH.PhotochemHostProbe(tables, {"oz": (nlat, nlf, ncf), "h": (nlat, hnlf, 3)})
    clock = ((1, 2, 0.3, 0.7), (1, 2, 0.3, 0.7))
    return probe, {"p": p, "dp": dp, "t": t, "oz": oz, "q": q}, clock, rng


def test_photochemistry_binary64_keeps_a_step_of_the_ozone_and_binary128_resolves_it():
    from woof.ad.gfsv17_drag_photochem import photochem_host_probe as PH
    _probe_or_skip(PH)
    probe, x, clock, rng = _photo()
    dt = 360.0
    v = {"dp": x["dp"] * 1e-3 * rng.standard_normal(x["dp"].shape)}
    d64 = probe.difference(x, dt, clock, v, 1e-6, precision="binary64")["ten_oz"]
    a = probe.difference(x, dt, clock, v, 1e-6)["ten_oz"]
    b = probe.difference(x, dt, clock, v, 1e-8)["ten_oz"]
    # the overhead column: every level under the top one answers, linearly
    moving = b != 0
    assert moving.sum() >= (x["p"].shape[0] - 1) * x["p"].shape[1]
    assert np.max(np.abs(a - b)[moving] / np.abs(b)[moving]) < 1e-9
    # the binary64 forward cannot hold that response: under one step of the ozone at most words
    still = (d64 == 0) & moving
    assert still.sum() > 0.5 * moving.sum()
    step = np.spacing(x["oz"]) / dt
    assert np.all(np.abs(b[still]) * 2e-6 < step[still])
    # and where it does move, it moves by whole steps: no judgement of a tangent there either
    off = moving & ~still
    assert np.all(np.abs(d64 - b)[off] * 2e-6 <= 1.01 * step[off])


def test_photochemistry_binary64_host_build_is_binary128_to_rounding_of_the_ozone():
    from woof.ad.gfsv17_drag_photochem import photochem_host_probe as PH
    _probe_or_skip(PH)
    _probe_or_skip(PH, "binary64")
    probe, x, clock, _ = _photo(seed=1)
    y64 = probe.values(x, 360.0, clock, precision="binary64")
    y128 = probe.values(x, 360.0, clock)
    assert np.all(np.abs(y64["ten_oz"] - y128["ten_oz"]) <= 4 * np.spacing(x["oz"]) / 360.0)
    assert np.all(np.abs(y64["ten_q"] - y128["ten_q"]) <= 4 * np.spacing(x["q"]) / 360.0)
    assert np.any(y128["ten_oz"] != 0) and np.any(y128["ten_q"] != 0)


def test_photochemistry_judge_fails_a_tangent_without_the_overhead_column_term():
    from woof.ad.gfsv17_drag_photochem import photochem_host_probe as PH
    _probe_or_skip(PH)
    probe, x, clock, rng = _photo(seed=2)
    v = {"dp": x["dp"] * 1e-3 * rng.standard_normal(x["dp"].shape)}
    a = probe.difference(x, 360.0, clock, v, 1e-6)["ten_oz"]
    b = probe.difference(x, 360.0, clock, v, 1e-8)["ten_oz"]
    fwd = probe.difference(x, 360.0, clock, v, 1e-8, side=1)["ten_oz"]
    bwd = probe.difference(x, 360.0, clock, v, 1e-8, side=-1)["ten_oz"]
    # the response is linear in the thickness: the difference at another size is its derivative
    assert J.judge_pair(a, b, a, fwd, bwd)["pass"]
    j = J.judge_pair(np.zeros_like(b), b, a, fwd, bwd)                  # the binary64 forward's reading: nothing
    assert not j["pass"] and j["wrong"] == int(np.sum(b != 0))


# --------------------------------------------------------------------------------------------------- SA-TKE-EDMF
def _fpvs_table():
    """The saturation table by its formula (funcphys fpvs, 7501 words over 180-330 K), in binary64."""
    rv, hvap, hfus, ttp = 461.5, 2.5e6, 3.3358e5, 273.16
    t = 180.0 + np.arange(7501) * ((330.0 - 180.0) / 7500.0)
    tr = ttp / t
    dl, di = 1846.0 - 4185.5, 1846.0 - 2106.0
    al, ai = -dl / rv, -di / rv
    bl, bi = al + hvap / (rv * ttp), ai + (hvap + hfus) / (rv * ttp)
    pvl = 610.78 * tr ** al * np.exp(bl * (1.0 - tr))
    pvi = 610.78 * tr ** ai * np.exp(bi * (1.0 - tr))
    w = np.clip((t - (ttp - 20.0)) / 20.0, 0.0, 1.0)
    return np.where(t >= ttp, pvl, np.where(t < ttp - 20.0, pvi, w * pvl + (1.0 - w) * pvi))


def _columns(n=6, k=40, nt=10, seed=0):
    """Daytime convective boundary layers under a stable troposphere, in run_device's packing (GFS v17 TEMPO's
    tracer order: vapour, cloud water, ..., TKE at nt - 1, ozone last)."""
    rng = np.random.default_rng(seed)
    g, rd, cp_ = 9.80665, 287.05, 1004.6
    ps = 1.0e5 + 500.0 * rng.standard_normal(n)
    sig_i = np.linspace(1.0, 0.02, k + 1) ** 1.6
    prsi = ps[:, None] * sig_i[None, :]
    prsl = 0.5 * (prsi[:, 1:] + prsi[:, :-1])
    tsfc = 296.0 + rng.standard_normal(n)
    zl = np.zeros((n, k))
    zi = np.zeros((n, k + 1))
    t = np.zeros((n, k))
    for j in range(k):
        tj = np.maximum(tsfc - 6.5e-3 * zi[:, j], 212.0)
        dz = rd * tj / g * np.log(prsi[:, j] / prsi[:, j + 1])
        zl[:, j] = zi[:, j] + 0.5 * dz
        zi[:, j + 1] = zi[:, j] + dz
        t[:, j] = np.maximum(tsfc - 6.5e-3 * zl[:, j], 212.0) + 0.05 * rng.standard_normal(n)
    q = np.zeros((n, k, nt))
    q[:, :, 0] = 1.2e-2 * np.exp(-zl / 2500.0) + 3e-6                    # vapour
    q[:, :, nt - 2] = 0.3 * np.exp(-zl / 800.0) + 1e-4                   # TKE
    q[:, :, nt - 1] = 5e-8 + 6e-6 * np.exp(-((zl - 22000.0) / 6000.0) ** 2)
    u = 4.0 + 12.0 * (1 - np.exp(-zl / 3000.0)) + 0.2 * rng.standard_normal((n, k))
    v = 1.0 + 3.0 * (1 - np.exp(-zl / 5000.0)) + 0.2 * rng.standard_normal((n, k))
    spd1 = np.hypot(u[:, 0], v[:, 0])
    sfc = np.stack([(ps / 1.0e5) ** (rd / cp_), np.full(n, -0.05), np.full(n, 5.0), tsfc + 2.0, np.full(n, 0.08),
                    np.full(n, 6e-5), 0.09 + 0.01 * rng.random(n), spd1, 0.7 * u[:, 0], 0.7 * v[:, 0],
                    np.full(n, 9.0), np.full(n, 7.5), np.ones(n), np.full(n, 3.6e9), np.full(n, 0.4),
                    np.full(n, 0.5)], axis=1)
    return {"u": u, "v": v, "t": t, "q": q, "swh": 2e-5 * np.exp(-zl / 8000.0), "hlw": -2.5e-5 * np.ones((n, k)),
            "prsi": prsi, "prsl": prsl, "prslk": (prsl / 1.0e5) ** (rd / cp_), "phii": g * zi, "phil": g * zl,
            "sfc": sfc}


def _fh_direction(x):
    d = np.zeros_like(x["sfc"])
    d[:, 11] = 0.3 * x["sfc"][:, 11]                                     # the Monin-Obukhov function for heat
    return {"sfc": d}


def test_satmedmf_binary64_reads_another_slope_above_the_boundary_layer_and_binary128_the_derivative():
    from woof.ad.gfs_v17 import satmedmf_host_probe as SP
    _probe_or_skip(SP)
    _probe_or_skip(SP, "binary64")
    probe = SP.SatmedmfHostProbe(table=_fpvs_table())
    x = _columns()
    dt = 360.0
    y = probe.values(x, dt, precision="binary64")
    assert all(np.all(np.isfinite(a)) for a in y.values()) and np.any(y["tdt"] != 0)
    v = _fh_direction(x)
    a = probe.difference(x, dt, v, 1e-6)["tdt"]
    b = probe.difference(x, dt, v, 1e-8)["tdt"]
    smooth = (b != 0) & (np.abs(a - b) <= 1e-6 * np.abs(b))
    assert smooth.sum() > 0.9 * b.size                                   # the surface stability reaches every level
    step = np.spacing(x["t"]) / dt                                       # what (f1 - t1) * rdt keeps of a word
    # a small probe: binary64 reads another slope at most words, and never further off than a few steps of T
    d64 = probe.difference(x, dt, v, 1e-6, precision="binary64")["tdt"]
    off = smooth & (np.abs(d64 - b) > 0.02 * np.abs(b))
    assert off.sum() > 100
    assert np.all(np.abs(d64 - b)[off] * 2e-6 <= 8 * step[off])
    # a probe large enough that a step is nothing: binary64 has the derivative, where it can be large enough
    d64 = probe.difference(x, dt, v, 1e-4, precision="binary64")["tdt"]
    held = smooth & (np.abs(b) * 2e-4 > 1e6 * step)
    assert held.sum() >= 6 and np.all(np.abs(d64 - b)[held] <= 1e-5 * np.abs(b)[held])


def test_satmedmf_binary64_host_build_is_the_card_unit_word_for_word():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.Device(0).compute_capability
    except Exception:
        pytest.skip("no card")
    from woof.ad.gfs_v17 import satmedmf_host_probe as SP
    from woof.core import satmedmf
    _probe_or_skip(SP, "binary64")
    x = _columns(n=64, seed=4)
    out = satmedmf.run_device({k: cp.asarray(np.asfortranarray(a)) for k, a in x.items()}, dt=360.0, strict=True,
                              options="gfs_v17_tempo")
    host = SP.SatmedmfHostProbe().values(x, 360.0, precision="binary64")
    for key in ("du", "dv", "tdt", "rtg", "hpbl", "dkt", "dku", "sflux"):
        assert np.array_equal(cp.asnumpy(out[key]), host[key]), key
    assert np.array_equal(cp.asnumpy(out["kpbl"]), host["kpbl"])


def test_satmedmf_judge_fails_the_binary64_slope_where_binary128_has_the_derivative():
    from woof.ad.gfs_v17 import satmedmf_host_probe as SP
    _probe_or_skip(SP)
    _probe_or_skip(SP, "binary64")
    probe = SP.SatmedmfHostProbe(table=_fpvs_table())
    x = _columns(seed=2)
    v = _fh_direction(x)
    a = probe.difference(x, 360.0, v, 1e-6)["tdt"]
    b = probe.difference(x, 360.0, v, 3e-7)["tdt"]
    c = probe.difference(x, 360.0, v, 1e-8)["tdt"]
    fwd = probe.difference(x, 360.0, v, 1e-8, side=1)["tdt"]
    bwd = probe.difference(x, 360.0, v, 1e-8, side=-1)["tdt"]
    right = J.judge_pair(b, c, a, fwd, bwd)                              # the derivative, read at another size
    assert right["pass"] and right["wrong"] == 0
    d64 = probe.difference(x, 360.0, v, 1e-6, precision="binary64")["tdt"]
    j = J.judge_pair(d64, c, a, fwd, bwd)                                # what the binary64 forward says it is
    assert j["wrong"] > 100 and not j["pass"]

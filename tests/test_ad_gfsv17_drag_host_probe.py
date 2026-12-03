# SPDX-License-Identifier: Apache-2.0
"""The GFS v17 drag's binary128 probe (woof.ad.gfsv17_drag_photochem.host_probe).

THE BREAKAGE THIS PREVENTS: the non-orographic drag forms its tendencies of u, v and T as (mixed state - state) / dt,
so the binary64 forward keeps ulp(state) / dt a word.  A finite difference of that forward read a correct tangent as
wrong at thousands of small words (the door failed the drag on 12 and 10 pairs of two real pools) and could as well
read a wrong one as right.  The probe evaluates the same kernel source in binary128, where a difference resolves
every word: a correct tangent agrees at every word, and a tangent that misses a term fails.

The deck tests read WOOF_GFSV17_DRAG_DECK (the drag reference test's deck of real 60 km columns, with the Fortran's
outputs); without it they skip, as tests/test_gfs_v17_drag.py does.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from woof.ad.gfsv17_drag_photochem import host_probe as HP
from woof.core import ugwpv1_gsldrag as m

DECK = os.environ.get("WOOF_GFSV17_DRAG_DECK")
N = 256


def _probe_or_skip(precision):
    try:
        HP.library(precision)
    except HP.HostProbeUnavailable as e:
        pytest.skip(str(e)[:200])


class _Drag:
    """What DragHostProbe reads of a GfsV17Drag, without a card."""

    def __init__(self, zu, settings):
        self.levels = len(zu)
        self.settings = settings
        self.tables = m.ngw_tables(zu, settings)


def _deck(n=N):
    if not DECK or not os.path.isfile(DECK):
        pytest.skip("WOOF_GFSV17_DRAG_DECK not set")
    z = dict(np.load(DECK))
    s = m.GfsV17DragSettings.for_mesh(float(np.sqrt(np.mean(z["area"]))))
    cols = {k: np.ascontiguousarray(z[k][..., :n]) for k in
            m.MASS_FIELDS + m.INTERFACE_FIELDS + m.SURFACE_FIELDS + ("kpbl", "vtype")}
    stat = {k: np.ascontiguousarray(z[k][..., :n]) for k in m.STATIC_FIELDS + m.STATIC_PLANES}
    return z, s, cols, stat, float(z.get("dtp", 150.0))


# ---------------------------------------------------------------------------------------------- the judge (no card)
def test_judge_passes_a_right_tangent_and_fails_one_missing_a_term():
    rng = np.random.default_rng(3)
    t = rng.standard_normal((5, 40)) * 10.0 ** rng.uniform(-18, -6, (5, 40))      # words over twelve decades
    fd = t * (1 + 1e-9 * rng.standard_normal(t.shape))
    j = HP.judge(t, fd, fd * (1 + 1e-8))
    assert j["pass"] and j["agree"] == t.size and abs(j["ratio"] - 1) < 1e-8
    missing = t.copy()
    missing[2, 7] *= 0.5                                                            # one small word, half its term
    j = HP.judge(missing, fd, fd * (1 + 1e-8))
    assert not j["pass"] and j["differ_converged"] == 1 and j["examples"][0]["index"] == [2, 7]
    assert j["worst_relative_gap"] == pytest.approx(0.5, rel=1e-6)


def test_judge_counts_a_switch_inside_the_larger_step_and_never_passes_it_as_agreement():
    t = np.array([1.0, 2.0, 3.0])
    fine, coarse = np.array([1.0, 2.0, 3.3]), np.array([1.0, 2.0, 5.0])            # the two sizes disagree at word 2
    j = HP.judge(t, fine, coarse)
    assert j["pass"] and j["agree"] == 2 and j["switch_inside_the_larger_step"] == 1


def test_judge_allowance_is_per_word():
    t = np.array([1e-10, 1e-10])
    fd = np.array([1e-10 + 3e-16, 1e-10 + 3e-16])
    assert not HP.judge(t, fd, fd)["pass"]
    j = HP.judge(t, fd, fd, allowance=np.array([4e-16, 0.0]))
    assert not j["pass"] and j["differ_converged"] == 1 and j["examples"][0]["index"] == [1]


def test_tangent_floor_is_sixteen_ulps_of_the_pairs_largest_word():
    t = np.array([[1e-3, -4e-3], [1e-20, 0.0]])
    assert HP.tangent_floor(t) == pytest.approx(16 * np.finfo(np.float64).eps * 4e-3)
    # a residue twenty decades under the pair beside a difference of exactly zero is the tangent's rounding ...
    fd = np.array([[1e-3, -4e-3], [0.0, 0.0]])
    assert not HP.judge(t, fd, fd)["pass"]
    assert HP.judge(t, fd, fd, allowance=HP.tangent_floor(t))["pass"]
    # ... and a term of 1e-12 of the pair is not
    t[1, 1] = 4e-15
    assert not HP.judge(t, fd, fd, allowance=HP.tangent_floor(t))["pass"]


def test_unknown_precision_is_refused():
    with pytest.raises(ValueError, match="binary128"):
        HP.library("binary80")


def test_no_compiler_stops_with_the_reason(monkeypatch):
    monkeypatch.setattr(HP, "_LIBS", {})
    monkeypatch.setenv("WOOF_HOST_CXX", "")
    monkeypatch.setattr(HP.shutil, "which", lambda name: None)
    with pytest.raises(HP.HostProbeUnavailable, match="C\\+\\+ compiler"):
        HP.library("binary128")


# --------------------------------------------------------------------------------- the host build is the forward
def test_host_binary64_is_the_fortran_and_binary128_is_the_same_function():
    z, s, cols, stat, dtp = _deck()
    _probe_or_skip("binary64")
    _probe_or_skip("binary128")
    probe = HP.DragHostProbe(_Drag(z["zu"], s))
    y64 = probe.values(cols, stat, dtp, precision="binary64")
    y128 = probe.values(cols, stat, dtp)
    port = {"du_ngw": "dudt_ngw", "dv_ngw": "dvdt_ngw", "dt_ngw": "dtdt_ngw", "dusfc": "dusfcg", "dvsfc": "dvsfcg",
            "tau_ngw": "tau_ngw"}
    for k, ref in port.items():
        r = z["ref64_" + ref][..., :N]
        scale = float(np.max(np.abs(r)))
        # the reference test's own bars (tests/test_gfs_v17_drag.py): the host build is the Fortran to rounding
        assert float(np.max(np.abs(y64[k] - r))) <= (1e-10 if k == "dt_ngw" else 1e-11) * scale, k
        assert float(np.max(np.abs(y128[k] - r))) <= 1e-9 * scale, k


def test_the_binary64_tendencies_keep_a_step_of_the_state_and_binary128_does_not():
    """The cause, read from the forward: the wind tendency is rdtp * (mixed wind - wind), so times dt it is a whole
    number of half-ulps of the wind in binary64; in binary128 it is not.  (Half an ulp: the mixed wind may sit one
    binade under the wind.)"""
    z, s, cols, stat, dtp = _deck()
    _probe_or_skip("binary64")
    _probe_or_skip("binary128")
    probe = HP.DragHostProbe(_Drag(z["zu"], s))
    y64 = probe.values(cols, stat, dtp, precision="binary64")
    y128 = probe.values(cols, stat, dtp)
    def whole(field, out):
        # below the top level (its tendency is the flux divergence itself), winds over 1 m/s, words of under 1e12
        # steps (so a whole number is told from a fraction within 1e-3 + the product's own rounding)
        x = cols[field][:-1]
        half_ulp = 0.5 * np.spacing(np.abs(x))
        s64, s128 = y64[out][:-1] * dtp / half_ulp, y128[out][:-1] * dtp / half_ulp
        live = (s64 != 0) & (np.abs(x) > 1.0) & (np.abs(s64) < 1e12)
        tol = 1e-3 + 4e-15 * np.abs(s64[live])
        return (int(np.sum(live)), float(np.mean(np.abs(s64[live] - np.rint(s64[live])) <= tol)),
                float(np.mean(np.abs(s128[live] - np.rint(s128[live])) <= tol)))

    for field, out in (("u", "du_ngw"), ("v", "dv_ngw")):
        n, whole64, whole128 = whole(field, out)
        assert n > 1000, (out, n)
        assert whole64 > 0.999, (out, whole64)
        assert whole128 < 0.02, (out, whole128)
    # the temperature tendency is the same difference PLUS the dissipation heating, a smooth term added after: no
    # word of it shows the step, which is why the door's own step detector (a word still at one size) cannot see it
    n, whole64, _ = whole("t", "dt_ngw")
    assert n > 1000 and whole64 < 0.02, (n, whole64)


# ------------------------------------------------------------------------- the tangent against binary128 (a card)
def _card():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    return cp


@pytest.mark.parametrize("name", ["u", "q", "prsl"])
def test_the_tangent_is_the_binary128_forwards_derivative_at_every_word(name):
    z, s, cols, stat, dtp = _deck()
    _probe_or_skip("binary128")
    cp = _card()
    from woof.ad.gfsv17_drag_photochem.drag import OUTPUTS, GfsV17DragTwin
    drag = m.GfsV17Drag(z["zu"], s, precision="double", threads=N)
    twin = GfsV17DragTwin(drag)
    rng = np.random.default_rng(11)
    x = cols[name]
    v = rng.standard_normal(x.shape) * (np.abs(x) + 1e-3 * float(np.sqrt(np.mean(x * x))))
    dcols = {k: cp.asarray(a) for k, a in cols.items()}
    dstat = {k: cp.asarray(a) for k, a in stat.items()}
    _, tan = twin.tl(dcols, dstat, dtp, {name: cp.asarray(v)})
    probe = HP.DragHostProbe(drag)
    fine = probe.difference(cols, stat, dtp, {name: v}, 1e-8)
    coarse = probe.difference(cols, stat, dtp, {name: v}, 1e-6)
    eps = float(np.finfo(np.float64).eps)
    for o in OUTPUTS:
        t = cp.asnumpy(tan[o])
        # the tangent's own binary64 rounding: 16 ulps of the pair's largest word, and where it cancels the
        # direction itself (u -> du/dt) 8 eps |du| / dt
        allow = HP.tangent_floor(t) + (8.0 * eps * np.abs(v) / dtp if (name, o) == ("u", "du_ngw") else 0.0)
        j = HP.judge(t, fine[o], coarse[o], allowance=allow)
        assert j["pass"], (name, o, j)
        if "ratio" in j:
            assert abs(j["ratio"] - 1.0) <= 1e-6, (name, o, j["ratio"])


def test_a_tangent_missing_the_orographic_part_fails_against_binary128():
    """The negative control: the twin's held-orographic option zeroes the orographic drag's tangent while the forward
    keeps it; the probe must say so."""
    z, s, cols, stat, dtp = _deck()
    _probe_or_skip("binary128")
    cp = _card()
    from woof.ad.gfsv17_drag_photochem.drag import GfsV17DragTwin
    drag = m.GfsV17Drag(z["zu"], s, precision="double", threads=N)
    twin = GfsV17DragTwin(drag, held_orographic=True)
    rng = np.random.default_rng(11)
    v = rng.standard_normal(cols["u"].shape) * (np.abs(cols["u"]) + 1e-2)
    _, tan = twin.tl({k: cp.asarray(a) for k, a in cols.items()}, {k: cp.asarray(a) for k, a in stat.items()}, dtp,
                     {"u": cp.asarray(v)})
    probe = HP.DragHostProbe(drag)
    fine = probe.difference(cols, stat, dtp, {"u": v}, 1e-8)
    coarse = probe.difference(cols, stat, dtp, {"u": v}, 1e-6)
    j = HP.judge(cp.asnumpy(tan["du_oro"]), fine["du_oro"], coarse["du_oro"],
                 allowance=HP.tangent_floor(fine["du_oro"]))
    assert not j["pass"] and j["differ_converged"] > 100, j

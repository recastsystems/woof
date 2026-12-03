# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 slot gate's higher-precision look at flagged words (woof.ad.gfs_v17.check.resolved_in_higher_precision).

THE BREAKAGE THIS PREVENTS, both ways.  A forward that forms a tendency as (new state - old state) / dt keeps
ulp(state) / dt of each word; with a smooth term added after, a binary64 difference reads the smooth term alone and
is steady at every size.  (a) A RIGHT tangent failed the gate there as "differs from a smooth forward" (the GFS v17
drag on real columns: 12 and 10 pairs of two pools).  (b) Nothing in a binary64 difference could tell that tangent
from a wrong one.  With the forward's own source evaluated in higher precision (a twin's ``forward_difference_hp``)
the right tangent is cleared and a tangent missing a term still fails; a twin without it, or one whose evaluation
cannot be built, clears nothing.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

X0 = 250.0          # the "state": ulp 2.84e-14, so the tendency below keeps 7.9e-17 a word
DT = 360.0


# --------------------------------------------------------------------------------------------- the rule (no card)
def test_only_agreement_with_the_higher_precision_difference_clears_a_word():
    from woof.ad.gfs_v17.check import resolved_in_higher_precision
    t = np.array([[3e-16, 3e-16, 3e-16, 3e-16]])
    wrong = np.array([[True, True, True, False]])
    fine = np.array([[3e-16 * (1 + 2e-7), 1e-16, 3e-16, 3e-16]])       # right; another derivative; right; not flagged
    coarse = np.array([[3e-16 * (1 + 2e-7), 1e-16, 9e-16, 3e-16]])     # ... but word 2 is not converged
    got = resolved_in_higher_precision(t, wrong, coarse, fine)
    assert got.tolist() == [[True, False, False, False]]


# ------------------------------------------------------------------------------------------- the gate (a card)
def _cupy():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    return cp


def _kept(n):
    """Every eighth column forms its output as a state difference; the others are plainly smooth and a thousand
    times larger, as the drag's resolved words are beside its small ones."""
    return (np.arange(n) % 8) == 0


class _Twin:
    slot = "toy"
    switches = "toy"
    reads = ("xin",)
    inputs = ("xin",)
    outputs = ("yout",)

    def __init__(self, cp, n, *, missing=1.0, hp="exact"):
        self.cp, self.kept = cp, cp.asarray(_kept(n))
        self.missing = missing
        if hp == "exact":
            self.forward_difference_hp = self._hp
        elif hp == "broken":
            self.forward_difference_hp = self._hp_broken

    def inputs_for(self, f):
        return self.inputs

    def outputs_for(self, f):
        return self.outputs

    def _deriv(self, x):
        cp = self.cp
        # d/dx of ((X0 + 1e-13 sin x) - X0) / DT + 1e-16 x in real arithmetic; ``missing`` scales the first term
        return cp.where(self.kept, self.missing * 1e-13 * cp.cos(x) / DT + 1e-16, 1e-13 * cp.exp(x))

    def tl(self, f, d):
        d("yout")[...] = self._deriv(f["xin"]) * d("xin")

    def ad(self, f, a):
        a("xin")[...] += self._deriv(f["xin"]) * a("yout")
        a("yout")[...] = 0.0

    def _hp(self, f, name, v, sizes):
        # the forward's function without the binary64 state step (the increment is never added to X0), its centred
        # difference written without its own cancellation: sin(x + s) - sin(x - s) = 2 cos x sin s, and exp likewise
        cp = self.cp
        x, v = cp.asnumpy(f["xin"]), cp.asnumpy(v)
        kept = cp.asnumpy(self.kept)

        def diff(h):
            s = h * v
            return np.where(kept, (1e-13 * np.cos(x) * np.sin(s) / DT + 1e-16 * s) / h,
                            1e-13 * np.exp(x) * np.sinh(s) / h)
        return {h: {"yout": diff(h)} for h in sizes}

    def _hp_broken(self, f, name, v, sizes):
        raise RuntimeError("no compiler on this machine")


def _gates(cp, twin, n):
    from woof.ad.gfs_v17.check import slot_gates
    x = np.random.default_rng(5).uniform(0.5, 1.0, n)
    kept = cp.asarray(_kept(n))
    pool = {"xin": cp.asarray(x), "yout": cp.zeros(n),
            "physics_timestep_initial_air_temperature": cp.full((2, n), 280.0)}

    def binding(state, ctx):
        f = state.fields
        z = f["xin"]
        f["yout"][...] = cp.where(kept, ((X0 + 1e-13 * cp.sin(z)) - X0) / DT + 1e-16 * z, 1e-13 * cp.exp(z))

    return slot_gates(binding, twin, pool, SimpleNamespace(iteration=0), seed=7)


def _failures(r):
    from woof.ad.gfs_v17.columns import verdict
    return verdict({"slots": [r]}, expected={"rows": (), "composed": False})    # the toy row's own gates


def test_a_right_tangent_fails_on_binary64_differences_alone():
    """The breakage, on the gate as it was: with no higher-precision evaluation the right tangent fails."""
    cp = _cupy()
    r = _gates(cp, _Twin(cp, 256, hp=None), 256)
    bad = _failures(r)
    assert len(bad) == 1 and "differs from a smooth forward" in bad[0], bad
    assert "pairs_with_words_resolved_in_higher_precision" not in r


def test_a_right_tangent_is_cleared_by_the_higher_precision_forward():
    cp = _cupy()
    r = _gates(cp, _Twin(cp, 256), 256)
    assert not _failures(r), _failures(r)
    row = r["pairs"][0]["resolved_in_higher_precision"]
    assert row["words"] == row["of_flagged_words"] >= 24 and row["worst_relative_gap"] < 1e-6, row
    assert len(r["pairs_with_words_resolved_in_higher_precision"]) == 1
    assert "pairs_with_wrong_words" not in r and "pairs_with_counted_wrong_words" not in r


def test_a_tangent_missing_part_of_the_term_still_fails_with_the_higher_precision_forward():
    cp = _cupy()
    r = _gates(cp, _Twin(cp, 256, missing=0.5), 256)
    bad = _failures(r)
    assert len(bad) == 1 and "differs from a smooth forward" in bad[0], bad
    assert "resolved_in_higher_precision" not in r["pairs"][0]


def test_an_evaluation_that_cannot_be_built_clears_nothing_and_is_named():
    cp = _cupy()
    r = _gates(cp, _Twin(cp, 256, hp="broken"), 256)
    bad = _failures(r)
    assert len(bad) == 1 and "differs from a smooth forward" in bad[0], bad
    assert "no compiler on this machine" in r["higher_precision_unavailable"][0]

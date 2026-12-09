# SPDX-License-Identifier: Apache-2.0
"""The regional adjoint's word-table rules (dycore_core: rk_copy_words, rk_zero_words, glue_add_arrays): each launch
writes only the first ``n`` words of a destination, so every word past ``n`` must pass its tangent and its cotangent
through unchanged, in both the expanded-argument and the pointer-only mode, and a zero-length row must still pass
the destination's cotangent.

Breakage this prevents: the 3.0.9 rules dropped the destination suffix (a seed on a word past ``n`` read 1 through
the tangent and 0 through the reverse), dropped a zero-length add's destination cotangent, and in pointer-only mode
returned no tangent while the reverse moved one.  Each case is a dot test <M x, y> = <x, A y> with independent
random directions and seeds, plus the exact one-word cases the audit gave.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu


def _card():
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:  # pragma: no cover - CPU-only host
        pytest.skip("no card")


def _h():
    from woof.ad.regional.families.dycore_core import handlers as H
    return H


def _table(rows):
    return cp.asarray(np.array(rows, dtype=np.uint64).reshape(-1, 3))


def _dot_expanded(kind, arrays, rows, x, y):
    """(TL dot, AD dot) for one launch in expanded-argument mode; ``rows`` name arrays by position."""
    H = _h()
    ptr = [int(a.data.ptr) for a in arrays]
    table = _table([(ptr[s] if s is not None else 0, ptr[d], n) for s, d, n in rows])
    pre = (table, *arrays)
    meta = {"grid": (1, len(rows))}
    tan_in = {1 + i: x[i] for i in range(len(arrays))}
    out = H.JVP_HANDLERS[kind](meta, pre, tan_in)
    dsts = sorted({d for _, d, _ in rows})
    tl = sum(float(cp.vdot(out[1 + d].ravel(), y[d].ravel())) for d in dsts if (1 + d) in out)
    grads = {}
    H.HANDLERS[kind](meta, pre, {1 + d: y[d] for d in dsts}, grads)
    ad = sum(float(cp.vdot(grads[1 + i].ravel(), x[i].ravel())) for i in range(len(arrays)) if (1 + i) in grads)
    return tl, ad


def _rand(rng, shapes):
    return [cp.asarray(rng.standard_normal(s)) for s in shapes]


@pytest.mark.parametrize("kind", ["glue_add_arrays", "rk_copy_words", "rk_zero_words"])
def test_a_seed_past_n_passes_through_both_directions(kind):
    """The audit's case: a two-word destination, a one-word row, direction and seed on the second word: 1 and 1."""
    _card()
    arrays = [cp.zeros(1, cp.float64), cp.zeros(2, cp.float64)]
    x = [cp.zeros(1), cp.asarray([0.0, 1.0])]
    y = [cp.zeros(1), cp.asarray([0.0, 1.0])]
    tl, ad = _dot_expanded(kind, arrays, [(0, 1, 1)], x, y)
    assert tl == 1.0 and ad == 1.0, (kind, tl, ad)


def test_a_zero_length_add_passes_the_destination_cotangent():
    _card()
    arrays = [cp.zeros(3, cp.float64), cp.zeros(3, cp.float64)]
    rng = np.random.default_rng(11)
    x, y = _rand(rng, [(3,), (3,)]), _rand(rng, [(3,), (3,)])
    tl, ad = _dot_expanded("glue_add_arrays", arrays, [(0, 1, 0)], x, y)
    want = float(cp.vdot(x[1], y[1]))
    assert abs(tl - want) <= 1e-14 * abs(want) and abs(ad - want) <= 1e-14 * abs(want), (tl, ad, want)


@pytest.mark.parametrize("kind", ["glue_add_arrays", "rk_copy_words", "rk_zero_words"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_rows_are_transposes(kind, seed):
    """Several rows (the engine runs a table's rows at once, so no row reads another row's destination), prefixes
    shorter than the destination, a zero-length row, 2-D arrays."""
    _card()
    rng = np.random.default_rng(seed)
    shapes = [(4, 5), (4, 5), (20,), (3, 7), (6,)]
    arrays = [cp.zeros(s, cp.float64) for s in shapes]
    rows = [(0, 1, 13), (2, 3, 9), (0, 4, 0)]
    x, y = _rand(rng, shapes), _rand(rng, shapes)
    tl, ad = _dot_expanded(kind, arrays, rows, x, y)
    assert abs(tl - ad) <= 1e-13 * max(1.0, abs(tl)), (kind, tl, ad)
    # and the tangent is the forward's own map, run on the tangent values
    H = _h()
    ptr = [int(a.data.ptr) for a in arrays]
    pre = (_table([(ptr[s], ptr[d], n) for s, d, n in rows]), *arrays)
    out = H.JVP_HANDLERS[kind]({"grid": (1, len(rows))}, pre, {1 + i: x[i] for i in range(len(arrays))})
    ref = [a.ravel().copy() for a in x]
    for s, d, n in rows:
        if kind == "rk_copy_words":
            ref[d][:n] = ref[s][:n]
        elif kind == "rk_zero_words":
            ref[d][:n] = 0.0
        else:
            ref[d][:n] += ref[s][:n]
    for d in {d for _, d, _ in rows}:
        assert bool(cp.array_equal(out[1 + d].ravel(), ref[d])), (kind, d)


@pytest.mark.parametrize("kind", ["glue_add_arrays", "rk_copy_words", "rk_zero_words"])
def test_pointer_only_mode_gives_the_same_dots(kind):
    """A one-word row in pointer-only mode (no arrays among the arguments; tangents, cotangents and gradients keyed
    by pointer): the tangent must answer, and TL and AD dots agree."""
    _card()
    H = _h()
    rng = np.random.default_rng(7)
    src, dst = cp.zeros(1, cp.float64), cp.zeros(2, cp.float64)
    ps, pd = int(src.data.ptr), int(dst.data.ptr)
    x = {ps: cp.asarray(rng.standard_normal(1)), pd: cp.asarray(rng.standard_normal(2))}
    y = cp.asarray(rng.standard_normal(2))
    pre = (_table([(ps, pd, 1)]),)
    out = H.JVP_HANDLERS[kind]({"grid": (1, 1), "ptr_tangents": x}, pre, {})
    assert pd in out, (kind, list(out))
    tl = float(cp.vdot(out[pd], y))
    grads = {ps: cp.zeros(1, cp.float64), pd: cp.zeros(2, cp.float64)}
    H.HANDLERS[kind]({"grid": (1, 1), "ptr_cotangents": {pd: y}, "ptr_grads": grads}, pre, {}, {})
    ad = float(cp.vdot(grads[ps], x[ps]) + cp.vdot(grads[pd], x[pd]))
    assert abs(tl - ad) <= 1e-14 * max(1.0, abs(tl)), (kind, tl, ad)

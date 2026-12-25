"""woof.core.joined_planes does, word for word, what the CuPy calls it stands for did one array at a time.

THE BREAKAGE THIS PREVENTS: a joined launch that contracts a multiply and an add, takes a neighbour's array, reads a
padded edge from the wrong row, or leaves negative zero as positive, and so moves an ordinary forecast's words.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


@pytest.fixture
def arrays(monkeypatch):
    import cupy as cp
    from woof.core import joined_planes
    if joined_planes.WRF_EXACT:
        pytest.skip("the one-by-one calls run under GPUWM_WRF_EXACT=1")
    rng = np.random.default_rng(3)

    def make(*shape, count=1):
        out = []
        for _ in range(count):
            a = (rng.normal(size=shape) * 10.0 ** rng.integers(-12, 6, size=shape)).astype(np.float32)
            a[rng.random(shape) < 0.1] = -0.0
            out.append(cp.asarray(a))
        return out
    return cp, joined_planes, make


def _same(got, want):
    return all(a.get().tobytes() == b.get().tobytes() for a, b in zip(got, want, strict=True))


def test_planes_are_copied_blended_and_accumulated_as_one_by_one(arrays):
    cp, joined, make = arrays
    a, b = make(37, 45, count=35), make(37, 45, count=35)
    want = [x.copy() for x in b]
    assert joined.copy(a, b) and _same(a, want)
    share = cp.clip(cp.abs(make(37, 45)[0]), 0, 1)
    ice = share > 0.3
    a = make(37, 45, count=20)
    want = [cp.where(ice, (x * share + (np.float32(1) - share) * y).astype(cp.float32), x) for x, y in zip(a, b)]
    assert joined.blend(a, b[:20], share, ice) and _same(a, want)
    a = make(37, 45, count=16)
    want = [x + y * np.float32(17.3) for x, y in zip(a, b)]
    assert joined.accumulate(a, b[:16], 17.3) and _same(a, want)


@pytest.mark.parametrize("skip", [0, 1])
def test_the_microphysics_floor_is_the_one_by_one_floor(arrays, skip, monkeypatch):
    cp, joined, make = arrays
    from woof.core.microphysics import _mp_zero_out_kernel
    fields, rules, least = make(12, 37, 45, count=9), [2, 1, 0, 0, 0, 0, 0, 0, 0], np.float32(1e-8)
    want = [x.copy() for x in fields]
    for x, rule in zip(want, rules):
        for ring in (x[:, 0, :], x[:, -1, :], x[:, :, 0], x[:, :, -1]):
            _mp_zero_out_kernel("floor_zero")(ring)
        inner = x[:, skip:37 - skip, skip:45 - skip]
        if rule == 1:
            _mp_zero_out_kernel("floor_zero")(inner)
        elif rule == 0:
            _mp_zero_out_kernel("zero_below")(least, inner)
    assert joined.zero_out(fields, rules, least, skip) and _same(fields, want)


def test_padded_edges_and_flags_are_the_one_by_one_ones(arrays, monkeypatch):
    cp, joined, make = arrays
    from woof.core import dycore
    for shape in ((12, 37, 45), (37, 45)):
        source, = make(*shape)
        big = shape[:-2] + (37 + 7, 45 + 7)
        got, want = cp.full(big, 7, cp.float32), cp.zeros(big, cp.float32)
        dycore._edge_pad_into(got, source)
        assert got.get().tobytes() == np.pad(source.get(), [(0, 0)] * (len(shape) - 2) + [(3, 4), (3, 4)],
                                             mode="edge").tobytes()
        want[..., 3:40, 3:48] = source
        assert joined.pad(got, source, 3, edge=False) and _same([got], [want])
        back = cp.full(shape, 5, cp.float32)
        assert joined.unpad(back, got, 3) and _same([back], [source])
    flags, word = cp.asarray([0, 3, 0, 0, 1, -2], cp.int32), cp.full(1, 99, cp.uint32)
    assert joined.flag_word(flags, word) and int(word[0]) == 0b110010


def test_the_edge_filter_makes_its_shared_planes_once_and_keeps_its_words(arrays, monkeypatch):
    cp, joined, make = arrays
    from woof.core import dycore
    nz, ny, nx = 12, 37, 45
    mut, msfu, msfv, msft = (cp.abs(make(*s)[0]) % 3 + 1 for s in ((ny, nx), (ny, nx + 1), (ny + 1, nx), (ny, nx)))
    phb = cp.cumsum(cp.abs(make(nz + 1, ny, nx)[0]) % 500 + 100, axis=0).astype(cp.float32)
    c1, c2 = cp.linspace(1, 0, nz + 1, dtype=cp.float32), cp.linspace(0, 9, nz + 1, dtype=cp.float32)
    rows = [("x", (nz, ny, nx + 1)), ("y", (nz, ny + 1, nx)), ("z", (nz + 1, ny, nx)), ("", (nz, ny, nx))]
    fields = [cp.abs(make(*shape)[0]) % 20 for _, shape in rows]
    out = {}
    for joined_on in (True, False):
        monkeypatch.setattr(joined, "allowed", lambda on=joined_on: on)
        work = dycore._diff6_edge_transient_work(nz + 1, ny, nx, True) if joined_on else None
        out[joined_on] = []
        for (stagger, shape), f in zip(rows, fields):
            tend = cp.full(shape, 0.25, cp.float32)
            dycore.launch_diff6_to_edge(f, tend, mut, c1, c2, 0.12, 15.0, 2, stagger=stagger, phb=phb, msfu=msfu,
                                        msfv=msfv, msft=msft, slopeopt=1, dx=3000.0, dy=3000.0, work=work)
            out[joined_on].append(tend)
    assert _same(out[True], out[False]) and float(cp.abs(out[True][3] - 0.25).max()) > 0

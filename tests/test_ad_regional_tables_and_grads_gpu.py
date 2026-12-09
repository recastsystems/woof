# SPDX-License-Identifier: Apache-2.0
"""Three regional adjoint defects of the 3.0.9 audit, each with the case that showed it.

- thompson_mp: a binary32 Fortran-order lookup table was converted to C order, so a kernel's flat offset read
  another coefficient than the forward's.
- pbl_sfclay_noah: the reverse gives the four constant tables of ``noah_column`` (vegtbl, soiltbl, genp, dzs) no
  gradient, while the tangent passed any tangent supplied for them into the kernel.
- rrtmgp_rad: a strided (or binary32) gradient destination was handed to a kernel as a temporary copy whose
  increment never came back; and a gradient buffer that is the output seed's own memory kept the whole seed on
  the first g-point tile, where the forward overwrites those words.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu


def test_a_binary32_fortran_order_table_keeps_its_memory_order():
    from woof.ad.regional.families.thompson_mp import handlers as T
    host = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    table = cp.asfortranarray(cp.asarray(host))
    assert table.flags.f_contiguous and not table.flags.c_contiguous
    out = T._as_f64_table(table)
    assert out.dtype == cp.float64
    # the kernel reads the table by flat offset: memory order is what must not change
    assert np.array_equal(cp.asnumpy(out).ravel(order="K"), cp.asnumpy(table).astype(np.float64).ravel(order="K"))
    assert out.flags.f_contiguous


def _noah_launch_slots(specs):
    """(tangent slot of each argument index) in the tangent kernel's launch tuple, as the handler builds it."""
    slots, pos = {}, 0
    for idx, sp in enumerate(specs):
        role = sp["role"]
        if role == "in":
            slots[idx] = pos + 1
            pos += 2
        elif role == "inout":
            slots[idx] = pos + 1
            pos += 4
        elif role == "out":
            pos += 2
        else:
            pos += 1
    return slots


def test_a_tangent_for_a_noah_constant_table_reaches_no_kernel(monkeypatch):
    from woof.ad.regional.families.pbl_sfclay_noah import handlers as N
    tables = N._SHARED_READONLY_TABLES["noah_column"]
    seen = {}

    real_get = N._get_generated_kernel

    def fake_get(stem, kernel_name, mode, held=()):
        _fn, kmeta = real_get(stem, kernel_name, mode, held)

        def fn(grid, block, args):
            seen["args"] = args
        return fn, kmeta

    monkeypatch.setattr(N, "_get_generated_kernel", fake_get)
    _fn, kmeta = real_get("noah_column", "noah_column", "tl", ())
    specs = kmeta["args"]
    pre = []
    for sp in specs:
        if sp["role"] in ("in", "inout", "out", "passive_ptr"):
            pre.append(cp.zeros(4, cp.float32) if sp["type"] != "int" else cp.zeros(4, cp.int32))
        else:
            pre.append(0.0 if sp["type"] == "real" else 0)
    tangents = {idx: cp.ones(4, cp.float64) for idx in tables}
    N.JVP_HANDLERS["noah_column"]({"grid": (1, 1, 1), "block": (4, 1, 1)}, tuple(pre), tangents)
    slots = _noah_launch_slots(specs)
    for idx in sorted(tables):
        t = seen["args"][slots[idx]]
        assert not (isinstance(t, cp.ndarray) and bool(cp.any(t != 0))), (idx, specs[idx]["name"])


def test_a_strided_gradient_destination_receives_its_increment():
    from woof.ad.regional.families.rrtmgp_rad import handlers as R
    n = 64
    rng = np.random.default_rng(1)
    xlat = cp.asarray(rng.uniform(-1.2, 1.2, n).astype(np.float32))
    xlon = cp.asarray(rng.uniform(-3.0, 3.0, n).astype(np.float32))
    declin_solcon = cp.asarray(np.array([0.3, 1361.0], np.float32))
    pre = (n, xlat, xlon, 100.0, 90.0, 12.0, float(np.pi / 180.0), 0, declin_solcon,
           cp.zeros(n, cp.float32), cp.zeros(n, cp.float32))
    cot = {9: cp.asarray(rng.standard_normal(n)), 10: cp.asarray(rng.standard_normal(n))}
    flat = {1: cp.zeros(n, cp.float64), 2: cp.zeros(n, cp.float64)}
    R.HANDLERS["rls_calc_coszen_hrang"]({}, pre, dict(cot), flat)
    big1, big2 = cp.zeros(2 * n, cp.float64), cp.zeros(2 * n, cp.float64)
    strided = {1: big1[::2], 2: big2[::2]}
    R.HANDLERS["rls_calc_coszen_hrang"]({}, pre, dict(cot), strided)
    assert float(cp.max(cp.abs(flat[1]))) > 0.0
    for i, big in ((1, big1), (2, big2)):
        assert bool(cp.array_equal(big[::2], flat[i])), i
        assert not bool(cp.any(big[1::2] != 0))


class _NoKernels:
    def get_function(self, name):
        return lambda grid, block, args: None


@pytest.mark.parametrize("kind", ["lw", "sw"])
@pytest.mark.parametrize("gpt0", [0, 16])
def test_a_gradient_that_is_its_seeds_memory_passes_back_only_what_the_forward_keeps(monkeypatch, kind, gpt0):
    """With the kernels stubbed out, what is left in the flux gradients is the handler's own pass-through: on the
    first tile only the interior levels of the two flux-profile outputs, on a later tile everything."""
    from woof.ad.regional.families.rrtmgp_rad import handlers as R
    monkeypatch.setattr(R, "_get_mod", lambda *a, **k: _NoKernels())
    ncol, nlay = 3, 5
    outs = (6, 7, 8, 9) if kind == "lw" else (6, 7, 8, 9, 10)
    interior = (8, 9) if kind == "lw" else (9, 10)
    pre = [None] * 64
    if kind == "lw":
        for i, v in {10: ncol, 11: nlay, 12: 16, 13: gpt0, 14: 16, 15: 1, 21: 0, 22: 0, 23: 0, 47: 0}.items():
            pre[i] = v
    else:
        for i, v in {11: ncol, 12: nlay, 13: 16, 14: gpt0, 15: 16, 21: 0, 22: 0, 23: 0.0}.items():
            pre[i] = v
    rng = np.random.default_rng(2)
    seeds = {oi: cp.asarray(rng.standard_normal((ncol, nlay + 1))) for oi in outs}
    want = {}
    for oi, s in seeds.items():
        w = s.copy()
        if gpt0 == 0:
            if oi in interior:
                w[:, :1] = 0.0
                w[:, nlay:] = 0.0
            else:
                w[...] = 0.0
        want[oi] = w
    grads = dict(seeds)                    # the same memory as the seeds
    name = "rrtmgp_lw_noscat_pair" if kind == "lw" else "rrtmgp_sw_2stream_pair"
    try:
        R.HANDLERS[name]({"grid": (1,), "block": (1,)}, tuple(pre), dict(seeds), grads)
    except (TypeError, AttributeError, IndexError, ValueError):
        pass                               # the stubbed launches' own arguments; the pass-through ran first
    for oi in outs:
        assert bool(cp.array_equal(grads[oi], want[oi])), (kind, gpt0, oi)

# SPDX-License-Identifier: Apache-2.0
"""The large-eddy family's coloured reverse: no two threads of one pass may add into the same gradient word.

Breakage this prevents (audit of the 3.0.9 regional families): ``wrf_smag_vd_u`` ran rows j and j + 1 in one pass
(colour stride 1 in j), and with a physical y boundary row 0 reads row 1's velocity, so both threads added into
row 1's gradient at once and one addition could be lost; ``wrf_smag_vd_v`` had the same in x; ``wrf_calc_n2`` ran
levels k and k + 4 in one pass, and its top copy (output nz - 1 evaluates level nz - 2) reads as far down as level
nz - 3 (``phi[5]`` with eight levels), which output nz - 5 reads too.

Each case runs one launch of the kernel on a small domain with random fields, and compares the coloured reverse
with the same generated reverse run with atomic additions (``make_bwd(..., atomic=True)``), word for word, and
checks the dot test <TL dx, w> = <dx, AD w> on the coloured one.  On 3.0.9 the coloured gradients lose additions.
The two closures run over sloping ground with the slope cap on.  Their neighbours' reads there are of the base state,
which is held constant, so ``wrf_tke_km``'s passes stay column-local.
A second check needs no card: the pass schedule itself never puts two threads that read a common input word into
one pass, for the stencil each kernel reads (read off the forward source).
"""
from __future__ import annotations

import numpy as np
import pytest


def _h():
    from woof.ad.regional.families.les import handlers as H
    return H


# ---------------------------------------------------------------------------------------- no card needed
#: the farthest any output thread of the kernel reads from its own (k, j, i) along each axis, on the side where a
#: boundary copy reaches furthest (read off woof/core/kernels/smag2d.cu: wrf_tau13 / wrf_tau23 clamp row 0 to 1 and
#: column 0 to 1 at a physical boundary; wrf_calc_n2's top copy evaluates level nz - 2 with its k - 1 stencil).
#: A colour stride must exceed the farthest reach of two threads' reads towards each other: 2 * reach.
REACH = {
    "wrf_smag_vd_u": (2, 1, 1),   # php spans k-1..k+2 (as the table's comment), j: row 0 reads row 1, i: i-1..i
    "wrf_smag_vd_v": (2, 1, 1),   # i: column 0 reads column 1, j: j-1..j
    "wrf_calc_n2": (2, 0, 0),     # column-local; k: output nz-1 reads level nz-3 (top copy of level nz-2)
}


@pytest.mark.parametrize("kname", sorted(REACH))
def test_the_colour_strides_cover_the_boundary_reads(kname):
    strides, _nodes = _h().COLOR_SPECS[kname]
    for axis, (s, r) in enumerate(zip(strides, REACH[kname])):
        if r == 0:
            continue
        assert s > r and s >= 2, (kname, axis, strides)
    sk, sj, si = strides
    if kname == "wrf_smag_vd_u":
        assert sj >= 2, ("row 0 and row 1 both read row 1 at a y boundary", strides)
    if kname == "wrf_smag_vd_v":
        assert si >= 2, ("column 0 and column 1 both read column 1 at an x boundary", strides)
    if kname == "wrf_calc_n2":
        # with eight levels the top copy (output 7) reads level 5, as output 3 does at stride 4
        # (an output at level k reads the geopotential at k - 1 .. k + 2, as wrf_smag_vd_s's comment in the table)
        nz = 8
        top_reads = set(range(nz - 2 - 1, nz - 2 + 3))
        for k in range(nz):
            if k != nz - 1 and (nz - 1 - k) % sk == 0:
                own = set(range(k - 1, k + 3))
                assert not (own & top_reads), (sk, k)


def test_the_passes_of_every_coloured_kernel_cover_its_whole_grid():
    """The passes' limits are the kernel's own nz, ny, nx, wherever they stand among its arguments.

    Breakage this prevents: they were counted from the end of the argument list, so the switch ``slope_cap``, added
    last, made the reverse of ``wrf_smag3d_km`` and ``wrf_tke_km`` cover two columns in x: a gradient without the
    eddy coefficients' part nearly everywhere, and only the per-kernel dot test showed it."""
    H = _h()
    for kname in H.COLOR_SPECS:
        specs = H._meta("smag2d")[kname]
        pre = [{"nz": 50, "ny": 48, "nx": 40}.get(sp["name"], 1) if sp["type"] == "int" else None for sp in specs]
        assert H._thread_limits(specs, pre, (52, 52, 48)) == (51, 49, 41), kname
        assert H._thread_limits(specs, pre, (52, 48, 40)) == (51, 48, 40), kname


# ------------------------------------------------------------------------------------------------ on a card
CLOSURES = ("wrf_smag3d_km", "wrf_tke_km")


def _launch(kname, nz, ny, nx, boundary_x, boundary_y, seed):
    """A launch of ``kname`` on random fields: (meta, pre_args) as the recorder hands them to the handlers."""
    import cupy as cp
    H = _h()
    specs = H._meta("smag2d")[kname]
    rng = np.random.default_rng(seed)
    one_d = {"fnm", "fnp", "dn", "dnw"}
    two_d = {"msft", "msfu", "msfv"}
    pre = []
    for sp in specs:
        n, role = sp["name"], sp["role"]
        if sp["type"] == "int":
            val = {"nz": nz, "ny": ny, "nx": nx, "phb3d": 1, "boundary_x": boundary_x, "boundary_y": boundary_y,
                   "moist": 0, "thb3d": 1, "has_qc": 0, "has_qi": 0, "isotropic": 0, "slope_cap": 1}[n]
            pre.append(val)
            continue
        if role == "passive_scalar":
            pre.append({"rdx": 1.0 / 200.0, "rdy": 1.0 / 200.0, "dx": 200.0, "dy": 200.0,
                        "cf1": 1.5, "cf2": -0.6, "cf3": 0.1, "c_s": 0.25, "c_k": 0.15, "prandtl": 1.0 / 3.0,
                        "dt": 60.0, "mix_upper_bound": 0.1, "tke_seed": 1.0e-6}[n])
            continue
        if n in one_d:
            a = (-0.02 - 0.01 * rng.random(nz + 2)) if n in ("dn", "dnw") else 0.5 + 0.0 * rng.random(nz + 2)
        elif n in two_d:
            a = np.ones((ny + 2, nx + 2))
        elif n == "phb":
            a = (np.arange(nz + 2)[:, None, None] * 2000.0 + np.zeros((nz + 2, ny + 2, nx + 2)))
            if kname in CLOSURES:   # rises of up to two layer depths between neighbouring cells
                a = a + 4000.0 * rng.random((ny + 2, nx + 2))
        elif n == "php":
            a = rng.standard_normal((nz + 2, ny + 2, nx + 2)) * 5.0
        elif n in ("alt",):
            a = 0.9 + 0.2 * rng.random((nz + 2, ny + 2, nx + 2))
        elif n in ("km",):
            a = 5.0 + 20.0 * rng.random((nz + 2, ny + 2, nx + 2))
        elif n in ("thp", "thb"):
            a = 290.0 + np.arange(nz + 2)[:, None, None] * 2.0 + rng.standard_normal((nz + 2, ny + 2, nx + 2))
        elif n == "tke":
            a = 0.5 + 20.0 * rng.random((nz + 2, ny + 2, nx + 2))
        elif n == "bn2":
            a = 1.0e-4 * rng.random((nz + 2, ny + 2, nx + 2))
        elif n == "p":
            a = 90000.0 - np.arange(nz + 2)[:, None, None] * 2000.0 + 0.0 * rng.random((nz + 2, ny + 2, nx + 2))
        else:
            a = rng.standard_normal((nz + 2, ny + 2, nx + 2))
        # binary32 values, as the forward holds them
        pre.append(cp.asarray(np.asarray(a, np.float32)))
    block = (8, 4, 4)
    gi = nx + 1
    grid = ((gi + block[0] - 1) // block[0], (ny + 1 + block[1] - 1) // block[1], (nz + block[2] - 1) // block[2])
    return {"grid": grid, "block": block}, tuple(pre), specs


def _random_like(cp, rng, a):
    return cp.asarray(rng.standard_normal(a.shape))


@pytest.mark.gpu
@pytest.mark.parametrize("kname,bx,by,nz", [("wrf_smag_vd_u", 0, 1, 6), ("wrf_smag_vd_v", 1, 0, 6),
                                            ("wrf_calc_n2", 0, 0, 8), ("wrf_smag3d_km", 0, 0, 6),
                                            ("wrf_smag3d_km", 1, 1, 6), ("wrf_tke_km", 0, 0, 6),
                                            ("wrf_tke_km", 1, 1, 6)])
@pytest.mark.parametrize("seed", [1, 2])
def test_the_coloured_reverse_equals_the_atomic_reverse_and_is_the_transpose(kname, bx, by, nz, seed):
    cp = pytest.importorskip("cupy")
    H = _h()
    ny, nx = 9, 10
    meta, pre, specs = _launch(kname, nz, ny, nx, bx, by, seed)
    held = H.CONSTANT_ARGUMENTS[kname]
    rng = np.random.default_rng(100 + seed)
    ins = [i for i, sp in enumerate(specs) if sp["role"] in ("in", "inout") and i not in held
           and isinstance(pre[i], cp.ndarray)]
    outs = [i for i, sp in enumerate(specs) if sp["role"] in ("out", "inout")]
    dx = {i: _random_like(cp, rng, pre[i]) for i in ins}
    tl = H.JVP_HANDLERS[kname](meta, pre, {i: v.copy() for i, v in dx.items()})
    w = {o: _random_like(cp, rng, pre[o]) for o in outs}
    lhs = sum(float(cp.sum(tl[o] * w[o])) for o in outs if o in tl)
    s_tl = sum(float(cp.sum(cp.abs(tl[o] * w[o]))) for o in outs if o in tl)

    def _rev(handler):
        grads = {}
        handler(meta, pre, {o: v.copy() for o, v in w.items()}, grads)
        return grads

    strides, nodes = H.COLOR_SPECS[kname]
    g_col = _rev(H.HANDLERS[kname])
    g_atom = _rev(H.make_bwd("smag2d", kname, colored=False, atomic=True, max_nodes=nodes))
    for i in ins:
        a, b = g_col.get(i), g_atom.get(i)
        if b is None:
            continue
        assert a is not None, (kname, i)
        scale = float(cp.max(cp.abs(b))) or 1.0
        worst = float(cp.max(cp.abs(a - b)))
        assert worst <= 1e-12 * scale, (kname, specs[i]["name"], worst, scale, strides)
    rhs = sum(float(cp.sum(g_col[i] * dx[i])) for i in ins if i in g_col)
    s_ad = sum(float(cp.sum(cp.abs(g_col[i] * dx[i]))) for i in ins if i in g_col)
    assert abs(lhs - rhs) <= 1e-12 * (s_tl + s_ad), (kname, lhs, rhs, s_tl + s_ad)

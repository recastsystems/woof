# SPDX-License-Identifier: Apache-2.0
"""divergence_damping_f32's taped reverse on halo-only edges (GPU tier).

The forward (cuda_horizontal.py) returns before writing rho_u_perturbation (argument 10) on an edge whose two cells
are both at or past n_cells_solve, so the tangent keeps its incoming value there. THE BREAKAGE THIS PREVENTS: the taped
reverse returned zero on those edges, so a unit direction and a unit seed on such an edge read tangent 1, adjoint 0;
a global launch has no such edge and cannot show it. The rule dot test below runs the registry's own tangent and
reverse on a small mesh with interior, seam and halo-only edges and holds <TL(dx), dy> = <dx, AD(dy)> in binary64.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu


def _case(rng, ncells=24, n_solve=16, nedges=40, nlev=5):
    coe = rng.integers(0, n_solve, size=(nedges, 2)).astype(np.int32)
    coe[30:34] = rng.integers(n_solve, ncells, size=(4, 2))             # halo-only edges (both cells past the solve)
    coe[34:38, 0] = rng.integers(n_solve, ncells, size=4)               # seam edges (one cell past the solve)
    args = [
        cp.asarray(rng.uniform(280.0, 320.0, (nlev, ncells)).astype(np.float32)),     # 0 theta_m
        cp.asarray(rng.normal(0.0, 1.0, (nlev, ncells)).astype(np.float32)),          # 1 rtheta_pp
        cp.asarray(rng.normal(0.0, 1.0, (nlev, ncells)).astype(np.float32)),          # 2 rtheta_pp_old
        cp.asarray(coe),                                                              # 3 cells_on_edge
        cp.asarray(rng.uniform(0.0, 1.0, (nedges,)).astype(np.float32)),              # 4 spec_zone_mask_edge
        np.float32(0.37), np.int32(n_solve), np.int32(nlev), np.int32(ncells), np.int32(nedges),
        cp.asarray(rng.normal(0.0, 1.0, (nlev, nedges)).astype(np.float32)),          # 10 rho_u_perturbation
    ]
    return args, coe, n_solve


def _meta(args):
    specs = []
    for a in args:
        if isinstance(a, cp.ndarray):
            specs.append({"kind": "ndarray", "dtype": str(a.dtype), "shape": list(a.shape)})
        elif isinstance(a, np.floating):
            specs.append({"kind": "scalar", "dtype": "float32", "value": float(a)})
        else:
            specs.append({"kind": "scalar", "dtype": "int32", "value": int(a)})
    nedges = int(args[9])
    return {"grid": ((nedges + 127) // 128,), "block": (128,), "arg_specs": specs}


def test_the_reverse_passes_the_gradient_through_on_halo_only_edges():
    from woof.hex.ad.compiled.kernels import mpas_dycore_ad as K
    assert K.PARTIAL_INOUT_IDENTITY["divergence_damping_f32"] == [(10, "halo_only_edges")]
    entry = K.load_registry()["divergence_damping_f32"]
    rng = np.random.default_rng(20261203)
    args, coe, n_solve = _case(rng)
    meta = _meta(args)
    inputs = {i: a for i, a in enumerate(args) if isinstance(a, cp.ndarray)}
    active_in = [0, 1, 2, 10]
    dx = {i: cp.asarray(rng.normal(0.0, 1.0, args[i].shape), dtype=cp.float64) for i in active_in}
    dy = {10: cp.asarray(rng.normal(0.0, 1.0, args[10].shape), dtype=cp.float64)}
    tl = entry.jvp(inputs, dx, meta, precision="f64")
    gx = entry.bwd(inputs, dy, meta, precision="f64")
    lhs = float(cp.sum(tl[10].astype(cp.float64) * dy[10]))
    rhs = sum(float(cp.sum(dx[i] * gx[i].astype(cp.float64))) for i in active_in if i in gx)
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs)), (lhs, rhs)

    # the halo-only edges alone: a unit direction and a unit seed on argument 10 read 1 on both sides
    halo = np.flatnonzero((coe[:, 0] >= n_solve) & (coe[:, 1] >= n_solve))
    assert halo.size == 4
    one = cp.zeros(args[10].shape, dtype=cp.float64)
    one[:, cp.asarray(halo)] = 1.0
    unit_dx = {i: (one if i == 10 else cp.zeros(args[i].shape, dtype=cp.float64)) for i in active_in}
    tl1 = entry.jvp(inputs, unit_dx, meta, precision="f64")
    g1 = entry.bwd(inputs, {10: one}, meta, precision="f64")
    tl_dot = float(cp.sum(tl1[10].astype(cp.float64) * one))
    ad_dot = float(cp.sum(g1[10].astype(cp.float64) * one))
    assert tl_dot == ad_dot == float(one.sum())

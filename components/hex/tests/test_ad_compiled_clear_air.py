# SPDX-License-Identifier: Apache-2.0
"""The compiled tangent and reverse of the limiter's last step in clear air.

THE BREAKAGE: where a species is zero in a cell and all around it, the forward's max(0, value) sits on its tie, and the
rule took the zero side there. Cloud or rain added to clear air then had no derivative: on a real 240 km start, 0.5 g/kg
of cloud water added to the lowest 20 levels of a 12 degree cap changed its mean in the box by 3.71e-4 kg/kg after two
steps and the gradient predicted 0. The tangent and both reverses lost it alike, so every dot test passed. A mixing
ratio of zero can only rise, so the derivative judged here is the forward's own one-sided slope. Needs a card."""
from __future__ import annotations

import numpy as np
import pytest

NTR, NLEV, NCELLS, NEDGES, MAX_EDGES = 3, 4, 5, 5, 2


def _launch_arguments(cp):
    """A ring of five cells. Species 0: clear air everywhere. Species 1: clear but for one cell, so its neighbours sit
    beside cloud. Species 2: present everywhere, with one cell the limiter's floor holds at zero."""
    rng = np.random.default_rng(20261222)
    cell = np.arange(NCELLS)
    counts = np.full(NCELLS, 2, np.int32)
    edges = np.stack([cell, (cell - 1) % NCELLS], axis=1).astype(np.int32)          # (cell, slot)
    signs = np.stack([np.ones(NCELLS), -np.ones(NCELLS)], axis=1).astype(np.float32)
    cells_on_edge = np.stack([cell, (cell + 1) % NCELLS], axis=1).astype(np.int32)
    inv_area = np.full(NCELLS, 0.5, np.float32)
    rdzw = np.linspace(0.02, 0.01, NLEV).astype(np.float32)
    density = (1.0 + 0.1 * rng.random((NLEV, NCELLS))).astype(np.float32)
    mass = np.zeros((NTR, NLEV, NCELLS), np.float32)
    hres = np.zeros((NTR, NLEV, NEDGES), np.float32)
    vres = np.zeros((NTR, NLEV + 1, NCELLS), np.float32)
    mass[1, :, 2] = 0.5
    hres[1, :, 2] = 0.1                                                              # cell 2 to cell 3
    mass[2] = 1.0 + rng.random((NLEV, NCELLS))
    hres[2] = 0.2 * rng.standard_normal((NLEV, NEDGES))
    vres[2, 1:NLEV] = rng.standard_normal((NLEV - 1, NCELLS))
    mass[2, 1, 4] = -3.0                                                             # the floor holds this one
    ints = [np.int32(v) for v in (NTR, NLEV, NCELLS, NEDGES, MAX_EDGES)]
    arrays = [counts, edges, signs, inv_area, rdzw, hres, vres, density, mass, np.zeros_like(mass)]
    return [*ints, *(cp.asarray(a) for a in arrays)], cp.asarray(cells_on_edge)


HRES, VRES, DENSITY, MASS, OUT = 10, 11, 12, 13, 14


@pytest.mark.gpu
def test_the_floor_of_clear_air_is_live_in_the_tangent_and_in_both_reverses():
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("needs a CUDA card")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("needs a CUDA card")
    from woof.hex import cuda_transport_v841 as transport
    from woof.hex.ad.compiled import engine as E

    name = "fct_finish_elem_v841"
    cache = E.ObservingKernelCache()
    kernel = transport._kernel(name, cache)
    grid, block = (1,), (NTR * NLEV * NCELLS,)
    args, cells_on_edge = _launch_arguments(cp)
    rng = np.random.default_rng(3)
    # admissible changes: up where there is nothing, either way where there is something
    step = {MASS: np.where(cp.asnumpy(args[MASS]) == 0, rng.random((NTR, NLEV, NCELLS)),
                           rng.standard_normal((NTR, NLEV, NCELLS))),
            HRES: rng.standard_normal((NTR, NLEV, NEDGES)) * 0.05, VRES: np.zeros((NTR, NLEV + 1, NCELLS)),
            DENSITY: rng.standard_normal((NLEV, NCELLS)) * 0.1}
    step[MASS][0:2] += 0.2                                   # above what the flux changes can take out of a clear cell
    step[VRES][:, 1:NLEV] = rng.standard_normal((NTR, NLEV - 1, NCELLS)) * 0.05

    def forward(h):
        moved = list(args)
        for i, d in step.items():
            moved[i] = cp.asarray(cp.asnumpy(args[i]).astype(np.float64) + h * d, dtype=cp.float32)
        moved[OUT] = cp.zeros_like(args[OUT])
        kernel(grid, block, tuple(moved))
        return cp.asnumpy(moved[OUT]).astype(np.float64)

    h = 2.0 ** -7
    slope = (forward(h) - forward(0.0)) / h
    assert slope[0].min() > 0.0 and forward(0.0)[2, 1, 4] == 0.0 and slope[2, 1, 4] == 0.0

    with E.NativeCompiledAdjointEngine(cells_on_edge=cells_on_edge, max_edges=MAX_EDGES, precision="f64") as eng:
        cache.engine = eng
        for i, d in step.items():
            eng.set_tl(args[i], cp.asarray(d))
        eng.tl_active = True
        kernel(grid, block, tuple(args))
        eng.tl_active = False
        tangent = cp.asnumpy(eng.tl_view(args[OUT])).astype(np.float64)
        cache.engine = None
    np.testing.assert_allclose(tangent, slope, rtol=0, atol=2e-2 * np.abs(slope).max())

    seed = rng.standard_normal(tangent.shape)
    want = float((tangent * seed).sum())
    for gather in (True, False):
        args, cells_on_edge = _launch_arguments(cp)
        with E.NativeCompiledAdjointEngine(cells_on_edge=cells_on_edge, max_edges=MAX_EDGES, precision="f64",
                                           use_fast_gather=gather) as eng:
            cache.engine = eng
            eng.protect_state({str(i): args[i] for i in step})
            eng.active = True
            kernel(grid, block, tuple(args))
            eng.active = False
            eng.add_grad(args[OUT], cp.asarray(seed))
            eng.reverse_all()
            got = sum(float((cp.asnumpy(eng.grad_view(args[i], create=False)).astype(np.float64) * d).sum())
                      for i, d in step.items())
            cache.engine = None
        assert got == pytest.approx(want, rel=1e-6), ("gather" if gather else "taped", got, want)

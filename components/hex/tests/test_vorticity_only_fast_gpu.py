"""GPU value tests for vorticity_only_fast_v841 (v2) and bdy_state_at_3stage_scatter_f32 FMA/FTZ parity."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def _has_cuda() -> bool:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _make_horizontal(cp, *, nlev: int, nedges: int, nvertices: int, vertex_degree: int, seed: int):
    from woof.hex.cuda_backend.runtime import KernelCache
    from woof.hex.cuda_horizontal_v841 import CudaHorizontalV841

    rng = np.random.default_rng(seed)
    eov = rng.integers(0, nedges, size=(nvertices, vertex_degree), dtype=np.int32)
    eov[0, -1] = -1
    eov[nvertices // 2, 0] = -1
    voe = np.empty((nedges, 2), dtype=np.int32)
    for e in range(nedges):
        v0 = int(rng.integers(0, nvertices))
        v1 = (v0 + int(rng.integers(1, nvertices))) % nvertices
        voe[e] = (v0, v1)
    for v in range(min(nvertices, nedges)):
        e = int(eov[v, 0])
        if e >= 0:
            voe[e, 0 if (v % 2 == 0) else 1] = v

    dc_edge = rng.uniform(2500.0, 3500.0, size=nedges).astype(np.float32)
    inv_at = rng.uniform(1e-7, 5e-7, size=nvertices).astype(np.float32)
    f_vert = rng.uniform(5e-5, 1.2e-4, size=nvertices).astype(np.float32)
    normal = rng.normal(0.0, 15.0, size=(nlev, nedges)).astype(np.float32)

    horiz = object.__new__(CudaHorizontalV841)
    horiz.cp = cp
    horiz.nlev = nlev
    horiz.nedges = nedges
    horiz.nvertices = nvertices
    horiz.vertex_degree = vertex_degree
    horiz.kernel_cache = KernelCache()
    horiz._v841_kernels = {}
    horiz.mesh = SimpleNamespace(
        edges_on_vertex=cp.asarray(eov),
        vertices_on_edge=cp.asarray(voe),
        dc_edge=cp.asarray(dc_edge),
        f_vertex=cp.asarray(f_vert),
    )
    horiz.v841 = SimpleNamespace(inv_area_triangle=cp.asarray(inv_at))
    horiz._edge_field = lambda name, arr: arr
    horiz._edge_state = lambda rho, rho_u, nv: (nv, None, cp.zeros_like(nv))
    return horiz, cp.asarray(normal)


@pytest.mark.gpu
@pytest.mark.parametrize("vertex_degree", [3, 4])
def test_vorticity_only_fast_matches_reference_bit_for_bit(vertex_degree, monkeypatch):
    cp = pytest.importorskip("cupy")
    if not _has_cuda():
        pytest.skip("no CUDA device")
    from woof.hex import numerics
    from woof.hex.cuda_horizontal_v841 import CudaHorizontalV841
    from woof.hex.cuda_horizontal_fast_v841 import install_fast_horizontal_methods
    from woof.hex.cuda_dycore_fast_v841 import launch_vorticity_only_fast

    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(numerics, "_bound", False)

    horiz, normal = _make_horizontal(cp, nlev=59, nedges=128, nvertices=64, vertex_degree=vertex_degree, seed=11 + vertex_degree)
    ref = CudaHorizontalV841.solve_vorticity(horiz, None, None, normal_velocity=normal)
    assert float(cp.max(cp.abs(ref))) > 0.0

    fast_direct = launch_vorticity_only_fast(horiz, normal)
    np.testing.assert_array_equal(cp.asnumpy(fast_direct), cp.asnumpy(ref))

    install_fast_horizontal_methods(horiz)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.delenv("WOOF_HEX_FAST_DYCORE", raising=False)
    wired_on = horiz.solve_vorticity(None, None, normal_velocity=normal)
    np.testing.assert_array_equal(cp.asnumpy(wired_on), cp.asnumpy(ref))

    monkeypatch.setenv("GPUWM_FWD_SPEED", "0")
    wired_off = horiz.solve_vorticity(None, None, normal_velocity=normal)
    np.testing.assert_array_equal(cp.asnumpy(wired_off), cp.asnumpy(ref))


@pytest.mark.gpu
@pytest.mark.parametrize("strict", [False, True])
def test_bdy_3stage_scatter_matches_eager_lbc_state_at_bit_for_bit(strict, monkeypatch):
    cp = pytest.importorskip("cupy")
    if not _has_cuda():
        pytest.skip("no CUDA device")
    from woof.hex import numerics
    from woof.hex.cuda_backend.runtime import KernelCache
    from woof.hex.cuda_regional_v841 import CUDA_REGIONAL_SOURCE
    from woof.hex.cuda_subcycle_graphs import _get_bdy_3stage_kernel

    monkeypatch.setattr(numerics, "_mode", "strict" if strict else "fast")
    monkeypatch.setattr(numerics, "_bound", False)
    assert numerics.is_strict() is strict

    rng = np.random.default_rng(42)
    nlev, nsup, extent = 16, 64, 96
    idx = cp.asarray(np.sort(rng.choice(extent, size=nsup, replace=False)).astype(np.int64))
    state = cp.asarray(rng.uniform(0.5, 2.0, size=(nlev, nsup)).astype(np.float32))
    tend = cp.asarray(rng.uniform(-0.3, 0.3, size=(nlev, nsup)).astype(np.float32))
    dts = (np.float32(3582.0), np.float32(3576.0), np.float32(3564.0))

    cache = KernelCache()
    eager_k = cache.raw_kernel("regional_lbc_state_at_v841", CUDA_REGIONAL_SOURCE,
                               module_key="hexcore.cuda_regional_v841")
    total = nlev * nsup
    blocks = (total + 255) // 256
    refs = []
    for dt in dts:
        out = cp.empty((nlev, nsup), dtype=cp.float32)
        eager_k((blocks,), (256,), (np.int32(total), dt, state, tend, out))
        refs.append(out)

    scatter_k = _get_bdy_3stage_kernel(cp)
    o1 = cp.zeros((nlev, extent), dtype=cp.float32)
    o2 = cp.zeros((nlev, extent), dtype=cp.float32)
    o3 = cp.zeros((nlev, extent), dtype=cp.float32)
    scatter_k((blocks,), (256,), (
        np.int32(nlev), np.int32(nsup), np.int32(extent),
        dts[0], dts[1], dts[2], idx, state, tend, o1, o2, o3,
    ))

    idx_np = cp.asnumpy(idx)
    for got, ref in zip((o1, o2, o3), refs):
        np.testing.assert_array_equal(cp.asnumpy(got)[:, idx_np], cp.asnumpy(ref))

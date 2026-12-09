"""Verify regional flux fusion and the post-launch padding invariant."""

import os

import numpy as np
import pytest

from woof.hex.cuda_regional_v841 import CUDA_REGIONAL_SOURCE
from woof.hex.cuda_transport import _CUDA_SOURCE as CUDA_TRANSPORT_SOURCE
from woof.hex.cuda_transport_regional_slot_v841 import (
    _FUSED_FLUX_SOURCE,
    _entrypoint,
    launch_fused_transport_fluxes,
)


@pytest.mark.parametrize(("source", "name"), [
    (CUDA_REGIONAL_SOURCE, "transport_edge_values_regional_hoist_v841"),
    (CUDA_TRANSPORT_SOURCE, "transport_vertical_flux_hoist"),
], ids=("edge", "vertical"))
def test_stock_stencil_is_retained(source, name):
    original = _entrypoint(source, name).split("\n{\n", 1)[1]
    indexed = original.replace("    const int element = blockDim.x * blockIdx.x + threadIdx.x;\n", "")
    assert indexed in _FUSED_FLUX_SOURCE


@pytest.mark.gpu
@pytest.mark.parametrize(("tracers", "levels", "tile"), [(1, 3, 8), (3, 17, 4)])
def test_fused_flux_matches_both_inputs_and_outputs(tracers, levels, tile):
    if os.environ.get("WOOF_HEX_FUSION_GPU_TEST") != "1":
        pytest.skip("set WOOF_HEX_FUSION_GPU_TEST=1 inside a card grant")
    import cupy as cp

    from woof.hex.cuda_backend.runtime import KernelCache
    from woof.hex.cuda_regional_forecast_v841 import RegionalGarbageDiscipline
    from woof.hex.cuda_regional_v841 import CudaRegionalKernels
    from woof.hex.cuda_solve_region_v841 import SolveRegionKernels
    from woof.hex.cuda_transport import _kernel as transport_kernel

    cells, edges, width = 139, 419, 11
    cache = KernelCache()
    kernels = CudaRegionalKernels(cache)
    discipline = RegionalGarbageDiscipline(
        n_cells_solve=cells - 1, n_edges_solve=edges - 1, n_vertices_solve=281,
    )
    discipline.fused = SolveRegionKernels(cache)
    cache.post_launch = discipline.scrub
    rng = np.random.default_rng(647)

    def random(shape):
        return cp.asarray(rng.uniform(-0.5, 0.5, size=shape).astype(np.float32))

    tracer = random((tracers, levels, cells))
    tracer[:, :, 10] = np.nextafter(np.float32(0), np.float32(1))
    tracer[:, :, -1] = np.float32(9)
    horizontal = random((levels, edges))
    vertical = random((levels + 1, cells))
    vertical[:, -1] = np.float32(8)
    edge_ids = cp.arange(edges, dtype=cp.int32)
    neighbor_ids = cp.arange(width, dtype=cp.int32)
    bdy_mask = (edge_ids % 8).astype(cp.int32)
    dv_edge = cp.ones(edges, dtype=cp.float32)
    discipline.hold_immutable(dv_edge)
    cells_on_edge = (edge_ids[:, None] + cp.arange(2, dtype=cp.int32)) % cells
    adv_cells = (edge_ids[:, None] + neighbor_ids) % cells
    n_adv = cp.where(edge_ids % 2, width, 6).astype(cp.int32)
    adv, adv3 = random((edges, width)), random((edges, width))
    fzm, fzp = random((levels + 1,)), random((levels + 1,))

    def arguments():
        stage = tracer.copy()
        u = horizontal.copy()
        w = vertical.copy()
        edge_flux = cp.empty((tracers, levels, edges), dtype=cp.float32)
        level_flux = cp.empty((tracers, levels + 1, cells), dtype=cp.float32)
        edge_args = (np.int32(tracers), np.int32(levels), np.int32(cells),
                     np.int32(edges), np.int32(width), np.float32(0.25),
                     bdy_mask, dv_edge, cells_on_edge, stage, u, adv, adv3,
                     n_adv, adv_cells, edge_flux, np.int32(tile))
        vertical_args = (w, fzm, fzp, level_flux)
        return edge_args, vertical_args, (stage, u, w, edge_flux, level_flux)

    edge_count = edges * ((levels + tile - 1) // tile)
    interface_count = (levels + 1) * cells
    edge_args, vertical_args, reference = arguments()
    kernels.launch("transport_edge_values_regional_hoist_v841", edge_count, edge_args)
    transport_kernel("transport_vertical_flux_hoist", cache)(
        ((interface_count + 127) // 128,), (128,),
        (*edge_args[:3], edge_args[5], reference[0], *vertical_args),
    )
    assert discipline.fused_launches == 2

    edge_args, vertical_args, candidate = arguments()
    launch_fused_transport_fluxes(kernels, edge_count, interface_count, edge_args, vertical_args)
    assert discipline.fused_launches == 3
    for old, new in zip(reference, candidate, strict=True):
        np.testing.assert_array_equal(old.get().view(np.uint32), new.get().view(np.uint32))
    assert float(dv_edge[-1]) == 1.0

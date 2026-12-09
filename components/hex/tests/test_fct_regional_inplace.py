"""The regional edge pass keeps the published limiter's output words."""

import numpy as np
import pytest


@pytest.mark.gpu
def test_regional_edge_residual_matches_separate_mask_and_preserves_upwind():
    cp = pytest.importorskip("cupy")
    from woof.hex.cuda_transport_v841 import _launch

    rng = np.random.default_rng(841)
    tracers, levels, cells, edges = 3, 4, 19, 53
    shape = (tracers, levels, edges)
    high = cp.asarray(rng.normal(size=shape).astype("f4"))
    high[:, 0, :2] = cp.asarray([0.0, -0.0], dtype="f4")
    velocity = cp.asarray(rng.normal(size=(levels, edges)).astype("f4"))
    velocity[0, :2] = 0
    masks = np.resize(np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype="i4"), edges)
    mask = cp.asarray(masks)
    upwind, residual = cp.empty_like(high), cp.empty_like(high)
    fused_upwind, fused = cp.empty_like(high), high.copy()
    inputs = (*map(np.int32, (tracers, levels, cells, edges)), np.float32(1.25),
              cp.asarray(rng.random((tracers, levels, cells), dtype=np.float32)),
              velocity, cp.asarray(rng.uniform(10, 80, edges).astype("f4")),
              cp.asarray(rng.integers(0, cells, size=(edges, 2), dtype=np.int32)))

    _launch("fct_edge_residual_hoist_v841", levels * edges,
            (*inputs, high, upwind, residual), None)
    _launch("fct_boundary_residual_v841", tracers * levels * edges,
            (*map(np.int32, (tracers, levels, edges)), mask, residual), None)
    _launch("fct_edge_residual_regional_inplace_v841", levels * edges,
            (*inputs, mask, fused, fused_upwind), None)

    np.testing.assert_array_equal(cp.asnumpy(fused.view("u4")), cp.asnumpy(residual.view("u4")))
    np.testing.assert_array_equal(cp.asnumpy(fused_upwind.view("u4")), cp.asnumpy(upwind.view("u4")))
    np.testing.assert_array_equal(cp.asnumpy(fused.view("u4")[..., (masks == 4) | (masks == 5)]), 0)

# SPDX-License-Identifier: Apache-2.0
"""The compiled derivative engine follows a table of OUTPUT rows (woof.hex.ad.compiled.engine, ``pointer_tables``):
``prep_mass_v841_f32`` writes the species it hands the physics through a table of device pointers, one row a species.

THE BREAKAGE THIS PREVENTS: the engine saw integer words where the species' output rows were, so the physics of the
coupled gfs_v17 step got a zero tangent in vapour, cloud water, ice and every other species, and the adjoint with
respect to them stopped at the hand-over: no path led from the moisture state into the physics, in the tangent and
the adjoint alike (so the two agreed with each other and the door's dot test said nothing).

The engine's part is shown on a small kernel of the same form (a table of output rows, a rule that takes a stacked
buffer in the table's place, as prep_mass's rule does), in the tangent run, the reverse with its tape on the card and
the reverse with host offload.
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

NAME = "toy_rows_out_f32"
SOURCE = r'''
extern "C" __global__ void toy_rows_out_f32(const int n, const int nrows, const float *x, float *const *rows)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    for (int s = 0; s < nrows; ++s) rows[s][i] = (float)(s + 1) * x[i] * x[i];
}
'''


@pytest.fixture()
def toy(monkeypatch):
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    from woof.hex.ad.compiled import engine as E
    from woof.hex.ad.compiled.kernels.mpas_dycore_ad import AdKernelEntry
    kernel = cp.RawModule(code=SOURCE).get_function(NAME)

    def rows_of(inputs):
        assert inputs[3].dtype == cp.float32, "the rule must be handed a stacked buffer in the table's place"
        return inputs[3].shape[0]

    def jvp(inputs, tangents, meta, **_):
        x, dx = inputs[2], tangents[2]
        return {3: cp.stack([(s + 1) * 2.0 * x * dx.astype(cp.float32) for s in range(rows_of(inputs))])}

    def bwd(inputs, cots, meta, **_):
        x = inputs[2]
        g = cp.zeros_like(x)
        if 3 in cots:
            for s in range(cots[3].shape[0]):
                g += (s + 1) * 2.0 * x * cots[3][s].astype(cp.float32)
        return {2: g}

    def fwd(inputs, meta):
        return {}

    entry = AdKernelEntry(NAME, "toy", [2], [3], [], fwd, jvp, bwd, False, True)
    monkeypatch.setitem(E._POINTER_TABLE_OUT_ROWS, NAME, {3: lambda kargs: (int(kargs[0]),)})
    return E, kernel, {NAME: entry}


def _launch(n=50, nrows=3, seed=4):
    rng = np.random.default_rng(seed)
    x = cp.asarray(rng.standard_normal(n).astype(np.float32))
    rows = [cp.zeros(n, cp.float32) for _ in range(nrows)]
    table = cp.asarray(np.array([int(r.data.ptr) for r in rows], dtype=np.uint64))
    return x, rows, table, ((1,), (64,), (np.int32(n), np.int32(nrows), x, table))


def test_the_rows_written_through_a_table_carry_their_tangent(toy):
    E, kernel, registry = toy
    x, rows, table, (grid, block, args) = _launch()
    dx = cp.asarray(np.random.default_rng(5).standard_normal(x.size).astype(np.float32))
    with E.NativeCompiledAdjointEngine(registry, use_fast_gather=False, precision="f32", pointer_tables=True) as eng:
        eng.set_tl(x, dx)
        eng.tl_active = True
        eng.record_cuda_launch(kernel, NAME, grid, block, args, {})
        eng.tl_active = False
        for s, row in enumerate(rows):
            np.testing.assert_allclose(cp.asnumpy(row), (s + 1) * cp.asnumpy(x) ** 2, rtol=1e-6)   # the forward ran
            t = eng.tl_view(row, create=False)
            assert t is not None, f"output row {s} carries no tangent"
            np.testing.assert_allclose(cp.asnumpy(t), (s + 1) * 2.0 * cp.asnumpy(x) * cp.asnumpy(dx), rtol=2e-6)
        assert eng.unfollowed_pointer_tables == set()


@pytest.mark.parametrize("offload", [False, True])
def test_the_reverse_takes_the_gradient_of_each_row_written_through_a_table(toy, offload):
    E, kernel, registry = toy
    x, rows, table, (grid, block, args) = _launch()
    w = [np.random.default_rng(6 + s).standard_normal(x.size).astype(np.float32).astype(np.float64)
         for s in range(len(rows))]
    words = dict(use_fast_gather=True, offload_intermediates=True, offload_inputs=True) if offload \
        else dict(use_fast_gather=False)
    with E.NativeCompiledAdjointEngine(registry, precision="f32", pointer_tables=True, **words) as eng:
        handle = eng.protect_state({"x": x})["x"]
        eng.active = True
        eng.record_cuda_launch(kernel, NAME, grid, block, args, {})
        eng.active = False
        for row, ws in zip(rows, w):
            eng.add_grad(row, cp.asarray(ws))
        eng.reverse_all()
        g = eng.grad_view(handle, create=False)
        assert g is not None, "the input got no gradient from the rows written through the table"
        want = sum((s + 1) * 2.0 * cp.asnumpy(x).astype(np.float64) * ws for s, ws in enumerate(w))
        np.testing.assert_allclose(cp.asnumpy(g), want, rtol=5e-6, atol=1e-6)
        for row in rows:   # each row's gradient was taken, not left to be counted twice
            left = eng.grad_view(row, create=False)
            assert left is None or float(cp.abs(left).max()) == 0.0


def test_the_hand_over_s_species_rows_are_declared():
    """prep_mass_v841_f32's species output table (argument 12) is followed, so the door does not name it."""
    from woof.hex.ad.compiled import engine as E
    assert 12 in E._POINTER_TABLE_OUT_ROWS["prep_mass_v841_f32"]
    assert E._POINTER_TABLE_OUT_ROWS["prep_mass_v841_f32"][12]([55, 40962, 10]) == (55, 40962)

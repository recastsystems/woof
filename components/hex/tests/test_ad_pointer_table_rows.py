# SPDX-License-Identifier: Apache-2.0
"""The compiled derivative engine follows a pointer-table argument to its rows (woof.hex.ad.compiled.engine,
``pointer_tables``): the coupling kernel ``couple_cells_v841_f32`` takes the species tendencies as a table of device
pointers, one row a species.

THE BREAKAGE THIS PREVENTS: the table is integer words, so the tangent of every species tendency stopped at the
coupling and the reverse gave the tendencies no gradient. The coupled gfs_v17 step's derivative then held none of
the physics' moisture and tracer tendencies, the tangent and the adjoint agreed with each other all the same, and
the reverse read the rows through pointers kept from the forward (an illegal address once a row was freed).
"""
from __future__ import annotations

import numpy as np
import pytest


def test_a_row_pointer_is_found_in_the_buffer_that_holds_it():
    """CPU: the pointer arithmetic alone (which buffer a row lies in, and where)."""
    from woof.hex.ad.compiled.engine import pointer_table_row
    roots = {1000: 400, 5000: 1200}
    assert pointer_table_row(1000, 400, roots) == (1000, 0)          # the buffer itself
    assert pointer_table_row(5400, 400, roots) == (5000, 400)        # a row inside a stacked buffer
    assert pointer_table_row(5000, 1600, roots) is None              # longer than its buffer
    assert pointer_table_row(1200, 400, roots) is None               # runs past the end of its buffer
    assert pointer_table_row(3000, 400, roots) is None               # a buffer nobody recorded: a constant


@pytest.fixture(scope="module")
def card():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    return cp


def _launch_args(cp, rng, nlev=4, ncells=37, nspecies=3):
    """One coupling launch on small arrays: the forward kernel, its launch shape and arguments, and the rate rows."""
    from woof.hex import cuda_physics_v841 as P
    f32 = lambda a: cp.asarray(np.asarray(a, np.float32))
    rho = f32(0.6 + rng.random((nlev, ncells)))
    rho_theta = f32(rho.get() * (290.0 + 10.0 * rng.random((nlev, ncells))))
    q = f32(1e-3 + 1e-2 * rng.random((nspecies, nlev, ncells)))
    dtheta = f32(1e-3 * rng.standard_normal((nlev, ncells)))
    rates = [f32(1e-6 * rng.standard_normal((nlev, ncells))) for _ in range(nspecies)]
    table = cp.asarray(np.array([int(r.data.ptr) for r in rates], dtype=np.uint64))
    outs = [cp.zeros((nlev, ncells), cp.float32), cp.zeros((nlev, ncells), cp.float32),
            cp.zeros((nspecies, nlev, ncells), cp.float32)]
    invalid = cp.zeros((1,), cp.int32)
    module = cp.RawModule(code=P._CUDA_SOURCE, options=("--std=c++17", "--fmad=false"))
    kernel = module.get_function("couple_cells_v841_f32")
    threads = 128
    grid, block = ((ncells + threads - 1) // threads,), (threads,)
    # the scalars go in whole, as the forecast hands them: the kernel reads the vapour plane, and its generated
    # reverse writes a gradient for every plane (a single plane here would be written past its end)
    args = (np.int32(nlev), np.int32(ncells), np.int32(nspecies), P.RV_OVER_RD_F32, rho, rho_theta, q, dtheta,
            table, outs[0], outs[1], outs[2], invalid)
    return kernel, grid, block, args, rates, outs, q


def test_the_species_tendencies_carry_their_tangent_through_the_coupling(card):
    cp = card
    from woof.hex.ad.compiled import engine as E
    rng = np.random.default_rng(11)
    kernel, grid, block, args, rates, outs, _q = _launch_args(cp, rng)
    d_rates = [cp.asarray(rng.standard_normal(r.shape).astype(np.float32)) for r in rates]
    with E.NativeCompiledAdjointEngine(use_fast_gather=False, precision="f32", pointer_tables=True) as eng:
        for r, d in zip(rates, d_rates):
            eng.set_tl(r, d)
        eng.tl_active = True
        eng.record_cuda_launch(kernel, "couple_cells_v841_f32", grid, block, args, {})
        eng.tl_active = False
        tl_q = eng.tl_view(outs[2], create=False)
        assert tl_q is not None, "the coupled species tendency carries no tangent"
        tl_q = cp.asnumpy(tl_q).astype(np.float64)
    # the coupled species tendency is mass times rate: its tangent in the rate is mass times the rate's tangent
    rho = cp.asnumpy(args[4]).astype(np.float64)
    want = np.stack([rho * cp.asnumpy(d).astype(np.float64) for d in d_rates])
    assert np.abs(tl_q).max() > 0
    np.testing.assert_allclose(tl_q, want, rtol=2e-6, atol=0)


@pytest.mark.parametrize("offload", [False, True])
def test_the_reverse_gives_each_species_tendency_its_gradient_and_reads_no_kept_pointer(card, offload, monkeypatch):
    cp = card
    from woof.hex.ad.compiled import engine as E
    rng = np.random.default_rng(12)
    kernel, grid, block, args, rates, outs, _q = _launch_args(cp, rng)
    w = rng.standard_normal(outs[2].shape)
    if offload:
        dispatch = E.fast_gather.dispatch_fast_gather_bwd

        def check_rows(*args, ptr_rows, **kwargs):
            stacked, targets = ptr_rows[8]
            for i, row in enumerate(targets):
                assert isinstance(row, cp.ndarray)
                np.testing.assert_array_equal(cp.asnumpy(row), cp.asnumpy(stacked[i]))
            return dispatch(*args, ptr_rows=ptr_rows, **kwargs)

        monkeypatch.setattr(E.fast_gather, "dispatch_fast_gather_bwd", check_rows)
    with E.NativeCompiledAdjointEngine(use_fast_gather=offload, precision="f32", pointer_tables=True,
                                      offload_intermediates=offload, offload_inputs=offload) as eng:
        eng.protect_state({str(i): row for i, row in enumerate(rates)})
        eng.active = True
        eng.record_cuda_launch(kernel, "couple_cells_v841_f32", grid, block, args, {})
        eng.active = False
        rho = cp.asnumpy(args[4]).astype(np.float64)
        # the rows change after the launch: the reverse must read what they were at the launch
        for r in rates:
            r[...] = cp.float32(7.0e3)
        eng.add_grad(outs[2], cp.asarray(w))
        eng.reverse_all()
        grads = [eng.grad_view(r, create=False) for r in rates]
        assert all(g is not None for g in grads), "a species tendency got no gradient from the coupling"
        got = np.stack([cp.asnumpy(g) for g in grads])
        g_rho = cp.asnumpy(eng.grad_view(args[4], create=False))
    np.testing.assert_allclose(got, rho[None] * w, rtol=2e-6, atol=0)
    # dry density's gradient holds the rows' values at the launch (about 1e-6), not what was written after it
    assert np.abs(g_rho).max() < 1.0


def test_without_the_word_the_table_is_left_alone(card):
    """The default: the routes that hand this kernel stacked rows see the engine they had."""
    cp = card
    from woof.hex.ad.compiled import engine as E
    rng = np.random.default_rng(13)
    kernel, grid, block, args, rates, outs, _q = _launch_args(cp, rng)
    with E.NativeCompiledAdjointEngine(use_fast_gather=False, precision="f32") as eng:
        assert eng.pointer_tables is False
        assert eng._pointer_table_tangents("couple_cells_v841_f32", list(args)) == {}
        assert eng._pointer_table_rows("couple_cells_v841_f32", list(args)) == {}

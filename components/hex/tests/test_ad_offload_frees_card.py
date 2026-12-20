# SPDX-License-Identifier: Apache-2.0
"""Host offload of the compiled derivative engine (woof.hex.ad.compiled.engine, ``offload_intermediates``): the reverse
keeps no dynamic argument array of a recorded launch on the card and restores the recorded inputs for the gather
and taped reverse rules.

THE BREAKAGE THIS PREVENTS: the reverse closure of every recorded launch read the launch's own argument list, so every
array the taped forward made stayed on the card until the tape was dropped; host offload wrote the step to the host
and to files and freed nothing (a 60 km gfs_v17 step's taped forward ran out of a 32 GB card with 21 GB of it also in
files). And external_tendency_f32, linear and with no gather reverse, stopped the reverse on "needs saved inputs
[1, 2] that host offload did not keep".
"""
from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


@pytest.fixture(scope="module")
def kernel():
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    from woof.hex.ad import external_tendency as ET
    return cp.RawModule(code=ET.SOURCE).get_function(ET.KIND), ET


def _engine():
    from woof.hex.ad.compiled import engine as E
    return E.NativeCompiledAdjointEngine(use_fast_gather=True, precision="f32", offload_intermediates=True,
                                         offload_inputs=True)


def test_the_reverse_keeps_no_argument_array_of_a_recorded_launch_on_the_card(kernel):
    fn, ET = kernel
    n = 4096
    with _engine() as eng:
        ext = cp.asarray(np.random.default_rng(1).standard_normal(n).astype(np.float32))
        target = cp.zeros(n, cp.float32)
        eng.protect_state({"ext": ext})
        eng.active = True
        eng.record_cuda_launch(fn, ET.KIND, ((n + ET.THREADS - 1) // ET.THREADS,), (ET.THREADS,),
                               (np.int32(n), ext, target), {})
        eng.active = False
        alive = weakref.ref(target)
        del target
        gc.collect()
        assert alive() is None, "the recorded launch still holds its output array on the card"


def test_a_linear_kernel_with_no_gather_reverse_runs_its_taped_rule(kernel, monkeypatch):
    from woof.hex.ad.compiled import engine as E

    fn, ET = kernel
    monkeypatch.setattr(E.fast_gather, "GATHER_OFF", frozenset({ET.KIND}))
    n = 1000
    rng = np.random.default_rng(2)
    w = rng.standard_normal(n).astype(np.float32).astype(np.float64)   # words the single-precision rule carries exactly
    with _engine() as eng:
        ext = cp.asarray(rng.standard_normal(n).astype(np.float32))
        target = cp.zeros(n, cp.float32)
        handle = eng.protect_state({"ext": ext})["ext"]
        eng.active = True
        eng.record_cuda_launch(fn, ET.KIND, ((n + ET.THREADS - 1) // ET.THREADS,), (ET.THREADS,),
                               (np.int32(n), ext, target), {})
        eng.active = False
        np.testing.assert_array_equal(cp.asnumpy(target), cp.asnumpy(ext))   # the forward ran as it is
        eng.add_grad(target, cp.asarray(w))
        eng.reverse_all()
        g = eng.grad_view(handle, create=False)
        assert g is not None, "the tendency table got no gradient"
        np.testing.assert_array_equal(cp.asnumpy(g), w)   # the axpy's transpose: the target's gradient, word for word


@pytest.mark.parametrize("taped", [False, True], ids=["gather", "taped"])
def test_reverse_receives_recorded_arrays_and_accumulates_into_the_original_view(kernel, monkeypatch, taped):
    """A protected input and an in-place output reached the gather as buffer tokens without a device."""
    from woof.hex.ad.compiled import engine as E

    fn, ET = kernel
    n = 16
    source = cp.arange(n + 2, dtype=cp.float32)
    ext = source[1:-1]
    target = cp.full(n, 7, dtype=cp.float32)
    with _engine() as eng:
        if taped:
            monkeypatch.setattr(E.fast_gather, "GATHER_OFF", frozenset({ET.KIND}))
            entry = eng.registry[ET.KIND]
            bwd = entry.bwd

            def check_values(inputs, *args, **kwargs):
                np.testing.assert_array_equal(cp.asnumpy(inputs[1]), np.arange(1, n + 1, dtype=np.float32))
                np.testing.assert_array_equal(cp.asnumpy(inputs[2]), np.full(n, 7, dtype=np.float32))
                return bwd(inputs, *args, **kwargs)

            monkeypatch.setattr(entry, "bwd", check_values)
        handle = eng.protect_state({"source": source})["source"]
        eng.active = True
        eng.record_cuda_launch(fn, ET.KIND, (1,), (ET.THREADS,), (np.int32(n), ext, target), {})
        eng.active = False
        ext.fill(-99)
        eng.add_grad(target, cp.arange(1, n + 1, dtype=cp.float64))
        eng.reverse_all()
        assert (eng.fast_gather_hits, eng.wengert_hits) == ((0, 1) if taped else (1, 0))
        np.testing.assert_array_equal(cp.asnumpy(eng.grad_view(handle)), np.r_[0, np.arange(1, n + 1), 0])
        np.testing.assert_array_equal(cp.asnumpy(eng.grad_view(target)), np.arange(1, n + 1))


@pytest.mark.parametrize("room", [10**9, 5 * 4096, 1])
def test_a_step_in_parts_gives_the_gradient_of_the_step_kept_whole(kernel, room):
    """Seven launches and a copy over four buffers, reversed whole from the host and in parts from the card: the same
    words, whatever the room (one part, a few, one an operation)."""
    from woof.hex.ad.compiled.step_parts import split

    fn, ET = kernel
    n = 1024
    rng = np.random.default_rng(5)
    start = {k: rng.standard_normal(n).astype(np.float32) for k in "abc"}
    seed = rng.standard_normal(n)
    fixed = cp.asarray(rng.standard_normal(n).astype(np.float32))

    def forward(eng, host):
        arrs = {k: cp.asarray(v) for k, v in host.items()}
        held = eng.protect_state(arrs)
        from woof.hex.ad.compiled.engine import ObservingCupyProxy
        proxy = ObservingCupyProxy(cp, eng)
        eng.active = True
        def add(x, y):
            eng.record_cuda_launch(fn, ET.KIND, ((n + ET.THREADS - 1) // ET.THREADS,), (ET.THREADS,), (np.int32(n), x, y), {})
        work = cp.zeros(n, cp.float32)
        add(arrs["a"], work); add(fixed, work); add(work, arrs["b"])
        kept = proxy.array(work, copy=True)
        work = cp.zeros(n, cp.float32)      # the first work array goes back to the pool: its place may be taken again
        add(arrs["b"], work); add(kept, arrs["c"]); add(work, arrs["c"]); add(arrs["c"], arrs["a"])
        eng.active = False
        return arrs, held

    def seeded(eng, arrs):
        eng.add_grad(arrs["a"], cp.asarray(seed))

    with _engine() as eng:
        eng.mark_static(fixed)
        arrs, held = forward(eng, start)
        seeded(eng, arrs)
        eng.reverse_all()
        whole = {k: cp.asnumpy(eng.grad_view(h)) for k, h in held.items()}
    assert all(np.abs(v).max() > 0 for v in whole.values())
    with _engine() as eng:
        eng.mark_static(fixed)
        eng.begin_parts()
        eng.rewind(None)
        forward(eng, start)
        assert eng.parts.finish() and not eng._offload_ops
        measured = eng.parts.measured
        cut = split(measured, room)
        assert len(measured) == 8 and (len(cut) == 1 if room == 10**9 else len(cut) > 1)
        eng.keep_on_card(max(b for _l, _h, b in cut))
        for i, (lo, hi, _b) in enumerate(cut):
            eng.rewind((lo, hi), measured)
            arrs, held = forward(eng, start)
            assert eng.parts.finish() and len(eng._offload_ops) == hi - lo
            if not i:
                seeded(eng, arrs)
            eng.reverse_all()
        parts = {k: cp.asnumpy(eng.grad_view(h)) for k, h in held.items()}
        assert eng.host_snap_spills == 0      # every array the reverse read stayed on the card
    for k in whole:
        np.testing.assert_array_equal(parts[k], whole[k])


def _tables(cache, idx):
    return [cp.asnumpy(a) for a in cache.get_transpose_csr(idx, 4, 4, 2)]


def test_the_mesh_cache_does_not_hold_the_slab_a_table_lies_in():
    """120 km, 32 GB card: the dynamics' reverse left 18 GB on the card, and the physics' reverse ran out."""
    from woof.hex.ad.compiled.engine import _TapeBumpArena
    from woof.hex.ad.compiled.kernels.mpas_v841_fast_gather import MeshTransposeCache
    slab, cache = _TapeBumpArena(1 << 20), MeshTransposeCache()
    _tables(cache, slab.alloc_copy(cp.asarray([[0, 1], [1, 2], [2, 3], [3, 0]], cp.int32)))
    block = weakref.ref(slab._buf)
    slab.release()
    gc.collect()
    assert block() is None


def test_the_mesh_cache_reads_the_table_that_lies_in_the_tape_slab_now():
    """The next part of a step writes another table where the last one lay."""
    from woof.hex.ad.compiled.engine import _TapeBumpArena
    from woof.hex.ad.compiled.kernels.mpas_v841_fast_gather import MeshTransposeCache
    slab, cache = _TapeBumpArena(1 << 20), MeshTransposeCache()
    first, then = (cp.asarray(t, cp.int32) for t in ([[0, 1], [1, 2], [2, 3], [3, 0]], [[3, 2], [0, 1], [1, 0], [2, 3]]))
    a = slab.alloc_copy(first)
    was = _tables(cache, a)
    slab.reset()
    b = slab.alloc_copy(then)
    assert int(a.data.ptr) == int(b.data.ptr)
    for got, want in zip(_tables(cache, b), _tables(MeshTransposeCache(), then)):
        assert np.array_equal(got, want)
    slab.reset()
    for got, want in zip(_tables(cache, slab.alloc_copy(first)), was):
        assert np.array_equal(got, want)

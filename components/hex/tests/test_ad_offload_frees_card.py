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

# SPDX-License-Identifier: Apache-2.0
"""Host offload of the compiled derivative engine (woof.hex.ad.compiled.engine, ``offload_intermediates``): the reverse
keeps no argument array of a recorded launch on the card, and a linear kernel with no gather reverse runs its taped
rule from the shapes of its arguments.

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


def test_a_linear_kernel_with_no_gather_reverse_runs_from_the_shapes_of_its_arguments(kernel):
    fn, ET = kernel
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

"""NTU (mp_physics=56): hail and cloud held at a size limit are divided as WRF divides them (3.1).

THE BREAKAGE THIS PREVENTS.  Hail that would be smaller than 1 mm gets the number that makes it 1 mm, and later in the step
hail smaller than 1 mm becomes graupel.  Which side of its own limit it lies on is a matter of the last bit.  With CUDA's
logf, which errs to one side there, a plain run turned nearly all of that hail to graupel where WRF keeps a third of it: on
2048 built columns hail was smaller in 6420 cells and larger in 200, and rain larger in 1233 and smaller in 743.  Hail known
by its mass and number alone, without a spread of sizes, shows it whole: WRF keeps all of it, a plain run kept none.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]
KERNEL = """
extern "C" __global__ void sides(const float* t, const float* q, const float* spread, int* hail, int* cloud, const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float number = 1.0e8f * q[i] / 1.0e-3f, second = 0.0f, slope = 0.0f, shape = 0.0f, size = 0.0f, av = 0.0f, bv = 0.0f;
    // Every second hail is known by its mass and number alone; the others have a spread of sizes.
    if (i % 2) second = NTU_POWF(0.1f * spread[i] * number * ntu_sq((q[i] * NTU_V2M3) / NTU_RHOH), NTU_THRD);
    ntu_solve_afah(t[i], 1.0f, q[i], number, second, slope, shape, size, av, bv);
    hail[i] = NTU_POWF(((q[i] * NTU_IAMH) / number), NTU_THRD) < NTU_DHMIN;
    number = 1.0e8f * q[i] * spread[i];
    ntu_solve_afac(nullptr, t[i], q[i], number, slope, size, shape);
    cloud[i] = size > NTU_DCR;
}
"""


def _sides(monkeypatch, mode):
    """Of 65536 hails and clouds held at the limit, the share the next limit takes with ``mode``'s functions: hail with mass
    and number alone, hail with a spread of sizes, cloud."""
    import cupy as cp
    from woof import numerics
    from woof.core import ntu
    with monkeypatch.context() as patch:
        patch.setattr(numerics, "mode", lambda: mode)
        source = ntu.module_source(64) + KERNEL
    n, r = 65536, np.random.default_rng(1)
    given = [cp.asarray(a.astype(np.float32)) for a in (r.uniform(230, 290, n), 10 ** r.uniform(-4.5, -2.3, n), r.uniform(1, 9, n))]
    out = [cp.zeros(n, cp.int32) for _ in range(2)]
    kernel = cp.RawModule(code=source, options=ntu.MODULE_OPTIONS).get_function("sides")
    kernel((n // 64,), (64,), (*given, *out, np.int32(n)))
    return float(out[0][::2].mean()), float(out[0][1::2].mean()), float(out[1].mean())


def test_what_is_held_at_a_limit_is_divided_as_wrf_divides_it(monkeypatch):
    strict, plain = _sides(monkeypatch, "strict"), _sides(monkeypatch, "fast")
    print("share over the limit (hail by mass and number, hail with a spread, cloud): strict", strict, "plain", plain)
    assert strict[0] < 0.02 and 0.1 < strict[1] < 0.9, strict      # the last bit decides, and WRF keeps the first kind as hail
    assert all(abs(a - b) < 0.05 for a, b in zip(plain, strict)), (plain, strict)

"""In-out views of a generated derivative kernel are never restrict-qualified.

Breakage this prevents: cuda-ad-gen emitted ``const ad_scalar_t* __restrict__ _ad_vin_<a>``
(and ``__restrict__`` on the other views) for an in-out array.  The two views name one
array; the in-out read goes through either (``vout ? *vout : *vin``), and NVRTC compiled
that read as a non-coherent load (``ld.global.nc``).  On an RTX 4090 (sm_89) a word read
back after this thread had stored to it then came back as it was on input: 8 of the reach
work's in-out kernels gave wrong derivatives there (primal off by up to 1.9 relative, dot
test off by up to 1.05) while the same files passed on sm_120 (25 Nov 2026).  The minimal
case is the generator's golden kernel ``inout_rw`` (``a[i] = a[i] * b[i]; a[i] = a[i] + 1``):
before the fix every one of its 4,096 primal words was wrong on the 4090.

This file runs ``inout_rw`` on the card; tests/test_ad_reach.py checks that no shipped or golden
file restrict-qualifies an in-out view.
"""
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tools" / "ad" / "cuda-ad-gen" / "tests" / "golden" / "expected"


@requires_gpu
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_inout_word_read_after_this_threads_store_on_this_card(precision):
    import cupy as cp
    from woof.ad.kernels import DerivativeKernels
    dk = DerivativeKernels("inout_rw", options=("-std=c++17",), precision=precision, generated_dir=GOLDEN)
    n = 4096
    rng = np.random.default_rng(3)
    a, b = rng.uniform(0.5, 1.5, n), rng.uniform(0.5, 1.5, n)
    grid, block = ((n + 127) // 128,), (128,)
    dt = np.dtype(precision).type
    y, _ = dk.tangent("inout_rw", grid, block, {"a": a, "b": b}, {}, {"n": n})
    want = (a.astype(precision) * b.astype(precision) + dt(1)).astype(precision)
    got = cp.asnumpy(y["a"])
    assert int(np.sum(got != want)) == 0, f"{int(np.sum(got != want))} of {n} primal words differ from a*b+1"
    dx = {"a": rng.uniform(-1, 1, n), "b": rng.uniform(-1, 1, n)}
    w = {"a": rng.uniform(-1, 1, n)}
    _, dy = dk.tangent("inout_rw", grid, block, {"a": a, "b": b}, dx, {"n": n})
    exact = dx["a"] * b + a * dx["b"]
    rel = np.max(np.abs(cp.asnumpy(dy["a"]) - exact) / (np.abs(exact) + 1e-30))
    assert rel < (1e-10 if precision == "float64" else 1e-2), rel   # elementwise, near-zero tangents included
    ya, g, _ = dk.adjoint("inout_rw", grid, block, {"a": a, "b": b}, w, {"n": n})
    assert int(np.sum(cp.asnumpy(ya["a"]) != want)) == 0
    lhs = float(cp.sum(cp.asarray(dy["a"], cp.float64) * cp.asarray(w["a"])))
    rhs = sum(float(cp.sum(cp.asarray(g[k], cp.float64) * cp.asarray(dx[k]))) for k in g)
    assert lhs != 0.0 and rhs != 0.0
    assert abs(lhs - rhs) / max(abs(lhs), abs(rhs)) < (1e-12 if precision == "float64" else 1e-5)

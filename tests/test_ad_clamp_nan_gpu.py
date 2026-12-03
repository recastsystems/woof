"""A generated kernel's primal gives a clamp of a NaN what the compiled forward gives it.

Breakage this prevents: the compiled forward ``fmaxf(0.0f, fminf(1.0f, x))`` is one saturating
instruction on the card, so a NaN ``x`` comes out 0 (IEEE fminf/fmaxf would give 1).  The header's
fmin/fmax picked their result with isnan and compare branches, which kept the IEEE 1: in an opaque
short-wave layer (woof-nam's spcvrtc, 1/0 then 0*inf) the generated tangent and adjoint gave 1 where
the released kernel gave 0, and a ``fminf(1, x)`` of x = 1e-40 kept x where the forward gave 0.  On an
RTX 5070 Ti (sm_120, NVRTC 13.4) 7 of 14 small clamp kernels through the generator differed from the
forward in 1 to 4 of 11 to 13 words with the engine's plain options, 5 of 14 with explicit IEEE options;
0 of 14 with the header changed (26 Nov 2026).  The header now computes the value with the forward's
own calls and picks only the derivative by branch.

This file runs the generator's golden case ``clamp_nan`` (tools/ad/cuda-ad-gen/tests/golden) on the card.
"""
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tools" / "ad" / "cuda-ad-gen" / "tests" / "golden"
SPECIAL = np.array([np.nan, -np.nan, np.inf, -np.inf, -1.0, -0.0, 0.0, 1e-40, 0.3, 1.0, 1.5, 3.0, -3.0],
                   np.float32)
PAIRS = np.array([(np.inf, 0.0), (0.0, np.inf), (np.nan, 1.0), (1e30, 1e30), (0.5, 0.5), (-1.0, 2.0),
                  (2.0, 2.0), (-np.inf, 0.0), (0.25, 4.0), (0.0, 0.0), (3.0, 0.5)], np.float32)


def _values(kernel):
    if kernel == "clamp01_product":
        return {"a": PAIRS[:, 0].copy(), "b": PAIRS[:, 1].copy()}, ["a", "b"]
    return {"x": SPECIAL.copy()}, ["x"]


@requires_gpu
@pytest.mark.parametrize("kernel", ["clamp01", "clamp01_product", "min_one"])
def test_generated_primal_gives_a_clamp_what_the_forward_gives_on_this_card(kernel):
    import cupy as cp
    from woof.ad.kernels import DerivativeKernels
    options = ("-std=c++17",)
    fwd = cp.RawModule(code=(GOLDEN / "clamp_nan.cu").read_text(encoding="utf-8"), options=options)
    vals, active = _values(kernel)
    n = len(vals[active[0]])
    dev = {k: cp.asarray(v) for k, v in vals.items()}
    y = cp.zeros(n, cp.float32)
    fwd.get_function(kernel)((1,), (32,), (*[dev[k] for k in active], y, np.int32(n)))
    want = cp.asnumpy(y)
    dk = DerivativeKernels("clamp_nan", options=options, precision="float32", generated_dir=GOLDEN / "expected")
    io = {**vals, "y": np.zeros(n, np.float32)}
    yt, dy = dk.tangent(kernel, (1,), (32,), io, {k: np.ones(n) for k in active}, {"n": n})
    ya, g, _ = dk.adjoint(kernel, (1,), (32,), io, {"y": np.ones(n)}, {"n": n})
    for label, got in (("tangent", yt["y"]), ("adjoint", ya["y"])):
        got = cp.asnumpy(got).astype(np.float32)
        bad = np.flatnonzero(got.view(np.uint32) != want.view(np.uint32))
        assert bad.size == 0, (f"{label} primal differs from the forward in {bad.size} of {n} words: "
                               + ", ".join(f"in {[float(vals[k][i]) for k in active]} forward {want[i]} "
                                           f"generated {got[i]}" for i in bad))
    d = cp.asnumpy(dy["y"])
    gsum = sum(cp.asnumpy(g[k]) for k in g)
    assert np.all(np.isfinite(d)) and np.all(np.isfinite(gsum))
    if kernel == "clamp01":
        nan_in = np.isnan(SPECIAL)
        assert np.all(d[nan_in] == 0) and np.all(gsum[nan_in] == 0)   # the forward's value there is a constant
        inside = (SPECIAL > 0) & (SPECIAL < 1) & (np.abs(SPECIAL) > 1e-30)
        assert np.all(d[inside] == 1) and np.all(gsum[inside] == 1)

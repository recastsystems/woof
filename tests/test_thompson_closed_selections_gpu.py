"""The closed Thompson limiter's integer-pipe selections return what fmax returns, bit for bit.

Breakage this catches: the closed limiter (woof.core.thompson_closed, on by default) picks each
species' bound in the two forecast networks with fmax(0.0, +-x) and "fmax(0.0, +-x) > 0".  On
compute capability 12.0 GeForce cards each of those is a double-precision compare (DSETP) at 1/64
rate, so there the closed form reads them from the bit patterns on the integer pipe (thc_pos,
thc_posn, thc_ispos, thc_isposn, inline PTX in its sm_120 diff kernels/closed/thompson_sm120.cu.diff;
fmax itself elsewhere), and it tests each species' bound factor against 1.0 on its bit pattern
(thc_isone) to skip the factors where no bound binds.  A helper that differs from fmax on any
input (a signed zero, a NaN of either sign, a subnormal, an infinity) would change forecasts without
a word.  This compiles the helpers exactly as the sm_120 diff carries them, beside fmax, on this
card, and compares the bits on every special value and on two million random bit patterns and
ordinary magnitudes.
"""
from __future__ import annotations

import re

import numpy as np

from conftest import requires_gpu

_SPECIAL = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.0e-300, -1.0e-300, 5e-324, -5e-324,
            2.2250738585072014e-308, -2.2250738585072014e-308, 2.225073858507201e-308,
            -2.225073858507201e-308, 1.7976931348623157e308, -1.7976931348623157e308,
            np.inf, -np.inf, 1.0e-12, 3.0e-3, -3.0e-3, 1.401298464324817e-45, -1.401298464324817e-45]
_NAN_BITS = [0x7FF8000000000000, 0xFFF8000000000000, 0x7FF0000000000001, 0xFFF0000000000001,
             0x7FFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF, 0x7FF4000000000000, 0xFFF4000000000000]


def _helpers() -> str:
    """The helper block as the sm_120 diff adds it to thompson.cu: thc_isone, then the four selections."""
    from woof.core import thompson_closed
    diff = (thompson_closed._DIR / thompson_closed.SM120_UNITS["thompson.cu"]).read_text(encoding="utf-8")
    added = "".join(line[1:] + "\n" for line in diff.splitlines()
                    if line.startswith("+") and not line.startswith("+++"))
    start = added.index("__device__ __forceinline__ bool thc_isone(double x)")
    fallback = added.index("__device__ __forceinline__ double thc_posn(double x) { return fmax(0.0, -x); }")
    end = added.index("#endif\n", fallback) + len("#endif\n")
    block = added[start:end]
    assert "asm(" in block and "thc_posn" in block and "#if defined(__CUDA_ARCH__)" in block, block[:200]
    return block


_KERNEL = r"""
extern "C" __global__ void sel(const double* x, unsigned long long* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double v = x[i];
    unsigned long long* o = out + 10 * (size_t)i;
    o[0] = __double_as_longlong(fmax(0.0, v));
    o[1] = __double_as_longlong(thc_pos(v));
    o[2] = __double_as_longlong(fmax(0.0, -v));
    o[3] = __double_as_longlong(thc_posn(v));
    o[4] = (fmax(0.0, v) > 0.0) ? 1ULL : 0ULL;
    o[5] = thc_ispos(v) ? 1ULL : 0ULL;
    o[6] = (fmax(0.0, -v) > 0.0) ? 1ULL : 0ULL;
    o[7] = thc_isposn(v) ? 1ULL : 0ULL;
    o[8] = (v == 1.0) ? 1ULL : 0ULL;
    o[9] = thc_isone(v) ? 1ULL : 0ULL;
}
"""


@requires_gpu
def test_closed_selections_match_fmax_on_this_card():
    import cupy as cp
    # the options the thompson module compiles with (woof.core.kernels.load_module, route R1)
    mod = cp.RawModule(code=_helpers() + _KERNEL, options=("-std=c++17",))
    sel = mod.get_function("sel")
    rng = np.random.default_rng(20261215)
    n = 1_000_000
    bits = np.concatenate([
        np.array(_SPECIAL, dtype=np.float64).view(np.uint64),
        np.array(_NAN_BITS, dtype=np.uint64),
        # 1.0, its neighbours and the bound factors the closure forms near it
        np.array([1.0, np.nextafter(1.0, 2.0), np.nextafter(1.0, 0.0), -1.0], dtype=np.float64).view(np.uint64),
        rng.integers(0, 2**64, n, dtype=np.uint64, endpoint=False),
        # ordinary magnitudes of either sign, where the closure lives
        (rng.uniform(-1.0, 1.0, n) * 10.0 ** rng.uniform(-30, 3, n)).view(np.uint64),
    ])
    x = cp.asarray(bits.view(np.float64))
    out = cp.zeros(10 * x.size, dtype=cp.uint64)
    sel(((x.size + 255) // 256,), (256,), (x, out, np.int32(x.size)))
    o = cp.asnumpy(out).reshape(-1, 10)
    for col, what in ((0, "thc_pos"), (2, "thc_posn"), (4, "thc_ispos"), (6, "thc_isposn"), (8, "thc_isone")):
        bad = np.flatnonzero(o[:, col] != o[:, col + 1])
        assert bad.size == 0, (what, [hex(int(bits[i])) for i in bad[:8]])

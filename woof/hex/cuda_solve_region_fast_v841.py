"""Opt-in zero-H2D inline-argument garbage column scrubber for regional meshes.

Activated ONLY when ``GPUWM_FWD_SPEED=1`` (default OFF).
Eliminates the per-launch H2D descriptor upload, ``cudaHostAlloc``, and
``cudaEvent`` churn in ``SolveRegionKernels.scrub_columns`` by passing up to
8 ``(ptr, rows, stride, solve, bits)`` descriptors directly by value in kernel
parameters (CUDA constant parameter bank).  0-ULP identical to
``solve_region_scrub_columns_v841``.
"""
from __future__ import annotations

from typing import Any, Sequence
import numpy as np

MODULE_KEY = "hexcore.cuda_solve_region_fast_v841"
_SCRUB_THREADS = 128

_FAST_SCRUB_SOURCE = r"""
struct ScrubEntry {
    unsigned long long ptr;
    int rows;
    int stride;
    int solve;
    unsigned int bits;
};

struct ScrubBatch8 {
    ScrubEntry e[8];
};

extern "C" __global__ void solve_region_scrub_inline8_v841(
    const ScrubBatch8 batch, const int n_arrays)
{
    const int j = blockIdx.y;
    if (j >= n_arrays) return;
    const int rows = batch.e[j].rows;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float* base = (float*)batch.e[j].ptr;
    const long long idx = (long long)r * (long long)batch.e[j].stride + (long long)batch.e[j].solve;
    base[idx] = __uint_as_float(batch.e[j].bits);
}
"""

_SCRUB_ENTRY_DTYPE = np.dtype([
    ("ptr", np.uint64),
    ("rows", np.int32),
    ("stride", np.int32),
    ("solve", np.int32),
    ("bits", np.uint32),
], align=True)

_BATCH8_DTYPE = np.dtype([("e", _SCRUB_ENTRY_DTYPE, (8,))], align=True)
_BATCH_BUF = np.zeros((1,), dtype=_BATCH8_DTYPE)


def scrub_columns_inline(
    cache: Any,
    entries: Sequence[tuple[int, int, int, int, float]],
) -> None:
    """Scrub garbage columns with by-value kernel parameters (0 H2D copies, 0-ULP identical)."""
    if not entries:
        return
    kern = getattr(cache, "_fast_scrub_inline8_kernel", None)
    if kern is None:
        kern = cache.raw_kernel(
            "solve_region_scrub_inline8_v841",
            _FAST_SCRUB_SOURCE,
            module_key=MODULE_KEY,
        )
        cache._fast_scrub_inline8_kernel = kern
    n_total = len(entries)
    pos = 0
    buf = _BATCH_BUF
    earr = buf["e"][0]
    while pos < n_total:
        end = min(pos + 8, n_total)
        chunk = end - pos
        tallest = 1
        for i in range(chunk):
            ptr, count, stride, solve, pool = entries[pos + i]
            if count > tallest:
                tallest = count
            earr[i]["ptr"] = int(ptr)
            earr[i]["rows"] = int(count)
            earr[i]["stride"] = int(stride)
            earr[i]["solve"] = int(solve)
            earr[i]["bits"] = np.float32(pool).view(np.uint32)
        blocks = max(1, (tallest + _SCRUB_THREADS - 1) // _SCRUB_THREADS)
        kern((blocks, chunk), (_SCRUB_THREADS,), (buf, np.int32(chunk)))
        pos = end

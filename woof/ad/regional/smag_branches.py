# SPDX-License-Identifier: Apache-2.0
"""The forward's own binary32 branch decisions of ``wrf_smag2d_km``, for the regional adjoint's Smagorinsky rules.

THE BREAKAGE THIS PREVENTS: the handwritten tangent and reverse of ``wrf_smag2d_km``
(``families/diff_lbc/smag2d_ad.cu``) re-decided the forward's three comparisons in binary64 from the binary32
inputs: the viscosity cap ``fminf(c_s^2 mlen^2 strain, 10 mlen)``, the slope factor ``fmaxf(|s|, 1)`` and
``strain > def_limit``.  At a tie or within a rounding of one they could take the other branch from the forward;
with ``mlen = 32768``, ``d11 = 2 * float32(0.001)``, ``d22 = d12 = 0`` the binary32 strain equals the binary32 limit
exactly, the forward divides by ``alpha``, and both derivatives divided by ``alpha**2`` (the binary64 literal 1e-3
is below 1e-3f), so they read half the forward's coefficient where alpha = 2.

The decisions are now taken by a kernel compiled from the forward's own module text, with the forward's own
options, whose body is the forward kernel's own text up to the comparisons (counted rewrites of
``wrf_smag2d_km``: a forward that no longer has exactly these words stops it).  Its byte per cell: bit 0 capped,
bit 1 alpha > 1, bit 2 strain > def_limit.  The rules read them; their values stay binary64.
"""
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import cupy as cp

KERNEL = "gpuwm_ad_wrf_smag2d_km_branches"

#: (forward words, replacement, count) applied to the forward kernel's text
REWRITES = (
    ("void wrf_smag2d_km(", f"void {KERNEL}(", 1),
    ("                   real* xkmh, real* xkhh,\n", "                   unsigned char* branches,\n", 1),
    ("    real km = fminf(c_s * c_s * mlen * mlen * strain, 10.0f * mlen);\n",
     "    bool capped = (c_s * c_s * mlen * mlen * strain) > (10.0f * mlen);\n", 1),
    ("    real alpha = fmaxf(sqrtf(sx * sx + sy * sy), 1.0f);\n",
     "    bool alpha_active = sqrtf(sx * sx + sy * sy) > 1.0f;\n", 1),
    ("    km /= strain > def_limit ? alpha * alpha : alpha;\n"
     "    xkmh[IDX3(k, j, i)] = km;\n"
     "    xkhh[IDX3(k, j, i)] = km / prandtl;\n",
     "    (void)prandtl;\n"
     "    branches[IDX3(k, j, i)] = (unsigned char)((capped ? 1 : 0) | (alpha_active ? 2 : 0)\n"
     "                                              | (strain > def_limit ? 4 : 0));\n", 1),
)


class ForwardMoved(RuntimeError):
    """The forward kernel's text no longer has the words the branch kernel is built from."""


def forward_kernel_text(source: str) -> str:
    """``wrf_smag2d_km``'s definition (``extern "C" __global__`` through its closing brace) in ``source``."""
    head = 'extern "C" __global__\nvoid wrf_smag2d_km('
    if source.count(head) != 1:
        raise ForwardMoved(f"smag2d: expected one definition of wrf_smag2d_km, found {source.count(head)}")
    a = source.index(head)
    b = source.index("\n}\n", a) + 3
    return source[a:b]


def branch_source() -> str:
    """The forward module's exact text followed by the branch kernel made from its ``wrf_smag2d_km``."""
    from woof.core import kernels
    src = kernels.module_source("smag2d")
    text = forward_kernel_text(src)
    for old, new, count in REWRITES:
        if text.count(old) != count:
            raise ForwardMoved(f"smag2d: wrf_smag2d_km no longer has {count} of {old!r}; the adjoint's branch "
                               "kernel (woof/ad/regional/smag_branches.py) needs review")
        text = text.replace(old, new)
    return src + "\n" + text


@lru_cache(maxsize=1)
def _function():
    import cupy as cp
    from woof.ad.kernels import forward_options
    from woof.certify.kernel_manifest import record_module
    from woof.cuda_subnormals import MARKER, install
    install()
    opts = tuple(forward_options("smag2d"))
    code = MARKER + branch_source()
    mod = cp.RawModule(code=code, options=opts)
    mod.compile()
    record_module("woof.ad.regional:smag2d_km_branches", source=code, options=opts, module=mod)
    return mod.get_function(KERNEL)


def smag2d_km_branches(pre_args) -> "cp.ndarray":
    """The forward's decisions for one ``wrf_smag2d_km`` launch (its arguments as the recorder holds them): a
    ``(nz, ny, nx)`` uint8 array, bit 0 capped, bit 1 alpha > 1, bit 2 strain > def_limit."""
    import cupy as cp
    nz, ny, nx = int(pre_args[29]), int(pre_args[30]), int(pre_args[31])
    f32 = lambda a: cp.ascontiguousarray(a, dtype=cp.float32) if isinstance(a, cp.ndarray) else a
    args = []
    for idx in range(22):
        a = pre_args[idx]
        if isinstance(a, cp.ndarray):
            args.append(f32(a))
        elif idx == 21:                     # moist
            args.append(np.int32(a))
        else:
            args.append(np.float32(a))
    args += [np.float32(pre_args[22]), np.float32(pre_args[23]),
             f32(pre_args[24]), f32(pre_args[25]), f32(pre_args[26])]
    out = cp.zeros((nz, ny, nx), dtype=cp.uint8)
    args += [out, np.int32(nz), np.int32(ny), np.int32(nx),
             np.int32(pre_args[32]), np.int32(pre_args[33]), np.int32(pre_args[34])]
    block = (16, 8, 1)
    grid = ((nx + 15) // 16, (ny + 7) // 8, nz)
    _function()(grid, block, tuple(args))
    return out

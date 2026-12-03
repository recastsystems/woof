# SPDX-License-Identifier: Apache-2.0
"""GFS v17 sea ice (sfc_sice, kice 2) evaluated in binary128 on the processor: a probe for the derivative gates
(experimental).

WHY.  The ice-layer temperatures and the skin temperature are 270 K words, and the scheme's answer to the snow on
the ice, to the precipitation or to the ice thickness is often a few parts in 1e12 of them: a kink of the forward at
a state that sits exactly on a bound (no snow at all, a skin at melting) shows in a binary64 difference as a second
difference of some 1e-12 K against a rounding of the same size.  The slot gate can then neither show that such a
word is on a switch nor judge the tangent there.

WHAT THIS IS.  The forward kernel's own source (kernels/gfs_sice_ocean.cu, which is written over one real type,
SIO_T), included unchanged and built for the processor with SIO_T = binary128 (GCC ``__float128``) and, for
comparison, binary64.  The constants and the saturation table are the binary64 values the card uses.  A centred or a
one-sided difference of the binary128 build carries no rounding worth the name, so a kink at the state reads as two
clean slopes.

It is a probe: nothing here runs in a forecast, nothing is fetched and the card never sees it.  It needs a C++
compiler with libquadmath (woof.ad.gfs_v17.host_build); without one it stops and says so.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from woof.ad.gfs_v17 import host_build as HB
from woof.ad.gfsv17_drag_photochem.host_probe import HostProbeUnavailable, _host, _pointers  # noqa: F401

_HOST_SOURCE = r'''
#include <cstddef>
#include <vector>
#include <math.h>
#ifdef SICE_HOST_QUAD
#include <quadmath.h>
#define SIO_T __float128
inline __float128 sqrt(__float128 x) { return sqrtq(x); }
inline __float128 log(__float128 x) { return logq(x); }
inline __float128 pow(__float128 x, __float128 y) { return powq(x, y); }
inline __float128 exp(__float128 x) { return expq(x); }
inline __float128 fabs(__float128 x) { return fabsq(x); }
#else
#define SIO_T double
#endif
#define __global__
#define __device__
#define __forceinline__ inline
struct SiceHostIdx { int x; };
static thread_local SiceHostIdx blockIdx, blockDim, threadIdx;

#include SICE_KERNEL_FILE

namespace {
typedef std::vector<T> vec;
vec lift(const double *x, const double *v, double h, size_t n) {       // x + h v, formed in the probe's type
    vec out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = (T)x[i];
        if (v) out[i] += (T)h * (T)v[i];
    }
    return out;
}
}  // namespace

// x, v: 35 rows of n (SICE_IN's 15, then SICE_INOUT's 20; a null row of v is no perturbation); cons: hvap cp rd
// eps epsm1 rvrdm1 sbc tgice t0c delt c1xpvs c2xpvs; out: SICE_INOUT's 20 rows as binary64.
// mode 0: out = y(x + h v) rounded to binary64.  mode 1: out = (y(x + h v) - y(x - h v)) / (2 h); mode 2: out =
// (4 y(x + h v) - y(x + 2 h v) - 3 y(x)) / (2 h), the second-order one-sided slope (h < 0: the backward one);
// both formed in the probe's type.
extern "C" int sice_host_run(long long n, const double *const *x, const double *const *v, const double *cons,
                             int thsfc_loc, const double *table, int ntable, const unsigned char *flag_iter,
                             const int *use_lake_model, const int *islmsk, double h, int mode,
                             double *const *out) {
    const int nsign = mode == 0 ? 1 : (mode == 1 ? 2 : 3);
    SioConst k{(T)cons[0], (T)cons[1], (T)cons[2], (T)cons[3], (T)cons[4], (T)cons[5], (T)cons[6], (T)cons[7],
               (T)cons[8]};
    vec tb = lift(table, nullptr, 0, ntable);
    std::vector<vec> res[3];
    for (int s = 0; s < nsign; ++s) {
        const double hh = (s == 0) ? h : (mode == 1 ? -h : (s == 1 ? 2.0 * h : 0.0));
        std::vector<vec> f(35);
        for (int r = 0; r < 35; ++r) f[r] = lift(x[r], v[r], hh, (size_t)n);
        std::vector<T *> p(35);
        for (int r = 0; r < 35; ++r) p[r] = f[r].data();
#pragma omp parallel for schedule(static)
        for (long long i = 0; i < n; ++i) {                              // one launch thread a column, as on the card
            blockIdx.x = (int)i;
            blockDim.x = 1;
            threadIdx.x = 0;
            gfs_sfc_sice(n, k, (T)cons[9], thsfc_loc, tb.data(), (T)cons[10], (T)cons[11],
                         p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13],
                         p[14], flag_iter, use_lake_model, islmsk,
                         p[15], p[16], p[17], p[18], p[19], p[20], p[21], p[22], p[23], p[24], p[25], p[26], p[27],
                         p[28], p[29], p[30], p[31], p[32], p[33], p[34]);
        }
        res[s].assign(f.begin() + 15, f.end());
    }
    for (int r = 0; r < 20; ++r) {
        for (long long i = 0; i < n; ++i) {
            if (mode == 1)
                out[r][i] = (double)((res[0][r][i] - res[1][r][i]) / ((T)2 * (T)h));
            else if (mode == 2)
                out[r][i] = (double)(((T)4 * res[0][r][i] - res[1][r][i] - (T)3 * res[2][r][i]) / ((T)2 * (T)h));
            else
                out[r][i] = (double)res[0][r][i];
        }
    }
    return 0;
}
'''


def kernel_file() -> Path:
    from woof.core import gfs_sice_ocean as so
    return Path(so.__file__).parent / "kernels" / "gfs_sice_ocean.cu"


def library(precision: str = "binary128"):
    """The host build of the sea-ice kernel at ``precision`` ("binary128" or "binary64")."""
    lib = HB.library("sice", _HOST_SOURCE, {"SICE_KERNEL_FILE": kernel_file()}, precision, "SICE_HOST_QUAD")
    lib.sice_host_run.restype = ctypes.c_int
    return lib


_PD = ctypes.POINTER(ctypes.c_double)


class SiceHostProbe:
    """sfc_sice_run on the processor at binary128 or binary64: X = SICE_IN (15) + SICE_INOUT (20) rows of n columns
    in, the SICE_INOUT rows (or their differences) out, as woof.ad.gfsv17.surface.SiceTwin packs them."""

    def __init__(self):
        from woof.core import gfs_sice_ocean as so
        tb, c1, c2 = so.fpvs_table_host()
        self.table = np.ascontiguousarray(tb, dtype=np.float64)
        self._cons = [so.CON_HVAP, so.CON_CP, so.CON_RD, so.CON_EPS, so.CON_EPSM1, so.CON_FVIRT, so.CON_SBC,
                      so.CON_TICE, so.CON_T0C, None, float(c1), float(c2)]

    def _run(self, X, flags, delt, thsfc_loc, dX, h, mode, precision):
        lib = library(precision)
        X = _host(X)
        if X.ndim != 2 or X.shape[0] != 35:
            raise ValueError(f"X: expected (35, n), got {X.shape}")
        n = int(X.shape[1])
        rows = [np.ascontiguousarray(X[r]) for r in range(35)]
        drows = [None] * 35
        if dX is not None:
            dX = _host(dX)
            if dX.shape != X.shape:
                raise ValueError(f"direction: expected {X.shape}, got {dX.shape}")
            drows = [np.ascontiguousarray(dX[r]) if np.any(dX[r]) else None for r in range(35)]
        flag_iter = _host(flags[0], np.uint8)
        lake = _host(flags[1], np.int32)
        islmsk = _host(flags[2], np.int32)
        cons = np.array([c if c is not None else float(delt) for c in self._cons], dtype=np.float64)
        out = [np.zeros(n) for _ in range(20)]
        rc = lib.sice_host_run(ctypes.c_longlong(n), _pointers(rows), _pointers(drows), cons.ctypes.data_as(_PD),
                               ctypes.c_int(1 if thsfc_loc else 0), self.table.ctypes.data_as(_PD),
                               ctypes.c_int(self.table.size), flag_iter.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
                               lake.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                               islmsk.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), ctypes.c_double(h),
                               ctypes.c_int(mode), _pointers(out))
        if rc != 0:
            raise RuntimeError(f"sice_host_run returned {rc}")
        return np.stack(out)

    def values(self, X, flags, *, delt, thsfc_loc=True, precision: str = "binary128"):
        """The 20 SICE_INOUT rows after the scheme (rounded to binary64 for the caller) at ``precision``.
        ``flags``: (flag_iter, use_lake_model, islmsk)."""
        return self._run(X, flags, delt, thsfc_loc, None, 0.0, 0, precision)

    def difference(self, X, flags, dX, h: float, *, delt, thsfc_loc=True, side: int = 0,
                   precision: str = "binary128"):
        """(y(x + h v) - y(x - h v)) / (2 h) along the direction ``dX`` (35 rows), every step of it formed at
        ``precision`` and only the result rounded to binary64.  ``side`` +1 or -1: the one-sided slope on that side,
        second order, instead: forward or backward."""
        if side:
            return self._run(X, flags, delt, thsfc_loc, dX, float(h) * (1 if side > 0 else -1), 2, precision)
        return self._run(X, flags, delt, thsfc_loc, dX, float(h), 1, precision)

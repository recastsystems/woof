# SPDX-License-Identifier: Apache-2.0
"""GFS v17 photochemistry evaluated in binary128 on the processor: a probe for the derivative gates (experimental).

WHY.  ``GFS_photochemistry`` returns ten = (new - old) / dt for ozone and for stratospheric vapour
(kernels/gfs_photochem.cu, as the Fortran), so in binary64 each tendency word keeps ulp(ozone) / dt whatever its own
size.  The ozone tendency's dependence on the layer pressure thickness (the overhead-column term) and, at many
levels, on pressure is far below that step: the binary64 forward is bit-for-bit still along such a direction at every
probe size, a correct tangent (1e-23 where the tendency is 1e-13) reads as a term the forward does not have, and a
wrong tangent could not be told from a right one.

WHAT THIS IS.  The forward kernel's own source, included unchanged, instantiated for the processor at binary128
(``gp_column<__float128, __float128>``; the file is a template over its storage and arithmetic types) and, for
comparison, at binary64.  Same operations in the same order on the same binary64 forcing tables and constants; only
the significand is wider, so a centred difference at 1e-6 or 1e-8 resolves every word.

It is a probe: nothing here runs in a forecast, nothing is fetched and the card never sees it.  It needs a C++
compiler with libquadmath (woof.ad.gfs_v17.host_build); without one it stops and says so.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from woof.ad.gfs_v17 import host_build as HB
from woof.ad.gfsv17_drag_photochem.host_probe import HostProbeUnavailable, _host, _pointers  # noqa: F401

#: The five active fields, each (level, column), in the order the host entry point takes them.
FIELDS = ("p", "dp", "t", "oz", "q")
OUTPUTS = ("ten_oz", "ten_q")

_HOST_SOURCE = r'''
#include <cstddef>
#include <vector>
#include <math.h>
#ifdef PHOTO_HOST_QUAD
#include <quadmath.h>
typedef __float128 host_real;
#else
typedef double host_real;
#endif
#define __global__
#define __device__
#define __forceinline__ inline
struct PhotoHostIdx { int x; };
static thread_local PhotoHostIdx blockIdx, blockDim, threadIdx;

namespace {
#include PHOTO_KERNEL_FILE

#ifdef PHOTO_HOST_QUAD
template <>
inline __float128 gp_log<__float128>(__float128 x) { return logq(x); }
#endif

typedef std::vector<host_real> vec;
vec lift(const double *x, const double *v, double h, size_t n) {   // x + h v, formed in host_real
    vec out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = (host_real)x[i];
        if (v) out[i] += (host_real)h * (host_real)v[i];
    }
    return out;
}
}  // namespace

// fields / dirs: p dp t oz q, each (nlev, ncol); a null direction is no perturbation.
// rs: dt con_1ovg pmaxl prsmax oz_tx1 oz_tx2 h_tx1 h_tx2.  is: do_oz oz_nlat oz_nlev oz_ncf oz_n1 oz_n2 do_h2o
// h_nlat h_nlev h_ncf h_n1 h_n2.  out: ten_oz ten_q as binary64.
// mode 0: out = y(x + h v) rounded to binary64.  mode 1: out = (y(x + h v) - y(x - h v)) / (2 h); mode 2: out =
// (4 y(x + h v) - y(x + 2 h v) - 3 y(x)) / (2 h), the second-order one-sided slope (h < 0: the backward one);
// both formed in host_real, then rounded.
extern "C" int photo_host_run(int ncol, int nlev, const double *const *fields, const double *const *dirs,
                              const double *lat, const double *rs, const long long *is, const double *oz_lat,
                              const double *oz_plog, const double *oz_data, long long oz_ndata, const double *h_lat,
                              const double *h_plog, const double *h_data, long long h_ndata, double h, int mode,
                              double *const *out) {
    const size_t nm = (size_t)nlev * ncol;
    const int nsign = mode == 0 ? 1 : (mode == 1 ? 2 : 3);
    vec tlat = lift(lat, nullptr, 0, ncol);
    vec ozl = lift(oz_lat, nullptr, 0, is[1]), ozp = lift(oz_plog, nullptr, 0, is[2]);
    vec ozd = lift(oz_data, nullptr, 0, oz_ndata);
    vec hl, hp, hd;
    if (is[6]) {
        hl = lift(h_lat, nullptr, 0, is[7]);
        hp = lift(h_plog, nullptr, 0, is[8]);
        hd = lift(h_data, nullptr, 0, h_ndata);
    }
    std::vector<vec> res[3];
    for (int s = 0; s < nsign; ++s) {
        const double hh = (s == 0) ? h : (mode == 1 ? -h : (s == 1 ? 2.0 * h : 0.0));
        std::vector<vec> f(5);
        for (int i = 0; i < 5; ++i) f[i] = lift(fields[i], dirs[i], hh, nm);
        std::vector<vec> o(2);
        o[0].assign(nm, (host_real)0);
        o[1].assign(nm, (host_real)0);
#pragma omp parallel for schedule(static)
        for (int tid = 0; tid < ncol; ++tid) {                            // one launch thread a column, as on the card
            blockIdx.x = tid;
            blockDim.x = 1;
            threadIdx.x = 0;
            gp_column<host_real, host_real>(
                ncol, nlev, (host_real)rs[0], (host_real)rs[1], (host_real)rs[2], (host_real)rs[3], tlat.data(),
                f[0].data(), f[1].data(), f[2].data(), f[3].data(), f[4].data(), o[0].data(), o[1].data(),
                (int)is[0], ozl.data(), ozp.data(), ozd.data(), (int)is[1], (int)is[2], (int)is[3], (int)is[4],
                (int)is[5], (host_real)rs[4], (host_real)rs[5],
                (int)is[6], is[6] ? hl.data() : nullptr, is[6] ? hp.data() : nullptr, is[6] ? hd.data() : nullptr,
                (int)is[7], (int)is[8], (int)is[9], (int)is[10], (int)is[11], (host_real)rs[6], (host_real)rs[7],
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        }
        res[s] = std::move(o);
    }
    for (int i = 0; i < 2; ++i) {
        for (size_t j = 0; j < nm; ++j) {
            if (mode == 1)
                out[i][j] = (double)((res[0][i][j] - res[1][i][j]) / ((host_real)2 * (host_real)h));
            else if (mode == 2)
                out[i][j] = (double)(((host_real)4 * res[0][i][j] - res[1][i][j] - (host_real)3 * res[2][i][j])
                                     / ((host_real)2 * (host_real)h));
            else
                out[i][j] = (double)res[0][i][j];
        }
    }
    return 0;
}
'''


def kernel_file() -> Path:
    from woof.core import gfs_photochem as G
    return Path(G.__file__).parent / "kernels" / "gfs_photochem.cu"


def library(precision: str = "binary128"):
    """The host build of the photochemistry kernel at ``precision`` ("binary128" or "binary64")."""
    lib = HB.library("photochem", _HOST_SOURCE, {"PHOTO_KERNEL_FILE": kernel_file()}, precision, "PHOTO_HOST_QUAD")
    lib.photo_host_run.restype = ctypes.c_int
    return lib


_PD = ctypes.POINTER(ctypes.c_double)


class PhotochemHostProbe:
    """One mesh's photochemistry on the processor: the forcing tables as the card holds them (binary64, the file's
    own order), the kernel at binary128 or binary64.

    ``tables``: ``lat`` (per column, degrees), ``oz_lat``, ``oz_plog``, ``oz_data`` and, with the vapour scheme,
    ``h_lat``, ``h_plog``, ``h_data``.  ``dims``: ``oz`` = (nlat, nlev, ncf) and ``h`` = (nlat, nlev, ncf) or None.
    ``clock``: ((n1, n2, tx1, tx2), (m1, m2, hx1, hx2)), the two time brackets and weights of a call."""

    def __init__(self, tables: dict, dims: dict, *, ozone: bool = True):
        from woof.core import gfs_photochem as G
        self.tables = {k: _host(v) for k, v in tables.items() if v is not None}
        self.oz_dims = tuple(int(x) for x in dims["oz"])
        self.h_dims = tuple(int(x) for x in dims["h"]) if dims.get("h") else None
        self.ozone = bool(ozone)
        self._fixed = (1.0 / G.CON_G, G.H2O_PMAXL, G.H2O_PRSMAX)

    @classmethod
    def of(cls, photo) -> "PhotochemHostProbe":
        """The probe of a :class:`woof.core.gfs_photochem.GfsPhotochemistry` built ``precision="double"``."""
        if photo.precision != "double":
            raise ValueError("the photochemistry probe evaluates the binary64 forward's source")
        d, h = photo._dev, photo.h2of
        return cls({k: d.get(k) for k in ("lat", "oz_lat", "oz_plog", "oz_data", "h_lat", "h_plog", "h_data")},
                   {"oz": (photo.oz.nlat, photo.oz.nlev, photo.oz.ncf),
                    "h": (h.nlat, h.nlev, h.ncf) if h is not None else None}, ozone=photo.ozone)

    def _run(self, x, dtp, clock, directions, h, mode, precision):
        lib = library(precision)
        f = [_host(x[k]) for k in FIELDS]
        nlev, ncol = f[0].shape
        for k, a in zip(FIELDS, f):
            if a.shape != (nlev, ncol):
                raise ValueError(f"{k}: expected {(nlev, ncol)}, got {a.shape}")
        d = [None] * len(FIELDS)
        for k, v in (directions or {}).items():
            i = FIELDS.index(k)
            d[i] = _host(v)
            if d[i].shape != (nlev, ncol):
                raise ValueError(f"direction of {k}: expected {(nlev, ncol)}, got {d[i].shape}")
        (n1, n2, tx1, tx2), (m1, m2, hx1, hx2) = clock
        tb = self.tables
        if tb["lat"].size != ncol:
            raise ValueError(f"the probe holds {tb['lat'].size} latitudes, given {ncol} columns")
        hd = self.h_dims
        rs = np.array([float(dtp), *self._fixed, tx1, tx2, hx1, hx2], dtype=np.float64)
        ints = np.array([1 if self.ozone else 0, *self.oz_dims, n1, n2, 1 if hd else 0, *(hd or (0, 0, 0)), m1, m2],
                        dtype=np.int64)
        out = [np.zeros((nlev, ncol)), np.zeros((nlev, ncol))]
        p = lambda a: a.ctypes.data_as(_PD) if a is not None else ctypes.cast(None, _PD)  # noqa: E731
        rc = lib.photo_host_run(ctypes.c_int(ncol), ctypes.c_int(nlev), _pointers(f), _pointers(d), p(tb["lat"]),
                                p(rs), ints.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)), p(tb["oz_lat"]),
                                p(tb["oz_plog"]), p(tb["oz_data"]), ctypes.c_longlong(tb["oz_data"].size),
                                p(tb.get("h_lat")), p(tb.get("h_plog")), p(tb.get("h_data")),
                                ctypes.c_longlong(tb["h_data"].size if hd else 0), ctypes.c_double(h),
                                ctypes.c_int(mode), _pointers(out))
        if rc != 0:
            raise RuntimeError(f"photo_host_run returned {rc}")
        return dict(zip(OUTPUTS, out))

    def values(self, x, dtp, clock, *, precision: str = "binary128") -> dict:
        """The kernel's two tendencies (rounded to binary64 for the caller) at ``precision``."""
        return self._run(x, dtp, clock, None, 0.0, 0, precision)

    def difference(self, x, dtp, clock, directions, h: float, *, side: int = 0,
                   precision: str = "binary128") -> dict:
        """(y(x + h v) - y(x - h v)) / (2 h) for the directions ``v`` by field name, every step of it formed at
        ``precision`` (the perturbed inputs included) and only the result rounded to binary64.  ``side`` +1 or -1:
        the second-order one-sided slope on that side instead, forward or backward."""
        if side:
            return self._run(x, dtp, clock, directions, float(h) * (1 if side > 0 else -1), 2, precision)
        return self._run(x, dtp, clock, directions, float(h), 1, precision)

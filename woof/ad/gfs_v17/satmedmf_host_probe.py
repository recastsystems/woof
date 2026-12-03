# SPDX-License-Identifier: Apache-2.0
"""GFS v17 SA-TKE-EDMF evaluated in binary128 on the processor: a probe for the derivative gates (experimental).

WHY.  ``satmedmfvdifq`` forms the temperature tendency as (f1 - t1) * rdt, the diffused temperature minus the
temperature, and then adds the dissipative heating, dspfac * diss / cp (kernels/satmedmf_column_gfsv17.cuh, as the
Fortran).  In binary64 the first term keeps ulp(T) / dt of every word (1.6e-16 K/s at 250 K and dt = 360 s); the
winds' and tracers' tendencies are formed the same way.  The surface stability reaches every level through the
mixing length, so above the boundary layer a surface perturbation moves the diffused temperature by far less than
one such step: a finite difference of the binary64 forward reads the dissipation term alone, steady at every size,
and a correct tangent (the derivative of both terms) differs from it, even in sign.

WHAT THIS IS.  The column's own source (satmedmf_common.cuh, satmedmf_column_gfsv17.cuh and satmedmf.cu with the GFS
v17 TEMPO tracer layout, exactly the text the card unit ``satmedmf_gfsv17_tempo`` compiles) built for the processor
with every ``double`` of it widened to binary128, and, for comparison, as it is (binary64: the existing host build
of the unit).  The physical constants and the saturation table stay the binary64 values the card uses.

It is a probe: nothing here runs in a forecast, nothing is fetched and the card never sees it.  It needs a C++
compiler with libquadmath (woof.ad.gfs_v17.host_build); without one it stops and says so.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from woof.ad.gfs_v17 import host_build as HB
from woof.ad.gfsv17_drag_photochem.host_probe import HostProbeUnavailable, _host  # noqa: F401

#: run_device's inputs, in the order the column unit unpacks them (woof.core.satmedmf._INPUTS).
INPUTS = ("u", "v", "t", "q", "swh", "hlw", "prsi", "prsl", "prslk", "phii", "phil", "sfc")
#: run_device's outputs with their trailing shape (k = levels, nt = tracers).
OUTPUTS = (("du", "k"), ("dv", "k"), ("tdt", "k"), ("rtg", "k nt"), ("hpbl", ""), ("dkt", "k"), ("dku", "k"),
           ("sflux", "4"))
UNIT = "satmedmf_gfsv17_tempo"

# The host entry point.  With SM_HOST_QUAD every `double` of the three included files is binary128: the standard
# headers come first (so the macro never reaches them), the constants file too (its values stay binary64), and the
# overloads below give a binary64 literal beside a binary128 value the one meaning it has in the binary64 build.
_HOST_SOURCE = r'''
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <vector>
typedef double f64;
#include SM_PHYSCONS_FILE
#ifdef SM_HOST_QUAD
#include <quadmath.h>
inline __float128 fabs(__float128 x) { return fabsq(x); }
inline __float128 sqrt(__float128 x) { return sqrtq(x); }
inline __float128 exp(__float128 x) { return expq(x); }
inline __float128 log(__float128 x) { return logq(x); }
inline __float128 pow(__float128 x, __float128 y) { return powq(x, y); }
#define double __float128
#endif
#define GPUWM_SATMEDMF_HOST
#define SM_GFS_V17 1
template <class T, class U>
inline auto sm_max(const T &a, const U &b) -> decltype(a + b) {
    typedef decltype(a + b) R;
    R ra(a), rb(b);
    return (ra > rb || ra != ra) ? ra : rb;
}
template <class T, class U>
inline auto sm_min(const T &a, const U &b) -> decltype(a + b) {
    typedef decltype(a + b) R;
    R ra(a), rb(b);
    return (ra < rb || ra != ra) ? ra : rb;
}
#ifdef SM_HOST_QUAD
inline double sm_add(f64 a, f64 b) { return (double)a + (double)b; }
inline double sm_sub(f64 a, f64 b) { return (double)a - (double)b; }
inline double sm_mul(f64 a, f64 b) { return (double)a * (double)b; }
inline double sm_div(f64 a, f64 b) { return (double)a / (double)b; }
inline double sm_add(double a, f64 b) { return a + (double)b; }
inline double sm_sub(double a, f64 b) { return a - (double)b; }
inline double sm_mul(double a, f64 b) { return a * (double)b; }
inline double sm_div(double a, f64 b) { return a / (double)b; }
inline double sm_add(f64 a, double b) { return (double)a + b; }
inline double sm_sub(f64 a, double b) { return (double)a - b; }
inline double sm_mul(f64 a, double b) { return (double)a * b; }
inline double sm_div(f64 a, double b) { return (double)a / b; }
inline double sm_pow(double a, f64 b) { return pow(a, (double)b); }
inline double sm_pow(f64 a, double b) { return pow((double)a, b); }
inline double sm_pow(f64 a, f64 b) { return pow((double)a, (double)b); }
inline double sm_sqrt(f64 a) { return sqrt((double)a); }
inline double sm_exp(f64 a) { return exp((double)a); }
inline double sm_log(f64 a) { return log((double)a); }
inline double sm_abs(f64 a) { return fabs((double)a); }
#endif
#include SM_COMMON_FILE
#include SM_COLUMN_FILE
#include "satmedmf_unit.cu"

// x, v: the packed input (nrows, nc) in the unit's layout input[row * nc + column] (v may be null); table: the
// saturation table as the card holds it (binary64); out: (nout, nc) as binary64, nout = (5 + ntrac) * km + 5.
// mode 0: out = y(x + h v) rounded to binary64.  mode 1: out = (y(x + h v) - y(x - h v)) / (2 h); mode 2: out =
// (4 y(x + h v) - y(x + 2 h v) - 3 y(x)) / (2 h), the second-order one-sided slope (h < 0: the backward one);
// both formed in the probe's type, then rounded.  Returns 1 when a column left the unit's declared bounds.
extern "C" int sm_host_run(int nc, int km, int ntrac, f64 dt, const f64 *x, const f64 *v, const f64 *table,
                           int ntable, f64 h, int mode, f64 *out, int *kpbl) {
    const size_t nrows = (size_t)(10 + ntrac) * km + 2 + 16;
    const size_t nout = (size_t)(5 + ntrac) * km + 5;
    const int cap = (220 + 16 * ntrac) * km + 4096;
    std::vector<double> tab(ntable);
    for (int i = 0; i < ntable; ++i) tab[i] = (double)table[i];
    const int nsign = mode == 0 ? 1 : (mode == 1 ? 2 : 3);
    std::vector<double> res[3];
    int fail = 0;
    for (int s = 0; s < nsign; ++s) {
        const f64 hh = (s == 0) ? h : (mode == 1 ? -h : (s == 1 ? 2.0 * h : 0.0));
        std::vector<double> in(nrows * nc);
        for (size_t i = 0; i < nrows * nc; ++i) {
            in[i] = (double)x[i];
            if (v) in[i] += (double)hh * (double)v[i];
        }
        res[s].assign(nout * nc, (double)0);
        std::vector<int> hw(nc, 0), kp(nc, 0);
#pragma omp parallel
        {
            std::vector<double> scratch(cap, (double)0);
#pragma omp for schedule(dynamic, 8)
            for (int c = 0; c < nc; ++c) {
                try {
                    sm_run_column(c, nc, km, ntrac, (double)dt, in.data(), res[s].data(), kp.data(), scratch.data(),
                                  cap, tab.data(), hw.data());
                } catch (const std::exception &) {
#pragma omp atomic write
                    fail = 1;
                }
            }
        }
        if (s == 0 && kpbl)
            for (int c = 0; c < nc; ++c) kpbl[c] = kp[c];
    }
    for (size_t i = 0; i < nout * nc; ++i) {
        if (mode == 1)
            out[i] = (f64)((res[0][i] - res[1][i]) / ((double)2 * (double)h));
        else if (mode == 2)
            out[i] = (f64)(((double)4 * res[0][i] - res[1][i] - (double)3 * res[2][i]) / ((double)2 * (double)h));
        else
            out[i] = (f64)res[0][i];
    }
    return fail;
}
'''

#: The edit woof.core.kernels._unit_text makes for the unit "satmedmf_gfsv17_tempo" (ntke = ntrac - 1).
_CALL = "sm_satmedmfvdifq_run(1,km,ntrac,2,3,4,ntrac,"
_CALL_TEMPO = "sm_satmedmfvdifq_run(1,km,ntrac,2,3,4,ntrac-1,"


def _kernel_dir() -> Path:
    from woof.core import satmedmf
    return Path(satmedmf.__file__).parent / "kernels"


def unit_text() -> str:
    """satmedmf.cu as the card unit ``satmedmf_gfsv17_tempo`` compiles it (the TEMPO tracer layout's two calls)."""
    src = (_kernel_dir() / "satmedmf.cu").read_text(encoding="utf-8")
    if src.count(_CALL) != 2:
        raise RuntimeError("satmedmf.cu no longer has the two satmedmfvdifq calls the GFS v17 TEMPO layout edits")
    return src.replace(_CALL, _CALL_TEMPO)


def library(precision: str = "binary128"):
    """The host build of the GFS v17 TEMPO SA-TKE-EDMF column at ``precision`` ("binary128" or "binary64")."""
    k = _kernel_dir()
    lib = HB.library("satmedmf", _HOST_SOURCE,
                     {"SM_PHYSCONS_FILE": k / "gfs_physcons.cuh", "SM_COMMON_FILE": k / "satmedmf_common.cuh",
                      "SM_COLUMN_FILE": k / "satmedmf_column_gfsv17.cuh"}, precision, "SM_HOST_QUAD",
                     sources=(("satmedmf_unit.cu", unit_text()),))
    lib.sm_host_run.restype = ctypes.c_int
    return lib


def saturation_table():
    """The unit's saturation table as the card holds it (binary64): the generated table file when it is on disk,
    else built on the card as the forecast builds it."""
    from woof.core import satmedmf
    try:
        from woof.table_assets import generated_table_root
        path = generated_table_root("satmedmf") / "fpvs-f64.bin"
        if path.is_file():
            t = np.fromfile(path, dtype=np.float64)
            if t.size == satmedmf._table_manifest()["elements"]:
                return t
    except Exception:
        pass
    return _host(satmedmf._table())


def pack(inputs: dict, k: int, nt: int, n: int):
    """run_device's packed input (n, rows), column-major, from its input dict; a missing key is zeros (a direction
    in one field)."""
    shapes = {"u": (n, k), "v": (n, k), "t": (n, k), "q": (n, k, nt), "swh": (n, k), "hlw": (n, k),
              "prsi": (n, k + 1), "prsl": (n, k), "prslk": (n, k), "phii": (n, k + 1), "phil": (n, k), "sfc": (n, 16)}
    parts = []
    for key in INPUTS:
        a = inputs.get(key)
        a = np.zeros(shapes[key]) if a is None else _host(a)
        if a.shape != shapes[key]:
            raise ValueError(f"{key}: expected {shapes[key]}, got {a.shape}")
        parts.append(a.reshape(n, -1, order="F"))
    return np.asfortranarray(np.concatenate(parts, axis=1))


_PD = ctypes.POINTER(ctypes.c_double)


class SatmedmfHostProbe:
    """SA-TKE-EDMF as GFS v17 TEMPO calls it, on the processor at binary128 or binary64: run_device's inputs in,
    run_device's outputs (or their centred differences) out."""

    def __init__(self, table=None):
        self.table = np.ascontiguousarray(saturation_table() if table is None else _host(table), dtype=np.float64)

    def _run(self, inputs, dt, directions, h, mode, precision):
        lib = library(precision)
        n, k = _host(inputs["u"]).shape
        nt = int(_host(inputs["q"]).shape[2])
        x = pack(inputs, k, nt, n)
        v = pack(directions, k, nt, n) if directions else None
        nout = (5 + nt) * k + 5
        out = np.zeros((n, nout), order="F")
        kp = np.zeros(n, dtype=np.int32)
        rc = lib.sm_host_run(ctypes.c_int(n), ctypes.c_int(k), ctypes.c_int(nt), ctypes.c_double(dt),
                             x.ctypes.data_as(_PD), v.ctypes.data_as(_PD) if v is not None else ctypes.cast(None, _PD),
                             self.table.ctypes.data_as(_PD), ctypes.c_int(self.table.size), ctypes.c_double(h),
                             ctypes.c_int(mode), out.ctypes.data_as(_PD), kp.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        if rc != 0:
            raise RuntimeError("a column left the SA-TKE-EDMF unit's declared bounds on the processor")
        res, off = {}, 0
        for key, tail in OUTPUTS:
            shape = tuple({"k": k, "nt": nt, "4": 4}[s] for s in tail.split())
            size = int(np.prod(shape)) if shape else 1
            res[key] = np.ascontiguousarray(out[:, off:off + size].reshape((n, *shape), order="F"))
            off += size
        res["kpbl"] = kp
        return res

    def values(self, inputs, dt, *, precision: str = "binary128") -> dict:
        """The column's outputs (rounded to binary64 for the caller) at ``precision``, keyed as run_device's."""
        return self._run(inputs, float(dt), None, 0.0, 0, precision)

    def difference(self, inputs, dt, directions, h: float, *, side: int = 0, precision: str = "binary128") -> dict:
        """(y(x + h v) - y(x - h v)) / (2 h) for the directions ``v`` by input key, every step of it formed at
        ``precision`` (the perturbed inputs included) and only the result rounded to binary64.  ``side`` +1 or -1:
        the second-order one-sided slope on that side instead, forward or backward."""
        if side:
            out = self._run(inputs, float(dt), directions, float(h) * (1 if side > 0 else -1), 2, precision)
        else:
            out = self._run(inputs, float(dt), directions, float(h), 1, precision)
        out.pop("kpbl")
        return out

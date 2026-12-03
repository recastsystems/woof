# SPDX-License-Identifier: Apache-2.0
"""The GFS v17 drag forward evaluated in binary128 on the processor: a probe for the derivative gates (experimental).

WHY.  ``cires_ugwpv1_ngw_solv2`` forms its tendencies of u, v and T as (state after eddy mixing - state) / dt
(kernels/ugwpv1_gsldrag.cu, the last loop of ``gfs_ugwpv1_ngw``), so in binary64 each of those words keeps
ulp(state) / dt whatever its own size: 7.9e-17 K/s for a temperature under 256 K at dt = 360 s, about 5e-18 m/s2 for a
10 m/s wind.  The dissipation heating is added after, as a smooth term.  Where a perturbation moves the mixed state by
less than one such step, a finite difference of the binary64 forward reads the smooth term alone, steady over
every size, and a correct tangent (the derivative of the whole expression) differs from it.  No difference of the
binary64 forward can judge the tangent at such a word.

WHAT THIS IS.  The forward kernel's own source, included unchanged, built for the processor with ``real_t`` = binary128
(GCC ``__float128``, libquadmath) and, for comparison, binary64.  Same operations in the same order, every constant
the binary64 value the card uses; only the significand is wider (113 bits), so the step above is 2^60 times smaller
and a centred difference at 1e-6 or 1e-8 resolves every word.  ``DragHostProbe.difference`` returns that centred
difference; ``DragHostProbe.values`` the outputs themselves.

It is a probe: nothing here runs in a forecast, nothing is fetched, and the card never sees it.  It needs a C++
compiler with libquadmath on the machine (``WOOF_HOST_CXX``, else ``g++``); without one it stops and says so
(:class:`HostProbeUnavailable`), it never answers with binary64 in binary128's place.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

#: The twelve active fields, in the order the host entry point takes them.
FIELDS = ("u", "v", "t", "q", "prsl", "prslk", "phil", "prsi", "phii", "br1", "hpbl", "rain")
PASSIVE = ("slmsk", "dx", "xlat_d", "sinlat")
STATICS = ("var", "oc1", "varss", "oc1ss", "elvmax", "oa4", "ol4", "oa4ss", "ol4ss")
#: What the host entry point returns, in its order: seven (level, column) fields, then three per column.
OUTPUTS = ("du_oro", "dv_oro", "dt_oro", "du_ngw", "dv_ngw", "dt_ngw", "kdis_ngw", "dusfc", "dvsfc", "tau_ngw")
_FLAGS = ("-O2", "-fopenmp", "-ffp-contract=off", "-shared", "-fPIC", "-std=c++17")


class HostProbeUnavailable(RuntimeError):
    """The binary128 probe cannot be built here (no compiler, no libquadmath): the reason is the message."""


# The host entry point.  The kernel file is included as it is; the five lines of shims stand in for what the
# CUDA compiler supplies (the launch index, the function qualifiers) and, for binary128, name libquadmath's
# functions as the kernel's X_* macros expect them.
_HOST_SOURCE = r'''
#include <cstddef>
#include <vector>
#ifdef DRAG_HOST_QUAD
#include <quadmath.h>
typedef __float128 host_real;
static inline host_real exp(host_real x) { return expq(x); }
static inline host_real log(host_real x) { return logq(x); }
static inline host_real sqrt(host_real x) { return sqrtq(x); }
static inline host_real pow(host_real x, host_real y) { return powq(x, y); }
static inline host_real sin(host_real x) { return sinq(x); }
static inline host_real atan2(host_real y, host_real x) { return atan2q(y, x); }
static inline host_real fabs(host_real x) { return fabsq(x); }
static inline host_real copysign(host_real x, host_real y) { return copysignq(x, y); }
static inline host_real floor(host_real x) { return floorq(x); }
static inline host_real round(host_real x) { return roundq(x); }
#define REAL_T __float128
#else
#include <math.h>
typedef double host_real;
#define REAL_T double
#endif
#define REAL_IS_DOUBLE 1
#define __global__
#define __device__ static
#define __forceinline__ inline
struct DragHostIdx { int x; };
static thread_local DragHostIdx blockIdx, blockDim, threadIdx;

#include DRAG_KERNEL_FILE

namespace {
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

extern "C" int drag_host_run(int nc, int L, int nwav, int nazd, const double *const *fields,
                             const double *const *dirs, const int *kpbl, const int *vtype,
                             const double *const *passive, const double *const *statics, const double *scalars,
                             const double *zci, const double *zdci, const double *zcosang, const double *zsinang,
                             const double *kvg, const double *kion, const double *kc, int nkc, double h, int mode,
                             double *const *out) {
    const size_t nm = (size_t)L * nc, ni = (size_t)(L + 1) * nc, ns = (size_t)nc;
    const size_t sz[12] = {nm, nm, nm, nm, nm, nm, nm, ni, ni, ns, ns, ns};
    const int LP = L + 2;
    const size_t per = (size_t)29 * LP + (size_t)4 * nazd * LP + (size_t)3 * nwav * nazd;
    const host_real dtp = (host_real)scalars[0];
    const bool geo = dirs[6] != nullptr || dirs[8] != nullptr;
    const int nsign = mode == 1 ? 2 : 1;
    std::vector<vec> res[2];
    for (int s = 0; s < nsign; ++s) {
        const double hh = (s == 0) ? h : -h;
        std::vector<vec> f(12);
        for (int i = 0; i < 12; ++i) f[i] = lift(fields[i], dirs[i], hh, sz[i]);
        vec slmsk = lift(passive[0], nullptr, 0, ns), dx = lift(passive[1], nullptr, 0, ns);
        vec xlat = lift(passive[2], nullptr, 0, ns), sinlat = lift(passive[3], nullptr, 0, ns);
        vec var = lift(statics[0], nullptr, 0, ns), oc1 = lift(statics[1], nullptr, 0, ns);
        vec varss = lift(statics[2], nullptr, 0, ns), oc1ss = lift(statics[3], nullptr, 0, ns);
        vec elvmax = lift(statics[4], nullptr, 0, ns);
        vec oa4 = lift(statics[5], nullptr, 0, 4 * ns), ol4 = lift(statics[6], nullptr, 0, 4 * ns);
        vec oa4ss = lift(statics[7], nullptr, 0, 4 * ns), ol4ss = lift(statics[8], nullptr, 0, 4 * ns);
        // the launcher forms zmet = phil * rgrav in binary64 before the kernel; kept so, unless the geopotential
        // is the perturbed field (then the product is the host type's)
        vec zmet(nm), zmeti(ni);
        for (size_t i = 0; i < nm; ++i)
            zmet[i] = geo ? f[6][i] * (host_real)scalars[11] : (host_real)(fields[6][i] * scalars[11]);
        for (size_t i = 0; i < ni; ++i)
            zmeti[i] = geo ? f[8][i] * (host_real)scalars[11] : (host_real)(fields[8][i] * scalars[11]);
        vec tzci = lift(zci, nullptr, 0, nwav), tzdci = lift(zdci, nullptr, 0, nwav);
        vec tcos = lift(zcosang, nullptr, 0, nazd), tsin = lift(zsinang, nullptr, 0, nazd);
        vec tkvg = lift(kvg, nullptr, 0, L + 1), tkion = lift(kion, nullptr, 0, L + 1), tkc = lift(kc, nullptr, 0, nkc);
        std::vector<vec> o(12);
        for (int i = 0; i < 7; ++i) o[i].assign(nm, (host_real)0);
        for (int i = 7; i < 12; ++i) o[i].assign(ns, (host_real)0);       // dusfc dvsfc tau_ngw rdxzb zngw
        vec scr(per * (size_t)nc, (host_real)0);
#pragma omp parallel for schedule(dynamic, 8)
        for (int tid = 0; tid < nc; ++tid) {                              // one launch thread a column, as on the card
            blockIdx.x = tid;
            blockDim.x = 1;
            threadIdx.x = 0;
            gfs_drag_suite_psl(nc, L, nc, f[0].data(), f[1].data(), f[2].data(), f[3].data(), f[4].data(),
                               f[5].data(), f[6].data(), f[7].data(), kpbl, var.data(), oc1.data(), oa4.data(),
                               ol4.data(), varss.data(), oc1ss.data(), oa4ss.data(), ol4ss.data(), elvmax.data(),
                               slmsk.data(), f[9].data(), f[10].data(), vtype, dx.data(), dtp,
                               (host_real)scalars[1], (host_real)scalars[2], (host_real)scalars[3],
                               (host_real)scalars[4], (host_real)scalars[5], (host_real)scalars[6],
                               (host_real)scalars[7], (int)scalars[8], (int)scalars[9], (int)scalars[10],
                               o[0].data(), o[1].data(), o[2].data(), o[7].data(), o[8].data(), o[10].data(),
                               nullptr, nullptr, scr.data());
            if (scalars[12] != 0.0)
                gfs_ugwpv1_ngw(nc, L, nc, nwav, nazd, f[0].data(), f[1].data(), f[2].data(), f[3].data(),
                               f[4].data(), f[5].data(), zmet.data(), f[7].data(), zmeti.data(), xlat.data(),
                               sinlat.data(), f[11].data(), tzci.data(), tzdci.data(), tcos.data(), tsin.data(),
                               tkvg.data(), tkion.data(), dtp, tkc.data(), o[3].data(), o[4].data(), o[5].data(),
                               o[6].data(), o[11].data(), o[9].data(), scr.data());
        }
        res[s] = std::move(o);
    }
    for (int i = 0; i < 10; ++i) {
        const size_t n = i < 7 ? nm : ns;
        for (size_t j = 0; j < n; ++j) {
            if (mode == 1)   // the centred difference, formed in host_real, then rounded
                out[i][j] = (double)((res[0][i][j] - res[1][i][j]) / ((host_real)2 * (host_real)h));
            else
                out[i][j] = (double)res[0][i][j];
        }
    }
    return 0;
}
'''


def kernel_file() -> Path:
    from woof.core import ugwpv1_gsldrag as U
    return Path(U.__file__).parent / "kernels" / "ugwpv1_gsldrag.cu"


def _cache_dir() -> Path:
    base = os.environ.get("WOOF_KERNEL_CACHE") or os.path.join(tempfile.gettempdir(), "gpuwm-host-probe")
    p = Path(base) / "drag-host-probe"
    p.mkdir(parents=True, exist_ok=True)
    return p


_LIBS: dict = {}


def library(precision: str = "binary128"):
    """The host build of the drag kernels at ``precision`` ("binary128" or "binary64"), compiled once and cached
    by the digest of the kernel source, this file's entry point and the flags."""
    if precision not in ("binary128", "binary64"):
        raise ValueError(f"precision must be 'binary128' or 'binary64', got {precision!r}")
    if precision in _LIBS:
        return _LIBS[precision]
    cxx = os.environ.get("WOOF_HOST_CXX") or shutil.which("g++")
    if not cxx:
        raise HostProbeUnavailable("the drag's binary128 probe needs a C++ compiler with libquadmath on this machine "
                                   "(set WOOF_HOST_CXX, or install g++)")
    kern = kernel_file()
    digest = hashlib.sha256(kern.read_bytes() + _HOST_SOURCE.encode() + " ".join(_FLAGS).encode()
                            + precision.encode()).hexdigest()[:20]
    so = _cache_dir() / f"drag_host_{precision}_{digest}.so"
    if not so.exists():
        with tempfile.TemporaryDirectory(dir=so.parent) as td:
            src = Path(td) / "drag_host.cpp"
            src.write_text(_HOST_SOURCE, encoding="utf-8")
            tmp = Path(td) / so.name
            cmd = [cxx, *_FLAGS, f'-DDRAG_KERNEL_FILE="{kern}"', str(src), "-o", str(tmp)]
            if precision == "binary128":
                cmd.insert(1, "-DDRAG_HOST_QUAD")
                cmd.append("-lquadmath")
            run = subprocess.run(cmd, capture_output=True, text=True)
            if run.returncode != 0:
                raise HostProbeUnavailable(f"the drag's {precision} host build failed with {cxx} (exit "
                                           f"{run.returncode}): {run.stderr.strip()[-600:]}")
            os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    lib.drag_host_run.restype = ctypes.c_int
    _LIBS[precision] = lib
    return lib


_PD = ctypes.POINTER(ctypes.c_double)
_PI = ctypes.POINTER(ctypes.c_int)


def _host(x, dtype=np.float64):
    """A C-contiguous host array of ``x`` (a device array is copied home)."""
    if hasattr(x, "get"):
        x = x.get()
    return np.ascontiguousarray(np.asarray(x), dtype=dtype)


def _pointers(arrays):
    out = (_PD * len(arrays))()
    for i, a in enumerate(arrays):
        out[i] = a.ctypes.data_as(_PD) if a is not None else ctypes.cast(None, _PD)
    return out


class DragHostProbe:
    """One mesh's drag on the processor: the tables and settings of a :class:`woof.core.ugwpv1_gsldrag.GfsV17Drag`
    (the binary64 ones the card uses), the kernels at binary128 or binary64."""

    def __init__(self, drag):
        from woof.core.ugwpv1_gsldrag import GFS_PHYSCONS as pc
        t, st = drag.tables, drag.settings
        self.levels = int(drag.levels)
        self.tables = {k: _host(getattr(t, k)) for k in ("constants", "zci", "zdci", "zcosang", "zsinang", "kvg",
                                                          "kion")}
        self._fixed = [pc["g"], pc["cp"], pc["rd"], pc["fvirt"], pc["pi"], float(st.alpha_fd),
                       float(st.psl_gwd_dx_factor), float(st.do_gsl_drag_ls_bl), float(st.do_gsl_drag_ss),
                       float(st.do_gsl_drag_tofd), float(t.named["rgrav"]), float(st.do_ugwp_v1)]

    def _run(self, columns, statics, dtp, directions, h, mode, precision):
        lib = library(precision)
        L = self.levels
        f = [_host(columns[k]) for k in FIELDS]
        nc = int(f[0].shape[1])
        shapes = [(L, nc)] * 7 + [(L + 1, nc)] * 2 + [(nc,)] * 3
        for k, a, s in zip(FIELDS, f, shapes):
            if a.shape != s:
                raise ValueError(f"{k}: expected {s}, got {a.shape}")
        d = [None] * len(FIELDS)
        for k, v in (directions or {}).items():
            i = FIELDS.index(k)
            d[i] = _host(v)
            if d[i].shape != shapes[i]:
                raise ValueError(f"direction of {k}: expected {shapes[i]}, got {d[i].shape}")
        pas = [_host(columns[k]) for k in PASSIVE]
        sta = [_host(statics[k]) for k in STATICS]
        kpbl, vtype = _host(columns["kpbl"], np.int32), _host(columns["vtype"], np.int32)
        scal = np.array([float(dtp)] + self._fixed, dtype=np.float64)
        tb = self.tables
        out = [np.zeros((L, nc)) for _ in range(7)] + [np.zeros(nc) for _ in range(3)]
        p = lambda a: a.ctypes.data_as(_PD)  # noqa: E731
        rc = lib.drag_host_run(ctypes.c_int(nc), ctypes.c_int(L), ctypes.c_int(len(tb["zci"])),
                               ctypes.c_int(len(tb["zcosang"])), _pointers(f), _pointers(d),
                               kpbl.ctypes.data_as(_PI), vtype.ctypes.data_as(_PI), _pointers(pas), _pointers(sta),
                               p(scal), p(tb["zci"]), p(tb["zdci"]), p(tb["zcosang"]), p(tb["zsinang"]), p(tb["kvg"]),
                               p(tb["kion"]), p(tb["constants"]), ctypes.c_int(len(tb["constants"])),
                               ctypes.c_double(h), ctypes.c_int(mode), _pointers(out))
        if rc != 0:
            raise RuntimeError(f"drag_host_run returned {rc}")
        return dict(zip(OUTPUTS, out))

    def values(self, columns, statics, dtp, *, precision: str = "binary128") -> dict:
        """The kernels' outputs (rounded to binary64 for the caller) at ``precision``."""
        return self._run(columns, statics, dtp, None, 0.0, 0, precision)

    def difference(self, columns, statics, dtp, directions, h: float, *, precision: str = "binary128") -> dict:
        """(y(x + h v) - y(x - h v)) / (2 h) for the directions ``v`` by field name, every step of it formed at
        ``precision`` (the perturbed inputs included) and only the result rounded to binary64."""
        return self._run(columns, statics, dtp, directions, float(h), 1, precision)


def slot_outputs(kernel_out: dict) -> dict:
    """The kernels' outputs (or their differences) under the slot's CCPP standard names: the totals are the
    orographic and non-orographic parts summed, as ``GfsV17Drag.run`` forms them, and the copies the binding makes
    (the generic gravity-wave diffusivity), by the rules read from the forward source."""
    from woof.ad.gfsv17_drag_photochem.slots import _DRAG_DISCRETE, DRAG_OUTPUTS
    out = {}
    for std, terms in DRAG_OUTPUTS.items():     # the forward's own sums and copies (slots.drag_output_rules)
        if not terms or any(t in _DRAG_DISCRETE for t in terms):
            continue
        acc = kernel_out[terms[0]]
        for t in terms[1:]:
            acc = acc + kernel_out[t]
        out[std] = acc
    return out


def judge(tangent, difference, difference_coarser, *, bar: float = 1e-6, allowance=0.0) -> dict:
    """The tangent against the binary128 centred difference, word by word.

    ``difference`` is at the smaller size, ``difference_coarser`` at the larger.  A word AGREES when the two differ by
    at most ``bar`` of the larger plus ``allowance`` (the tangent's own binary64 rounding where the caller can bound
    it, per word or one number; 0 by default).  A word that does not agree is CONVERGED when the two sizes agree with
    each other within the same band: the forward is smooth there and has another derivative than the tangent, which
    fails.  A word that is not converged has a switch inside the larger step; it is counted, never passed as
    agreement.  Returns the counts, the worst converged gap relative to the word and up to three examples."""
    t = np.asarray(tangent, dtype=np.float64)
    b = np.asarray(difference, dtype=np.float64)
    a = np.asarray(difference_coarser, dtype=np.float64)
    allow = np.broadcast_to(np.asarray(allowance, dtype=np.float64), t.shape)
    big = np.maximum(np.abs(b), np.abs(t))
    gap = np.abs(b - t)
    agree = gap <= bar * big + allow
    conv = np.abs(a - b) <= bar * np.maximum(np.abs(a), np.abs(b)) + allow
    bad = ~agree & conv
    out = {"words": int(t.size), "words_moving": int(np.sum(big > 0)), "agree": int(np.sum(agree)),
           "differ_converged": int(np.sum(bad)), "switch_inside_the_larger_step": int(np.sum(~agree & ~conv)),
           "pass": not bool(np.any(bad))}
    tt = float(np.sum(t * t))
    if tt > 0:
        out["ratio"] = float(np.sum(b * t)) / tt
    if np.any(bad):
        rel = np.where(bad, gap / np.maximum(big, 1e-300), 0.0)
        out["worst_relative_gap"] = float(np.max(rel))
        out["share_of_the_pair"] = float(np.sqrt(np.sum(np.where(bad, big * big, 0.0)) / max(tt, 1e-300)))
        flat = np.argsort(-rel.ravel())[:3]
        out["examples"] = [{"index": [int(i) for i in np.unravel_index(int(j), t.shape)], "tangent": float(t.ravel()[j]),
                            "difference": float(b.ravel()[j]), "difference_coarser": float(a.ravel()[j])}
                           for j in flat.tolist() if bad.ravel()[j]]
    return out


#: A gap under this many ulps of the pair's largest tangent word is the tangent's own binary64 rounding.
TANGENT_ROUNDING_ULPS = 16.0


def tangent_floor(tangent) -> float:
    """The binary64 rounding a tangent carries at any word of a pair: TANGENT_ROUNDING_ULPS ulps of the pair's
    largest tangent word.  The tangent is itself a binary64 computation; a word twenty decades under its pair (a
    derivative that cancels to nothing, or nearly) holds the cancellation's residue, which binary128 does not.
    The breakage this prevents: such a residue of 1e-19 beside a difference of exactly zero read as a missing term.
    What it cannot hide: any term over 3.6e-15 of the pair's largest word."""
    t = np.asarray(tangent, dtype=np.float64)
    return TANGENT_ROUNDING_ULPS * float(np.finfo(np.float64).eps) * (float(np.max(np.abs(t))) if t.size else 0.0)

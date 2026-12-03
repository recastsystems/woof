# SPDX-License-Identifier: Apache-2.0
"""The GFS v17 convection chain (samfdeepcnv, GFS_DCNV_generic_post, samfshalcnv, GFS_SCNV_generic_post) evaluated in
binary128 on the processor: a probe for the derivative gates (experimental).

WHY.  The chain updates the wind and the temperature in place, u = u + dt du, so the wind after convection is a
30 m/s word carrying a response of 1e-4 m/s: a binary64 difference of it has 1e-11 of rounding a word against a
tangent of 1e-6, the slot gate resolves the pair at one probe size at most, and at that size the centred
difference's own truncation (convection is strongly curved in the temperature) is over the gate's bar.  A right
tangent then reads 1.4e-6, or cannot be judged at all, while the same derivative read as the tendency passes.

WHAT THIS IS.  The chain's own kernel sources (kernels/samf_deep_ccpp.cuh, samf_shal_ccpp.cuh and samf_post.cu,
the transcriptions the card compiles), included unchanged and built for the processor with every ``double`` of them
widened to binary128 (GCC ``__float128``; exp, log, pow and sqrt from libquadmath) and, for comparison, as they are
(binary64, the C library's functions).  The four launches run in the chain's order on arrays that stay in the
probe's type from the perturbed input to the differenced output; the constants, settings and the saturation table
are the binary64 values the card uses.  The launch lines are written from the kernels' own sidecars
(samf_*_ccpp.json), as woof.core.samf_ccpp.SamfGfsV17._launch assembles them.

It is a probe: nothing here runs in a forecast, nothing is fetched and the card never sees it.  It needs a C++
compiler with libquadmath (woof.ad.gfs_v17.host_build); without one it stops and says so.
"""
from __future__ import annotations

import ctypes
import json
import os
from types import SimpleNamespace

import numpy as np

from woof.ad.gfs_v17 import host_build as HB
from woof.ad.gfsv17_drag_photochem.host_probe import HostProbeUnavailable, _host  # noqa: F401

#: The chain's host state (SamfGfsV17.chain's ``st``), real arrays, with their shape letters: k levels, n columns,
#: t tracers, c convective tracers, i interfaces.
STATE = (("gt0", "kn"), ("gu0", "kn"), ("gv0", "kn"), ("gq0", "tkn"), ("clw", "ckn"), ("prsl", "kn"), ("delp", "kn"),
         ("phil", "kn"), ("dot", "kn"), ("q", "kn"), ("prevsq", "kn"), ("qmicro", "kn"), ("tkeh", "in"),
         ("tmf", "tkn"), ("psp", "n"), ("garea", "n"), ("hpbl", "n"), ("cnvw_phy_f3d", "kn"), ("rainc", "n"),
         ("st_cldwrk", "n"), ("sigmain", "kn"), ("sigmaout", "kn"), ("ca_deep", "n"))
#: The chain's own buffers (SamfGfsV17.buf): written by the schemes, or zeros they read.
BUFFERS = (("ten_t", "kn"), ("ten_u", "kn"), ("ten_v", "kn"), ("ten_q", "tkn"), ("dqtr", "ckn"), ("ud_mf", "kn"),
           ("dd_mf", "kn"), ("dt_mf", "kn"), ("cnvw", "kn"), ("cnvc", "kn"), ("omegain", "kn"), ("omegaout", "kn"),
           ("qlcn", "kn"), ("qicn", "kn"), ("w_upi", "kn"), ("cf_upi", "kn"), ("cnv_mfd", "kn"), ("cnv_dqldt", "kn"),
           ("clcn", "kn"), ("cnv_fice", "kn"), ("cnv_ndrop", "kn"), ("cnv_nice", "kn"), ("cldwrk", "n"), ("rn", "n"),
           ("rainevap", "n"), ("maxmf", "n"), ("fscav", "1"))
REAL = STATE + BUFFERS
INTS = ("kbot", "ktop", "kcnv", "islimsk")
#: A kernel parameter that is not the array of its own name (SamfGfsV17.chain's ``arrays``); q1 is tracer 1 of gq0.
ALIAS = {"prslp": "prsl", "qtr": "clw", "q1": "gq0", "t1": "gt0", "u1": "gu0", "v1": "gv0"}
#: Snapshots taken after the deep scheme (its rain, cloud work function and downdraught mass flux), which the
#: shallow scheme's launch then overwrites.
DEEP_SNAPSHOTS = ("rn", "cldwrk", "dd_mf")
_POST = ("gt0", "gu0", "gv0", "gq0", "ten_t", "ten_u", "ten_v", "ten_q", "dqtr", "clw", "cnvw", "cnvw_phy_f3d", "rn",
         "cldwrk", "rainc", "st_cldwrk")

_HOST_HEAD = r'''
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>
typedef double f64;
static inline f64 __longlong_as_double(long long v) { f64 d; std::memcpy(&d, &v, sizeof d); return d; }
static inline void __trap() { std::abort(); }
#ifdef SAMF_HOST_QUAD
#include <quadmath.h>
inline __float128 fabs(__float128 x) { return fabsq(x); }
inline __float128 round(__float128 x) { return roundq(x); }
inline __float128 copysign(__float128 x, __float128 y) { return copysignq(x, y); }
inline __float128 copysign(f64 x, __float128 y) { return copysignq((__float128)x, y); }
inline __float128 copysign(__float128 x, f64 y) { return copysignq(x, (__float128)y); }
inline __float128 fmod(__float128 x, __float128 y) { return fmodq(x, y); }
inline __float128 fmod(f64 x, __float128 y) { return fmodq((__float128)x, y); }
inline __float128 fmod(__float128 x, f64 y) { return fmodq(x, (__float128)y); }
inline bool isnan(__float128 x) { return x != x; }
#define SAMF_EXP expq
#define SAMF_LOG logq
#define SAMF_POW powq
#define SAMF_SQRT sqrtq
// every `double` of the three kernel files is the probe's real type from here on
#define double __float128
#else
#define SAMF_EXP exp
#define SAMF_LOG log
#define SAMF_POW pow
#define SAMF_SQRT sqrt
#endif
#define SAMF_EXPF expf
#define SAMF_LOGF logf
#define SAMF_POWF powf
#define SAMF_SQRTF sqrtf
#define __global__
#define __device__
#define __forceinline__ inline
#define __noinline__
struct SamfHostIdx { long long x; };
static thread_local SamfHostIdx blockIdx, blockDim, threadIdx;

// each transcription is a module of its own on the card (both carry progsigma_calc and the prelude)
namespace samf_deep_unit {
#include SAMF_DEEP_FILE
}
#undef SAMF_PRELUDE
namespace samf_shal_unit {
#include SAMF_SHAL_FILE
}
#include SAMF_POST_FILE
using samf_deep_unit::samf_deep_ccpp;
using samf_shal_unit::samf_shal_ccpp;

namespace {
typedef std::vector<double> vec;
typedef std::vector<int> ivec;
inline void at(long long i) { blockIdx.x = i; blockDim.x = 1; threadIdx.x = 0; }
}  // namespace

// nd real arrays (values, directions or null, sizes) and ni int arrays in the order the module's tables give;
// the scalars and extents of each scheme's launch; post: the 16 array numbers the two post kernels take.
// out: the nd arrays after the chain, then the deep snapshots, as binary64.
// mode 0: out = y(x + h v) rounded to binary64.  mode 1: out = (y(x + h v) - y(x - h v)) / (2 h); mode 2: out =
// (4 y(x + h v) - y(x + 2 h v) - 3 y(x)) / (2 h), the second-order one-sided slope (h < 0: the backward one);
// both formed in the probe's type, then rounded.
extern "C" int samf_host_run(int ncol, int km, int ntrac, int nn, int ntrans, const int *trmap, int ntcw, int ntiw,
                             int refill, int nd, const f64 *const *dv, const f64 *const *dd, const long long *dn,
                             int ni, const int *const *iv, const long long *in_, const f64 *SDd, const int *SId,
                             const int *EXd, const f64 *SDs, const int *SIs, const int *EXs, const int *post,
                             const int *snap, int nsnap, const f64 *fpvs, int nfpvs, f64 delt, f64 dtf, f64 frain,
                             long long ws_units, f64 h, int mode, f64 *const *out, int *const *iout) {
    const int nsign = mode == 0 ? 1 : (mode == 1 ? 2 : 3);
    vec fp(nfpvs);
    for (int i = 0; i < nfpvs; ++i) fp[i] = (double)fpvs[i];
    std::vector<vec> res[3];
    for (int s = 0; s < nsign; ++s) {
        const f64 hh = (s == 0) ? h : (mode == 1 ? -h : (s == 1 ? 2.0 * h : 0.0));
        std::vector<vec> D(nd);
        for (int a = 0; a < nd; ++a) {
            D[a].resize((size_t)dn[a]);
            for (long long j = 0; j < dn[a]; ++j) {
                D[a][j] = (double)dv[a][j];
                if (dd[a]) D[a][j] += (double)hh * (double)dd[a][j];
            }
        }
        std::vector<ivec> I(ni);
        for (int a = 0; a < ni; ++a) I[a].assign(iv[a], iv[a] + in_[a]);
        vec wsb((size_t)ws_units + 64, (double)0);                       // aligned for the probe's type
        char *ws = (char *)wsb.data();
        const long long plane = (long long)ncol * km;
#pragma omp parallel for schedule(dynamic, 8)
        for (int ct = 0; ct < ncol; ++ct) {                              // one launch thread a column, as on the card
            at(ct);
            samf_deep_ccpp(@DEEP_ARGS@, fp.data(), ncol, 0, ncol, ncol, ws);
        }
        std::vector<vec> S(nsnap);
        for (int a = 0; a < nsnap; ++a) S[a] = D[snap[a]];
        for (int deep = 1; deep >= 0; --deep) {
            if (!deep) {
#pragma omp parallel for schedule(dynamic, 8)
                for (int ct = 0; ct < ncol; ++ct) {
                    at(ct);
                    samf_shal_ccpp(@SHAL_ARGS@, fp.data(), ncol, 0, ncol, ncol, ws);
                }
            }
#pragma omp parallel for schedule(static)
            for (long long idx = 0; idx < plane; ++idx) {                // one launch thread a (column, level)
                at(idx);
                samf_cnv_post(ncol, km, ntrac, nn, ntrans, trmap, ntcw, ntiw, refill, (double)delt,
                              D[post[0]].data(), D[post[1]].data(), D[post[2]].data(), D[post[3]].data(),
                              D[post[4]].data(), D[post[5]].data(), D[post[6]].data(), D[post[7]].data(),
                              D[post[8]].data(), D[post[9]].data(), D[post[10]].data(), D[post[11]].data(), deep);
            }
            for (int i = 0; i < ncol; ++i) {
                at(i);
                samf_cnv_post_col(ncol, deep, (double)frain, (double)dtf, D[post[12]].data(), D[post[13]].data(),
                                  D[post[14]].data(), D[post[15]].data());
            }
        }
        if (s == 0 && iout)
            for (int a = 0; a < ni; ++a)
                if (iout[a]) std::memcpy(iout[a], I[a].data(), sizeof(int) * (size_t)in_[a]);
        res[s] = std::move(D);
        for (int a = 0; a < nsnap; ++a) res[s].push_back(std::move(S[a]));
    }
    for (int a = 0; a < nd + nsnap; ++a) {
        const size_t n = res[0][a].size();
        for (size_t j = 0; j < n; ++j) {
            if (mode == 1)
                out[a][j] = (f64)((res[0][a][j] - res[1][a][j]) / ((double)2 * (double)h));
            else if (mode == 2)
                out[a][j] = (f64)(((double)4 * res[0][a][j] - res[1][a][j] - (double)3 * res[2][a][j])
                                  / ((double)2 * (double)h));
            else
                out[a][j] = (f64)res[0][a][j];
        }
    }
    return 0;
}
'''


def _kernel_dir() -> str:
    from woof.core import samf_ccpp as S
    return S.KERNEL_DIR


def _sidecar(name: str) -> dict:
    with open(os.path.join(_kernel_dir(), f"samf_{name}_ccpp.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _launch_plan(side: dict):
    """A scheme's launch line for the host entry point, from its sidecar: the C++ argument list, and the names of
    its real scalars, int scalars and extents in the order the entry point's SD, SI and EX arrays hold them."""
    args, sd, si, ex = [], [], [], []
    r_index = {n: i for i, (n, _) in enumerate(REAL)}
    for p in side["params"]:
        n = p["name"]
        if p["array"]:
            if p["ctype"] == "int":
                args.append(f"I[{INTS.index(n)}].data()")
            elif p["ctype"] == "double":
                args.append(f"D[{r_index[ALIAS.get(n, n)]}].data()")
            else:
                raise ValueError(f"{n}: a {p['ctype']} array is not in this probe")
        elif "extent_of" in p:
            args.append(f"X[{len(ex)}]")
            ex.append((p["extent_of"], p["dim"]))
        elif p["ctype"] == "double":
            args.append(f"(double)SD[{len(sd)}]")
            sd.append(n)
        elif p["ctype"] in ("int", "bool"):
            args.append(f"({p['ctype']})SI[{len(si)}]")
            si.append(n)
        else:
            raise ValueError(f"{n}: a {p['ctype']} scalar is not in this probe")
    return ", ".join(args), sd, si, ex


def _source():
    deep, shal = _sidecar("deep"), _sidecar("shal")
    pd, ps = _launch_plan(deep), _launch_plan(shal)
    src = _HOST_HEAD.replace("@DEEP_ARGS@", pd[0].replace("SD[", "SDd[").replace("SI[", "SId[").replace("X[", "EXd["))
    src = src.replace("@SHAL_ARGS@", ps[0].replace("SD[", "SDs[").replace("SI[", "SIs[").replace("X[", "EXs["))
    return src, (deep, pd), (shal, ps)


def library(precision: str = "binary128"):
    """The host build of the chain's kernels at ``precision`` ("binary128" or "binary64")."""
    k = _kernel_dir()
    src, _, _ = _source()
    lib = HB.library("samf", src, {"SAMF_DEEP_FILE": os.path.join(k, "samf_deep_ccpp.cuh"),
                                   "SAMF_SHAL_FILE": os.path.join(k, "samf_shal_ccpp.cuh"),
                                   "SAMF_POST_FILE": os.path.join(k, "samf_post.cu")}, precision, "SAMF_HOST_QUAD")
    lib.samf_host_run.restype = ctypes.c_int
    return lib


_PD = ctypes.POINTER(ctypes.c_double)
_PI = ctypes.POINTER(ctypes.c_int)


def _ptrs(arrays, ptype):
    out = (ptype * len(arrays))()
    for i, a in enumerate(arrays):
        out[i] = a.ctypes.data_as(ptype) if a is not None else ctypes.cast(None, ptype)
    return out


class SamfHostProbe:
    """SamfGfsV17.chain on the processor at binary128 or binary64, for ``ncol`` columns of ``km`` levels: the
    chain's host state in (STATE's names, as the chain's ``st``; ``st_cldwrk`` is its cumulative cloud work
    function), every real array of the chain out (or its difference), with the deep scheme's rain, cloud work
    function and downdraught mass flux under ``deep_rn``, ``deep_cldwrk``, ``deep_dd_mf``."""

    def __init__(self, km, ncol, *, settings=None, tracers=None):
        from woof.core import samf_ccpp as S
        self.km, self.ncol = int(km), int(ncol)
        self.s = settings or S.SamfSettings()
        self.tr = tracers or S.GFSV17_TEMPO
        if self.s.progomega:
            raise NotImplementedError("progomega is not in the forward port; GFS v17 runs it off")
        self.fpvs = np.ascontiguousarray(S.fpvs_table(), dtype=np.float64)
        _, (self.sdeep, self.pdeep), (self.sshal, self.pshal) = _source()
        d = {"k": self.km, "n": self.ncol, "t": self.tr.ntrac, "c": self.tr.nn, "i": self.km + 1, "1": 1}
        self.shapes = {name: tuple(d[c] for c in letters) for name, letters in REAL}
        self.ext = {"tkeh": [None, self.km + 1], "qtr": [None, self.km, self.tr.nn],
                    "dqtr": [None, self.km, self.tr.nn], "tmf": [None, self.km, self.tr.ntrac],
                    "ten_q": [None, self.km, self.tr.ntrac]}

    def _workspace_units(self) -> int:
        """Words of the probe's type that hold either scheme's locals (woof.core.samf_ccpp._ws_bytes, with a
        real local as wide as binary128)."""
        env = dict(im=1, km=self.km, nn=self.tr.nn, ntr=len(self.tr.transported), ntc=0)
        best = 0
        for side in (self.sdeep, self.sshal):
            tot = 0
            for locs in side["locals"].values():
                for loc in locs:
                    cnt = 1
                    for lo, hi in loc["dims"]:
                        cnt *= eval(hi, {"__builtins__": {}}, env) - eval(lo, {"__builtins__": {}}, env) + 1
                    b = max(cnt, 0) * self.ncol * (16 if loc["ctype"] == "double" else 4)
                    tot += (b + 255) & ~255
            best = max(best, tot)
        return best // 16 + 1

    def _scalars(self, deep, plan, delt, first_time_step, restart):
        from woof.core import samf_ccpp as S
        scal = S.SamfGfsV17._scalars(SimpleNamespace(s=self.s, tr=self.tr, km=self.km), deep, delt, first_time_step,
                                     restart)
        _, sd, si, ex = plan
        return (np.array([float(scal[n]) for n in sd], dtype=np.float64),
                np.array([int(scal[n]) for n in si], dtype=np.int32),
                np.array([int(self.ext.get(a, [None, self.km, None])[dim - 1]) for a, dim in ex], dtype=np.int32))

    def _run(self, st, kints, delt, first_time_step, restart, directions, h, mode, precision):
        lib = library(precision)
        vals, dirs = [], []
        for name, _ in REAL:
            shape = self.shapes[name]
            a = st.get(name)
            a = np.zeros(shape) if a is None else _host(a)
            if a.shape != shape:
                raise ValueError(f"{name}: expected {shape}, got {a.shape}")
            vals.append(a)
            v = (directions or {}).get(name)
            if v is not None:
                v = _host(v)
                if v.shape != shape:
                    raise ValueError(f"direction of {name}: expected {shape}, got {v.shape}")
            dirs.append(v)
        ints = []
        for name in INTS:
            a = kints.get(name)
            ints.append(np.zeros(self.ncol, dtype=np.int32) if a is None else _host(a, np.int32))
        sizes = np.array([a.size for a in vals], dtype=np.int64)
        isizes = np.array([a.size for a in ints], dtype=np.int64)
        sdd, sid, exd = self._scalars(True, self.pdeep, delt, first_time_step, restart)
        sds, sis, exs = self._scalars(False, self.pshal, delt, first_time_step, restart)
        names = [n for n, _ in REAL]
        post = np.array([names.index(n) for n in _POST], dtype=np.int32)
        snap = np.array([names.index(n) for n in DEEP_SNAPSHOTS], dtype=np.int32)
        out = [np.zeros(a.shape) for a in vals] + [np.zeros(self.shapes[n]) for n in DEEP_SNAPSHOTS]
        iout = [np.zeros(self.ncol, dtype=np.int32) for _ in INTS]
        tr = self.tr
        trmap = np.array(tr.transported, dtype=np.int32)
        pi = lambda a: a.ctypes.data_as(_PI)  # noqa: E731
        pdp = lambda a: a.ctypes.data_as(_PD)  # noqa: E731
        pll = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong))  # noqa: E731
        rc = lib.samf_host_run(
            ctypes.c_int(self.ncol), ctypes.c_int(self.km), ctypes.c_int(tr.ntrac), ctypes.c_int(tr.nn),
            ctypes.c_int(len(tr.transported)), pi(trmap), ctypes.c_int(tr.ntcw), ctypes.c_int(tr.ntiw),
            ctypes.c_int(1 if tr.imp_physics == 8 else 0), ctypes.c_int(len(vals)), _ptrs(vals, _PD),
            _ptrs(dirs, _PD), pll(sizes), ctypes.c_int(len(ints)), _ptrs(ints, _PI), pll(isizes), pdp(sdd), pi(sid),
            pi(exd), pdp(sds), pi(sis), pi(exs), pi(post), pi(snap), ctypes.c_int(len(snap)), pdp(self.fpvs),
            ctypes.c_int(self.fpvs.size), ctypes.c_double(delt), ctypes.c_double(delt), ctypes.c_double(1.0),
            ctypes.c_longlong(self._workspace_units()), ctypes.c_double(h), ctypes.c_int(mode), _ptrs(out, _PD),
            _ptrs(iout, _PI))
        if rc != 0:
            raise RuntimeError(f"samf_host_run returned {rc}")
        res = dict(zip(names + ["deep_" + n for n in DEEP_SNAPSHOTS], out))
        if mode == 0:
            res.update(zip(INTS, iout))
        return res

    def values(self, st, kints, *, delt, first_time_step=False, restart=False, precision: str = "binary128") -> dict:
        """Every real array of the chain after it (rounded to binary64 for the caller) at ``precision``, the deep
        snapshots, and the int arrays after the chain."""
        return self._run(st, kints, float(delt), first_time_step, restart, None, 0.0, 0, precision)

    def difference(self, st, kints, directions, h: float, *, delt, first_time_step=False, restart=False,
                   side: int = 0, precision: str = "binary128") -> dict:
        """(y(x + h v) - y(x - h v)) / (2 h) for the directions ``v`` by state name, every step of it formed at
        ``precision`` (the perturbed inputs included) and only the result rounded to binary64.  ``side`` +1 or -1:
        the second-order one-sided slope on that side instead, forward or backward."""
        if side:
            return self._run(st, kints, float(delt), first_time_step, restart, directions,
                             float(h) * (1 if side > 0 else -1), 2, precision)
        return self._run(st, kints, float(delt), first_time_step, restart, directions, float(h), 1, precision)

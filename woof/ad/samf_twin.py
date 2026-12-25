"""Tangent-linear and adjoint of the GFS v17 convection chain and cnvc90 (woof.core.samf_ccpp), on the GPU.

Experimental, opt-in, off by default: nothing in a forecast imports this module.  The twins are the forward's own
statements with the working real replaced (tools/ad/samf_twin_gen.py writes kernels/samf/samf_chain_twin.cuh and
samf_cnvc90_twin.cuh from the forward kernels and pins them by sha256): ``mode="tl"`` runs on ad::Dual<double>,
``mode="ad"`` on ad::RevVar<double> with one reverse tape per column (trajectory recorded by running the forward
inside the adjoint call), ``mode="primal"`` on double (the forward again, for the identity check).

Under ``numerics="strict"`` (auto-selected under GPUWM_NUMERICS=strict), compiles with ``--fmad=false`` and
``-DSAMF_TWIN_STRICT`` so transcendental values go through ``glibc_flt64.cuh`` and match ``SamfGfsV17(...,
numerics="strict")`` bitwise (0 differing words).

Optional regularized mode (``held_massflux=True``, OFF by default): compiles with ``-DSAMF_TWIN_HELD_MF`` to hold
the final cloud-base mass flux ``xmb[0]`` at its trajectory value (zero derivative through the closure; exact
linear transpose pair with identical primal trajectory) for bounded multi-hour tangent validity.

WOOF-ArWen contribution, Apache-2.0.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TWIN_DIR = os.path.join(HERE, "kernels", "samf")
HEADERS = os.path.join(HERE, "headers")
ENGINE = os.path.dirname(HERE)
CORE_KERNELS = os.path.join(ENGINE, "core", "kernels")
RSIZE = {"primal": 8, "tl": 16, "ad": 24}
_MOD: dict = {}
_CNVC_MOD: dict = {}


def _resolve_numerics(numerics):
    try:
        from woof import numerics as _engine_numerics
        process = _engine_numerics.mode()
    except Exception:
        process = None
    if numerics is None:
        numerics = process or "fast"
    if numerics not in ("strict", "fast"):
        raise ValueError(f"numerics {numerics!r}: strict or fast")
    return numerics


def manifest():
    with open(os.path.join(TWIN_DIR, "MANIFEST.json")) as f:
        return json.load(f)


def check_pins():
    """Refuse to run a twin whose forward kernels have changed since it was generated and proven."""
    man = manifest()
    bad = []
    for rel, want in man["forward_sha256"].items():
        with open(os.path.join(ENGINE, os.pardir, rel.replace("gpuwm/", "woof/", 1)), "rb") as f:     # (WOOF) the pins are gpuwm's
            got = hashlib.sha256(f.read()).hexdigest()
        if got != want:
            bad.append(rel)
    with open(os.path.join(TWIN_DIR, "samf_chain_twin.cuh"), "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != man["twin_sha256"]:
            bad.append("woof/ad/kernels/samf/samf_chain_twin.cuh")
    if "cnvc90_twin_sha256" in man:
        with open(os.path.join(TWIN_DIR, "samf_cnvc90_twin.cuh"), "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != man["cnvc90_twin_sha256"]:
                bad.append("woof/ad/kernels/samf/samf_cnvc90_twin.cuh")
    if bad:
        raise RuntimeError("the SAMF twin is out of step with its forward (" + ", ".join(bad) + "): rerun "
                           "tools/ad/samf_twin_gen.py and re-prove it (tests/test_ad_samf_twin.py)")
    return man


def _module(mode, numerics="fast", fmad=None, tape="aos", held_massflux=False):
    import cupy as cp
    strict = numerics == "strict"
    if fmad is None:
        fmad = not strict
    key = (mode, strict, bool(fmad), tape, bool(held_massflux))
    if key not in _MOD:
        src = open(os.path.join(TWIN_DIR, "samf_chain_twin.cuh")).read()
        defs = {"tl": ("-DSAMF_TWIN_TL",), "ad": ("-DSAMF_TWIN_AD",), "primal": ()}[mode]
        if strict:
            defs += ("-DSAMF_TWIN_STRICT",)
        if held_massflux:
            defs += ("-DSAMF_TWIN_HELD_MF",)
        if mode == "ad" and tape == "soa":
            defs += ("-DAD_TAPE_SOA",)
        opts = ("-std=c++17", "--fmad=true" if fmad else "--fmad=false", f"-I{HEADERS}", f"-I{CORE_KERNELS}",
                "-diag-suppress=177,550,20012,128") + defs
        mod = cp.RawModule(code=src, options=opts)
        _MOD[key] = mod.get_function("samf_chain_twin")
    return _MOD[key]


def _cnvc90_module(mode, numerics="fast", fmad=None):
    import cupy as cp
    strict = numerics == "strict"
    if fmad is None:
        fmad = not strict
    key = (mode, bool(fmad))
    if key not in _CNVC_MOD:
        src = open(os.path.join(TWIN_DIR, "samf_cnvc90_twin.cuh")).read()
        defs = {"tl": ("-DSAMF_TWIN_TL",), "ad": ("-DSAMF_TWIN_AD",), "primal": ()}[mode]
        opts = ("-std=c++17", "--fmad=true" if fmad else "--fmad=false", f"-I{HEADERS}",
                "-diag-suppress=177,550,20012,128") + defs
        mod = cp.RawModule(code=src, options=opts)
        _CNVC_MOD[key] = mod.get_function("samf_cnvc90_twin")
    return _CNVC_MOD[key]


def _words(expr, env):
    return int(eval(expr, {"__builtins__": {}}, env))


class SamfChainTwin:
    """TL / AD / primal of SamfGfsV17.chain for ncol columns of km levels (GFS v17 settings, gfs_v17_bind's
    configuration by default)."""

    def __init__(self, km, ncol, *, mode="tl", numerics=None, settings=None, tracers=None, tile=2048,
                 max_nodes=None, fmad=None, tape="aos", held_massflux=False):
        import cupy as cp
        from woof.core import samf_ccpp as S
        if mode not in RSIZE:
            raise ValueError(f"mode {mode!r}: tl, ad or primal")
        self.man = check_pins()
        self.km, self.ncol, self.mode = int(km), int(ncol), mode
        self.numerics = _resolve_numerics(numerics)
        self.held_massflux = bool(held_massflux)
        self.s = settings or S.SamfSettings()
        if self.s.progomega:
            raise NotImplementedError("progomega is not in the forward port; GFS v17 runs it off")
        self.tr = tracers or S.GFSV17_TEMPO
        self.nt = min(self.ncol, int(tile))
        self.fwd = S.SamfGfsV17(self.km, 1, numerics=self.numerics, settings=self.s, tracers=self.tr)
        self.kern = _module(mode, numerics=self.numerics, fmad=fmad, tape=tape,
                            held_massflux=self.held_massflux)
        self.env = dict(km=self.km, nn=self.tr.nn, ntrac=self.tr.ntrac, im=1,
                        ntr=len(self.tr.transported), ntc=0)
        self.active = [a["name"] for a in self.man["active"]]
        self.words = np.array([_words(a["words"], self.env) for a in self.man["active"]], dtype=np.int32)
        self.d_words = cp.asarray(self.words)
        rs = RSIZE[mode]
        self.arena = cp.zeros(int(self.words.sum()) * self.nt * rs + 256, cp.uint8)
        self.iarena = cp.zeros(len(self.man["ints"]) * self.nt * 4 + 256, cp.uint8)
        self.ws_shal_off = self._ws(self.man["deep_locals"], rs)
        self.ws = cp.zeros(self.ws_shal_off + self._ws(self.man["shal_locals"], rs), cp.uint8)
        self.fpvs = cp.asarray(S.fpvs_table())
        self.trmap = cp.asarray(np.array(self.tr.transported, dtype=np.int32))
        self.max_nodes = int(max_nodes or 0)
        if mode == "ad":
            if not self.max_nodes:
                self.max_nodes = 80_000 if self.km <= 64 else 200_000
            self.nodes = cp.zeros(self.nt * self.max_nodes * 24, cp.uint8)
            self.adj = cp.zeros(self.nt * self.max_nodes, cp.float64)
            self.overflow = cp.zeros(1, cp.int32)
            self.n_nodes = cp.zeros(self.nt, cp.uint32)
            self.peak = cp.zeros(1, cp.uint32)

    def _ws(self, locs, rs):
        tot = 0
        for ls in locs.values():
            for L in ls:
                cnt = 1
                for lo, hi in L["dims"]:
                    cnt *= _words(hi.replace("/", "//"), self.env) - _words(lo, self.env) + 1
                b = max(cnt, 0) * self.nt * (rs if L["ctype"] == "double" else 4)
                tot += (b + 255) & ~255
        return ((tot + 256) + 255) & ~255

    def _scal(self, deep, delt, first, restart):
        sc = self.fwd._scalars(deep, delt, first, restart)
        o = self.man["deep_scalars" if deep else "shal_scalars"]
        import cupy as cp
        d = cp.asarray(np.array([float(sc[n]) for n in o["double"]] or [0.0]))
        i = cp.asarray(np.array([int(sc[n]) for n in o["int"]] or [0], np.int32))
        return d, i

    def run(self, x, dx=None, ybar=None, *, kints, delt, first_time_step=False, restart=False, dtf=None,
            frain=1.0):
        """x: active arrays by name (missing ones zero).  kints: {"kcnv": int32 (ncol), "islimsk": int32 (ncol)}.

        tl: returns (y, dy, ints) with dx the input tangent.  ad: returns (y, xbar, ints) with ybar the adjoint
        of the outputs.  primal: returns (y, None, ints)."""
        import cupy as cp
        ncol, km = self.ncol, self.km
        shp = lambda a: (int(self.words[a]), ncol)
        z = lambda a: cp.zeros(shp(a), dtype=cp.float64)
        xs = [cp.ascontiguousarray(x[n], dtype=cp.float64).reshape(shp(a)) if n in x else z(a)
              for a, n in enumerate(self.active)]
        ys = [z(a) for a in range(len(self.active))]
        if self.mode == "tl":
            ds = [cp.ascontiguousarray(dx[n], dtype=cp.float64).reshape(shp(a)) if dx and n in dx else z(a)
                  for a, n in enumerate(self.active)]
            gs = [z(a) for a in range(len(self.active))]
        elif self.mode == "ad":
            ds = [cp.ascontiguousarray(ybar[n], dtype=cp.float64).reshape(shp(a)) if ybar and n in ybar else z(a)
                  for a, n in enumerate(self.active)]
            gs = [z(a) for a in range(len(self.active))]
        else:
            ds = gs = [z(a)[:1] for a in range(len(self.active))]
        ptr = lambda L: cp.asarray(np.array([a.data.ptr for a in L], np.int64))
        ints_in = [kints.get(n) for n in self.man["ints"]]
        ints_out = [cp.zeros(ncol, cp.int32) for _ in self.man["ints"]]
        pin = cp.asarray(np.array([a.data.ptr if a is not None else 0 for a in ints_in], np.int64))
        pout = ptr(ints_out)
        dsd, dsi = self._scal(True, delt, first_time_step, restart)
        ssd, ssi = self._scal(False, delt, first_time_step, restart)
        tr = self.tr
        dtf = float(delt if dtf is None else dtf)
        common = (ptr(xs), ptr(ds), ptr(ys), ptr(gs), self.d_words, pin, pout, dsd, dsi, ssd, ssi, np.int32(km),
                  np.int32(tr.nn), np.int32(tr.ntrac), self.trmap, np.int32(len(tr.transported)),
                  np.int32(tr.ntcw), np.int32(tr.ntiw), np.int32(1 if tr.imp_physics == 8 else 0),
                  np.float64(delt), np.float64(dtf), np.float64(frain), self.fpvs, np.int32(ncol))
        block = 64
        for col0 in range(0, ncol, self.nt):
            args = common + (np.int32(col0), np.int32(self.nt), self.arena, self.iarena, self.ws,
                             np.int64(self.ws_shal_off))
            if self.mode == "ad":
                self.adj.fill(0)
                args += (self.nodes, self.adj, np.uint32(self.max_nodes), self.overflow, self.n_nodes, self.peak)
            self.kern(((self.nt + block - 1) // block,), (block,), args)
        if self.mode == "ad" and int(self.overflow.get()[0]):
            raise RuntimeError(f"SAMF adjoint tape overflow at {self.max_nodes} nodes a column: raise max_nodes")
        y = {n: ys[a] for a, n in enumerate(self.active)}
        ints = {n: ints_out[a] for a, n in enumerate(self.man["ints"])}
        if self.mode == "primal":
            return y, None, ints
        return y, {n: gs[a] for a, n in enumerate(self.active)}, ints


class Cnvc90Twin:
    """Generated TL / AD / primal twin of samf_cnvc90 (woof/core/kernels/samf_post.cu)."""

    INPUTS = ("rn", "prsi", "acv", "acvb", "acvt", "cv", "cvb", "cvt")
    OUTPUTS = ("acv", "acvb", "acvt", "cv", "cvb", "cvt")

    def __init__(self, km, ncol, *, mode="tl", numerics=None, max_nodes=128, fmad=None):
        import cupy as cp
        if mode not in RSIZE:
            raise ValueError(f"mode {mode!r}: tl, ad or primal")
        self.man = check_pins()
        self.km, self.ncol, self.mode = int(km), int(ncol), mode
        self.numerics = _resolve_numerics(numerics)
        self.kern = _cnvc90_module(mode, numerics=self.numerics, fmad=fmad)
        self.max_nodes = int(max_nodes)
        if mode == "ad":
            self.nodes = cp.zeros(self.ncol * self.max_nodes * 24, cp.uint8)
            self.adj = cp.zeros(self.ncol * self.max_nodes, cp.float64)
            self.overflow = cp.zeros(1, cp.int32)
            self.n_nodes = cp.zeros(self.ncol, cp.uint32)
            self.peak = cp.zeros(1, cp.uint32)

    def run(self, x, dx=None, ybar=None, *, kbot, ktop, clstp):
        import cupy as cp
        ncol, km = self.ncol, self.km
        shp = lambda n: (km + 1, ncol) if n == "prsi" else (ncol,)
        z = lambda n: cp.zeros(shp(n), dtype=cp.float64)
        xs = [cp.ascontiguousarray(x[n], dtype=cp.float64).reshape(shp(n)) for n in self.INPUTS]
        ys = [z(n) for n in self.OUTPUTS]
        if self.mode == "tl":
            ds = [cp.ascontiguousarray(dx[n], dtype=cp.float64).reshape(shp(n)) if dx and n in dx else z(n)
                  for n in self.INPUTS]
            gs = [z(n) for n in self.OUTPUTS]
        elif self.mode == "ad":
            ds = [cp.ascontiguousarray(ybar[n], dtype=cp.float64).reshape(shp(n)) if ybar and n in ybar else z(n)
                  for n in self.OUTPUTS]
            gs = [z(n) for n in self.INPUTS]
        else:
            ds = [z("rn")[:1]]
            gs = [z("rn")[:1]]
        ptr = lambda L: cp.asarray(np.array([a.data.ptr for a in L], np.int64))
        kb = cp.ascontiguousarray(kbot, dtype=cp.int32).reshape(ncol)
        kt = cp.ascontiguousarray(ktop, dtype=cp.int32).reshape(ncol)
        args = (np.int32(ncol), np.int32(km), np.float64(clstp), ptr(xs), ptr(ds), ptr(ys), ptr(gs), kb, kt)
        if self.mode == "ad":
            self.adj.fill(0)
            self.overflow.fill(0)
            args += (self.nodes, self.adj, np.uint32(self.max_nodes), self.overflow, self.n_nodes, self.peak)
        block = 128
        self.kern(((ncol + block - 1) // block,), (block,), args)
        if self.mode == "ad" and int(self.overflow.get()[0]):
            raise RuntimeError(f"cnvc90 adjoint tape overflow at {self.max_nodes} nodes a column")
        y = {n: ys[k] for k, n in enumerate(self.OUTPUTS)}
        if self.mode == "primal":
            return y, None
        if self.mode == "tl":
            return y, {n: gs[k] for k, n in enumerate(self.OUTPUTS)}
        return y, {n: gs[k] for k, n in enumerate(self.INPUTS)}

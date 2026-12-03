# SPDX-License-Identifier: Apache-2.0
"""Generator-emitted pure-FP32, zero-Wengert-tape tangent-linear and reverse-mode AD twins
for GFS v17 SAMF convection (samfdeepcnv -> GFS_DCNV_generic_post -> samfshalcnv ->
GFS_SCNV_generic_post) and cnvc90.

All device kernels are generated from the pinned forward CUDA sources by
``tools/ad/samf_twin_gen.py`` + ``tools/ad/samf_rev_codegen.py`` into:
  * ``woof/ad/kernels/samf/samf_chain_f32_rev.cuh``
  * ``woof/ad/kernels/samf/samf_cnvc90_f32_rev.cuh``
and verified against ``woof/ad/kernels/samf/MANIFEST.json`` sha256 pins.

Properties:
  * 0 ``.f64`` PTX instructions (pure FP32 on sm_103 / sm_120).
  * 0 Wengert tape (source-to-source Tapenade value/int/bit stacks + linear post adjoint).
  * Active-class stream compaction (cls 0 inactive reversed inline in Pass 1; cls 1 deep-only,
    cls 2 shallow-only, cls 3 both run in 100%-dense, zero-divergence warps in Pass 2).
  * Supports both exact (``held_massflux=False``) and regularized (``held_massflux=True``)
    modes, plus ``progsigma=False`` and ``progsigma=True``.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile

import numpy as np

from woof.ad import samf_twin as ST

_MOD_CHAIN: dict = {}
_MOD_CNVC: dict = {}


def check_f32_pins() -> dict:
    """Verify forward kernel pins AND generated pure-FP32 source-to-source reverse kernel pins."""
    man = ST.check_pins()
    for key, fname in (
        ("chain_f32_rev_sha256", "samf_chain_f32_rev.cuh"),
        ("cnvc90_f32_rev_sha256", "samf_cnvc90_f32_rev.cuh"),
    ):
        p = os.path.join(ST.TWIN_DIR, fname)
        if key not in man or not os.path.exists(p):
            raise RuntimeError(f"Missing generated F32 reverse twin {fname}; rerun tools/ad/samf_twin_gen.py")
        got = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if got != man[key]:
            raise RuntimeError(f"{fname} sha256 mismatch vs MANIFEST.json; rerun tools/ad/samf_twin_gen.py")
    return man


def _compile_nvcc_cubin_path(src_path: str, defs: tuple, extra_opts: tuple = ()) -> str:
    """Compile with nvcc directly to cubin (fast, full -O3, cached in CUPY_CACHE_DIR) and return path."""
    import shutil
    import subprocess
    import cupy as cp

    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    arch = f"sm_{props['major']}{props['minor']}"
    cache_dir = os.environ.get("SAMF_AD_CACHE_DIR") or os.path.join(
        os.environ.get("CUPY_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".cupy", "kernel_cache"),
        "samf_f32_rev",
    )
    os.makedirs(cache_dir, exist_ok=True)
    src_bytes = open(src_path, "rb").read()
    hdr_bytes = open(os.path.join(ST.TWIN_DIR, "samf_df32_core.cuh"), "rb").read()
    opt_lvl = os.environ.get("SAMF_AD_NVCC_OPT", "-O2")
    h = hashlib.sha256()
    h.update(b"samf_df32_rev_v3:")
    h.update(arch.encode())
    h.update(repr((opt_lvl, defs, extra_opts)).encode())
    h.update(src_bytes)
    h.update(hdr_bytes)
    cubin_path = os.path.join(cache_dir, f"samf_f32_{h.hexdigest()[:24]}_{arch}.cubin")
    if os.path.exists(cubin_path):
        return cubin_path

    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    tmp_out = cubin_path + f".tmp.{os.getpid()}"
    cmd = [
        nvcc, "-x", "cu", "--cubin", f"-arch={arch}", "-std=c++17", opt_lvl,
        f"-I{ST.TWIN_DIR}", f"-I{ST.HEADERS}", f"-I{ST.CORE_KERNELS}",
        "-diag-suppress=177,550,20012,128",
        *defs, *extra_opts,
        src_path, "-o", tmp_out,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        raise RuntimeError(f"nvcc compile failed for {src_path}:\n{r.stdout}\n{r.stderr}")
    os.replace(tmp_out, cubin_path)
    return cubin_path


def _chain_module(mode: str, held_massflux: bool = False, fmad: bool = True):
    import cupy as cp
    key = (mode, bool(held_massflux), bool(fmad))
    if key not in _MOD_CHAIN:
        src_path = os.path.join(ST.TWIN_DIR, "samf_chain_f32_rev.cuh")
        defs = ("-DSAMF_F32_TL",) if mode == "tl" else ()
        if held_massflux:
            defs += ("-DSAMF_TWIN_HELD_MF",)
        extra = ("--fmad=true",) if fmad else ("--fmad=false",)
        cubin_path = _compile_nvcc_cubin_path(src_path, defs, extra)
        mod = cp.RawModule(path=cubin_path)
        if mode == "tl":
            _MOD_CHAIN[key] = (mod.get_function("samf_chain_f32_tl"), None)
        else:
            _MOD_CHAIN[key] = (
                mod.get_function("samf_chain_f32_primal_classify"),
                mod.get_function("samf_chain_f32_rev_indexed"),
            )
    return _MOD_CHAIN[key]


def _cnvc90_module(mode: str, fmad: bool = True):
    import cupy as cp
    key = (mode, bool(fmad))
    if key not in _MOD_CNVC:
        src_path = os.path.join(ST.TWIN_DIR, "samf_cnvc90_f32_rev.cuh")
        defs = ("-DSAMF_F32_TL",) if mode == "tl" else ()
        extra = ("--fmad=true",) if fmad else ("--fmad=false",)
        cubin_path = _compile_nvcc_cubin_path(src_path, defs, extra)
        mod = cp.RawModule(path=cubin_path)
        fn_name = "samf_cnvc90_f32_tl" if mode == "tl" else "samf_cnvc90_f32_rev"
        _MOD_CNVC[key] = mod.get_function(fn_name)
    return _MOD_CNVC[key]


class SamfAnalyticalF32Twin:
    """Drop-in pure-FP32, zero-Wengert-tape generated twin of SamfGfsV17.chain.

    Matches the exact constructor and ``.run(...)`` interface of ``SamfChainTwin``.
    """

    def __init__(self, km: int, ncol: int, *, mode: str = "ad", numerics=None, settings=None,
                 tracers=None, tile: int = 16384, held_massflux: bool = False, fmad: bool = False,
                 vcap: int = 16384, icap: int = 1024, bcap: int = 512):
        import cupy as cp
        from woof.core import samf_ccpp as S

        if mode not in ("primal", "tl", "ad"):
            raise ValueError(f"mode {mode!r}: primal, tl, or ad")
        self.man = check_f32_pins()
        self.km, self.ncol, self.mode = int(km), int(ncol), mode
        self.numerics = "fast"
        self.held_massflux = bool(held_massflux)
        self.s = settings or S.SamfSettings()
        if self.s.progomega:
            raise NotImplementedError("progomega is not in the forward port; GFS v17 runs it off")
        self.tr = tracers or S.GFSV17_TEMPO
        self.nt = min(self.ncol, int(tile))
        self.fwd = S.SamfGfsV17(self.km, 1, numerics="fast", settings=self.s, tracers=self.tr)
        self.kern_a, self.kern_b = _chain_module(mode, held_massflux=self.held_massflux, fmad=fmad)
        self.env = dict(km=self.km, nn=self.tr.nn, ntrac=self.tr.ntrac, im=1,
                        ntr=len(self.tr.transported), ntc=0)
        self.active = [a["name"] for a in self.man["active"]]
        self.words = np.array([ST._words(a["words"], self.env) for a in self.man["active"]], dtype=np.int32)
        self.d_words = cp.asarray(self.words)
        rs = 16 if mode == "tl" else 8
        # Disjoint workspaces for deep and shallow eliminate any inter-warp workspace aliasing
        ws_d = self._ws(self.man["deep_locals"], rs)
        ws_s = self._ws(self.man["shal_locals"], rs)
        self.ws_d = cp.empty(ws_d, cp.uint8)
        self.ws_s = cp.empty(ws_s, cp.uint8)
        if mode in ("tl", "ad"):
            self.arena = cp.empty(int(self.words.sum()) * self.nt * rs + 256, cp.uint8)
            self.iarena = cp.empty(len(self.man["ints"]) * self.nt * 4 + 256, cp.uint8)
        else:
            self.arena = self.iarena = None
        if mode == "ad":
            self.arena_b = cp.empty(int(self.words.sum()) * self.nt * 8 + 256, cp.uint8)
            self.ws_d_b = cp.empty(ws_d, cp.uint8)
            self.ws_s_b = cp.empty(ws_s, cp.uint8)
        else:
            self.arena_b = self.ws_d_b = self.ws_s_b = None
        self.fpvs = cp.asarray(np.ascontiguousarray(S.fpvs_table(), dtype=np.float64)).view(cp.uint64)
        self.trmap = cp.asarray(np.array(self.tr.transported, dtype=np.int32))
        self.cls_buf = cp.empty(self.ncol, cp.uint8) if mode == "ad" else None
        self.vcap = int(vcap)
        self.icap = int(icap)
        self.bcap = int(bcap)
        if mode == "ad":
            self.vstack = cp.empty((self.vcap, self.nt), dtype=cp.uint64)
            self.istack = cp.empty((self.icap, self.nt), dtype=cp.int32)
            self.bstack = cp.empty((self.bcap, self.nt), dtype=cp.uint32)
            self.overflow = cp.zeros(1, dtype=cp.int32)
            self.peaks = cp.zeros(3, dtype=cp.uint32)
        self._scal_cache: dict = {}
        self.stats: dict = {}

    def _ws(self, locs, rs: int) -> int:
        tot = 0
        for ls in locs.values():
            for L in ls:
                cnt = 1
                for lo, hi in L["dims"]:
                    cnt *= ST._words(hi.replace("/", "//"), self.env) - ST._words(lo, self.env) + 1
                b = max(cnt, 0) * self.nt * (rs if L["ctype"] == "double" else 4)
                tot += (b + 255) & ~255
        return ((tot + 256) + 255) & ~255

    def _scal(self, deep: bool, delt: float, first: bool, restart: bool):
        key = (deep, float(delt), bool(first), bool(restart))
        if key not in self._scal_cache:
            import cupy as cp
            sc = self.fwd._scalars(deep, delt, first, restart)
            o = self.man["deep_scalars" if deep else "shal_scalars"]
            vals = np.array([float(sc[n]) for n in o["double"]] or [0.0], dtype=np.float64)
            hi = vals.astype(np.float32)
            lo = (vals - hi.astype(np.float64)).astype(np.float32)
            d = cp.asarray(np.ascontiguousarray(np.stack([hi, lo], axis=-1)))
            i = cp.asarray(np.array([int(sc[n]) for n in o["int"]] or [0], dtype=np.int32))
            self._scal_cache[key] = (d, i)
        return self._scal_cache[key]

    def run(self, x, dx=None, ybar=None, *, kints, delt, first_time_step=False, restart=False,
            dtf=None, frain=1.0, block: int = 64):
        import cupy as cp
        ncol, km = self.ncol, self.km
        shp = lambda a: (int(self.words[a]), ncol)
        z = lambda a: cp.zeros(shp(a), dtype=cp.float64)

        # Pass NULL (0) for absent x / dx / ybar keys to avoid allocating & zeroing gigabytes of dummy buffers!
        xs = [cp.ascontiguousarray(cp.asarray(x[n], dtype=cp.float64)).reshape(shp(a)) if (n in x and x[n] is not None) else None
              for a, n in enumerate(self.active)]
        ys = [z(a) for a in range(len(self.active))]
        if self.mode == "tl":
            ds = [cp.ascontiguousarray(cp.asarray(dx[n], dtype=cp.float64)).reshape(shp(a)) if (dx and n in dx and dx[n] is not None) else None
                  for a, n in enumerate(self.active)]
            gs = [z(a) for a in range(len(self.active))]
        elif self.mode == "ad":
            ds = [cp.ascontiguousarray(cp.asarray(ybar[n], dtype=cp.float64)).reshape(shp(a)) if (ybar and n in ybar and ybar[n] is not None) else None
                  for a, n in enumerate(self.active)]
            gs = [z(a) for a in range(len(self.active))]
        else:
            ds = [None for _ in range(len(self.active))]
            gs = [None for _ in range(len(self.active))]

        ptr = lambda L: cp.asarray(np.array([a.data.ptr if a is not None else 0 for a in L], np.int64))
        ints_in = [cp.ascontiguousarray(cp.asarray(kints[n], dtype=cp.int32)) if (kints and n in kints and kints[n] is not None) else None
                   for n in self.man["ints"]]
        ints_out = [cp.zeros(ncol, cp.int32) for _ in self.man["ints"]]
        pin = ptr(ints_in)
        pout = ptr(ints_out)
        dsd, dsi = self._scal(True, delt, first_time_step, restart)
        ssd, ssi = self._scal(False, delt, first_time_step, restart)
        tr = self.tr
        dtf_v = np.uint64(np.float64(delt if dtf is None else dtf).view(np.uint64))
        delt_v = np.uint64(np.float64(delt).view(np.uint64))
        frain_v = np.uint64(np.float64(frain).view(np.uint64))

        p_xs, p_ds, p_ys, p_gs = ptr(xs), ptr(ds), ptr(ys), ptr(gs)

        if self.mode == "tl":
            common = (p_xs, p_ds, p_ys, p_gs, self.d_words, pin, pout, dsd, dsi, ssd, ssi,
                      np.int32(km), np.int32(tr.nn), np.int32(tr.ntrac), self.trmap,
                      np.int32(len(tr.transported)), np.int32(tr.ntcw), np.int32(tr.ntiw),
                      np.int32(1 if tr.imp_physics == 8 else 0),
                      delt_v, dtf_v, frain_v, self.fpvs, np.int32(ncol))
            for col0 in range(0, ncol, self.nt):
                n_sub = min(self.nt, ncol - col0)
                self.kern_a(((n_sub + block - 1) // block,), (block,),
                            common + (np.int32(col0), np.int32(self.nt), self.arena, self.iarena, self.ws_d, self.ws_s))
            return ({n: ys[a] for a, n in enumerate(self.active)},
                    {n: gs[a] for a, n in enumerate(self.active)},
                    {n: ints_out[a] for a, n in enumerate(self.man["ints"])})

        # Primal or AD: Pass 1 = direct-on-po primal + classify + instant direct inactive reverse for cls == 0
        do_inact = np.int32(1 if self.mode == "ad" else 0)
        cls_arg = self.cls_buf if self.mode == "ad" else np.uint64(0)
        common_p1 = (p_xs, p_ds, p_ys, p_gs, self.d_words, pin, pout, dsd, dsi, ssd, ssi,
                     np.int32(km), np.int32(tr.nn), np.int32(tr.ntrac), self.trmap,
                     np.int32(len(tr.transported)), np.int32(tr.ntcw), np.int32(tr.ntiw),
                     np.int32(1 if tr.imp_physics == 8 else 0),
                     delt_v, dtf_v, frain_v, self.fpvs, np.int32(ncol))
        for col0 in range(0, ncol, self.nt):
            n_sub = min(self.nt, ncol - col0)
            self.kern_a(((n_sub + block - 1) // block,), (block,),
                        common_p1 + (np.int32(col0), np.int32(self.nt),
                                     self.ws_d, self.ws_s, cls_arg, do_inact))

        if self.mode == "primal":
            return ({n: ys[a] for a, n in enumerate(self.active)},
                    None,
                    {n: ints_out[a] for a, n in enumerate(self.man["ints"])})

        # AD Pass 2: Dense-warp source-to-source reverse on compacted active classes (1=deep, 2=shal, 3=both)
        self.peaks.fill(0)
        cls_counts = {}
        common_p2 = (p_xs, p_ds, p_gs, self.d_words, pin, dsd, dsi, ssd, ssi,
                     np.int32(km), np.int32(tr.nn), np.int32(tr.ntrac), self.trmap,
                     np.int32(len(tr.transported)), np.int32(tr.ntcw), np.int32(tr.ntiw),
                     np.int32(1 if tr.imp_physics == 8 else 0),
                     delt_v, dtf_v, frain_v, self.fpvs, np.int32(ncol))
        for cls_mode in (1, 2, 3):
            idx = cp.nonzero(self.cls_buf == cls_mode)[0].astype(cp.int32)
            n_idx = int(idx.size)
            cls_counts[cls_mode] = n_idx
            if n_idx == 0:
                continue
            blk2 = 1 if cls_mode == 3 else min(block, 32)
            while True:
                self.overflow.fill(0)
                for idx0 in range(0, n_idx, self.nt):
                    n_sub = min(self.nt, n_idx - idx0)
                    self.kern_b(
                        ((n_sub + blk2 - 1) // blk2,), (blk2,),
                        common_p2 + (
                            idx, np.int32(n_idx), np.int32(idx0), np.int32(self.nt), np.int32(cls_mode),
                            self.arena, self.arena_b, self.iarena,
                            self.ws_d, self.ws_s, self.ws_d_b, self.ws_s_b,
                            self.vstack, self.istack, self.bstack,
                            np.uint32(self.vcap), np.uint32(self.icap), np.uint32(self.bcap),
                            self.overflow, self.peaks,
                        ),
                    )
                ov = int(self.overflow.item())
                if ov == 0:
                    break
                if (ov & 8) and not (ov & 7):
                    raise RuntimeError(f"SAMF F32 reverse stack imbalance detected (cls_mode={cls_mode}, ov={ov})")
                if ov & 1:
                    self.vcap *= 2
                    self.vstack = cp.empty((self.vcap, self.nt), dtype=cp.uint64)
                if ov & 2:
                    self.icap *= 2
                    self.istack = cp.empty((self.icap, self.nt), dtype=cp.int32)
                if ov & 4:
                    self.bcap *= 2
                    self.bstack = cp.empty((self.bcap, self.nt), dtype=cp.uint32)

        pk = self.peaks.get()
        self.stats = {
            "cls_counts": cls_counts,
            "vpeak": int(pk[0]),
            "ipeak": int(pk[1]),
            "bpeak": int(pk[2]),
            "stack_bytes_per_col": int(pk[0]) * 8 + int(pk[1]) * 4 + int(pk[2]) * 4,
            "wengert_nodes": 0,
        }
        return ({n: ys[a] for a, n in enumerate(self.active)},
                {n: gs[a] for a, n in enumerate(self.active)},
                {n: ints_out[a] for a, n in enumerate(self.man["ints"])})


class Cnvc90AnalyticalF32Twin:
    """Drop-in pure-FP32, zero-Wengert-tape generated twin of samf_cnvc90."""

    INPUTS = ST.Cnvc90Twin.INPUTS
    OUTPUTS = ST.Cnvc90Twin.OUTPUTS

    def __init__(self, km: int, ncol: int, *, mode: str = "ad", numerics=None, fmad: bool = True):
        if mode not in ("primal", "tl", "ad"):
            raise ValueError(f"mode {mode!r}: primal, tl, or ad")
        self.man = check_f32_pins()
        self.km, self.ncol, self.mode = int(km), int(ncol), mode
        self.numerics = "fast"
        self.kern = _cnvc90_module(mode, fmad=fmad)

    def run(self, x, dx=None, ybar=None, *, kbot, ktop, clstp):
        import cupy as cp
        ncol, km = self.ncol, self.km
        shp = lambda n: (km + 1, ncol) if n == "prsi" else (ncol,)
        z = lambda n: cp.zeros(shp(n), dtype=cp.float64)
        xs = [cp.ascontiguousarray(cp.asarray(x[n], dtype=cp.float64)).reshape(shp(n)) for n in self.INPUTS]
        ys = [z(n) for n in self.OUTPUTS]
        if self.mode == "tl":
            ds = [cp.ascontiguousarray(cp.asarray(dx[n], dtype=cp.float64)).reshape(shp(n)) if (dx and n in dx) else z(n)
                  for n in self.INPUTS]
            gs = [z(n) for n in self.OUTPUTS]
        elif self.mode == "ad":
            ds = [cp.ascontiguousarray(cp.asarray(ybar[n], dtype=cp.float64)).reshape(shp(n)) if (ybar and n in ybar) else z(n)
                  for n in self.OUTPUTS]
            gs = [z(n) for n in self.INPUTS]
        else:
            ds = [z("rn")[:1]]
            gs = [z("rn")[:1]]
        ptr = lambda L: cp.asarray(np.array([a.data.ptr for a in L], np.int64))
        kb = cp.ascontiguousarray(cp.asarray(kbot, dtype=cp.int32)).reshape(ncol)
        kt = cp.ascontiguousarray(cp.asarray(ktop, dtype=cp.int32)).reshape(ncol)
        args = (np.int32(ncol), np.int32(km), np.uint64(np.float64(clstp).view(np.uint64)), ptr(xs), ptr(ds), ptr(ys), ptr(gs), kb, kt)
        if self.mode != "tl":
            args += (np.int32(1 if self.mode == "ad" else 0),)
        block = 128
        self.kern(((ncol + block - 1) // block,), (block,), args)
        y = {n: ys[k] for k, n in enumerate(self.OUTPUTS)}
        if self.mode == "primal":
            return y, None
        if self.mode == "tl":
            return y, {n: gs[k] for k, n in enumerate(self.OUTPUTS)}
        return y, {n: gs[k] for k, n in enumerate(self.INPUTS)}

# SPDX-License-Identifier: Apache-2.0
"""Tangent-linear and adjoint of one TEMPO call as tempo_profile "gfs_v17" makes it (binary64 column).

Experimental, opt-in; nothing in the forecast imports this module.  ``TempoGfsTwin.record`` runs the
active copy of the forward on whole columns in a single slab pass (with automatic fallback on overflow)
and compacts the executed-branch tape via GPU backward-liveness dead-node pruning; ``tl`` and ``adj``
sweep the resulting compact jagged tape.  Passing ``regularized=True`` (or its alias
``held_precip=True``; default False) builds the regularized twin that holds precipitation microphysics
derivatives at the base trajectory while keeping T, qv, and smooth cloud saturation adjustment active.
"""
from __future__ import annotations

import threading
import numpy as np

_TEMPO_DEV_LOCKS: dict[int, threading.RLock] = {}
_TEMPO_LOCKS_GUARD = threading.Lock()


def device_lock(dev_id: int) -> threading.RLock:
    """Per-device reentrant lock serializing CuPy RawModule global `g_ad` writes across ALL TEMPO callers."""
    with _TEMPO_LOCKS_GUARD:
        lk = _TEMPO_DEV_LOCKS.get(dev_id)
        if lk is None:
            lk = threading.RLock()
            _TEMPO_DEV_LOCKS[dev_id] = lk
        return lk


def _sync_stream(cp) -> None:
    if hasattr(cp, "cuda") and hasattr(cp.cuda, "get_current_stream"):
        cp.cuda.get_current_stream().synchronize()

IN_FIELDS = ("t", "p", "w", "dz", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
OUT_FIELDS = ("t", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
OUT_SURFACE = ("rain_precip", "ice_liquid_equiv_precip", "snow_liquid_equiv_precip",
               "graupel_liquid_equiv_precip", "frz_rain_precip", "frozen_fraction")
AD_BLOCK = 32
AD_SWEEP_BLOCK = 32

_TAPE = np.dtype([
    ("tag", "<u8"), ("b_buf", "<u8"), ("p_buf", "<u8"),
    ("tag_off", "<u8"), ("b_off", "<u8"), ("p_off", "<u8"), ("av_off", "<u8"),
    ("order", "<u8"),
    ("br", "<u8"), ("il", "<u8"), ("count", "<u8"),
    ("rbr", "<u8"), ("ril", "<u8"),
    ("T", "<i8"), ("bcap", "<i8"), ("icap", "<i8"),
    ("nin", "<i4"), ("log_br", "<i4"),
    ("slab_ops", "<i4"), ("slab_b", "<i4"), ("slab_p", "<i4"), ("_pad", "<i4"),
])


#: Compute capabilities whose own cubin of the twin is built wrong, and the build the twin takes there instead.
#: THE BREAKAGE THIS PREVENTS (8 Dec 2026, RTX 4090, compute capability 8.9, NVRTC 13.4.92 and 13.5.79): the record
#: kernel built for sm_89 or sm_86 at ptxas -O1 or above stops with cudaErrorIllegalAddress (compute-sanitizer: an
#: invalid __local__ write in adt::cloud_fallspeed, through its pointer to tempo_main_column's own ktop_sedi)
#: when columns that call it and columns that do not share a warp: 16 real 60 km columns fault together while each
#: half of them runs alone.  The same source built for sm_80 (a cubin that runs on 8.6 and 8.9 cards), at ptxas -O0
#: or with -G runs and gives the same words; sm_80 and sm_120 builds are not affected.
SM80_BUILD_CAPABILITIES = ("86", "87", "89")


def twin_build_arch(capability=None):
    """The architecture the TEMPO twin is built for on a card of ``capability`` (e.g. "89"); None for the card's
    own, CuPy's default build."""
    if capability is None:
        import cupy as cp
        capability = str(cp.cuda.Device().compute_capability)
    return "80" if str(capability) in SM80_BUILD_CAPABILITIES else None


def load_twin_module(source: str, options: tuple):
    """The twin's RawModule: CuPy's own build where :func:`twin_build_arch` is None, else an NVRTC cubin for that
    architecture, kept beside CuPy's kernel cache under a digest name."""
    import hashlib
    import os
    from pathlib import Path
    import cupy as cp
    arch = twin_build_arch()
    if arch is None:
        return cp.RawModule(code=source, options=options)
    from cupy.cuda import compiler
    material = "\n".join((source, *options, arch, repr(cp.cuda.nvrtc.getVersion())))
    key = hashlib.sha256(material.encode()).hexdigest()[:32]
    # CuPy's own kernel cache folder, by CuPy's own rule (cupy/cuda/_compiler_cache.py)
    cache = os.environ.get("CUPY_CACHE_DIR") or os.path.expanduser("~/.cupy/kernel_cache")
    path = Path(cache) / f"tempo_gfs_twin_sm{arch}_{key}.cubin"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        cubin, _ = compiler.compile_using_nvrtc(source, options=options, arch=arch)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
        tmp.write_bytes(cubin)
        tmp.replace(path)
    return cp.RawModule(path=str(path))


def gfs_v17_config(limiter=None):
    """The TempoConfig woof.core.tempo.apply builds under tempo_profile "gfs_v17" (refl10cm off: GFS lradar F)."""
    from woof.core.tempo_profile import GFS_V17_SEMI_FLAG
    from woof.core.tempo_runtime import TempoConfig
    return TempoConfig(refl10cm=False, aerosolaware=False, hailaware=False, hailhyperaware=False,
                       cloud_condensation=True, rain_snow_limiter=limiter, semi_sedi=GFS_V17_SEMI_FLAG,
                       semi_sedi_decfl=0)


def ctx_for(rt, cfg, dt: float, first_call: bool = False) -> np.ndarray:
    """TempoCtx bytes as TempoRuntime.step fills them."""
    from woof.core import tempo_runtime as tr
    ctx = np.zeros(1, dtype=rt.ctx_dtype)
    ctx["global_dt"] = dt
    ctx["global_inverse_dt"] = 1.0 / dt
    ctx["aerosolaware_flag"] = int(cfg.aerosolaware)
    ctx["hailaware_flag"] = int(cfg.hailaware)
    ctx["semi_sedi_flag"] = int(cfg.semi_sedi)
    ctx["semi_sedi_decfl"] = int(cfg.semi_sedi_decfl)
    ctx["refl10cm_from_melting_flag"] = int(cfg.refl10cm_from_melting)
    ctx["cloud_condensation_flag"] = int(cfg.cloud_condensation)
    ctx["refl10cm_flag"] = int(cfg.refl10cm)
    ctx["re_cloud_flag"] = int(cfg.re_cloud)
    ctx["re_ice_flag"] = int(cfg.re_ice)
    ctx["re_snow_flag"] = int(cfg.re_snow)
    ctx["max_hail_diameter_flag"] = int(cfg.max_hail_diameter)
    ctx["first_call_main"] = int(first_call)
    host = rt.host_constants
    ctx["rain_snow_closed_flag"] = tr.closed_flag(tr.rain_snow_limiter(cfg.rain_snow_limiter, host), host)
    ctx["hailhyperaware_flag"] = int(cfg.hailaware and cfg.hailhyperaware)
    ctx["diagnostic_aerosols_flag"] = 0
    return ctx


class TempoGfsTwin:
    """Compiled twin module plus the forward's blob (a binary64 TempoRuntime of the gfs_v17 profile).

    ``regularized`` / ``held_precip`` (default False): opt-in named switch for the regularized
    held-precipitation tangent-linear and adjoint.
    """

    def __init__(self, rt, nz_max: int, *, regularized: bool = False, held_precip: bool = False):
        import cupy as cp
        from woof.ad.tempo_gfs.generate import generate
        if rt.tiled or rt.mixed:
            raise ValueError("the TEMPO twin is of the binary64 column: build the runtime in strict numerics "
                             "(GPUWM_WRF_EXACT=1); the binary32 column has its own source (tempo_fast)")
        self.rt = rt
        self.regularized = bool(regularized or held_precip)
        self.held_precip = self.regularized
        self.source, self.manifest = generate(regularized=self.regularized)
        opts = ("-std=c++17", f"-DTEMPO_NZ_MAX={int(nz_max)}", "-DTEMPO_GEN=325", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1",
                f"-DAD_BLOCK={AD_BLOCK}")
        self.module = load_twin_module(self.source, opts)
        sizes = cp.zeros(4, dtype=cp.uint64)
        self.module.get_function("tempo_gfs_ad_sizes")((1,), (1,), (sizes,))
        self.work_bytes, self.col_bytes, tape_bytes, self.nz_max = (int(x) for x in sizes.get())
        if tape_bytes != _TAPE.itemsize:
            raise RuntimeError(f"AdTape {tape_bytes} bytes != host {_TAPE.itemsize}")
        self._g = self.module.get_global("g_ad")
        self._kern_record = self.module.get_function("tempo_gfs_ad_record")
        self._kern_radii = self.module.get_function("tempo_gfs_ad_radii_record")
        self._kern_prune_mark = self.module.get_function("tempo_gfs_ad_prune_mark")
        self._kern_prune_compact = self.module.get_function("tempo_gfs_ad_prune_compact")
        self._kern_tl = self.module.get_function("tempo_gfs_ad_tl")
        self._kern_adj = self.module.get_function("tempo_gfs_ad_adj")
        self._kern_tl_dd = self.module.get_function("tempo_gfs_ad_tl_dd")
        self._kern_adj_dd = self.module.get_function("tempo_gfs_ad_adj_dd")
        self._states = None
        self._work = None
        self._scratch_av = None
        self._scratch_dd_h = None
        self._scratch_dd_l = None
        self._live_buf = None
        self._remap_buf = None
        self._slab_tag = None
        self._slab_b = None
        self._slab_p = None
        self._slab_ops = 0
        self._slab_nb = 0
        self._slab_np = 0

    def _ensure_work(self, n: int):
        import cupy as cp
        need_st = n * self.col_bytes // 8 + 1
        need_wk = n * self.work_bytes // 8 + 1
        if self._states is None or self._states.size < need_st:
            self._states = cp.empty(need_st, dtype=cp.float64)
        if self._work is None or self._work.size < need_wk:
            self._work = cp.empty(need_wk, dtype=cp.float64)
        st = self._states[:need_st]
        wk = self._work[:need_wk]
        st.fill(0)
        wk.fill(0)
        return st, wk

    def _ensure_slab(self, n: int, ops: int, nb: int, np_: int):
        import cupy as cp
        if (self._slab_tag is None or n * ops > self._slab_tag.size
                or n * nb > self._slab_b.size or n * np_ > self._slab_p.size):
            self._slab_tag = cp.empty(max(n * ops, 1), dtype=cp.uint32)
            self._slab_b = cp.empty(max(n * nb, 1), dtype=cp.uint32)
            self._slab_p = cp.empty(max(n * np_, 1), dtype=cp.float64)
        self._slab_ops = ops
        self._slab_nb = nb
        self._slab_np = np_
        return self._slab_tag, self._slab_b, self._slab_p

    def _ensure_prune_bufs(self, total_av: int):
        import cupy as cp
        need = max(int(total_av), 1)
        if self._live_buf is None or self._live_buf.size < need:
            self._live_buf = cp.empty(need, dtype=cp.uint8)
            self._remap_buf = cp.empty(need, dtype=cp.int32)
        return self._live_buf[:need], self._remap_buf[:need]

    def _ensure_av(self, total_av: int):
        import cupy as cp
        need = max(int(total_av), 1)
        if self._scratch_av is None or self._scratch_av.size < need:
            self._scratch_av = cp.empty(need, dtype=cp.float64)
        return self._scratch_av[:need]

    def _ensure_dd(self, total_av: int):
        import cupy as cp
        need = max(int(total_av), 1)
        if self._scratch_dd_h is None or self._scratch_dd_h.size < need:
            self._scratch_dd_h = cp.empty(need, dtype=cp.float64)
            self._scratch_dd_l = cp.empty(need, dtype=cp.float64)
        return self._scratch_dd_h[:need], self._scratch_dd_l[:need]

    def _set_tape(self, **kw):
        rec = np.zeros(1, dtype=_TAPE)
        for k, v in kw.items():
            rec[k] = v
        self._g.copy_from_host(rec.ctypes.data, _TAPE.itemsize)

    def _prune_compact(self, n: int, nin: int, nout: int, oidx, raw_cnt,
                       raw_tag, raw_b, raw_p, raw_tag_off, raw_b_off, raw_p_off,
                       slab_ops: int, slab_b: int, slab_p: int):
        import cupy as cp
        N_raw = raw_cnt[:, 0].astype(cp.int64)
        raw_ops = cp.maximum(N_raw - (nin + 1), 0)
        raw_av_off = cp.empty(n + 1, dtype=cp.int64); raw_av_off[0] = 0; cp.cumsum(N_raw, out=raw_av_off[1:])
        tot_raw_av = int(raw_av_off[n].item())
        live, remap = self._ensure_prune_bufs(tot_raw_av)
        raw_order = cp.argsort(-raw_ops).astype(cp.int32)
        new_cnt = cp.empty((n, 6), dtype=cp.int32)
        self._set_tape(order=raw_order.data.ptr, T=n, nin=nin)
        grid = ((n + AD_SWEEP_BLOCK - 1) // AD_SWEEP_BLOCK,)
        self._kern_prune_mark(grid, (AD_SWEEP_BLOCK,), (
            np.int32(n), np.int32(nin), np.int32(nout),
            raw_tag, raw_b,
            raw_tag_off if raw_tag_off is not None else np.uint64(0),
            raw_b_off if raw_b_off is not None else np.uint64(0),
            np.int32(slab_ops), np.int32(slab_b),
            raw_av_off, raw_cnt, oidx, live, new_cnt))
        N_live = new_cnt[:, 0].astype(cp.int64)
        n_ops_live = cp.maximum(N_live - (nin + 1), 0)
        n_b_live = new_cnt[:, 4].astype(cp.int64)
        n_p_live = new_cnt[:, 5].astype(cp.int64)
        c_tag_off = cp.empty(n + 1, dtype=cp.int64); c_tag_off[0] = 0; cp.cumsum(n_ops_live, out=c_tag_off[1:])
        c_b_off = cp.empty(n + 1, dtype=cp.int64); c_b_off[0] = 0; cp.cumsum(n_b_live, out=c_b_off[1:])
        c_p_off = cp.empty(n + 1, dtype=cp.int64); c_p_off[0] = 0; cp.cumsum(n_p_live, out=c_p_off[1:])
        c_av_off = cp.empty(n + 1, dtype=cp.int64); c_av_off[0] = 0; cp.cumsum(N_live, out=c_av_off[1:])
        tot_ops = int(c_tag_off[n].item())
        tot_b = int(c_b_off[n].item())
        tot_p = int(c_p_off[n].item())
        tot_av = int(c_av_off[n].item())
        c_tag = cp.empty(max(tot_ops, 1), dtype=cp.uint32)
        c_b = cp.empty(max(tot_b, 1), dtype=cp.uint32)
        c_p = cp.empty(max(tot_p, 1), dtype=cp.float64)
        if tot_ops > 0:
            self._kern_prune_compact(grid, (AD_SWEEP_BLOCK,), (
                np.int32(n), np.int32(nin), np.int32(nout),
                raw_tag, raw_b, raw_p,
                raw_tag_off if raw_tag_off is not None else np.uint64(0),
                raw_b_off if raw_b_off is not None else np.uint64(0),
                raw_p_off if raw_p_off is not None else np.uint64(0),
                np.int32(slab_ops), np.int32(slab_b), np.int32(slab_p),
                raw_av_off, raw_cnt, live, remap,
                c_tag, c_b, c_p, c_tag_off, c_b_off, c_p_off, oidx))
        order = cp.argsort(-n_ops_live).astype(cp.int32)
        return new_cnt, c_tag, c_b, c_p, c_tag_off, c_b_off, c_p_off, c_av_off, order, tot_av

    def record_radii(self, fields: dict, land, cols, **kw):
        """Record GFS v17's TEMPO radii for radiation (tempo_runtime's kernel tempo_gfs_radii) on one tile:
        the same input slots as :meth:`record` (``fields`` needs t, p, qv, qc, qi, qs, ni; the other slots are
        read as given and carry no derivative), ``land`` a float32 (ncol_total,) mask (1 where GFS's
        nint(slmsk) is 1).  Outputs (3 x nz): cloud, ice and snow radii in microns, by level.  The forward
        runs with dt = 1, as the radiation's call does."""
        import cupy as cp
        ctx = np.zeros(1, dtype=self.rt.ctx_dtype)
        ctx["global_dt"] = 1.0
        ctx["global_inverse_dt"] = 1.0
        return self.record(fields, ctx, cols, _radii_land=cp.ascontiguousarray(land, dtype=cp.float32), **kw)

    def _launch_record(self, grid, ctx, nz, ncol_total, ptrs, cols, n, states, work, yout, oidx, xp_arg, land):
        if land is None:
            self._kern_record(grid, (AD_BLOCK,), (
                self.rt.blob, ctx, np.int32(nz), np.int32(ncol_total), ptrs, cols, np.int32(n),
                states, work, yout, oidx, xp_arg))
        else:
            self._kern_radii(grid, (AD_BLOCK,), (
                self.rt.blob, ctx, np.int32(nz), np.int32(ncol_total), ptrs, land, cols, np.int32(n),
                states, work, yout, oidx, xp_arg))

    def record(self, fields: dict, ctx: np.ndarray, cols, *, xpert=None, replay=None, keep=True,
               log_branches: bool = False, prune: bool = True, _radii_land=None):
        """Record one tile of columns.  fields: name -> (nz, ncol_total) float64 cupy arrays."""
        import cupy as cp
        dev_id = int(cp.cuda.Device().id) if hasattr(cp, "cuda") else 0
        with device_lock(dev_id):
            try:
                return self._record_locked(
                    fields, ctx, cols, xpert=xpert, replay=replay, keep=keep,
                    log_branches=log_branches, prune=prune, _radii_land=_radii_land,
                )
            finally:
                _sync_stream(cp)

    def _record_locked(self, fields: dict, ctx: np.ndarray, cols, *, xpert=None, replay=None, keep=True,
                       log_branches: bool = False, prune: bool = True, _radii_land=None):
        import cupy as cp
        nz = fields["t"].shape[0]
        ncol_total = fields["t"].shape[1]
        cols = cp.asarray(cols, dtype=cp.int32)
        n = int(cols.size)
        ptrs = cp.asarray(np.array([fields[k].data.ptr for k in IN_FIELDS], dtype=np.uint64))
        nin = len(IN_FIELDS) * nz
        nout = 3 * nz if _radii_land is not None else len(OUT_FIELDS) * nz + len(OUT_SURFACE)
        yout = cp.empty((nout, n), dtype=cp.float64)
        oidx = cp.empty((nout, n), dtype=cp.int32)
        counts = cp.zeros((n, 6), dtype=cp.int32)
        grid = ((n + AD_BLOCK - 1) // AD_BLOCK,)
        xp_arg = xpert if xpert is not None else np.uint64(0)
        want_br = bool(log_branches or (replay is not None))

        if keep and not want_br and prune:
            if self._slab_ops == 0:
                if self.regularized:
                    ops0, nb0, np0 = 20480, 10240, 24576
                else:
                    ops0, nb0, np0 = 148000, 82000, 175000
            else:
                ops0, nb0, np0 = self._slab_ops, self._slab_nb, self._slab_np
            est_bytes = n * (ops0 * 4 + nb0 * 4 + np0 * 8)
            if est_bytes <= 12 * (1024 ** 3):
                raw_tag, raw_b, raw_p = self._ensure_slab(n, ops0, nb0, np0)
                states, work = self._ensure_work(n)
                self._set_tape(
                    tag=raw_tag.data.ptr, b_buf=raw_b.data.ptr, p_buf=raw_p.data.ptr,
                    count=counts.data.ptr, T=n, nin=nin, log_br=0,
                    slab_ops=ops0, slab_b=nb0, slab_p=np0,
                )
                self._launch_record(grid, ctx, nz, ncol_total, ptrs, cols, n, states, work, yout, oidx, xp_arg,
                                    _radii_land)
                ovf_any = int(counts[:, 3].max().item()) if n > 0 else 0
                if ovf_any == 0:
                    (new_cnt, tag, b_buf, p_buf, tag_off, b_off, p_off, av_off, order, tot_av
                     ) = self._prune_compact(n, nin, nout, oidx, counts, raw_tag, raw_b, raw_p,
                                             None, None, None, ops0, nb0, np0)
                    cnt = new_cnt.get()
                    cap = int(cnt[:, 0].max()) if n > 0 else 0
                    n_ops_h = np.maximum(cnt[:, 0].astype(np.int64) - (nin + 1), 0)
                    tape_bytes_col = n_ops_h * 4 + cnt[:, 4].astype(np.int64) * 4 + cnt[:, 5].astype(np.int64) * 8
                    total_bytes = (tag.nbytes + b_buf.nbytes + p_buf.nbytes
                                   + tag_off.nbytes + b_off.nbytes + p_off.nbytes + av_off.nbytes)
                    return {
                        "yout": yout, "oidx": oidx, "counts": cnt, "cap": cap, "bcap": 0, "icap": 0,
                        "tag": tag, "b_buf": b_buf, "p_buf": p_buf,
                        "tag_off": tag_off, "b_off": b_off, "p_off": p_off, "av_off": av_off, "order": order,
                        "br": None, "il": None, "n": n, "nin": nin, "nout": nout, "count_dev": new_cnt,
                        "total_av": tot_av, "tape_bytes_per_col": tape_bytes_col,
                        "total_tape_bytes": int(total_bytes), "log_branches": False,
                        "regularized": self.regularized,
                    }
                max_ops = int(cp.maximum(counts[:, 0] - (nin + 1), 0).max().item())
                max_b = int(counts[:, 4].max().item())
                max_p = int(counts[:, 5].max().item())
                self._slab_ops = max(ops0, int(max_ops * 1.15) + 1024)
                self._slab_nb = max(nb0, int(max_b * 1.15) + 1024)
                self._slab_np = max(np0, int(max_p * 1.15) + 1024)
                N_dev = counts[:, 0].astype(cp.int64)
                n_ops_dev = cp.maximum(N_dev - (nin + 1), 0)
                n_b_dev = counts[:, 4].astype(cp.int64)
                n_p_dev = counts[:, 5].astype(cp.int64)
                bcap = 0; icap = 0
                have_pass1 = True
            else:
                have_pass1 = False
        else:
            have_pass1 = False

        if not have_pass1:
            if replay is None:
                states, work = self._ensure_work(n)
                self._set_tape(count=counts.data.ptr, T=n, nin=nin, log_br=int(want_br))
                self._launch_record(grid, ctx, nz, ncol_total, ptrs, cols, n, states, work, yout, oidx, xp_arg,
                                    _radii_land)
                N_dev = counts[:, 0].astype(cp.int64)
                n_ops_dev = cp.maximum(N_dev - (nin + 1), 0)
                n_b_dev = counts[:, 4].astype(cp.int64)
                n_p_dev = counts[:, 5].astype(cp.int64)
                bcap = int(counts[:, 1].max().item()) if (want_br and n > 0) else 0
                icap = int(counts[:, 2].max().item()) if (want_br and n > 0) else 0
            else:
                states, work = self._ensure_work(n)
                bcap, icap = int(replay["bcap"]), int(replay["icap"])
                br_tmp = cp.zeros(((bcap + 31) // 32 + 1, n), dtype=cp.uint32)
                il_tmp = cp.zeros((icap + 1, n), dtype=cp.int32)
                self._set_tape(count=counts.data.ptr, br=br_tmp.data.ptr, il=il_tmp.data.ptr,
                               rbr=replay["br"].data.ptr, ril=replay["il"].data.ptr,
                               T=n, bcap=bcap + 32, icap=icap + 1, nin=nin, log_br=1)
                self._launch_record(grid, ctx, nz, ncol_total, ptrs, cols, n, states, work, yout, oidx, xp_arg,
                                    _radii_land)
                if not keep:
                    cnt = counts.get()
                    return {"yout": yout, "oidx": oidx, "counts": cnt, "cap": int(cnt[:, 0].max()),
                            "bcap": bcap, "icap": icap, "br": br_tmp, "il": il_tmp}
                N_dev = counts[:, 0].astype(cp.int64)
                n_ops_dev = cp.maximum(N_dev - (nin + 1), 0)
                n_b_dev = counts[:, 4].astype(cp.int64)
                n_p_dev = counts[:, 5].astype(cp.int64)

        if not keep:
            cnt = counts.get()
            return {"yout": yout, "oidx": oidx, "counts": cnt, "cap": int(cnt[:, 0].max()),
                    "bcap": bcap, "icap": icap}

        tag_off = cp.empty(n + 1, dtype=cp.int64); tag_off[0] = 0; cp.cumsum(n_ops_dev, out=tag_off[1:])
        b_off = cp.empty(n + 1, dtype=cp.int64); b_off[0] = 0; cp.cumsum(n_b_dev, out=b_off[1:])
        p_off = cp.empty(n + 1, dtype=cp.int64); p_off[0] = 0; cp.cumsum(n_p_dev, out=p_off[1:])
        av_off = cp.empty(n + 1, dtype=cp.int64); av_off[0] = 0; cp.cumsum(N_dev, out=av_off[1:])
        tot_ops = int(tag_off[n].item())
        tot_b = int(b_off[n].item())
        tot_p = int(p_off[n].item())
        tot_av = int(av_off[n].item())
        order = cp.argsort(-n_ops_dev).astype(cp.int32)
        tag = cp.empty(max(tot_ops, 1), dtype=cp.uint32)
        b_buf = cp.empty(max(tot_b, 1), dtype=cp.uint32)
        p_buf = cp.empty(max(tot_p, 1), dtype=cp.float64)
        br = cp.zeros(((bcap + 31) // 32 + 1, n), dtype=cp.uint32) if want_br else None
        il = cp.zeros((icap + 1, n), dtype=cp.int32) if want_br else None

        if tot_ops > 0 or want_br:
            states, work = self._ensure_work(n)
            counts.fill(0)
            self._set_tape(
                tag=tag.data.ptr, b_buf=b_buf.data.ptr, p_buf=p_buf.data.ptr,
                tag_off=tag_off.data.ptr, b_off=b_off.data.ptr, p_off=p_off.data.ptr, av_off=av_off.data.ptr,
                order=order.data.ptr,
                br=br.data.ptr if br is not None else 0,
                il=il.data.ptr if il is not None else 0,
                count=counts.data.ptr,
                rbr=replay["br"].data.ptr if replay is not None else 0,
                ril=replay["il"].data.ptr if replay is not None else 0,
                T=n, bcap=(bcap + 32) if want_br else 0, icap=(icap + 1) if want_br else 0,
                nin=nin, log_br=int(want_br),
            )
            self._launch_record(grid, ctx, nz, ncol_total, ptrs, cols, n, states, work, yout, oidx, xp_arg,
                                _radii_land)

        if prune and tot_ops > 0:
            (counts, tag, b_buf, p_buf, tag_off, b_off, p_off, av_off, order, tot_av
             ) = self._prune_compact(n, nin, nout, oidx, counts, tag, b_buf, p_buf,
                                     tag_off, b_off, p_off, 0, 0, 0)

        cnt = counts.get()
        if (cnt[:, 3] != 0).any():
            raise RuntimeError(f"tape overflow in {(cnt[:, 3] != 0).sum()} columns")
        cap = int(cnt[:, 0].max()) if n > 0 else 0
        n_ops_h = np.maximum(cnt[:, 0].astype(np.int64) - (nin + 1), 0)
        tape_bytes_col = n_ops_h * 4 + cnt[:, 4].astype(np.int64) * 4 + cnt[:, 5].astype(np.int64) * 8
        if want_br:
            tape_bytes_col = tape_bytes_col + ((cnt[:, 1].astype(np.int64) + 31) // 32) * 4 + cnt[:, 2].astype(np.int64) * 4
        total_bytes = (tag.nbytes + b_buf.nbytes + p_buf.nbytes
                       + tag_off.nbytes + b_off.nbytes + p_off.nbytes + av_off.nbytes
                       + (br.nbytes + il.nbytes if want_br else 0))
        return {
            "yout": yout, "oidx": oidx, "counts": cnt, "cap": cap, "bcap": bcap, "icap": icap,
            "tag": tag, "b_buf": b_buf, "p_buf": p_buf,
            "tag_off": tag_off, "b_off": b_off, "p_off": p_off, "av_off": av_off, "order": order,
            "br": br, "il": il, "n": n, "nin": nin, "nout": nout, "count_dev": counts,
            "total_av": tot_av, "tape_bytes_per_col": tape_bytes_col, "total_tape_bytes": int(total_bytes),
            "log_branches": want_br, "regularized": self.regularized,
        }

    def _bind(self, rec):
        self._set_tape(
            tag=rec["tag"].data.ptr, b_buf=rec["b_buf"].data.ptr, p_buf=rec["p_buf"].data.ptr,
            tag_off=rec["tag_off"].data.ptr, b_off=rec["b_off"].data.ptr, p_off=rec["p_off"].data.ptr,
            av_off=rec["av_off"].data.ptr, order=rec["order"].data.ptr,
            br=rec["br"].data.ptr if rec["br"] is not None else 0,
            il=rec["il"].data.ptr if rec["il"] is not None else 0,
            count=rec["count_dev"].data.ptr,
            T=rec["n"],
            bcap=(rec["bcap"] + 32) if rec["log_branches"] else 0,
            icap=(rec["icap"] + 1) if rec["log_branches"] else 0,
            nin=rec["nin"], log_br=int(rec["log_branches"]),
        )

    def tl(self, rec, xdot, scratch=False, compensated=True):
        """The tangent of one recorded call.  Compensated (double-double) sums by default: in deep convection the
        tape's internal terms run to 1e9 times its outputs, and a plain binary64 sweep there lost up to 6.7e-8 of a
        column's largest value and broke the transpose test (1.6e-8 of the summed terms against the house bar of
        1e-12, 14 of 1,120 real 60 km columns).  ``compensated=False`` (or ``scratch=True``, which hands back the
        node values) runs the plain binary64 sweep."""
        import cupy as cp
        if compensated and not scratch:
            return self.tl_dd(rec, xdot)
        dev_id = int(cp.cuda.Device().id) if hasattr(cp, "cuda") else 0
        with device_lock(dev_id):
            try:
                self._bind(rec)
                n = rec["n"]
                tv = cp.empty(max(rec["total_av"], 1), dtype=cp.float64) if scratch else self._ensure_av(rec["total_av"])
                ydot = cp.empty((rec["nout"], n), dtype=cp.float64)
                self._kern_tl(((n + AD_SWEEP_BLOCK - 1) // AD_SWEEP_BLOCK,), (AD_SWEEP_BLOCK,), (
                    np.int32(n), np.int32(rec["nin"]), np.int32(rec["nout"]), cp.ascontiguousarray(xdot), tv,
                    rec["oidx"], ydot))
                return (ydot, tv) if scratch else ydot
            finally:
                _sync_stream(cp)

    def adj(self, rec, ybar, scratch=False, compensated=True):
        """The adjoint of one recorded call; compensated sums by default, as :meth:`tl`."""
        import cupy as cp
        if compensated and not scratch:
            return self.adj_dd(rec, ybar)
        dev_id = int(cp.cuda.Device().id) if hasattr(cp, "cuda") else 0
        with device_lock(dev_id):
            try:
                self._bind(rec)
                n = rec["n"]
                av = cp.empty(max(rec["total_av"], 1), dtype=cp.float64) if scratch else self._ensure_av(rec["total_av"])
                xbar = cp.empty((rec["nin"], n), dtype=cp.float64)
                self._kern_adj(((n + AD_SWEEP_BLOCK - 1) // AD_SWEEP_BLOCK,), (AD_SWEEP_BLOCK,), (
                    np.int32(n), np.int32(rec["nin"]), np.int32(rec["nout"]), cp.ascontiguousarray(ybar), av,
                    rec["oidx"], xbar))
                return (xbar, av) if scratch else xbar
            finally:
                _sync_stream(cp)

    def tl_dd(self, rec, xdot):
        """Tangent with compensated (double-double) sums."""
        import cupy as cp
        dev_id = int(cp.cuda.Device().id) if hasattr(cp, "cuda") else 0
        with device_lock(dev_id):
            try:
                self._bind(rec)
                n = rec["n"]
                th, tl_ = self._ensure_dd(rec["total_av"])
                ydot = cp.empty((rec["nout"], n), dtype=cp.float64)
                self._kern_tl_dd(((n + AD_SWEEP_BLOCK - 1) // AD_SWEEP_BLOCK,), (AD_SWEEP_BLOCK,), (
                    np.int32(n), np.int32(rec["nin"]), np.int32(rec["nout"]), cp.ascontiguousarray(xdot), th, tl_,
                    rec["oidx"], ydot))
                return ydot
            finally:
                _sync_stream(cp)

    def adj_dd(self, rec, ybar):
        """Adjoint with compensated (double-double) sums."""
        import cupy as cp
        dev_id = int(cp.cuda.Device().id) if hasattr(cp, "cuda") else 0
        with device_lock(dev_id):
            try:
                self._bind(rec)
                n = rec["n"]
                ah, al = self._ensure_dd(rec["total_av"])
                xbar = cp.empty((rec["nin"], n), dtype=cp.float64)
                self._kern_adj_dd(((n + AD_SWEEP_BLOCK - 1) // AD_SWEEP_BLOCK,), (AD_SWEEP_BLOCK,), (
                    np.int32(n), np.int32(rec["nin"]), np.int32(rec["nout"]), cp.ascontiguousarray(ybar), ah, al,
                    rec["oidx"], xbar))
                return xbar
            finally:
                _sync_stream(cp)


ANALYTICAL_AD_ENV = "WOOF_GFS_V17_ANALYTICAL_AD"
_TWIN_CHOICE_SAID: set = set()


def analytical_ad_on(env=None) -> bool:
    """True when WOOF_GFS_V17_ANALYTICAL_AD asks for the binary32 analytical derivative twins."""
    import os
    env = os.environ if env is None else env
    return str(env.get(ANALYTICAL_AD_ENV, "0")).strip().lower() in ("1", "true", "yes", "on")


def twin_choice(policy, env=None) -> str:
    """Which TEMPO column twin a gfs_v17 derivative builds, as the stabilisation policy decides:

    * ``"regularized"``: the policy holds precipitation (``tempo_held_precip``; WOOF_AD_STABILIZE=1 sets it unless
      WOOF_AD_STAB_TEMPO_HELD_PRECIP=0).  Only the generated binary64 twin has the held form, so it is taken with or
      without WOOF_GFS_V17_ANALYTICAL_AD.  THE BREAKAGE THIS PREVENTS: up to 3.0.13 that switch built the
      unregularized analytical twin whatever the policy said.  On the whole 60 km globe (x1.163842, 55 levels, GFS
      2026-12-08 00Z, 360 s phase twos, J = the summed final theta) the rain adjoint went from 3.3e3 into one reverse
      call to 3.0e9 out of it at 2 steps and reached 2.0e21 at 30 steps, where the gradient's projection read
      -5.3e14 against centred differences of 2.2e3.
    * ``"analytical"``: WOOF_GFS_V17_ANALYTICAL_AD=1 and no held precipitation (the binary32 analytical twin).
    * ``"exact"``: otherwise (the generated binary64 twin, unregularized).
    """
    held = bool(policy is not None and getattr(policy, "tempo_held_precip", False))
    if held:
        return "regularized"
    return "analytical" if analytical_ad_on(env) else "exact"


def build_twin(rt, nz: int, policy, *, env=None, log=print):
    """The TEMPO column twin of :func:`twin_choice`, built on ``rt``; returns ``(twin, choice)``.

    When WOOF_GFS_V17_ANALYTICAL_AD=1 is set and the policy's held precipitation takes the binary64 twin instead,
    one line says so (once per process).  The held twin is of the binary64 column, so a binary32 or mixed runtime is
    refused with that reason and the two ways on, instead of a derivative that drops the policy."""
    choice = twin_choice(policy, env)
    if choice == "analytical":
        from woof.ad.gfs_v17.analytical.tempo325_ad_fast import Tempo325AnalyticalF32Twin
        return Tempo325AnalyticalF32Twin(rt, nz), choice
    if choice == "regularized" and analytical_ad_on(env):
        if getattr(rt, "tiled", False) or getattr(rt, "mixed", False):
            raise ValueError(
                f"TEMPO derivative: {ANALYTICAL_AD_ENV}=1 with the stabilisation policy's held precipitation "
                "(WOOF_AD_STABILIZE=1): the held form exists only in the binary64 twin, and this runtime is the "
                "binary32 or mixed column. Run strict numerics (GPUWM_WRF_EXACT=1), or set "
                "WOOF_AD_STAB_TEMPO_HELD_PRECIP=0 to take the analytical twin without held precipitation")
        if "regularized-over-analytical" not in _TWIN_CHOICE_SAID:
            _TWIN_CHOICE_SAID.add("regularized-over-analytical")
            if log is not None:
                log(f"TEMPO derivative: the regularized binary64 twin (the stabilisation policy holds precipitation); "
                    f"{ANALYTICAL_AD_ENV}=1 applies to the other physics twins, the binary32 analytical TEMPO twin has "
                    "no held form. WOOF_AD_STAB_TEMPO_HELD_PRECIP=0 takes it unregularized")
    return TempoGfsTwin(rt, nz, regularized=(choice == "regularized")), choice

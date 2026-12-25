# SPDX-License-Identifier: Apache-2.0
"""Pure-FP32, 1-global-launch wrapper for the generator-emitted GFS v17 drag twins (ugwpv1_gsldrag_tl/ad.cu)."""
from __future__ import annotations

from functools import lru_cache
import numpy as np

from woof.ad.gfsv17_drag_photochem import _launch as L_
from woof.ad.gfsv17_drag_photochem.drag import (
    ACTIVE, ACTIVE_IFACE, ACTIVE_MASS, ACTIVE_SURF, OUT_MASS, OUTPUTS, STEM,
    _NGW_IN, _NGW_OUT, _PSL_IN, _PSL_OUT, _psl_names, by_rows,
)

OPTIONS_F32_TL = (
    "-std=c++17", "-DAD_REAL=float", "-DAD_PURE_FP32=1",
    "-diag-suppress=177,550,549", f"-I{L_.HEADERS}", f"-I{L_.PKG}", "--fmad=true",
)
OPTIONS_F32_NGW = (
    "-std=c++17", "-DAD_REAL=float", "-DAD_PURE_FP32=1",
    "-DAD_COMPACT_TAPE16=1", "-DAD_TAPE_TILE8=1", "-DAD_ELIDE_ID=1", "-DAD_NOINLINE_PUSH",
    "-diag-suppress=177,550,549", f"-I{L_.HEADERS}", f"-I{L_.PKG}", "--fmad=true",
)
OPTIONS_F32_PSL = OPTIONS_F32_NGW + ("--maxrregcount=128",)

DUAL_BYTES_F32 = 8
REV_BYTES_F32 = 16
NODE_BYTES_F32 = 16
_BLOCK = 64


@lru_cache(maxsize=None)
def module_f32(mode: str, options: tuple[str, ...], device: int):
    import cupy as cp
    code = (L_.GEN / f"{STEM}_{mode}.cu").read_text(encoding="utf-8")
    with cp.cuda.Device(device):
        mod = cp.RawModule(code=code, options=options)
        mod.compile()
    return mod


def function_f32(kernel: str, mode: str):
    import cupy as cp
    if mode == "tl":
        opts = OPTIONS_F32_TL
    elif kernel == "gfs_drag_suite_psl":
        opts = OPTIONS_F32_PSL
    else:
        opts = OPTIONS_F32_NGW
    return module_f32(mode, opts, cp.cuda.Device().id).get_function(f"{kernel}_{mode}")


import threading as _threading


def _stream_owner_key(cp) -> tuple[int, int, int]:
    dev_id = int(cp.cuda.Device().id)
    sptr = int(cp.cuda.get_current_stream().ptr)
    # Per-thread default stream (ptr == 2) and legacy default stream (ptr <= 1) share handles across threads;
    # include host thread ID so two threads on per-thread default streams NEVER alias scratch tapes!
    tid = _threading.get_ident() if sptr <= 2 else 0
    return (dev_id, sptr, tid)


class _CompactTapeF32:
    def __init__(self):
        self.nodes = None
        self.dummy_adj = None
        self.capacity = 0
        self.overflow = None
        self.peak = None
        self.max_nodes = {}
        self._lock = _threading.Lock()

    def ensure(self, threads: int, max_nodes: int):
        import cupy as cp
        t_pad = ((int(threads) + 31) // 32) * 32
        mn = ((int(max_nodes) + 255) // 256) * 256
        need = t_pad * mn
        if self.nodes is None or need > self.capacity:
            self.nodes = None
            self.nodes = cp.empty(need * 16, dtype=cp.uint8)
            self.capacity = need
        if self.dummy_adj is None:
            self.dummy_adj = cp.zeros(1, dtype=cp.float32)
        if self.overflow is None:
            self.overflow = cp.zeros(1, dtype=cp.int32)
            self.peak = cp.zeros(1, dtype=cp.uint32)
        self.overflow.fill(0)
        self.peak.fill(0)
        return t_pad, mn

    def release_scratch(self) -> None:
        """Drop GPU tape buffer safely under lock (never interrupts an active ensure()..launch sequence)."""
        with self._lock:
            self.nodes = None
            self.capacity = 0

    def launch(self, fn, key: str, grid, block, args: tuple, threads: int, zero_before=(), start: int = 6144,
               limit: int = 65280):
        with self._lock:
            n = self.max_nodes.get(key, start)
            while True:
                for a in zero_before:
                    a.fill(0)
                t_pad, n = self.ensure(threads, n)
                fn(grid, block, tuple(args) + (self.nodes, self.dummy_adj, np.uint64(t_pad), np.uint32(n),
                                               self.overflow, np.int32(0), np.uint64(0), self.peak))
                if int(self.overflow.item()) == 0:
                    self.max_nodes[key] = n
                    return {"max_nodes": n, "peak_nodes": int(self.peak.item()),
                            "tape_bytes": t_pad * n * NODE_BYTES_F32, "nthr": threads}
                if n >= limit:
                    raise RuntimeError(f"{key}: FP32 compact16 adjoint tape overflow at {n} nodes per thread")
                n = min(limit, ((max(n + 1024, (n * 3) // 2) + 255) // 256) * 256)


_TAPE_NGW = _CompactTapeF32()
_TAPE_PSL = _CompactTapeF32()
_TAPES_NGW_BY_DEV: dict = {}
_TAPES_PSL_BY_DEV: dict = {}
_TAPES_MAP_LOCK = _threading.Lock()


def _get_drag_tapes():
    import cupy as cp
    key = _stream_owner_key(cp)
    with _TAPES_MAP_LOCK:
        t_ngw = _TAPES_NGW_BY_DEV.get(key)
        if t_ngw is None:
            if len(_TAPES_NGW_BY_DEV) >= 16:
                _TAPES_NGW_BY_DEV.clear()
            # Always allocate a fresh per-(device, stream, tid) tape so rollover NEVER aliases an active stream!
            t_ngw = _CompactTapeF32()
            _TAPES_NGW_BY_DEV[key] = t_ngw
        t_psl = _TAPES_PSL_BY_DEV.get(key)
        if t_psl is None:
            if len(_TAPES_PSL_BY_DEV) >= 16:
                _TAPES_PSL_BY_DEV.clear()
            t_psl = _CompactTapeF32()
            _TAPES_PSL_BY_DEV[key] = t_psl
    return t_ngw, t_psl


def release_scratch_tapes(*, current_only: bool = True) -> None:
    """Release GPU drag tape buffers safely. By default releases ONLY the caller's own (device, stream, thread)
    tapes so concurrent windows on other streams/threads are never touched; even with `current_only=False`,
    each tape's `_lock` ensures eviction never occurs between `ensure()` and kernel launch."""
    import cupy as cp
    cur_key = _stream_owner_key(cp)
    tapes: list[_CompactTapeF32] = []
    with _TAPES_MAP_LOCK:
        if current_only:
            for d in (_TAPES_NGW_BY_DEV, _TAPES_PSL_BY_DEV):
                t = d.get(cur_key)
                if t is not None:
                    tapes.append(t)
        else:
            tapes.extend((_TAPE_NGW, _TAPE_PSL))
            for d in (_TAPES_NGW_BY_DEV, _TAPES_PSL_BY_DEV):
                tapes.extend(d.values())
    for t in tapes:
        t.release_scratch()


class UgwpAdFastTwin:
    """Pure-FP32, 1-global-launch tangent-linear and adjoint of GfsV17Drag (generator-emitted)."""

    def __init__(self, drag, *, nthr_max: int = 48128, held_orographic: bool = False):
        self.drag = drag
        self.nthr_max = int(nthr_max)
        self.held_orographic = bool(held_orographic)
        self.meta = {k["name"]: k for k in L_.meta(STEM)["kernels"]}
        self.stats = {}
        self._ws_tl = None
        self._ws_ngw = None
        self._ws_psl = None
        self._dev_f32 = None
        self._s_ngw = None
        self._s_psl = None

    def _dev_tables_f32(self):
        import cupy as cp
        if self._dev_f32 is None:
            self._dev_f32 = {k: cp.ascontiguousarray(v.astype(cp.float32)) for k, v in self.drag._dev.items()}
        return self._dev_f32

    def _prep_f32(self, columns, statics):
        import cupy as cp
        d = self.drag
        L = d.levels
        nc = int(cp.asarray(columns["u"]).shape[1])

        def arr(x, shape, dt=np.float32):
            a = cp.asarray(x, dtype=dt)
            if not a.flags.c_contiguous:
                a = cp.ascontiguousarray(a)
            if a.shape != shape:
                raise ValueError(f"expected {shape}, got {a.shape}")
            return a

        c = {n: arr(columns[n], (L, nc)) for n in ACTIVE_MASS}
        c.update({n: arr(columns[n], (L + 1, nc)) for n in ACTIVE_IFACE})
        c.update({n: arr(columns[n], (nc,)) for n in ACTIVE_SURF + ("slmsk", "dx", "xlat_d", "sinlat")})
        c["kpbl"] = arr(columns["kpbl"], (nc,), np.int32)
        c["vtype"] = arr(columns["vtype"], (nc,), np.int32)
        s = {n: arr(statics[n], (nc,)) for n in ("var", "oc1", "varss", "oc1ss", "elvmax")}
        s.update({n: arr(statics[n], (4, nc)) for n in ("oa4", "ol4", "oa4ss", "ol4ss")})
        return c, s, nc

    def _scalars_f32(self, dtp: float):
        from woof.core.ugwpv1_gsldrag import GFS_PHYSCONS as pc
        st = self.drag.settings
        return {
            "deltim": np.float32(dtp), "dtp": np.float32(dtp),
            "cst_g": np.float32(pc["g"]), "cst_cp": np.float32(pc["cp"]),
            "cst_rd": np.float32(pc["rd"]), "cst_fv": np.float32(pc["fvirt"]),
            "cst_pi": np.float32(pc["pi"]),
            "alpha_fd": np.float32(st.alpha_fd),
            "psl_gwd_dx_factor": np.float32(st.psl_gwd_dx_factor),
            "do_ls_bl": np.int32(st.do_gsl_drag_ls_bl),
            "do_ss": np.int32(st.do_gsl_drag_ss),
            "do_tofd": np.int32(st.do_gsl_drag_tofd),
        }

    def _workspace_tl(self, nthr: int):
        import cupy as cp
        from woof.core.ugwpv1_gsldrag import NGW_ARRAYS
        d = self.drag
        LP = d.levels + 2
        nw, na = len(d.tables.zci), len(d.tables.zcosang)
        need = max(7 * LP, NGW_ARRAYS * LP + 4 * na * LP + 3 * nw * na) * int(nthr) * DUAL_BYTES_F32
        if self._ws_tl is None or self._ws_tl.nbytes < need:
            self._ws_tl = cp.empty(need, dtype=cp.uint8)
        return self._ws_tl

    def _workspace_ngw(self, nthr: int):
        import cupy as cp
        d = self.drag
        LP = d.levels + 2
        nw, na = len(d.tables.zci), len(d.tables.zcosang)
        n_ad = (33 + 4 * na) * LP + nw
        n_wact_u64 = LP * na
        n_ck_f32 = LP * na * nw + 8 * LP * na + na * nw + 37 * LP + 3 * LP * na
        need = (n_ad * REV_BYTES_F32 + n_wact_u64 * 8 + n_ck_f32 * 4 + 64) * int(nthr)
        if self._ws_ngw is None or self._ws_ngw.nbytes < need:
            self._ws_ngw = cp.empty(need, dtype=cp.uint8)
        return self._ws_ngw

    def _workspace_psl(self, nthr: int):
        import cupy as cp
        LP = self.drag.levels + 2
        need = 14 * LP * int(nthr) * REV_BYTES_F32
        if self._ws_psl is None or self._ws_psl.nbytes < need:
            self._ws_psl = cp.empty(need, dtype=cp.uint8)
        return self._ws_psl

    def _args(self, kernel: str, vals: dict, g_or_d: dict, outs_v: dict, outs_d: dict, passive: dict, ws):
        out = []
        for a in self.meta[kernel]["args"]:
            nm, role = a["name"], a["role"]
            if role == "in":
                out += [vals[nm], g_or_d[nm]]
            elif role == "out":
                out += [outs_v.get(nm, np.uint64(0)), outs_d.get(nm, np.uint64(0))]
            elif role == "workspace":
                out.append(ws)
            else:
                out.append(passive[nm])
        return out

    @by_rows
    def tl(self, columns, statics, dtp, dcol, *, held_orographic: bool | None = None):
        import cupy as cp
        hold_oro = self.held_orographic if held_orographic is None else bool(held_orographic)
        d = self.drag
        L = d.levels
        c, s, nc = self._prep_f32(columns, statics)
        rgrav = np.float32(d.tables.named["rgrav"])
        dd = {}
        for n in ACTIVE:
            sh = (L, nc) if n in ACTIVE_MASS else (L + 1, nc) if n in ACTIVE_IFACE else (nc,)
            v = dcol.get(n) if dcol else None
            dd[n] = cp.zeros(sh, dtype=cp.float32) if v is None else cp.ascontiguousarray(cp.asarray(v, dtype=cp.float32))
        ov = {k: cp.zeros((L, nc) if k in OUT_MASS else (nc,), dtype=cp.float32) for k in OUTPUTS}
        od = {k: cp.zeros_like(v) for k, v in ov.items()}
        sc = self._scalars_f32(dtp)
        dev = self._dev_tables_f32()
        nthr = min(nc, self.nthr_max)
        nthr = ((nthr + _BLOCK - 1) // _BLOCK) * _BLOCK
        grid = (max(1, nthr // _BLOCK),)
        ws = self._workspace_tl(nthr)

        if not hold_oro:
            oro_idx = cp.nonzero(((c["slmsk"] == 1) | (c["slmsk"] == 2)) & ((s["var"] > 0) | (s["varss"] > 0)))[0]
            n_oro = int(oro_idx.size)
            if n_oro > 0:
                ntl = min(nthr, ((n_oro + _BLOCK - 1) // _BLOCK) * _BLOCK)
                c_l = {k: (cp.ascontiguousarray(v[:, oro_idx]) if v.ndim == 2 else cp.ascontiguousarray(v[oro_idx])) for k, v in c.items()}
                s_l = {k: (cp.ascontiguousarray(v[:, oro_idx]) if v.ndim == 2 else cp.ascontiguousarray(v[oro_idx])) for k, v in s.items()}
                dd_l = {k: (cp.ascontiguousarray(v[:, oro_idx]) if v.ndim == 2 else cp.ascontiguousarray(v[oro_idx])) for k, v in dd.items()}
                pv = {**_psl_names(c_l, s_l), **sc, "nc": np.int32(n_oro), "L": np.int32(L), "nthr": np.int32(ntl)}
                vals = {k: pv[k] for k in _PSL_IN}
                tans = {k: dd_l[v] for k, v in _PSL_IN.items()}
                ov_p = {k: cp.zeros((L, n_oro) if v in OUT_MASS else (n_oro,), dtype=cp.float32) for k, v in _PSL_OUT.items()}
                od_p = {k: cp.zeros_like(val) for k, val in ov_p.items()}
                ov_p["rdxzb"] = cp.zeros((n_oro,), dtype=cp.float32)
                od_p["rdxzb"] = cp.zeros((n_oro,), dtype=cp.float32)
                args = self._args("gfs_drag_suite_psl", vals, tans, ov_p, od_p, pv, ws)
                function_f32("gfs_drag_suite_psl", "tl")((max(1, ntl // _BLOCK),), (_BLOCK,), tuple(args))
                for fk, ok in _PSL_OUT.items():
                    if ov[ok].ndim == 2:
                        ov[ok][:, oro_idx] = ov_p[fk]
                        od[ok][:, oro_idx] = od_p[fk]
                    else:
                        ov[ok][oro_idx] = ov_p[fk]
                        od[ok][oro_idx] = od_p[fk]

        if d.settings.do_ugwp_v1:
            pn = {"nc": np.int32(nc), "L": np.int32(L), "nthr": np.int32(nthr), "nwav": np.int32(len(d.tables.zci)),
                  "nazd": np.int32(len(d.tables.zcosang)), "xlatd": c["xlat_d"], "sinlat": c["sinlat"],
                  "zci": dev["zci"], "zdci": dev["zdci"], "zcosang": dev["zcosang"], "zsinang": dev["zsinang"],
                  "kvg": dev["kvg"], "kion": dev["kion"], "kc": dev["constants"], "dtp": sc["dtp"]}
            vals = {"um": c["u"], "vm": c["v"], "tm": c["t"], "qm": c["q"], "prsl": c["prsl"],
                    "prslk": c["prslk"], "zmet": c["phil"] * rgrav, "prsi": c["prsi"],
                    "zmeti": c["phii"] * rgrav, "rain": c["rain"]}
            tans = {"um": dd["u"], "vm": dd["v"], "tm": dd["t"], "qm": dd["q"], "prsl": dd["prsl"],
                    "prslk": dd["prslk"], "zmet": dd["phil"] * rgrav, "prsi": dd["prsi"],
                    "zmeti": dd["phii"] * rgrav, "rain": dd["rain"]}
            ov_n = {k: cp.zeros((L, nc) if v in OUT_MASS else (nc,), dtype=cp.float32) for k, v in _NGW_OUT.items()}
            od_n = {k: cp.zeros_like(val) for k, val in ov_n.items()}
            ov_n["zngw"] = cp.zeros((nc,), dtype=cp.float32)
            od_n["zngw"] = cp.zeros((nc,), dtype=cp.float32)
            args = self._args("gfs_ugwpv1_ngw", vals, tans, ov_n, od_n, pn, ws)
            function_f32("gfs_ugwpv1_ngw", "tl")(grid, (_BLOCK,), tuple(args))
            for fk, ok in _NGW_OUT.items():
                ov[ok] += ov_n[fk]
                od[ok] += od_n[fk]
        return ({k: v.astype(cp.float64) for k, v in ov.items()},
                {k: v.astype(cp.float64) for k, v in od.items()})

    @by_rows
    def ad(self, columns, statics, dtp, cot, *, held_orographic: bool | None = None):
        import cupy as cp
        hold_oro = self.held_orographic if held_orographic is None else bool(held_orographic)
        d = self.drag
        L = d.levels
        c, s, nc = self._prep_f32(columns, statics)
        rgrav = np.float32(d.tables.named["rgrav"])
        gy = {}
        for k in OUTPUTS:
            shape = (L, nc) if k in OUT_MASS else (nc,)
            v = cot.get(k) if cot else None
            gy[k] = cp.zeros(shape, dtype=cp.float32) if v is None else cp.ascontiguousarray(cp.asarray(v, dtype=cp.float32))
        sc = self._scalars_f32(dtp)
        dev = self._dev_tables_f32()
        nthr = min(nc, self.nthr_max)
        nthr = ((nthr + _BLOCK - 1) // _BLOCK) * _BLOCK
        grid = (max(1, nthr // _BLOCK),)

        do_ngw = bool(d.settings.do_ugwp_v1)
        oro_idx = None
        n_oro = 0
        if not hold_oro:
            oro_idx = cp.nonzero(((c["slmsk"] == 1) | (c["slmsk"] == 2)) & ((s["var"] > 0) | (s["varss"] > 0)))[0]
            n_oro = int(oro_idx.size)
        do_psl = (not hold_oro) and (n_oro > 0)

        g_ngw = None
        if do_ngw:
            ws_n = self._workspace_ngw(nthr)
            zmet, zmeti = c["phil"] * rgrav, c["phii"] * rgrav
            pn = {"nc": np.int32(nc), "L": np.int32(L), "nthr": np.int32(nthr), "nwav": np.int32(len(d.tables.zci)),
                  "nazd": np.int32(len(d.tables.zcosang)), "xlatd": c["xlat_d"], "sinlat": c["sinlat"],
                  "zci": dev["zci"], "zdci": dev["zdci"], "zcosang": dev["zcosang"], "zsinang": dev["zsinang"],
                  "kvg": dev["kvg"], "kion": dev["kion"], "kc": dev["constants"], "dtp": sc["dtp"]}
            vals_n = {"um": c["u"], "vm": c["v"], "tm": c["t"], "qm": c["q"], "prsl": c["prsl"],
                      "prslk": c["prslk"], "zmet": zmet, "prsi": c["prsi"], "zmeti": zmeti, "rain": c["rain"]}
            g_ngw = {k: cp.zeros_like(v) for k, v in vals_n.items()}
            outs_n = {k: gy[v] for k, v in _NGW_OUT.items()}
            args_n = self._args("gfs_ugwpv1_ngw", vals_n, g_ngw, {}, outs_n, pn, ws_n)
            fn_ngw = function_f32("gfs_ugwpv1_ngw", "ad")

        g_psl = None
        if do_psl:
            ntl = min(nthr, ((n_oro + _BLOCK - 1) // _BLOCK) * _BLOCK)
            grid_p = (max(1, ntl // _BLOCK),)
            ws_p = self._workspace_psl(ntl)
            c_l = {k: (cp.ascontiguousarray(v[:, oro_idx]) if v.ndim == 2 else cp.ascontiguousarray(v[oro_idx])) for k, v in c.items()}
            s_l = {k: (cp.ascontiguousarray(v[:, oro_idx]) if v.ndim == 2 else cp.ascontiguousarray(v[oro_idx])) for k, v in s.items()}
            gy_l = {k: (cp.ascontiguousarray(v[:, oro_idx]) if v.ndim == 2 else cp.ascontiguousarray(v[oro_idx])) for k, v in gy.items()}
            pv = {**_psl_names(c_l, s_l), **sc, "nc": np.int32(n_oro), "L": np.int32(L), "nthr": np.int32(ntl)}
            vals_p = {k: pv[k] for k in _PSL_IN}
            g_psl = {k: cp.zeros_like(v) for k, v in vals_p.items()}
            outs_p = {k: gy_l[v] for k, v in _PSL_OUT.items()}
            args_p = self._args("gfs_drag_suite_psl", vals_p, g_psl, {}, outs_p, pv, ws_p)
            fn_psl = function_f32("gfs_drag_suite_psl", "ad")

        tape_ngw, tape_psl = _get_drag_tapes()
        if do_ngw and do_psl and ("ngw" in tape_ngw.max_nodes) and ("psl" in tape_psl.max_nodes):
            if self._s_ngw is None:
                self._s_ngw = cp.cuda.Stream(non_blocking=True)
                self._s_psl = cp.cuda.Stream(non_blocking=True)
            with tape_ngw._lock, tape_psl._lock:
                mn_n = tape_ngw.max_nodes.get("ngw")
                mn_p = tape_psl.max_nodes.get("psl")
                if mn_n is None or mn_p is None:
                    warm_overflow = True
                    mn_n = 6144 if mn_n is None else mn_n
                    mn_p = 4608 if mn_p is None else mn_p
                else:
                    t_pad_n, mn_n = tape_ngw.ensure(nthr, mn_n)
                    t_pad_p, mn_p = tape_psl.ensure(ntl, mn_p)
                    # Record ready event AFTER ensure() (which allocates/zeroes overflow & peak on caller stream!)
                    ready = cp.cuda.Event()
                    ready.record()
                    self._s_ngw.wait_event(ready)
                    self._s_psl.wait_event(ready)
                    with self._s_ngw:
                        fn_ngw(grid, (_BLOCK,), tuple(args_n) + (
                            tape_ngw.nodes, tape_ngw.dummy_adj, np.uint64(t_pad_n), np.uint32(mn_n),
                            tape_ngw.overflow, np.int32(0), np.uint64(0), tape_ngw.peak))
                    with self._s_psl:
                        fn_psl(grid_p, (_BLOCK,), tuple(args_p) + (
                            tape_psl.nodes, tape_psl.dummy_adj, np.uint64(t_pad_p), np.uint32(mn_p),
                            tape_psl.overflow, np.int32(0), np.uint64(0), tape_psl.peak))
                    e_n = self._s_ngw.record()
                    e_p = self._s_psl.record()
                    cp.cuda.get_current_stream().wait_event(e_n)
                    cp.cuda.get_current_stream().wait_event(e_p)
                    warm_overflow = (int(tape_ngw.overflow.item()) != 0 or int(tape_psl.overflow.item()) != 0)
                    if not warm_overflow:
                        self.stats["ngw"] = {"max_nodes": mn_n, "peak_nodes": int(tape_ngw.peak.item()),
                                             "tape_bytes": t_pad_n * mn_n * NODE_BYTES_F32, "nthr": nthr}
                        self.stats["psl"] = {"max_nodes": mn_p, "peak_nodes": int(tape_psl.peak.item()),
                                             "tape_bytes": t_pad_p * mn_p * NODE_BYTES_F32, "nthr": ntl, "n_oro": n_oro}
            if warm_overflow:
                self.stats["ngw"] = tape_ngw.launch(fn_ngw, "ngw", grid, (_BLOCK,), args_n, nthr,
                                                    zero_before=list(g_ngw.values()), start=max(mn_n + 1024, 6144))
                self.stats["psl"] = tape_psl.launch(fn_psl, "psl", grid_p, (_BLOCK,), args_p, ntl,
                                                    zero_before=list(g_psl.values()), start=max(mn_p + 1024, 4608))
                self.stats["psl"]["n_oro"] = n_oro
        else:
            if do_ngw:
                self.stats["ngw"] = tape_ngw.launch(fn_ngw, "ngw", grid, (_BLOCK,), args_n, nthr,
                                                    zero_before=list(g_ngw.values()), start=6144)
            if do_psl:
                self.stats["psl"] = tape_psl.launch(fn_psl, "psl", grid_p, (_BLOCK,), args_p, ntl,
                                                    zero_before=list(g_psl.values()), start=4608)
                self.stats["psl"]["n_oro"] = n_oro
            else:
                self.stats["psl"] = {"held_orographic": hold_oro, "n_oro": 0, "max_nodes": 0, "peak_nodes": 0, "tape_bytes": 0}

        grad = {}
        if do_ngw:
            for fk, ik in (("um", "u"), ("vm", "v"), ("tm", "t"), ("qm", "q"), ("prsl", "prsl"),
                           ("prslk", "prslk"), ("prsi", "prsi"), ("rain", "rain")):
                grad[ik] = g_ngw[fk]
            grad["phil"] = g_ngw["zmet"] * rgrav
            grad["phii"] = g_ngw["zmeti"] * rgrav
        for n in ACTIVE:
            if n not in grad:
                sh = (L, nc) if n in ACTIVE_MASS else (L + 1, nc) if n in ACTIVE_IFACE else (nc,)
                grad[n] = cp.zeros(sh, dtype=cp.float32)
        if do_psl:
            for fk, ik in _PSL_IN.items():
                if grad[ik].ndim == 2:
                    grad[ik][:, oro_idx] += g_psl[fk]
                else:
                    grad[ik][oro_idx] += g_psl[fk]
        return {k: v.astype(cp.float64) for k, v in grad.items()}

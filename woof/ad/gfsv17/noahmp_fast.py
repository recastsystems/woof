# SPDX-License-Identifier: Apache-2.0
"""Pure-FP32, 1-global-land-launch wrapper for the generator-emitted GFS v17 Noah-MP twins.

Uses the exact cuda-ad-gen + tools/ad/gfsv17/noahmp_twin.py generated sources (woof/ad/gfsv17/noahmp/)
with SHA256 forward pin checked, compiled with pure-FP32 (-DAD_REAL=float -DAD_PURE_FP32=1 -DNMP_FP32=1,
0 .f64 PTX ops), warp-coalesced tape (-DAD_TAPE_WARP_STRIDE), O(1) L1 store table (-DAD_FAST_STORE_TABLE=1),
and persistent-grid loop (-DNMP_PERSISTENT_GRID=1).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from woof.ad.gfsv17.noahmp import HERE, KERNEL, STEM, ForwardChanged, forward_source_matches

HEADERS = Path(__file__).resolve().parents[1] / "headers"
NODE_BYTES_F32 = 16  # 16 B unified CompactRevNode (p0,p1,w0,w1,adj)


@lru_cache(maxsize=None)
def _meta():
    return json.loads((HERE / f"{STEM}_ad_meta.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _module(mode: str, options: tuple[str, ...], device: int):
    import cupy as cp
    src = (HERE / f"{STEM}_{mode}.cu").read_text(encoding="utf-8")
    with cp.cuda.Device(device):
        mod = cp.RawModule(code=src, options=options)
        mod.compile()
    return mod


class NoahmpAdFastTwin:
    """Pure-FP32, 1-global-launch tangent-linear and adjoint of NoahmpGFS (generator-emitted)."""

    def __init__(
        self,
        *,
        held_phase_change: bool = False,
        nthr_max: int = 49152,
        block: int = 64,
        max_nodes: int = 16_384,
        tape_mode: str = "aos",
        inline_push: bool = False,
        fast_store: bool = True,
    ):
        if not forward_source_matches():
            raise ForwardChanged("woof/core/kernels/noahmp_gfs/noahmp_gfs_gen.cuh changed after generation")
        from woof.core import noahmp_gfs as fwd
        fwd.derivative_options()  # refuses, by name, a process whose forecast runs another option set
        self.fwd = fwd
        self.held_phase_change = bool(held_phase_change)
        self.nthr_max = int(nthr_max)
        self.block = int(block)
        self.max_nodes = int(max_nodes)
        self.layout = json.loads((fwd.KDIR / "noahmp_gfs_layout.json").read_text(encoding="utf-8"))
        opts = [
            "-std=c++17",
            "-DAD_REAL=float",
            "-DAD_PURE_FP32=1",
            "-DAD_COMPACT_TAPE16=1",
            "-DNMP_FP32=1",
            "-DNMP_PERSISTENT_GRID=1",
            "-diag-suppress=177,550,549",
            "--fmad=true",
            f"-I{HEADERS}",
        ]
        if tape_mode == "warp":
            opts.append("-DAD_TAPE_WARP_STRIDE")
        elif tape_mode == "soa":
            opts.append("-DAD_TAPE_SOA")
        if inline_push:
            opts.append("-DAD_INLINE_PUSH")
        else:
            opts.append("-DAD_NOINLINE_PUSH")
        if fast_store and tape_mode != "soa":
            opts.append("-DAD_FAST_STORE_TABLE=1")
        opts += [f"-DNMP_OPT_{k}={v}" for k, v in sorted(fwd.suite_options().items())]
        if self.held_phase_change:
            opts.append("-DNOAHMP_HELD_PHASE_CHANGE=1")
        self.options = tuple(opts)
        self.kmeta = next(k for k in _meta()["kernels"] if k["name"] == KERNEL)
        self.active_in = [a["name"] for a in self.kmeta["args"] if a["role"] == "in"]
        self.active_inout = [a["name"] for a in self.kmeta["args"] if a["role"] == "inout"]
        self._tabs = None
        self._tape_nodes = None
        self._tape_adj = None
        self._tape_cap = 0
        self._thread_n = None
        self._overflow = None
        self._peak = None

    def tables(self):
        if self._tabs is None:
            import cupy as cp
            from woof.core import noahmp_gfs_tables as _tables
            tm = json.loads((self.fwd.KDIR / "noahmp_gfs_table_map.json").read_text())
            tabs = _tables.build_tables(self.fwd.KDIR / "noahmptable.tbl", self.layout, tm)
            rec = _tables.pack_tables(_tables.land_tables(tabs, self.fwd.derivative_options()), self.layout,
                                      fp32=True)
            fp64 = _tables.fpvs_table()
            fp32 = np.zeros(1, np.dtype([("c1", np.float32), ("c2", np.float32),
                                         ("tb", np.float32, (fp64["tb"].shape[-1],))], align=True))
            fp32["c1"] = fp64["c1"].astype(np.float32)
            fp32["c2"] = fp64["c2"].astype(np.float32)
            fp32["tb"] = fp64["tb"].astype(np.float32)
            self._tabs = (cp.asarray(rec.view(np.uint8)), cp.asarray(fp32.view(np.uint8)))
        return self._tabs

    def _values_f32(self, values: dict, ncol: int) -> dict:
        import cupy as cp
        tb, fp = self.tables()
        v = {"tb": tb, "fp": fp, "errflg": cp.zeros(1, cp.int32)}
        ext = dict(self.fwd.STATE_FIELDS, albedo_direct_snow_ccpp=2, albedo_diffuse_snow_ccpp=2)
        for f in self.layout["drv_args"]:
            if f["kind"] != "array":
                continue
            nm = f["name"]
            ct = f["ctype"]
            is_real = ct in ("real_t", "double", "float")
            if nm in values:
                a = cp.asarray(values[nm])
                if is_real:
                    v[nm] = cp.ascontiguousarray(a, dtype=cp.float32)
                elif ct == "bool":
                    v[nm] = cp.ascontiguousarray(a != 0, dtype=cp.bool_)
                else:
                    v[nm] = cp.ascontiguousarray(a, dtype=cp.int32)
            elif f.get("optional") or f["intent"] == "out":
                shape = (ncol,) if f["rank"] == 1 else (ext[nm], ncol)
                v[nm] = cp.zeros(shape, cp.float32 if is_real else cp.int32)
            else:
                raise KeyError(f"noahmpdrv_run array {nm} not given")
        return v

    def _scalars_f32(self, scalars: dict, ncol: int) -> dict:
        s = {}
        scal_types = {f["name"]: f["ctype"] for f in self.layout["drv_args"] if f["kind"] == "scalar"}
        merged = dict(scalars)
        merged["im"] = ncol
        merged.setdefault("km", self.fwd.NSOIL)
        merged.setdefault("lsnowl", self.fwd.LSNOWL)
        for k, val in merged.items():
            ct = scal_types.get(k, "real_t")
            if ct == "int":
                s[k] = np.int32(val)
            elif ct == "bool":
                s[k] = np.bool_(bool(val))
            else:
                s[k] = np.float32(val)
        return s

    def _ensure_tape(self, nthr: int, max_nodes: int):
        import cupy as cp
        t_pad = ((int(nthr) + 31) // 32) * 32
        need = t_pad * int(max_nodes)
        if self._tape_nodes is None or need > self._tape_cap:
            self._tape_nodes = self._tape_adj = None
            self._tape_nodes = cp.empty(need * 16, dtype=cp.uint8)
            self._tape_adj = cp.zeros(1, dtype=cp.float32)
            self._tape_cap = need
        if self._thread_n is None or self._thread_n.size < t_pad:
            self._thread_n = cp.zeros(t_pad, dtype=cp.uint32)
        if self._overflow is None:
            self._overflow = cp.zeros(1, dtype=cp.int32)
            self._peak = cp.zeros(1, dtype=cp.uint32)
        self._overflow.fill(0)
        self._peak.fill(0)
        return t_pad

    def tangent(self, values: dict, tangents: dict, scalars: dict, ncol: int):
        import cupy as cp
        vals = self._values_f32(values, ncol)
        sc = self._scalars_f32(scalars, ncol)
        outs, out_tans = {}, {}
        args = []
        for a in self.kmeta["args"]:
            nm, role = a["name"], a["role"]
            if role == "in":
                tv = tangents.get(nm)
                dt = cp.zeros_like(vals[nm]) if tv is None else cp.ascontiguousarray(cp.asarray(tv, dtype=cp.float32))
                args += [vals[nm], dt]
            elif role == "inout":
                tv = tangents.get(nm)
                dt = cp.zeros_like(vals[nm]) if tv is None else cp.ascontiguousarray(cp.asarray(tv, dtype=cp.float32))
                vo = vals[nm].copy()
                do = dt.copy()
                outs[nm] = vo
                out_tans[nm] = do
                args += [vals[nm], dt, vo, do]
            elif role == "passive_ptr":
                args.append(vals[nm])
            elif role == "passive_scalar":
                args.append(sc[nm])
            else:
                raise ValueError(f"unexpected role {role} for {nm}")
        blk = self.block
        nthr = min(ncol, self.nthr_max)
        nthr = ((nthr + blk - 1) // blk) * blk
        grid = (max(1, nthr // blk),)
        fn = _module("tl", self.options, cp.cuda.Device().id).get_function(f"{KERNEL}_tl")
        fn(grid, (blk,), tuple(args))
        return ({k: v.astype(cp.float64) for k, v in outs.items()},
                {k: v.astype(cp.float64) for k, v in out_tans.items()})

    def adjoint(self, values: dict, seeds: dict, scalars: dict, ncol: int, *, max_nodes: int | None = None):
        import cupy as cp
        vals = self._values_f32(values, ncol)
        sc = self._scalars_f32(scalars, ncol)
        mn = int(self.max_nodes if max_nodes is None else max_nodes)
        blk = self.block
        nthr = min(ncol, self.nthr_max)
        nthr = ((nthr + blk - 1) // blk) * blk
        grid = (max(1, nthr // blk),)
        fn = _module("ad", self.options, cp.cuda.Device().id).get_function(f"{KERNEL}_ad")

        _SENTINEL_F32 = np.uint32(0x7FC0DEAD)
        while True:
            t_pad = self._ensure_tape(nthr, mn)
            outs, grads, passthrough = {}, {}, []
            args = []
            for a in self.kmeta["args"]:
                nm, role = a["name"], a["role"]
                if role == "in":
                    g = cp.zeros_like(vals[nm])
                    grads[nm] = g
                    args += [vals[nm], g]
                elif role == "inout":
                    vin = vals[nm]
                    vo = cp.full(vin.shape, _SENTINEL_F32, dtype=cp.uint32).view(cp.float32)
                    sd = seeds.get(nm)
                    gy = cp.zeros_like(vin) if sd is None else cp.ascontiguousarray(cp.asarray(sd, dtype=cp.float32))
                    g = cp.zeros_like(vin)
                    outs[nm] = vo
                    grads[nm] = g
                    passthrough.append((vin, vo, gy, g))
                    args += [vin, vo, gy, g]
                elif role == "passive_ptr":
                    args.append(vals[nm])
                elif role == "passive_scalar":
                    args.append(sc[nm])
                else:
                    raise ValueError(f"unexpected role {role} for {nm}")
            args += [self._tape_nodes, self._tape_adj, np.uint64(t_pad), np.uint32(mn),
                     self._overflow, np.int32(0), np.uint64(0), self._peak]
            fn(grid, (blk,), tuple(args))
            if int(self._overflow.item()) == 0:
                for vin, vo, gy, g in passthrough:
                    untouched = vo.view(cp.uint32) == _SENTINEL_F32
                    vo[untouched] = vin[untouched]
                    g += cp.where(untouched, gy, cp.float32(0.0))
                self.max_nodes = mn
                info = {"peak_nodes": int(self._peak.item()), "max_nodes": mn,
                        "nthr": nthr, "tape_bytes": t_pad * mn * NODE_BYTES_F32}
                return ({k: v.astype(cp.float64) for k, v in outs.items()},
                        {k: v.astype(cp.float64) for k, v in grads.items()}, info)
            mn = min(1 << 20, ((max(mn + 4096, (mn * 3) // 2) + 255) // 256) * 256)

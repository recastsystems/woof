# SPDX-License-Identifier: Apache-2.0
"""Tangent-linear and adjoint of the GFS v17 radiation chain (suite gfs_v17), experimental and opt-in.

The twin is the REAL forward: the GPU kernels of ``woof/core/kernels/gfs_rrtmgp.cu`` (GFS_rrtmgp_pre,
cloud_mp with TEMPO's radii, the decorrelation-length overlap, g128/g112 gas optics, LUT cloud optics,
rain and snow optics, aerosols as inputs, the Tang LW solver, the SW two-stream and adding, the
by-band sums, GFS_radiation_post and dcyc2t3), compiled from that file's own bytes (pinned by sha256)
with its real type R replaced by a dual number (tangent-linear, ``ad::Dual<double>`` from
woof/ad/headers/ad_dual_rev.cuh) or by a taped reverse-mode scalar (adjoint, ``gad::AV`` from
gfs_rad_rev.cuh beside this file). The host path is the forward driver's own ``GfsRadiation.run`` and
``GfsRadiation.dcyc2t3`` (woof/core/gfs_radiation.py, pinned too).

In adjoint mode, the forward pass runs untaped in binary64 to produce bitwise-exact outputs and the per-column
layer state, then every kernel of the chain is run again with ``R = gad::AV`` and recorded by the tape, and the
tape is swept backwards; no derivative rule is written by hand:
  1. ``gfs_rad_post``, column tiles,
  2. ``gfs_rad_sw`` and its five ``gfs_rad_reduce`` sums, column chunks,
  3. ``gfs_rad_lw`` and its four ``gfs_rad_reduce`` sums, the same chunks,
  4. ``gfs_rad_prep``, column tiles.
The solvers run one block a column and one thread a g-point, so a column's g-points share the layer state they
read: their sweep adds each leaf into the thread's own lane and the lanes are summed in order (gad_sweep_lanes,
gad_fold_lanes), so two runs give the same bits. The tape of a chunk is about 140 MB a column at 55 layers;
the chunk is sized from the card's free memory (``rev_columns`` fixes it). The cost against the forward is
measured by tools/ad/gfs_v17_radiation/prove.py.

Nothing in a forecast imports this module; the forward's bytes do not change with it.
"""
from __future__ import annotations

import ctypes
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from woof.core import gfs_radiation as gr

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[3]
_HEADERS = _ROOT / "woof" / "ad" / "headers"

# The forward this twin is built from. A changed byte turns these red (tests/test_ad_gfsv17_radiation.py)
# and the twin refuses to build: re-prove the twin, then move the pins.
PINS = {
    "woof/core/kernels/gfs_rrtmgp.cu": "4261fb575f51eedf161a8b7b03db071f3982776523a251d81e1e24b8ac4f064c",
    "woof/core/gfs_radiation.py": "024764cec553e65c368176f959fe953752243c5e8b5fb362eaca3455bc4d3594",
}

# The only edits made to the forward's text, each required to match exactly once.
SUBSTITUTIONS = (
    ("typedef double R;", "typedef {REAL} R;"),
    ("__device__ __forceinline__ double dmax(double a, double b)", "__device__ __forceinline__ R dmax(R a, R b)"),
    ("__device__ __forceinline__ double dmin(double a, double b)", "__device__ __forceinline__ R dmin(R a, R b)"),
    ("typedef double D;", "typedef R D;"),     # the SW two-stream's double is R itself in binary64
    # near k mu0 = 1 the partials of the two direct-beam terms come from the same terms with their common factor
    # divided out (gfs_rad_sw_beam.cuh beside this file); the values stay the forward's
    ("    Rdir = dmax((D)0.0, dmin(Rdir, ((D)1.0 - Tn)));",
     "    gfs_sw_beam(ts, w0, gs, mu, k_mu, Rdir, Tdir);\n    Rdir = dmax((D)0.0, dmin(Rdir, ((D)1.0 - Tn)));"),
)
BEAM = "gfs_rad_sw_beam.cuh"
REALS = {"tl": ("ad_dual_rev.cuh", "ad::Dual<double>"), "ad": ("gfs_rad_rev.cuh", "gad::AV")}
TAPED = ("gfs_rad_prep", "gfs_rad_lw", "gfs_rad_sw", "gfs_rad_reduce", "gfs_rad_post", "gfs_dcyc2t3")
CAPS_PER_LAYER = {"gfs_rad_prep": 120, "gfs_rad_lw": 400, "gfs_rad_sw": 600, "gfs_rad_post": 24, "gfs_dcyc2t3": 4}
CAPS_FIXED = {"gfs_rad_reduce": 512}
OUT_CAP_PER_LAYER = {"gfs_rad_prep": 24, "gfs_rad_lw": 10, "gfs_rad_sw": 12, "gfs_rad_post": 8, "gfs_dcyc2t3": 4}
OUT_CAP_FIXED = {"gfs_rad_reduce": 64}

# The tape of the prep and post column tiles: 2,064,384 node slots * 32 B = 66.06 MB
_DEFAULT_TAPE_SLOTS = 384 * 32 * 168
_TILE_THREADS = 384 * 32
# share of the card's free memory one chunk of the taped solver reverse may take, when rev_columns is not given
_REV_SHARE = 0.5


def check_pins() -> dict:
    """sha256 of each pinned forward file; raises naming the file when one differs."""
    got = {}
    for rel, want in PINS.items():
        h = hashlib.sha256((_ROOT / rel).read_bytes()).hexdigest()
        got[rel] = h
        if h != want:
            raise RuntimeError(f"gfs_v17 radiation twin: the forward {rel} changed (sha256 {h}, pinned {want}); "
                               "the twin no longer describes it: re-prove the twin, then move the pin")
    return got


def twin_source(mode: str) -> str:
    check_pins()
    header, real = REALS[mode]
    src = (_ROOT / "woof/core/kernels/gfs_rrtmgp.cu").read_text()
    for a, b in SUBSTITUTIONS:
        if src.count(a) != 1:
            raise RuntimeError(f"gfs_v17 radiation twin: forward text {a!r} found {src.count(a)} times")
        src = src.replace(a, b.replace("{REAL}", real))
    hdir = _HERE if header == "gfs_rad_rev.cuh" else _HEADERS
    hsha = hashlib.sha256((hdir / header).read_bytes()).hexdigest()
    bsha = hashlib.sha256((_HERE / BEAM).read_bytes()).hexdigest()
    beam = f'#define GFS_SW_BEAM_{mode.upper()} 1\n#include "{BEAM}"\n'
    return f'// {header} sha256 {hsha}\n// {BEAM} sha256 {bsha}\n#include "{header}"\n' + beam + src


class _Real16(ctypes.Structure):
    """A 16-byte real: (value, tangent) for the tangent-linear, (value, index) for the adjoint."""
    _fields_ = [("v", ctypes.c_double), ("w", ctypes.c_int64)]


class _FwdRunner(gr.GfsRadiation):
    """Lightweight plain-double forward runner sharing the twin's loaded tables (zero duplicate I/O)."""

    def __init__(self, twin):
        self.nlay = twin.nlay
        self.precision = "double"
        self.chunk = min(twin.chunk, 512)
        self.data_dir = twin.data_dir
        self.cp = twin.cp
        self.dir = twin.dir
        self.lw = twin.lw
        self.sw = twin.sw
        self.cl = twin.cl
        self.cs = twin.cs
        self.tbpvs, self.c1xpvs, self.c2xpvs, self.nxpvs = twin.tbpvs, twin.c1xpvs, twin.c2xpvs, twin.nxpvs
        src = (_ROOT / "woof/core/kernels/gfs_rrtmgp.cu").read_text()
        opts = ("-std=c++17", f"-DMAXLAY={self.nlay}", f"-DNGPT_LW={self.lw['ngpt']}",
                f"-DNGPT_SW={self.sw['ngpt']}", "-DGFS_FP64", "--fmad=false")
        self.mod = self.cp.RawModule(code=src, options=opts)
        self.dt = np.float64
        self._dev = []
        gr.GfsRadiation._build_structs(self)
        self._captured_post = None

    def _struct(self, spec, values):
        if "sw_bdn" in values and "sw_bdir" in values and "sw_bdnc" in values:
            self._captured_post = (values["sw_bdn"], values["sw_bdir"], values["sw_bdnc"])
        return super()._struct(spec, values)


@dataclass
class GfsRadiationTwin(gr.GfsRadiation):
    """``mode`` 'tl' or 'ad'. Same tables and host path as GfsRadiation(precision='double')."""
    mode: str = "tl"
    caps: dict | None = None
    rev_columns: int | None = None

    def __post_init__(self):
        import cupy as cp
        if self.mode not in REALS:
            raise ValueError(f"mode {self.mode!r}: 'tl' or 'ad'")
        self.precision = "double"
        self.cp = cp
        d = self.data_dir or gr._data_dir()
        self.dir = d
        self.lw = gr.load_gas_table(gr._pinned(d, "rrtmgp-data-lw-g128-210809.nc"), "lw")
        self.sw = gr.load_gas_table(gr._pinned(d, "rrtmgp-data-sw-g112-210809.nc"), "sw")
        self.cl = gr.load_cloud_table(gr._pinned(d, "rrtmgp-cloud-optics-coeffs-lw.nc"))
        self.cs = gr.load_cloud_table(gr._pinned(d, "rrtmgp-cloud-optics-coeffs-sw.nc"))
        self.tbpvs, self.c1xpvs, self.c2xpvs, self.nxpvs = gr.fpvs_table()
        opts = ("-std=c++17", f"-DMAXLAY={self.nlay}", f"-DNGPT_LW={self.lw['ngpt']}",
                f"-DNGPT_SW={self.sw['ngpt']}", "-DGFS_FP64", "--fmad=false", "-DGPUWM_AD_NO_CONTRACTION=1", f"-I{_HEADERS}", f"-I{_HERE}")
        self._raw = cp.RawModule(code=twin_source(self.mode), options=opts)
        self._dev = []
        self.dt = np.float64
        gr.GfsRadiation._build_structs(self)
        self._widen_tables()
        self.dt = np.complex128
        nl = self.nlay + 8
        self._caps = dict({k: v * nl for k, v in CAPS_PER_LAYER.items()}, **CAPS_FIXED, **(self.caps or {}))
        self._ocaps = dict({k: v * nl for k, v in OUT_CAP_PER_LAYER.items()}, **OUT_CAP_FIXED)
        self._fwd = None
        self._pool = None
        self._rev_pools = {}
        self._rev_chunk = None
        if self.mode == "ad":
            self._fwd = _FwdRunner(self)
            self._init_tape_pool()
            # the widened table structs the taped solver launches read (passive)
            self._dev_gaslw = self._upload_const(self.gas_lw)
            self._dev_gassw = self._upload_const(self.gas_sw)
            self._dev_cldlw = self._upload_const(self.cld_lw)
            self._dev_cldsw = self._upload_const(self.cld_sw)
            self._dev_V = self._upload_const_struct(
                [("ch4", "R"), ("n2o", "R"), ("o2", "R")],
                dict(ch4=gr.CH4VMR_DEF, n2o=gr.N2OVMR_DEF, o2=gr.O2VMR_DEF),
            )
            self._dev_P = self._upload_const_struct(
                [("a0r", "R"), ("a0s", "R"), ("a1s", "R")] + [(n, "P") for n in ("b0r", "b0s", "b1s", "c0r", "c0s")],
                dict(a0r=3.07e-3, a0s=0.0, a1s=1.5, **self.sw_precip),
            )
        self._reset_ad()
        self.mod = _AdModule(self) if self.mode == "ad" else self._raw

    def _upload_const(self, st):
        b = np.frombuffer(bytes(st), dtype=np.uint8).copy()
        d = self.cp.asarray(b)
        self._dev.append(d)
        return d

    def _pack_const_struct(self, spec, values):
        types = {"R": _Real16, "P": ctypes.c_void_p, "I": ctypes.c_int}
        cls = type("SC", (ctypes.Structure,), {"_fields_": [(n, types[t]) for n, t in spec]})
        st = cls()
        for n, t in spec:
            v = values[n]
            if t == "P":
                v = 0 if v is None else (v.data.ptr if hasattr(v, "data") else int(v))
            elif t == "R":
                v = _Real16(float(v), -1)
            setattr(st, n, v)
        return self.cp.asarray(np.frombuffer(bytes(st), dtype=np.uint8).copy())

    def _upload_const_struct(self, spec, values):
        d = self._pack_const_struct(spec, values)
        self._dev.append(d)
        return d

    def _init_tape_pool(self):
        cp = self.cp
        min_prep = 32 * self._caps["gfs_rad_prep"]
        total_slots = max(_DEFAULT_TAPE_SLOTS, min_prep)
        max_thr = _TILE_THREADS
        max_out_slots = max(256 * self._ocaps["gfs_rad_prep"], 512 * self._ocaps["gfs_rad_post"])
        self._pool = {
            "total_slots": int(total_slots),
            "max_out_slots": int(max_out_slots),
            "pa": cp.empty(total_slots, np.int32),
            "pb": cp.empty(total_slots, np.int32),
            "da": cp.empty(total_slots, np.float64),
            "db": cp.empty(total_slots, np.float64),
            "adj": cp.zeros(total_slots, np.float64),
            "cnt": cp.zeros(max_thr, np.int32),
            "nout": cp.zeros(max_thr, np.int32),
            "outs": cp.empty(max_out_slots, np.uint64),
            "onode": cp.empty(max_out_slots, np.int64),
            "overflow": cp.zeros(1, np.int32),
            "maxcnt": cp.zeros(1, np.int32),
            "missing": cp.zeros(1, np.int32),
        }

    @property
    def tape_bytes(self) -> int:
        """Persistent card bytes of the tapes: the prep/post tile tape and the solver chunk tapes."""
        pools = ([] if self._pool is None else [self._pool]) + list(self._rev_pools.values())
        return sum(v.nbytes for p in pools for v in p.values() if hasattr(v, "nbytes"))

    def _ensure_pool(self, need_slots: int, need_thr: int, need_out_slots: int = 0):
        cp = self.cp
        p = self._pool
        if need_slots > p["total_slots"]:
            p["total_slots"] = int(need_slots)
            p["pa"] = cp.empty(need_slots, np.int32)
            p["pb"] = cp.empty(need_slots, np.int32)
            p["da"] = cp.empty(need_slots, np.float64)
            p["db"] = cp.empty(need_slots, np.float64)
            p["adj"] = cp.zeros(need_slots, np.float64)
        if need_thr > p["cnt"].size:
            p["cnt"] = cp.zeros(need_thr, np.int32)
            p["nout"] = cp.zeros(need_thr, np.int32)
        if need_out_slots > p["max_out_slots"]:
            p["max_out_slots"] = int(need_out_slots)
            p["outs"] = cp.empty(need_out_slots, np.uint64)
            p["onode"] = cp.empty(need_out_slots, np.int64)

    # ---------------------------------------------------------------- tables to 16-byte reals
    def _widen_tables(self):
        cp = self.cp
        by_ptr = {a.data.ptr: a for a in self._dev if a.dtype == np.float64}
        self._tables = []
        self._table_ptrs = set()
        wide = {}

        def W(ptr):
            if ptr in (None, 0) or ptr not in by_ptr:
                return ptr
            if ptr not in wide:
                a = by_ptr[ptr]
                z = cp.zeros(a.size, np.complex128)
                z.real[...] = a.reshape(-1)
                if self.mode == "ad":
                    z.view(np.int64)[1::2] = -1
                self._tables.append(z)
                self._table_ptrs.add(z.data.ptr)
                wide[ptr] = z
            return wide[ptr].data.ptr

        def convert(st):
            fields = []
            for n, t in st._fields_:
                if t is ctypes.c_double:
                    fields.append((n, _Real16))
                else:
                    fields.append((n, t))
            cls = type(type(st).__name__ + "16", (ctypes.Structure,), {"_fields_": fields})
            out = cls()
            for n, t in st._fields_:
                v = getattr(st, n)
                if t is ctypes.c_double:
                    setattr(out, n, _Real16(float(v), -1 if self.mode == "ad" else 0))
                elif t is ctypes.c_void_p:
                    setattr(out, n, W(v))
                elif hasattr(t, "_length_") and t._type_ is ctypes.c_void_p:
                    arr = getattr(out, n)
                    for j in range(t._length_):
                        arr[j] = W(v[j])
                else:
                    setattr(out, n, v)
            return out

        self.gas_lw, self.gas_sw = convert(self.gas_lw), convert(self.gas_sw)
        self.cld_lw, self.cld_sw = convert(self.cld_lw), convert(self.cld_sw)
        self._toa_dev = wide[self._toa_dev.data.ptr] if self._toa_dev.data.ptr in wide else self._toa_dev
        self.tbpvs_dev = self._wide_passive(self.tbpvs_dev)
        self.sw_precip = {k: self._wide_passive(v) for k, v in self.sw_precip.items()}

    def _wide_passive(self, a):
        cp = self.cp
        z = cp.zeros(a.size, np.complex128)
        z.real[...] = a.reshape(-1)
        if self.mode == "ad":
            z.view(np.int64)[1::2] = -1
        self._tables.append(z)
        self._table_ptrs.add(z.data.ptr)
        return z

    # ---------------------------------------------------------------- struct packing (16-byte reals)
    def _struct(self, spec, values):
        types = {"R": _Real16, "P": ctypes.c_void_p, "I": ctypes.c_int}
        cls = type("S", (ctypes.Structure,), {"_fields_": [(n, types[t]) for n, t in spec]})
        st = cls()
        for n, t in spec:
            v = values[n]
            if t == "P":
                if v is not None and hasattr(v, "data") and v.dtype == np.complex128:
                    self._track(v, n)
                v = 0 if v is None else (v.data.ptr if hasattr(v, "data") else int(v))
            elif t == "R":
                v = _Real16(float(v), -1 if self.mode == "ad" else 0)
            setattr(st, n, v)
        return self._upload(st)

    # ---------------------------------------------------------------- adjoint bookkeeping
    def _reset_ad(self):
        self._tracked = []          # (array, gid0, name)
        self._tracked_ptr = {}
        self._ntracked = 0
        self._launches = []
        self._named = {}

    def _track(self, a, name=None):
        if self.mode != "ad":
            return
        p = a.data.ptr
        if p in self._table_ptrs:
            return
        if p in self._tracked_ptr:
            if name is not None:
                self._named.setdefault(name, a)
            return
        self._tracked_ptr[p] = len(self._tracked)
        self._tracked.append((a, self._ntracked, name))
        self._ntracked += a.size
        if name is not None:
            self._named.setdefault(name, a)

    def gid0(self, a):
        return self._tracked[self._tracked_ptr[a.data.ptr]][1]


class _AdModule:
    """Coalesced tape launcher for legacy global-store kernels (dcyc2t3, etc.)."""

    def __init__(self, twin):
        self.t = twin

    def get_function(self, name):
        t = self.t
        fn = t._raw.get_function(name)
        if name not in TAPED:
            return fn

        def launch(grid, block, args):
            cp = t.cp
            for j, a in enumerate(args):
                if hasattr(a, "data") and getattr(a, "dtype", None) == np.complex128:
                    t._track(a, f"{name}:{j}")
            tag = t._raw.get_function("gad_tag")
            for a, g0, _ in t._tracked:
                tag(((a.size + 255) // 256,), (256,), (np.int64(a.size), np.int64(g0), a.view(np.int64)))
            nthr = int(np.prod(grid)) * int(np.prod(block))
            cap, ocap = t._caps[name], t._ocaps[name]
            t._ensure_pool(nthr * cap, nthr, nthr * ocap)
            p = t._pool
            p["cnt"][:nthr] = 0
            p["nout"][:nthr] = 0
            p["overflow"][0] = 0
            p["maxcnt"][0] = 0
            ctx = _ctx_bytes(p, cap, nthr, ocap)
            _set_ctx(t._raw, ctx)
            fn(grid, block, args)
            ov = int(p["overflow"].get()[0])
            if ov:
                raise RuntimeError(f"gfs_v17 radiation adjoint: {name} overflowed its "
                                   f"{'tape' if ov == 1 else 'store list'} (cap {cap}, store cap {ocap}); "
                                   f"pass caps={{'{name}': larger}}")
            t._raw.get_function("gad_capture")(((nthr + 127) // 128,), (128,), (np.int64(nthr), p["onode"]))
            mx = int(p["cnt"][:nthr].max().get()) if nthr > 0 else 0
            t._launches.append((name, nthr, p, ctx, mx))
        return launch


class _CtxStruct(ctypes.Structure):
    _fields_ = [
        ("pa", ctypes.c_void_p), ("pb", ctypes.c_void_p),
        ("da", ctypes.c_void_p), ("db", ctypes.c_void_p),
        ("adj", ctypes.c_void_p), ("cnt", ctypes.c_void_p),
        ("cap", ctypes.c_int), ("stride", ctypes.c_int),
        ("outs", ctypes.c_void_p), ("nout", ctypes.c_void_p),
        ("ocap", ctypes.c_int),
        ("overflow", ctypes.c_void_p), ("maxcnt", ctypes.c_void_p),
    ]


def _ctx_bytes(pool, cap: int, stride: int, ocap: int) -> bytes:
    c = _CtxStruct(
        pool["pa"].data.ptr, pool["pb"].data.ptr,
        pool["da"].data.ptr, pool["db"].data.ptr,
        pool["adj"].data.ptr, pool["cnt"].data.ptr,
        int(cap), int(stride),
        pool["outs"].data.ptr if ocap > 0 else 0,
        pool["nout"].data.ptr if ocap > 0 else 0,
        int(ocap),
        pool["overflow"].data.ptr, pool["maxcnt"].data.ptr,
    )
    return bytes(c)


def _set_ctx(raw, ctx: bytes):
    g = raw.get_global("gad_ctx")
    host = np.frombuffer(ctx, np.uint8).copy()
    g.copy_from_host(host.ctypes.data, len(ctx))


def _pack_ptr_struct(cp, names, arrays):
    cls = type("PS", (ctypes.Structure,), {"_fields_": [(n, ctypes.c_void_p) for n in names]})
    st = cls()
    for n, a in zip(names, arrays):
        setattr(st, n, 0 if a is None else int(a.data.ptr))
    return cp.asarray(np.frombuffer(bytes(st), dtype=np.uint8).copy())


# ==================================================================================== front doors
def _complexify(a, t=None):
    import cupy as cp
    z = cp.asarray(a, dtype=np.complex128).copy()
    if t is not None:
        z.imag[...] = cp.asarray(t, dtype=np.float64)
    return z


def _to_av(a, passive=False):
    import cupy as cp
    z = cp.zeros(a.shape, dtype=np.complex128)
    z.real[...] = cp.asarray(a, dtype=np.float64)
    if passive:
        z.view(np.int64).reshape(-1)[1::2] = -1
    return z


def tangent_linear(twin, cols, dcols, ts, cells, nmesh, aer=None, daer=None, clear_sky=True):
    """One radiation call and its tangent: returns (values, tangents), dicts of float64 device arrays."""
    assert twin.mode == "tl"
    zc = {k: _complexify(v, (dcols or {}).get(k)) for k, v in cols.items()}
    za = None if aer is None else {k: _complexify(v, (daer or {}).get(k)) for k, v in aer.items()}
    res = gr.GfsRadiation.run(twin, zc, ts, cells, nmesh, aer=za, clear_sky=clear_sky)
    val, tan = {}, {}
    for k, v in res.items():
        if getattr(v, "dtype", None) == np.complex128:
            val[k], tan[k] = v.real.copy(), v.imag.copy()
        else:
            val[k] = v
    return val, tan


INPUT_COLS = ("prsl", "tgrs", "prsi", "q", "o3", "qc", "qi", "qr", "qs", "effc", "effi", "effs", "cnvw", "tsfc",
              "semis", "alb_nir_dir", "alb_nir_dif", "alb_vis_dir", "alb_vis_dif")
HELD_COLS = ("lat", "lon")
AER = ("lw_tau", "sw_tau", "sw_ssa", "sw_g")

_POST_OUTS_2D = ("htrlw", "htrsw")
_POST_OUTS_1D = ("nirbm", "nirdf", "visbm", "visdf", "uvbfc", "uvbf0", "sfcdlw", "sfculw",
                 "sfcdsw", "sfcnsw", "sfcdswc", "topflw_up", "topfsw_up", "topfsw_dn")
_POST_OUTS = _POST_OUTS_2D + _POST_OUTS_1D
_FLUX_OUTS = ("flwu", "flwd", "flwuc", "flwdc", "fswu", "fswd", "fswuc", "fswdc")
_CW_FLOAT = gr.GfsRadiation.COLWORK_LAY + ("p_lev", "t_lev", "coszen", "coszdg", "tsfg", "tsfa", "cldfra2d", "de_lgth")


def _run_tiled_legacy_rev(twin, name, nthr, grid, block, args, tracked_arrays, seed_pairs, read_pairs):
    """Run one legacy global-store kernel (prep or post) on a column tile using the shared coalesced tape."""
    cp = twin.cp
    raw = twin._raw
    cap, ocap = twin._caps[name], twin._ocaps[name]
    twin._ensure_pool(nthr * cap, nthr, nthr * ocap)
    p = twin._pool

    tag = raw.get_function("gad_tag")
    ranges = np.zeros((len(tracked_arrays), 3), np.int64)
    ntracked = 0
    g0_map = {}
    for j, (key, arr, passive) in enumerate(tracked_arrays):
        if passive:
            arr.view(np.int64).reshape(-1)[1::2] = -1
            ranges[j] = (arr.data.ptr, arr.data.ptr + 16 * arr.size, -1)
        else:
            g0 = ntracked
            g0_map[key] = g0
            tag(((arr.size + 255) // 256,), (256,), (np.int64(arr.size), np.int64(g0), arr.view(np.int64)))
            ranges[j] = (arr.data.ptr, arr.data.ptr + 16 * arr.size, g0)
            ntracked += arr.size
    assert ntracked < 2_000_000_000

    p["cnt"][:nthr] = 0
    p["nout"][:nthr] = 0
    ctx = _ctx_bytes(p, cap, nthr, ocap)
    _set_ctx(raw, ctx)
    raw.get_function(name)(grid, block, args)

    blocks = (nthr + 127) // 128
    raw.get_function("gad_capture")((blocks,), (128,), (np.int64(nthr), p["onode"]))

    A = cp.zeros(ntracked, np.float64)
    for key, src_adj in seed_pairs:
        g0 = g0_map[key]
        A[g0:g0 + src_adj.size] += src_adj.reshape(-1)

    valid_ranges = ranges[ranges[:, 2] >= 0]
    rg = cp.asarray(valid_ranges.view(np.int64))
    raw.get_function("gad_seed")((blocks,), (128,),
                                 (np.int64(nthr), rg, np.int32(len(valid_ranges)), A, p["missing"], p["onode"]))
    raw.get_function("gad_sweep")((blocks,), (128,), (np.int64(nthr), A))

    for key, dst_adj in read_pairs:
        g0 = g0_map[key]
        dst_adj[...] += A[g0:g0 + dst_adj.size].reshape(dst_adj.shape)


def _reverse_post_tiled(twin, res, sw_bdn, sw_bdir, sw_bdnc, adj_post, adj_flux, adj_cw, nc, L):
    cp = twin.cp
    p = twin._pool
    nbs = twin.sw["nbnd"]
    cap = twin._caps["gfs_rad_post"]
    ocap = twin._ocaps["gfs_rad_post"]
    tile_by_nodes = (p["total_slots"] // max(1, cap)) // 32 * 32
    tile_by_outs = (p["max_out_slots"] // max(1, ocap)) // 32 * 32
    tile = max(32, min(nc, tile_by_nodes, tile_by_outs))
    band_wn_av = _to_av(cp.asarray(twin.sw["band_wn"], dtype=np.float64), passive=True)
    p["overflow"][0] = 0
    p["missing"][0] = 0
    p["maxcnt"][0] = 0

    for c0 in range(0, nc, tile):
        c1 = min(nc, c0 + tile)
        nt = c1 - c0
        s = slice(c0, c1)
        nthr = ((nt + 31) // 32) * 32

        p_lev_t = _to_av(cp.ascontiguousarray(res["p_lev"][:, s]))
        coszen_t = _to_av(cp.ascontiguousarray(res["coszen"][s]), passive=True)
        cloudy_t = cp.ascontiguousarray(res["cloudy_lw"][s])
        cw_vals = {n: None for n, _ in gr.GfsRadiation.COLWORK}
        cw_vals["p_lev"] = p_lev_t
        cw_vals["coszen"] = coszen_t
        cw_vals["cloudy_lw"] = cloudy_t
        colwork_s = _pack_ptr_struct(cp, [n for n, _ in gr.GfsRadiation.COLWORK],
                                     [cw_vals[n] for n, _ in gr.GfsRadiation.COLWORK])

        fl_names = ("flwu", "flwd", "fswu", "fswd", "fswuc", "fswdc")
        fl_t = {n: _to_av(cp.ascontiguousarray(res[n][:, s])) for n in fl_names}
        bdn_t = _to_av(cp.ascontiguousarray(sw_bdn[:, s]))
        bdir_t = _to_av(cp.ascontiguousarray(sw_bdir[:, s]))
        bdnc_t = _to_av(cp.ascontiguousarray(sw_bdnc[:, s]))

        class _PostInS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_void_p) for n in (
                "flwu", "flwd", "fswu", "fswd", "fswuc", "fswdc", "sw_bdn", "sw_bdir", "sw_bdnc", "band_wn"
            )] + [("nbs", ctypes.c_int)]

        pin_st = _PostInS(
            fl_t["flwu"].data.ptr, fl_t["flwd"].data.ptr, fl_t["fswu"].data.ptr,
            fl_t["fswd"].data.ptr, fl_t["fswuc"].data.ptr, fl_t["fswdc"].data.ptr,
            bdn_t.data.ptr, bdir_t.data.ptr, bdnc_t.data.ptr, band_wn_av.data.ptr, int(nbs),
        )
        pin_d = cp.asarray(np.frombuffer(bytes(pin_st), dtype=np.uint8).copy())

        post_t = {n: cp.empty((L, nt), np.complex128) for n in _POST_OUTS_2D}
        for n in _POST_OUTS_1D:
            post_t[n] = cp.empty(nt, np.complex128)
        pout_d = _pack_ptr_struct(cp, _POST_OUTS, [post_t[n] for n in _POST_OUTS])

        tracked = [("p_lev", p_lev_t, False), ("sw_bdn", bdn_t, False),
                   ("sw_bdir", bdir_t, False), ("sw_bdnc", bdnc_t, False)]
        tracked += [(n, fl_t[n], False) for n in fl_names]
        tracked += [(n, post_t[n], False) for n in _POST_OUTS]

        seed_pairs = []
        for n in _POST_OUTS_2D:
            if n in adj_post:
                seed_pairs.append((n, cp.ascontiguousarray(adj_post[n][:, s])))
        for n in _POST_OUTS_1D:
            if n in adj_post:
                seed_pairs.append((n, cp.ascontiguousarray(adj_post[n][s])))

        read_pairs = [("p_lev", adj_cw["p_lev"][:, s]),
                      ("sw_bdn", adj_flux["sw_bdn"][:, s]),
                      ("sw_bdir", adj_flux["sw_bdir"][:, s]),
                      ("sw_bdnc", adj_flux["sw_bdnc"][:, s])]
        read_pairs += [(n, adj_flux[n][:, s]) for n in fl_names]

        _run_tiled_legacy_rev(
            twin, "gfs_rad_post", nthr, ((nt + 31) // 32,), (32,),
            (colwork_s, np.int32(nt), np.int32(L), pin_d, pout_d),
            tracked, seed_pairs, read_pairs,
        )
    ov = int(p["overflow"].get()[0])
    if ov:
        raise RuntimeError(f"gfs_v17 radiation adjoint: gfs_rad_post overflowed (cap {cap}, store cap {ocap})")
    if int(p["missing"].get()[0]):
        raise RuntimeError("gfs_v17 radiation adjoint: gfs_rad_post stored into an untracked array")
    return int(p["maxcnt"].get()[0])


def _reverse_prep_tiled(twin, cols, ts, adj_cw, grads, nc, L):
    cp = twin.cp
    p = twin._pool
    cap = twin._caps["gfs_rad_prep"]
    ocap = twin._ocaps["gfs_rad_prep"]
    tile_by_nodes = (p["total_slots"] // max(1, cap)) // 32 * 32
    tile_by_outs = (p["max_out_slots"] // max(1, ocap)) // 32 * 32
    tile = max(32, min(nc, tile_by_nodes, tile_by_outs))
    co2map_av = _to_av(cp.asarray(ts["co2map"], dtype=np.float64), passive=True)
    cfg_vals = dict(
        lw_tmin=twin.lw["temp_ref_min"], lw_tmax=twin.lw["temp_ref_max"],
        lw_pmin=twin.lw["press_ref_min"], lw_pmax=twin.lw["press_ref_max"],
        radliq_lwr=twin.cl["radliq_lwr"], radliq_upr=twin.cl["radliq_upr"],
        radice_lwr=twin.cl["radice_lwr"], radice_upr=twin.cl["radice_upr"],
        con_g=gr.CON_G, con_rd=gr.CON_RD, con_eps=gr.CON_EPS, con_epsm1=gr.CON_EPSM1,
        con_fvirt=gr.CON_FVIRT, con_epsqs=gr.CON_EPSQS, con_ttp=gr.CON_TTP, con_pi=gr.CON_PI,
        alpha0=200.0, smear=1, tbpvs=twin.tbpvs_dev, nxpvs=twin.nxpvs,
        c1xpvs=twin.c1xpvs, c2xpvs=twin.c2xpvs, co2map=co2map_av,
        co2_glb_cyc=ts["co2glb"], prsco2=788.0, resco2_tmp=(180.0 / gr.CON_PI) / 15.0,
        hfpi=0.5 * gr.CON_PI, ch4=gr.CH4VMR_DEF, n2o=gr.N2OVMR_DEF, o2=gr.O2VMR_DEF,
        sdec=ts["sdec"], cdec=ts["cdec"], slag=ts["slag"], solhr=ts["solhr"],
        anginc=ts["anginc"], pid12=ts["pid12"], nstp=ts["nstp"],
    )
    prepcfg_d = twin._pack_const_struct(gr.GfsRadiation.PREPCFG, cfg_vals)

    colin_names = [n for n, t in gr.GfsRadiation.COLIN if t == "P"]
    prep_active_inputs = ("prsl", "tgrs", "prsi", "q", "o3", "qc", "qi", "qr", "qs",
                          "effc", "effi", "effs", "cnvw", "tsfc")
    p["overflow"][0] = 0
    p["missing"][0] = 0
    p["maxcnt"][0] = 0

    for c0 in range(0, nc, tile):
        c1 = min(nc, c0 + tile)
        nt = c1 - c0
        s = slice(c0, c1)
        nthr = ((nt + 31) // 32) * 32

        c_t = {}
        tracked = []
        for k in colin_names:
            v = cols[k]
            sl = cp.ascontiguousarray(v[:, s] if v.ndim == 2 else v[s])
            passive = k not in prep_active_inputs
            av = _to_av(sl, passive=passive)
            c_t[k] = av
            tracked.append((f"in:{k}", av, passive))

        class _ColInS(ctypes.Structure):
            _fields_ = [("nc", ctypes.c_int), ("nlay", ctypes.c_int)] + [(n, ctypes.c_void_p) for n in colin_names]

        colin_st = _ColInS(int(nt), int(L), *[c_t[n].data.ptr for n in colin_names])
        colin_d = cp.asarray(np.frombuffer(bytes(colin_st), dtype=np.uint8).copy())

        w_t = {n: cp.empty((L, nt), np.complex128) for n in gr.GfsRadiation.COLWORK_LAY}
        w_t["p_lev"] = cp.empty((L + 1, nt), np.complex128)
        w_t["t_lev"] = cp.empty((L + 1, nt), np.complex128)
        for n in ("coszen", "coszdg", "tsfg", "tsfa", "cldfra2d", "de_lgth"):
            w_t[n] = cp.empty(nt, np.complex128)
        w_t["cloudy_lw"] = cp.empty(nt, cp.int32)
        colwork_d = _pack_ptr_struct(cp, [n for n, _ in gr.GfsRadiation.COLWORK],
                                     [w_t[n] for n, _ in gr.GfsRadiation.COLWORK])

        for n in _CW_FLOAT:
            tracked.append((f"w:{n}", w_t[n], False))

        seed_pairs = []
        for n in _CW_FLOAT:
            a = adj_cw[n]
            sl = cp.ascontiguousarray(a[:, s] if a.ndim == 2 else a[s])
            seed_pairs.append((f"w:{n}", sl))

        read_pairs = []
        for k in prep_active_inputs:
            g = grads[k]
            read_pairs.append((f"in:{k}", g[:, s] if g.ndim == 2 else g[s]))

        _run_tiled_legacy_rev(
            twin, "gfs_rad_prep", nthr, ((nt + 31) // 32,), (32,),
            (colin_d, colwork_d, prepcfg_d),
            tracked, seed_pairs, read_pairs,
        )
    ov = int(p["overflow"].get()[0])
    if ov:
        raise RuntimeError(f"gfs_v17 radiation adjoint: gfs_rad_prep overflowed (cap {cap}, store cap {ocap})")
    if int(p["missing"].get()[0]):
        raise RuntimeError("gfs_v17 radiation adjoint: gfs_rad_prep stored into an untracked array")
    return int(p["maxcnt"].get()[0])


# ------------------------------------------------------------------ the taped reverse of the solvers and their sums
def _rev_pool(twin, key, slots, nthr, out_slots):
    """A tape of ``slots`` nodes over ``nthr`` threads with a store list of ``out_slots`` words, kept on the twin and
    grown when a call needs more."""
    cp = twin.cp
    p = twin._rev_pools.get(key)
    if p is not None and p["slots"] >= slots and p["nthr"] >= nthr and p["out_slots"] >= out_slots:
        return p
    twin._rev_pools.pop(key, None)
    p = None
    p = {"slots": int(slots), "nthr": int(nthr), "out_slots": int(out_slots),
         "pa": cp.empty(slots, np.int32), "pb": cp.empty(slots, np.int32),
         "da": cp.empty(slots, np.float64), "db": cp.empty(slots, np.float64), "adj": cp.zeros(slots, np.float64),
         "cnt": cp.zeros(nthr, np.int32), "nout": cp.zeros(nthr, np.int32),
         "outs": cp.empty(out_slots, np.uint64), "onode": cp.empty(out_slots, np.int64),
         "overflow": cp.zeros(1, np.int32), "maxcnt": cp.zeros(1, np.int32), "missing": cp.zeros(1, np.int32)}
    twin._rev_pools[key] = p
    return p


def _taped_launch(twin, p, name, grid, block, args, cap, ocap, tracked):
    """Run the forward kernel ``name`` (compiled with R = gad::AV) recording its tape; ``tracked`` are the
    (array, gid0) pairs whose words carry their place in the adjoint vector. Returns (context, threads)."""
    raw = twin._raw
    nthr = int(np.prod(grid)) * int(np.prod(block))
    if nthr * cap >= 2 ** 31:
        raise RuntimeError(f"gfs_v17 radiation adjoint: {name}: {nthr} threads x {cap} nodes exceed the tape's index")
    tag = raw.get_function("gad_tag")
    for a, g0 in tracked:
        tag(((a.size + 255) // 256,), (256,), (np.int64(a.size), np.int64(g0), a.view(np.int64)))
    p["cnt"][:nthr] = 0
    p["nout"][:nthr] = 0
    p["overflow"][0] = 0
    ctx = _ctx_bytes(p, cap, nthr, ocap)
    _set_ctx(raw, ctx)
    raw.get_function(name)(grid, block, args)
    ov = int(p["overflow"].get()[0])
    if ov:
        p["adj"][...] = 0.0
        raise RuntimeError(f"gfs_v17 radiation adjoint: {name} overflowed its "
                           f"{'tape' if ov == 1 else 'store list'} (cap {cap}, store cap {ocap}); "
                           f"pass caps={{'{name}': larger}}")
    raw.get_function("gad_capture")(((nthr + 127) // 128,), (128,), (np.int64(nthr), p["onode"]))
    return ctx, nthr


def _taped_sweep(twin, p, name, ctx, nthr, rg, nrg, A, lanes=0, A2=None, nlane=0):
    """The reverse of one recorded launch: the adjoints of the words it stored move onto its tape (gad_seed), then
    the tape is walked backwards (gad_sweep; gad_sweep_lanes when the launch's threads share their inputs)."""
    raw = twin._raw
    _set_ctx(raw, ctx)
    b = ((nthr + 127) // 128,)
    p["missing"][0] = 0
    p["maxcnt"][0] = 0
    raw.get_function("gad_seed")(b, (128,), (np.int64(nthr), rg, np.int32(nrg), A, p["missing"], p["onode"]))
    if lanes:
        raw.get_function("gad_sweep_lanes")(b, (128,), (np.int64(nthr), A2, np.int64(nlane), np.int32(lanes)))
    else:
        raw.get_function("gad_sweep")(b, (128,), (np.int64(nthr), A))
    if int(p["missing"].get()[0]):
        raise RuntimeError(f"gfs_v17 radiation adjoint: {name} stored into an array the reverse does not track")
    if int(p["overflow"].get()[0]) == 3:
        p["adj"][...] = 0.0
        raise RuntimeError(f"gfs_v17 radiation adjoint: {name} read a tracked word outside its column's inputs")
    return int(p["maxcnt"].get()[0])


def _rev_column_bytes(twin, L, nin):
    """Card bytes one column of a chunk takes: the larger solver tape and store list, one sum's tape, the lanes,
    the 16-byte copies and the adjoint vector."""
    ngl, ngs, nbs = twin.lw["ngpt"], twin.sw["ngpt"], twin.sw["nbnd"]
    c, o = twin._caps, twin._ocaps
    tape = max(ngl * c["gfs_rad_lw"], ngs * c["gfs_rad_sw"]) * 32
    outs = max(ngl * o["gfs_rad_lw"], ngs * o["gfs_rad_sw"]) * 16
    red = (L + 1) * (c["gfs_rad_reduce"] * 32 + o["gfs_rad_reduce"] * 16)
    nout = (5 * ngs + 4 * ngl + 9) * (L + 1) + 3 * nbs
    return tape + outs + red + nin * max(ngl, ngs) * 8 + (nin + nout) * 24


def _rev_columns(twin, nc, L, nin):
    """Columns a chunk of the solver reverse holds: ``rev_columns`` when given, else the share of the memory this
    process may take (the card's free memory, under CUPY_GPU_MEMORY_LIMIT when set), and never more than the
    tape's 32-bit index allows."""
    if twin._rev_chunk is None:
        if twin.rev_columns:
            n = int(twin.rev_columns)
        else:
            cp = twin.cp
            pool = cp.get_default_memory_pool()
            free = int(cp.cuda.runtime.memGetInfo()[0]) + int(pool.free_bytes())
            # a CUPY_GPU_MEMORY_LIMIT caps what this process may take, whatever the card has free
            limit = int(pool.get_limit())
            if limit:
                free = min(free, max(0, limit - int(pool.used_bytes())))
            free += sum(v.nbytes for p in twin._rev_pools.values() for v in p.values() if hasattr(v, "nbytes"))
            n = int(_REV_SHARE * free // _rev_column_bytes(twin, L, nin))
        c = twin._caps
        lim = (2 ** 31 - 1) // max(twin.lw["ngpt"] * c["gfs_rad_lw"], twin.sw["ngpt"] * c["gfs_rad_sw"])
        twin._rev_chunk = max(1, min(n, lim))
    return max(1, min(nc, twin._rev_chunk))


def _reverse_solvers_taped(twin, cols, res, aer, adj_flux, adj_cw, adj_semis, adj_alb4, adj_aer, clear_sky, nc, L):
    """The reverse of gfs_rad_sw, gfs_rad_lw and their gfs_rad_reduce sums, recorded by the tape from the forward's
    own kernels, chunk by chunk of columns. Adds into adj_cw, adj_semis, adj_alb4 and adj_aer."""
    cp = twin.cp
    ngl, ngs = twin.lw["ngpt"], twin.sw["ngpt"]
    nbl, nbs = twin.lw["nbnd"], twin.sw["nbnd"]
    wl, ws = (ngl + 31) // 32, (ngs + 31) // 32
    c, o = twin._caps, twin._ocaps
    bl_lw = cp.asarray(np.asarray(twin.lw["band_lims"], np.int32).reshape(-1))
    bl_sw = cp.asarray(np.asarray(twin.sw["band_lims"], np.int32).reshape(-1))
    cw_names = [n for n, _ in gr.GfsRadiation.COLWORK]
    alb4_f = cp.stack([cp.asarray(cols[k], dtype=np.float64)
                       for k in ("alb_nir_dir", "alb_nir_dif", "alb_vis_dir", "alb_vis_dif")])
    semis_f = cp.asarray(cols["semis"], dtype=np.float64)
    nin_col = sum(int(np.prod(res[n].shape[:-1])) for n in _CW_FLOAT) + 5
    if aer is not None:
        nin_col += sum(int(np.prod(aer[k].shape[:-1])) for k in AER if k in aer)
    ch = _rev_columns(twin, nc, L, nin_col)
    sizes = []
    for c0 in range(0, nc, ch):
        c1 = min(nc, c0 + ch)
        nck = c1 - c0
        s = slice(c0, c1)
        cut = lambda a: cp.ascontiguousarray(a[..., s])
        # the inputs a column's g-points share, then the words the launches store
        ins = [(f"w:{n}", _to_av(cut(res[n]))) for n in _CW_FLOAT]
        semis_t, alb4_t = _to_av(cut(semis_f)), _to_av(cut(alb4_f))
        ins += [("semis", semis_t), ("alb4", alb4_t)]
        aer_t = {}
        for k, nb in (("lw_tau", nbl), ("sw_tau", nbs), ("sw_ssa", nbs), ("sw_g", nbs)):
            if aer is not None and k in aer:
                aer_t[k] = _to_av(cut(cp.asarray(aer[k], dtype=np.float64)))
                ins.append((k, aer_t[k]))
            else:
                aer_t[k] = _to_av(cp.zeros((nb, L, nck)), passive=True)
        wv = dict((k[2:], v) for k, v in ins if k.startswith("w:"))
        wv["cloudy_lw"] = cp.ascontiguousarray(res["cloudy_lw"][s])
        colwork_d = _pack_ptr_struct(cp, cw_names, [wv[n] for n in cw_names])
        sw_sc = {n: cp.empty(((L + 1) * ngs * nck,), np.complex128) for n in ("up", "dn", "dir", "upc", "dnc")}
        lw_sc = {n: cp.empty(((L + 1) * ngl * nck,), np.complex128) for n in ("up", "dn", "upc", "dnc")}
        fl = {n: cp.empty((L + 1, nck), np.complex128) for n in _FLUX_OUTS + ("sw_dir",)}
        bands = {n: cp.empty((nbs, nck), np.complex128) for n in ("sw_bdn", "sw_bdir", "sw_bdnc")}
        outs = [(f"sw:{n}", a) for n, a in sw_sc.items()] + [(f"lw:{n}", a) for n, a in lw_sc.items()]
        outs += list(fl.items()) + list(bands.items())
        g0, gid, tracked = 0, {}, []
        for k, a in ins + outs:
            gid[k] = g0
            tracked.append((a, g0))
            g0 += a.size
        nin = gid[outs[0][0]]
        if g0 >= 2 ** 31 - 2:
            raise RuntimeError("gfs_v17 radiation adjoint: a chunk tracks more words than the tape's index holds")
        rg = cp.asarray(np.array([(a.data.ptr, a.data.ptr + 16 * a.size, g) for a, g in tracked], np.int64))
        A = cp.zeros(g0, np.float64)
        A2 = cp.zeros(nin * max(ngl, ngs), np.float64)
        rpool = _rev_pool(twin, "reduce", ((nck * (L + 1) + 255) // 256 * 256) * c["gfs_rad_reduce"],
                          (nck * (L + 1) + 255) // 256 * 256,
                          ((nck * (L + 1) + 255) // 256 * 256) * o["gfs_rad_reduce"])
        spool = _rev_pool(twin, "solver", nck * max(ngl * c["gfs_rad_lw"], ngs * c["gfs_rad_sw"]),
                          nck * max(ngl, ngs), nck * max(ngl * o["gfs_rad_lw"], ngs * o["gfs_rad_sw"]))

        def sums(pre, ng, nb, bl, plan):
            # each sum of a solver's g-points, recorded and reversed at once: its outputs' adjoints are the seeds
            nt = nck * (L + 1)
            for src, dst, bo, lev in plan:
                ob = bands[bo] if bo else None
                args = (sc_of[pre][src], np.int32(nck), np.int32(L + 1), np.int32(ng), np.int32(nb), bl, fl[dst],
                        (ob if ob is not None else np.uint64(0)), np.int32(lev), np.int32(nck), np.int32(0))
                ctx, nthr = _taped_launch(twin, rpool, "gfs_rad_reduce", ((nt + 255) // 256,), (256,), args,
                                          c["gfs_rad_reduce"], o["gfs_rad_reduce"], tracked)
                if dst in adj_flux:
                    A[gid[dst]:gid[dst] + fl[dst].size] = adj_flux[dst][:, s].reshape(-1)
                if bo:
                    A[gid[bo]:gid[bo] + ob.size] = adj_flux[bo][:, s].reshape(-1)
                _taped_sweep(twin, rpool, "gfs_rad_reduce", ctx, nthr, rg, len(tracked), A)

        sc_of = {"sw": sw_sc, "lw": lw_sc}
        # shortwave: the solver, its five sums reversed, then the solver reversed
        swo = _pack_ptr_struct(cp, ("up", "dn", "dir", "upc", "dnc"), [sw_sc[n] for n in ("up", "dn", "dir", "upc", "dnc")])
        mws = res["mask_sw"][c0 * L * ws:c1 * L * ws]
        ctx, nthr = _taped_launch(
            twin, spool, "gfs_rad_sw", (nck,), (ngs,),
            (twin._dev_gassw, twin._dev_cldsw, colwork_d, np.int32(nck), np.int32(L), twin.gas_src_sw, twin._dev_V,
             mws, aer_t["sw_tau"], aer_t["sw_ssa"], aer_t["sw_g"], alb4_t, twin._dev_P, swo,
             np.int32(0), np.int32(nck), np.int32(1 if clear_sky else 0)),
            c["gfs_rad_sw"], o["gfs_rad_sw"], tracked)
        sums("sw", ngs, nbs, bl_sw, (("up", "fswu", None, 0), ("dn", "fswd", "sw_bdn", 0), ("dir", "sw_dir", "sw_bdir", 0),
                                     ("upc", "fswuc", None, 0), ("dnc", "fswdc", "sw_bdnc", 0)))
        mx_sw = _taped_sweep(twin, spool, "gfs_rad_sw", ctx, nthr, rg, len(tracked), A, lanes=ngs, A2=A2, nlane=nin)
        twin._raw.get_function("gad_fold_lanes")(((nin + 255) // 256,), (256,), (np.int64(nin), A2, np.int32(ngs), A))
        # longwave, the same way
        A2[...] = 0.0
        lwo = _pack_ptr_struct(cp, ("up", "dn", "upc", "dnc"), [lw_sc[n] for n in ("up", "dn", "upc", "dnc")])
        mwl = res["mask_lw"][c0 * L * wl:c1 * L * wl]
        ctx, nthr = _taped_launch(
            twin, spool, "gfs_rad_lw", (nck,), (ngl,),
            (twin._dev_gaslw, twin._dev_cldlw, colwork_d, np.int32(nck), np.int32(L), twin.gas_src_lw, twin._dev_V,
             semis_t, mwl, aer_t["lw_tau"], lwo, np.int32(0), np.int32(nck),
             np.int32(1 if clear_sky else 0)),
            c["gfs_rad_lw"], o["gfs_rad_lw"], tracked)
        sums("lw", ngl, nbl, bl_lw, (("up", "flwu", None, -1), ("dn", "flwd", None, -1),
                                     ("upc", "flwuc", None, -1), ("dnc", "flwdc", None, -1)))
        mx_lw = _taped_sweep(twin, spool, "gfs_rad_lw", ctx, nthr, rg, len(tracked), A, lanes=ngl, A2=A2, nlane=nin)
        twin._raw.get_function("gad_fold_lanes")(((nin + 255) // 256,), (256,), (np.int64(nin), A2, np.int32(ngl), A))
        # the inputs' adjoints back to the whole call's arrays
        for k, a in ins:
            g = A[gid[k]:gid[k] + a.size].reshape(a.shape)
            if k.startswith("w:"):
                adj_cw[k[2:]][..., s] += g
            elif k == "semis":
                adj_semis[s] += g
            elif k == "alb4":
                adj_alb4[:, s] += g
            else:
                adj_aer[k][..., s] += g
        sizes.append((nck, mx_sw, mx_lw))
    return ch, sizes


def adjoint(twin, cols, ts, cells, nmesh, seeds, aer=None, clear_sky=True, cw_seeds_fn=None):
    """The adjoint of one radiation call: seeds maps output names (as run() returns them) to their
    adjoints; returns (values, grads) with grads for every input in INPUT_COLS and, when aer is given,
    the four aerosol fields. Every kernel's reverse is recorded by the tape from the forward's own kernel; the
    solvers run in column chunks (``rev_columns``, else sized from the card's free memory).

    ``cw_seeds_fn`` (with ``aer``): called with the aerosol fields' adjoints once the LW and SW solvers are reversed,
    it returns adjoints of prep's layer state ({colwork name: array}) that are added before prep is reversed: the
    caller's aerosol optics read prep's layer state (the radiation step, :mod:`.step`)."""
    import cupy as cp
    assert twin.mode == "ad"
    twin._reset_ad()
    L = twin.nlay
    nc = int(cols["tsfc"].size)
    nbl, nbs = twin.lw["nbnd"], twin.sw["nbnd"]

    # 1. Exact untaped binary64 forward (bitwise identical values + compact float64 checkpoints)
    fwd = twin._fwd
    fwd._captured_post = None
    res = fwd.run(cols, ts, cells, nmesh, aer=aer, sync=False, clear_sky=clear_sky)
    sw_bdn, sw_bdir, sw_bdnc = fwd._captured_post

    # Sync TOA into the twin's 16-byte passive _toa_dev (solcon changes per call)
    twin._toa_dev.real[...] = fwd._toa_dev
    twin._toa_dev.view(np.int64)[1::2] = -1

    # 2. Allocate float64 adjoint arrays
    adj_post = {}
    has_post_seed = False
    for k in _POST_OUTS:
        if k in seeds:
            adj_post[k] = cp.asarray(seeds[k], dtype=np.float64)
            has_post_seed = True

    adj_flux = {}
    for k in _FLUX_OUTS:
        if k in seeds:
            adj_flux[k] = cp.asarray(seeds[k], dtype=np.float64).copy()
        else:
            adj_flux[k] = cp.zeros((L + 1, nc), dtype=np.float64)
    adj_flux["sw_bdn"] = cp.zeros((nbs, nc), dtype=np.float64)
    adj_flux["sw_bdir"] = cp.zeros((nbs, nc), dtype=np.float64)
    adj_flux["sw_bdnc"] = cp.zeros((nbs, nc), dtype=np.float64)

    adj_cw = {}
    for k in _CW_FLOAT:
        if k in seeds:
            adj_cw[k] = cp.asarray(seeds[k], dtype=np.float64).copy()
        else:
            adj_cw[k] = cp.zeros_like(res[k], dtype=np.float64)

    grads = {k: cp.zeros_like(cols[k], dtype=np.float64) for k in INPUT_COLS}
    adj_semis = cp.zeros(nc, dtype=np.float64)
    adj_alb4 = cp.zeros((4, nc), dtype=np.float64)

    if aer is not None:
        adj_alw = cp.zeros((nbl, L, nc), dtype=np.float64)
        adj_ast = cp.zeros((nbs, L, nc), dtype=np.float64)
        adj_ass = cp.zeros((nbs, L, nc), dtype=np.float64)
        adj_asg = cp.zeros((nbs, L, nc), dtype=np.float64)
    else:
        adj_alw = adj_ast = adj_ass = adj_asg = None

    # 3. Reverse gfs_rad_post (tiled)
    mx_post = 0
    if has_post_seed:
        mx_post = _reverse_post_tiled(twin, res, sw_bdn, sw_bdir, sw_bdnc, adj_post, adj_flux, adj_cw, nc, L)
    twin._launches.append(("gfs_rad_post", nc, None, None, mx_post))

    # 4-5. gfs_rad_sw, gfs_rad_lw and their sums, recorded by the tape from the forward's kernels (column chunks)
    adj_aer = {"lw_tau": adj_alw, "sw_tau": adj_ast, "sw_ssa": adj_ass, "sw_g": adj_asg}
    ch, sizes = _reverse_solvers_taped(twin, cols, res, aer, adj_flux, adj_cw, adj_semis, adj_alb4, adj_aer,
                                       clear_sky, nc, L)
    twin._launches.append(("gfs_rad_sw", ch, None, None, max(m for _, m, _ in sizes)))
    twin._launches.append(("gfs_rad_lw", ch, None, None, max(m for _, _, m in sizes)))

    # 5b. Adjoints of prep's layer state from the caller's aerosol optics
    if cw_seeds_fn is not None:
        if aer is None:
            raise ValueError("gfs_v17 radiation adjoint: cw_seeds_fn needs the aerosol fields")
        for k, v in cw_seeds_fn({"lw_tau": adj_alw, "sw_tau": adj_ast, "sw_ssa": adj_ass, "sw_g": adj_asg}).items():
            adj_cw[k] += v

    # 6. Reverse gfs_rad_prep (tiled)
    mx_prep = _reverse_prep_tiled(twin, cols, ts, adj_cw, grads, nc, L)
    twin._launches.append(("gfs_rad_prep", nc, None, None, mx_prep))

    # 7. Finalize surface/aerosol gradients
    grads["semis"] = grads["semis"] + adj_semis
    for j, k in enumerate(("alb_nir_dir", "alb_nir_dif", "alb_vis_dir", "alb_vis_dif")):
        grads[k] = grads[k] + adj_alb4[j]
    if aer is not None:
        grads["lw_tau"] = adj_alw
        grads["sw_tau"] = adj_ast
        grads["sw_ssa"] = adj_ass
        grads["sw_g"] = adj_asg

    return res, grads


def _reverse(twin, A):
    import cupy as cp
    seed = twin._raw.get_function("gad_seed")
    sweep = twin._raw.get_function("gad_sweep")
    ranges = np.zeros((len(twin._tracked), 3), np.int64)
    for j, (a, g0, _) in enumerate(twin._tracked):
        ranges[j] = (a.data.ptr, a.data.ptr + 16 * a.size, g0)
    rg = cp.asarray(ranges.view(np.int64))
    missing = cp.zeros(1, np.int32)
    for name, nthr, p, ctx, _ in reversed(twin._launches):
        _set_ctx(twin._raw, ctx)
        blocks = (nthr + 127) // 128
        seed((blocks,), (128,), (np.int64(nthr), rg, np.int32(len(ranges)), A, missing, p["onode"]))
        sweep((blocks,), (128,), (np.int64(nthr), A))
    cp.cuda.get_current_stream().synchronize()
    if int(missing.get()[0]):
        raise RuntimeError("gfs_v17 radiation adjoint: a kernel stored into an array the twin does not track")


def dcyc2t3_tl(twin, inp, dinp, *scal):
    assert twin.mode == "tl"
    z = {k: (v if k == "surf" else _complexify(v, (dinp or {}).get(k))) for k, v in inp.items()}
    o = gr.GfsRadiation.dcyc2t3(twin, z, *scal)
    return {k: v.real.copy() for k, v in o.items()}, {k: v.imag.copy() for k, v in o.items()}


DCYC_ACTIVE = ("coszen", "tf", "tsflw", "sfcdlw", "tsfc_lnd", "tsfc_ice", "tsfc_wat", "emis_lnd", "emis_ice",
               "emis_wat", "sfcnsw", "sfcdsw", "sfcdswc", "nirbmu", "nirdfu", "visbmu", "visdfu", "nirbmd", "nirdfd",
               "visbmd", "visdfd", "swh", "hlw")


def dcyc2t3_ad(twin, inp, seeds, *scal):
    import cupy as cp
    assert twin.mode == "ad"
    twin._reset_ad()
    z = {k: (v if k == "surf" else _complexify(v)) for k, v in inp.items()}
    o = gr.GfsRadiation.dcyc2t3(twin, z, *scal)
    A = cp.zeros(twin._ntracked, np.float64)
    for k, s in seeds.items():
        g0 = twin.gid0(o[k])
        A[g0:g0 + o[k].size] += cp.asarray(s, np.float64).reshape(-1)
    _reverse(twin, A)
    grads = {}
    for k in DCYC_ACTIVE:
        a = twin._named[k]
        g0 = twin.gid0(a)
        grads[k] = A[g0:g0 + a.size].reshape(a.shape).copy()
    return {k: v.real.copy() for k, v in o.items()}, grads

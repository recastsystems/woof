# SPDX-License-Identifier: Apache-2.0
"""Opt-in binary64 (float64) shadow comparison forward for the gfs_v17 derivative doors.

The forecast and the recorded window remain binary32 (unchanged, byte-identical when
``--check-precision f32`` is used).  Under ``--check-precision f64``, the door's
nudged comparison forwards run the same coupled MPAS v8.4.1 + GFS v17 step with:

* Every active MPAS dycore, preparation, coupling, clamping, recovery, and lagged-heating
  CUDA kernel mechanically transformed from its single-source shipped CUDA string to strict
  IEEE-754 ``binary64`` (:mod:`woof.hex.ad.f64_kernel_gen`: ``--fmad=false --ftz=false
  --prec-div=true --prec-sqrt=true -std=c++17``);
* All resident dycore state, geometry, vertical metrics, tendencies, and Phase-1/Phase-2
  handovers kept in ``float64`` (zero ``float32`` truncation at step or phase boundaries);
* Phase-1 GFS v17 physics (``GfsV17Host`` strict) and Phase-2 TEMPO (``TempoGfsTwin``,
  ``AR<double>``) running natively in ``binary64`` without ``float32`` pack/unpack casts;
* Optional bit-identical Step-0 Phase-1 caching for ``param-grad`` (where ``x0`` is fixed
  and only the tendency multiplier ``alpha = 1 +/- h`` varies).
"""
from __future__ import annotations

#: Read by woof.hex.cuda_backend.aot_build: the opt-in --check-precision f64 comparison builds each binary64 twin
#: from a shipped kernel string at its first launch (f64_kernel_gen), so the ahead-of-time pack does not hold them.
#: THE BREAKAGE THIS PREVENTS: this module's cache forwards raw_kernel/raw_kernels with run-time sources, the
#: inventory could not resolve them, and every wheel inventory (four G0 tests) failed on it.
AOT_FIRST_USE_ONLY = "opt-in --check-precision f64: binary64 twins generated from the shipped kernels at their first launch"

import contextlib
import copy
import dataclasses
import hashlib
import sys
import threading
import types
from typing import Any, Callable, Mapping

_BINARY64_MODE_LOCK = threading.RLock()

import numpy as np

from . import external_tendency as ET
from . import f64_kernel_gen as KG
from . import gfs_v17_coupled as C

_REAL_F32 = np.dtype(np.float32)
_REAL_F32_TYPE = np.float32
# Exact binary64 MPAS gas-constant ratio Rv / Rd (461.6 / 287.0), matching the engine's
# thermodynamic formula without binary32 literal truncation.
_RV_OVER_RD_F64 = 461.6 / 287.0

_DYCORE_MOD_PREFIXES = (
    "hexcore.cuda_",
    "hexcore.lagged_heating_v841",
    "hexcore.ad.external_tendency",
)


def _cp():
    import cupy as cp
    return cp


def _is_f32_dtype(dtype) -> bool:
    if dtype is None:
        return False
    try:
        return np.dtype(dtype) == _REAL_F32
    except Exception:
        return False


class _ModuleFloat64Proxy:
    """Delegate all attributes to numpy/cupy while mapping ``float32`` -> ``float64``."""

    def __init__(self, real_mod, f64_type):
        object.__setattr__(self, "_real", real_mod)
        object.__setattr__(self, "_f64", f64_type)

    def __getattr__(self, name):
        if name == "float32":
            return object.__getattribute__(self, "_f64")
        return getattr(object.__getattribute__(self, "_real"), name)


class _F64WrappedKernel:
    """Launch wrapper that promotes float32 scalar args to float64 and asserts no float32 arrays."""

    def __init__(self, name: str, fn: Any):
        self.name = name
        self.fn = fn

    def __call__(self, grid, block, args, **kw):
        cp = _cp()
        promoted = []
        for idx, a in enumerate(args):
            if isinstance(a, _REAL_F32_TYPE):
                promoted.append(np.float64(float(a)))
            elif isinstance(a, cp.ndarray):
                if a.dtype == _REAL_F32:
                    raise AssertionError(
                        f"F64ComparisonShadow: kernel {self.name!r} arg[{idx}] is float32 (shape={a.shape})"
                    )
                promoted.append(a)
            else:
                promoted.append(a)
        return self.fn(grid, block, tuple(promoted), **kw)


class F64ShadowKernelCache:
    """KernelCache-compatible cache compiling single-source hexcore kernels in strict IEEE-754 binary64."""

    def __new__(cls, *args, **kwargs):
        from ..cuda_backend.runtime import KernelCache
        if not issubclass(cls, KernelCache):
            sub = type("F64ShadowKernelCache", (cls, KernelCache), {})
            return object.__new__(sub)
        return object.__new__(cls)

    def __init__(self, base_options=("-std=c++17", "--fmad=false"), compile_manifest=None):
        self.base_options = tuple(base_options)
        self._compile_manifest = compile_manifest
        self._modules: dict[str, Any] = {}
        self._kernels: dict[tuple[str, str], _F64WrappedKernel] = {}

    def raw_kernel(self, name: str, source: str, *, module_key: str, options=()):
        cp = _cp()
        if module_key == "hexcore.cuda_backend.recovery":
            f64_src = source
            target_name = (name[:-4] + "_f64") if name.endswith("_f32") else name
        else:
            f64_src = KG.transform_cuda_f32_to_f64(source, strict_audit=True)
            target_name = name
        opts = KG._sanitize_extra_options(options)
        opts_hash = hashlib.sha256("\0".join(opts).encode("utf-8")).hexdigest()[:12]
        src_hash = hashlib.sha256(f64_src.encode("utf-8")).hexdigest()[:16]
        mkey = f"f64_strict::{module_key}::{opts_hash}::{src_hash}"
        kkey = (mkey, target_name)
        wk = self._kernels.get(kkey)
        if wk is not None:
            return wk
        mod = self._modules.get(mkey)
        if mod is None:
            mod = cp.RawModule(code=f64_src, options=opts, backend="nvrtc")
            self._modules[mkey] = mod
        fn = mod.get_function(target_name)
        wk = _F64WrappedKernel(target_name, fn)
        self._kernels[kkey] = wk
        return wk

    def raw_kernels(self, names, source: str, *, module_key: str, options=()):
        return {n: self.raw_kernel(n, source, module_key=module_key, options=options) for n in names}

    def record_shape_origin(self, *a, **kw):
        return None


@contextlib.contextmanager
def binary64_dycore_mode():
    """Temporarily promote dycore float32 array factories, dtype checks, and container dtypes to float64."""
    with _BINARY64_MODE_LOCK:
        cp = _cp()
        from ..cuda_backend import containers

        np_proxy = _ModuleFloat64Proxy(np, np.float64)
        cp_proxy = _ModuleFloat64Proxy(cp, cp.float64)
        orig_req = containers.require_resident_array

        def req_f64(name, value, *, dtype=None, shape=None, ndim=None):
            if _is_f32_dtype(dtype):
                dtype = cp.float64
            return orig_req(name, value, dtype=dtype, shape=shape, ndim=ndim)

        patched_mods = []
        for mod in list(sys.modules.values()):
            if mod is not None and getattr(mod, "require_resident_array", None) is orig_req:
                setattr(mod, "require_resident_array", req_f64)
                patched_mods.append(mod)

        patched_dc = []
        for cname in dir(containers):
            cls = getattr(containers, cname)
            if isinstance(cls, type) and dataclasses.is_dataclass(cls) and any(
                f.name == "dtype" for f in dataclasses.fields(cls)
            ):
                orig_init = cls.__init__

                def _make_init(oi):
                    def _wrapped_init(self, *a, **kw):
                        if "dtype" in kw and _is_f32_dtype(kw["dtype"]):
                            kw["dtype"] = np.dtype(np.float64)
                        a = tuple(
                            np.dtype(np.float64) if isinstance(x, np.dtype) and _is_f32_dtype(x) else x
                            for x in a
                        )
                        return oi(self, *a, **kw)
                    return _wrapped_init

                cls.__init__ = _make_init(orig_init)
                patched_dc.append((cls, orig_init))

        patched_np_cp = []
        for mname, mod in list(sys.modules.items()):
            if mod is None or not any(mname.startswith(pref) for pref in _DYCORE_MOD_PREFIXES):
                continue
            if getattr(mod, "np", None) is np:
                setattr(mod, "np", np_proxy)
                patched_np_cp.append((mod, "np", np))
            if getattr(mod, "cp", None) is cp:
                setattr(mod, "cp", cp_proxy)
                patched_np_cp.append((mod, "cp", cp))
            if callable(getattr(mod, "_cp", None)):
                orig_cp_fn = getattr(mod, "_cp")
                setattr(mod, "_cp", lambda _p=cp_proxy: _p)
                patched_np_cp.append((mod, "_cp", orig_cp_fn))

        orig_cp_f32 = cp.float32
        orig_empty = cp.empty
        orig_zeros = cp.zeros
        orig_ones = cp.ones
        orig_full = cp.full
        orig_asarray = cp.asarray
        orig_ascontig = cp.ascontiguousarray
        orig_empty_like = cp.empty_like
        orig_zeros_like = cp.zeros_like

        def _map(d):
            return cp.float64 if _is_f32_dtype(d) else d

        cp.float32 = cp.float64
        cp.empty = lambda shape, dtype=float, order="C": orig_empty(shape, dtype=_map(dtype), order=order)
        cp.zeros = lambda shape, dtype=float, order="C": orig_zeros(shape, dtype=_map(dtype), order=order)
        cp.ones = lambda shape, dtype=None, order="C": orig_ones(shape, dtype=_map(dtype) if dtype is not None else float, order=order)
        cp.full = lambda shape, fill_value, dtype=None, order="C": orig_full(shape, fill_value, dtype=_map(dtype), order=order)
        cp.asarray = lambda a, dtype=None, order=None, blocking=False: orig_asarray(
            a,
            dtype=_map(dtype) if dtype is not None else (cp.float64 if isinstance(a, (np.ndarray, cp.ndarray)) and a.dtype == _REAL_F32 else None),
            order=order,
            blocking=blocking,
        )
        cp.ascontiguousarray = lambda a, dtype=None: orig_ascontig(
            a,
            dtype=_map(dtype) if dtype is not None else (cp.float64 if isinstance(a, (np.ndarray, cp.ndarray)) and a.dtype == _REAL_F32 else None),
        )
        cp.empty_like = lambda a, dtype=None, order="K", subok=None, shape=None: orig_empty_like(a, dtype=_map(dtype), order=order, subok=subok, shape=shape)
        cp.zeros_like = lambda a, dtype=None, order="K", subok=None, shape=None: orig_zeros_like(a, dtype=_map(dtype), order=order, subok=subok, shape=shape)
        try:
            yield
        finally:
            cp.float32 = orig_cp_f32
            cp.empty = orig_empty
            cp.zeros = orig_zeros
            cp.ones = orig_ones
            cp.full = orig_full
            cp.asarray = orig_asarray
            cp.ascontiguousarray = orig_ascontig
            cp.empty_like = orig_empty_like
            cp.zeros_like = orig_zeros_like
            for mod, attr, orig_val in patched_np_cp:
                setattr(mod, attr, orig_val)
            for cls, orig_init in patched_dc:
                cls.__init__ = orig_init
            for mod in patched_mods:
                setattr(mod, "require_resident_array", orig_req)


class _OnHost:
    """A card array of the window as built, kept on the host until :class:`F64ComparisonShadow` is made from it."""
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


def hold_window(window) -> dict[str, Any]:
    """The window's dynamics and geometry as built, with every card array copied to the host: what
    :class:`F64ComparisonShadow` is made from when its forwards are wanted only after the reverse.
    THE BREAKAGES THIS PREVENTS: cloned after the recorded forward the binary64 forward steps to NaN (120 km, 2 Dec 2026),
    and cloned before it the clone sits on the card through the whole reverse, where the window's price has no room for it."""
    memo: dict[int, Any] = {}
    return {name: promote_tree_f64(getattr(window, name), memo, hold=True) for name in ("dycore", "phys_geom", "prep_geom")}


def held_bytes(obj: Any, seen: set | None = None) -> int:
    """The host memory of a :func:`hold_window` graph (bytes), each array once."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, _OnHost):
        return int(obj.value.nbytes)
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, Mapping):
        return sum(held_bytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return sum(held_bytes(v, seen) for v in obj)
    if callable(obj) or isinstance(obj, (type, types.ModuleType)) or hasattr(obj, "raw_kernel"):
        return 0
    inside = list(getattr(obj, "__dict__", {}).values())
    for cls in type(obj).__mro__:
        slots = getattr(cls, "__slots__", ())
        inside += [getattr(obj, n) for n in ((slots,) if isinstance(slots, str) else slots) if hasattr(obj, n)]
    return sum(held_bytes(v, seen) for v in inside)


def promote_tree_f64(obj: Any, memo: dict[int, Any] | None = None, *, hold: bool = False) -> Any:
    """Deep-clone a dycore/geometry object graph promoting every float32 array & dtype to float64.  ``hold``: clone it as it
    is, each card array as a host copy (:class:`_OnHost`), which a later promotion puts on the card in float64."""
    cp = _cp()
    if memo is None:
        memo = {}
    oid = id(obj)
    if oid in memo:
        return memo[oid]

    if isinstance(obj, _OnHost):
        res = cp.asarray(obj.value, dtype=cp.float64 if obj.value.dtype == _REAL_F32 else obj.value.dtype)
        memo[oid] = res
        return res
    if hold and isinstance(obj, cp.ndarray):
        res = memo[oid] = _OnHost(np.ascontiguousarray(cp.asnumpy(obj)))
        return res
    if hold and isinstance(obj, np.ndarray):
        res = memo[oid] = obj.copy()
        return res
    if hold and isinstance(obj, (_REAL_F32_TYPE, np.dtype, cp.dtype)):
        return obj
    if isinstance(obj, cp.ndarray):
        res = cp.ascontiguousarray(obj.astype(cp.float64)) if obj.dtype == _REAL_F32 else obj.copy()
        memo[oid] = res
        return res
    if isinstance(obj, np.ndarray):
        res = np.ascontiguousarray(obj.astype(np.float64)) if obj.dtype == _REAL_F32 else obj.copy()
        memo[oid] = res
        return res
    if isinstance(obj, _REAL_F32_TYPE):
        return np.float64(float(obj))
    if isinstance(obj, (np.dtype, cp.dtype)):
        return np.dtype(np.float64) if obj == _REAL_F32 else obj
    if isinstance(obj, (int, float, str, bytes, bool, type(None))):
        return obj
    if isinstance(obj, tuple):
        res = tuple(promote_tree_f64(x, memo, hold=hold) for x in obj)
        memo[oid] = res
        return res
    if isinstance(obj, list):
        res = [promote_tree_f64(x, memo, hold=hold) for x in obj]
        memo[oid] = res
        return res
    if isinstance(obj, dict):
        # Drop any pre-populated binary32 RawKernels or cache-keyed geometry tables so
        # the cloned binary64 dycore always compiles fresh binary64 kernels via cache64.
        res = {}
        memo[oid] = res
        for k, v in obj.items():
            if isinstance(v, (cp.RawKernel, _F64WrappedKernel)) or hasattr(k, "raw_kernel"):
                continue
            res[k] = promote_tree_f64(v, memo, hold=hold)
        return res
    if isinstance(obj, (set, frozenset)):
        res = type(obj)(promote_tree_f64(x, memo, hold=hold) for x in obj)
        memo[oid] = res
        return res
    if isinstance(obj, types.MappingProxyType):
        res = types.MappingProxyType({k: promote_tree_f64(v, memo, hold=hold) for k, v in obj.items()})
        memo[oid] = res
        return res
    if callable(obj) or isinstance(obj, (type, types.ModuleType)) or hasattr(obj, "raw_kernel"):
        memo[oid] = obj
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        cls = type(obj)
        inst = object.__new__(cls)
        memo[oid] = inst
        for f in dataclasses.fields(obj):
            object.__setattr__(inst, f.name, promote_tree_f64(getattr(obj, f.name), memo, hold=hold))
        return inst
    if hasattr(obj, "__dict__"):
        cls = type(obj)
        try:
            inst = object.__new__(cls)
        except TypeError:
            memo[oid] = obj
            return obj
        memo[oid] = inst
        for k, v in obj.__dict__.items():
            object.__setattr__(inst, k, promote_tree_f64(v, memo, hold=hold))
        return inst
    if hasattr(obj, "__slots__"):
        cls = type(obj)
        try:
            inst = object.__new__(cls)
        except TypeError:
            memo[oid] = obj
            return obj
        memo[oid] = inst
        for cls_m in cls.__mro__:
            slots = getattr(cls_m, "__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sl in slots:
                if hasattr(obj, sl):
                    object.__setattr__(inst, sl, promote_tree_f64(getattr(obj, sl), memo, hold=hold))
        return inst
    return obj


class TempoPhase2F64:
    """Pure binary64 Phase-2 TEMPO wrapper using the existing AR<double> TempoGfsTwin."""

    def __init__(self, phase2_f32):
        from woof.core import constants as c
        self.nz = phase2_f32.nz
        self.dt = float(phase2_f32.dt)
        self.n_sub = phase2_f32.n_sub
        self.sub_dt = float(phase2_f32.sub_dt)
        self.mp_tend_lim = float(phase2_f32.mp_tend_lim)
        self.tile = phase2_f32.tile
        self.rt = phase2_f32.rt
        # Shallow-copy the TempoGfsTwin handle with private scratch buffers so
        # binary64 comparison forwards never mutate or release the strict f32 twin's buffers.
        tw = copy.copy(phase2_f32.tw)
        for name in (
            "_states", "_work", "_scratch_av", "_scratch_dd_h", "_scratch_dd_l",
            "_live_buf", "_remap_buf", "_slab_tag", "_slab_b", "_slab_p",
        ):
            if hasattr(tw, name):
                setattr(tw, name, None)
        tw._slab_ops = tw._slab_nb = tw._slab_np = 0
        self.tw = tw
        self.cfg = phase2_f32.cfg
        self.ctx = phase2_f32.ctx
        self.g = float(c.G)
        self.rcp = float(c.RCP)
        self.p0 = float(c.P0)
        self.call = 0                  # how many times this forward run has called it (the run sets it to 0)

    #: the switches every call takes, where a check holds them (:class:`HeldSwitches`); None: each run takes its own
    switches: HeldSwitches | None = None

    def release(self) -> None:
        cp = _cp()
        for name in (
            "_states", "_work", "_scratch_av", "_scratch_dd_h", "_scratch_dd_l",
            "_live_buf", "_remap_buf", "_slab_tag", "_slab_b", "_slab_p",
        ):
            if hasattr(self.tw, name):
                setattr(self.tw, name, None)
        self.tw._slab_ops = self.tw._slab_nb = self.tw._slab_np = 0
        cp.get_default_memory_pool().free_all_blocks()

    def forward(self, theta, pressure, z_interface, w_interface, species: Mapping[str, Any], *,
                log_branches: bool = False) -> dict:
        cp = _cp()
        from woof.ad.tempo_gfs import phase2 as P2
        from woof.ad.tempo_gfs import runtime as R
        nz, ncol = theta.shape
        th0 = cp.ascontiguousarray(theta, dtype=cp.float64).copy()
        p64 = cp.ascontiguousarray(pressure, dtype=cp.float64)
        pii64 = cp.power(p64 / self.p0, self.rcp)
        z64 = cp.ascontiguousarray(z_interface, dtype=cp.float64)
        dz64 = cp.ascontiguousarray(z64[1:] - z64[:-1], dtype=cp.float64)
        w64 = cp.ascontiguousarray(w_interface[:-1], dtype=cp.float64)
        q64 = {k: cp.ascontiguousarray(species[k], dtype=cp.float64).copy() for k in P2.SPECIES}
        th = th0.copy()
        sfc = {k: cp.zeros(ncol, dtype=cp.float64) for k in P2.SURFACE}
        logs = [] if log_branches else None
        held = None if log_branches else self.switches
        for sub in range(self.n_sub):
            f = {"t": th * pii64, "p": p64, "w": w64, "dz": dz64}
            for k in P2.SPECIES:
                f[k] = q64[k]
            out = {k: cp.empty((nz, ncol), dtype=cp.float64) for k in R.OUT_FIELDS}
            osfc = {k: cp.empty(ncol, dtype=cp.float64) for k in R.OUT_SURFACE}
            fields = {k: cp.ascontiguousarray(f[k], dtype=cp.float64) for k in R.IN_FIELDS}
            sub_logs = [] if log_branches else None
            for c0 in range(0, ncol, self.tile):
                c1 = min(ncol, c0 + self.tile)
                if log_branches:
                    rec = self.tw.record(fields, self.ctx, np.arange(c0, c1, dtype=np.int32),
                                         log_branches=True, prune=False)
                    sub_logs.append({
                        "br": rec["br"], "il": rec["il"],
                        "bcap": rec.get("bcap", 0), "icap": rec.get("icap", 0),
                        "counts": rec.get("counts"),
                    })
                elif held is not None:
                    rec = held.record(self.tw, fields, self.ctx, c0, c1, (self.call, sub))
                else:
                    rec = self.tw.record(fields, self.ctx, np.arange(c0, c1, dtype=np.int32), keep=False)
                y = rec["yout"]
                for i, k in enumerate(R.OUT_FIELDS):
                    out[k][:, c0:c1] = y[i * nz:(i + 1) * nz]
                base = len(R.OUT_FIELDS) * nz
                for i, k in enumerate(R.OUT_SURFACE):
                    osfc[k][c0:c1] = y[base + i]
            if logs is not None:
                logs.append(sub_logs)
            th = out["t"] / pii64
            for k in P2.SPECIES:
                q64[k] = out[k]
            for k in P2.SURFACE[:4]:
                sfc[k] += osfc[k]
            sfc["frozen_fraction"] = osfc["frozen_fraction"]
        self.call += 1
        lim = float(self.mp_tend_lim * self.dt)
        mpten = cp.maximum(-lim, cp.minimum(lim, th - th0))
        theta_out = th0 + mpten
        return {
            "theta": theta_out, "species": q64, "surface": sfc,
            "inside": cp.abs(th - th0) <= lim,
            "logs": logs,
        }


def _deep_copy_host_chunks(d: Mapping[int, Mapping[str, Any]]) -> dict:
    return {c: {k: (v.copy() if hasattr(v, "copy") else v) for k, v in sub.items()} for c, sub in d.items()}


def _record_radii_f64(op, k: int, atm_c: Mapping[str, Any], scal_c: Mapping[str, Any], dt: float) -> None:
    cp = _cp()
    from woof.core import constants as K
    from woof.ad.gfs_v17.radiation.step import RADII
    from woof.ad.tempo_gfs.runtime import IN_FIELDS
    op._radii_rec = None
    if not op._is_radiation_step(k, dt) or op.land is None:
        return
    T = cp.ascontiguousarray(atm_c["temperature"], cp.float64)
    nz, n = T.shape
    p = cp.ascontiguousarray(atm_c["pressure"], cp.float64)
    ex = cp.ascontiguousarray(atm_c["exner"], cp.float64)
    th = T / ex
    pii = cp.power(p / float(K.P0), float(K.RCP))
    fields = {"t": th * pii, "p": p}
    for name in ("qv", "qc", "qi", "qs", "ni"):
        fields[name] = cp.ascontiguousarray(scal_c[name], cp.float64) if name in scal_c else cp.zeros((nz, n), cp.float64)
    for name in IN_FIELDS:
        if name not in fields:
            fields[name] = cp.zeros((nz, n), cp.float64)
    land_c = cp.asarray(np.asarray(op.land, np.float32)[op.chunk_slice])
    rec = op._radii_twin(nz).record_radii(fields, land_c, np.arange(n, dtype=np.int32), keep=False)
    y = rec["yout"].reshape(3, nz, n)
    op.radii = {name: cp.ascontiguousarray(y[i], cp.float64) for i, (_, name) in enumerate(RADII)}
    op._radii_rec = (rec, th, pii, p, ex, nz, n)


class _NoLog:
    """Stands for a log the twin is not to replay: it runs free and writes its own."""
    class data:
        ptr = 0


class HeldSwitches:
    """The microphysics' switches and table indices as the first run inside :meth:`kept` took them, taken by every later one.
    The tangent and the reverse hold them, so this is the forward they are the derivative of.

    THE BREAKAGE THIS PREVENTS (240 km, 19 Dec 2026): a 1e-9 K change of the start switched 3,195 of 10,242 columns in TEMPO
    and took the lowest levels' rain in one of them from nothing to 2.6e-5 kg/kg, so J moved by 1e-4 Pa however small the
    change, and no size could say whether the derivative was right. The largest part is the fall speeds' test for rain: the
    sedimentation leaves a level with none on its floor, 1e-12 kg m-3 exactly, and the last digit decides whether it is above.
    Moved off the floor, that test alone takes the columns whose rain jumps from 138 to 52; the rest is other tests of the
    scheme, not traced. With every switch held the same change moves no field by more than 3e-8 of its largest value.

    A column whose state has left the switches' own (its cloud gone where the first run had one) can be asked for what is not a
    number. It takes its own switches for that call and is counted in ``own``. THE BREAKAGE THIS PREVENTS (120 km, 15 steps,
    19 Dec 2026): 2 of 40,962 columns stopped every forward of the check, at 1e-5 K down to 1e-8 K, and nothing was read.

    Kept on the host, each column only as many words as it has switches (79 MiB for 2 steps of 10,242 columns;
    the door's host price counts it, gfs_v17_door.HOST held_mib_per_cell_step)."""

    def __init__(self):
        self.logs: dict[tuple, dict[str, Any]] = {}
        self.own = 0                                   # column calls that could not follow the held switches

    @contextlib.contextmanager
    def kept(self):
        before = TempoPhase2F64.switches
        TempoPhase2F64.switches = self
        try:
            yield self
        finally:
            TempoPhase2F64.switches = before

    def record(self, tw, fields: Mapping[str, Any], ctx, c0: int, c1: int, at: tuple) -> dict:
        cp, cols = _cp(), np.arange(c0, c1, dtype=np.int32)
        log = self.logs.get((at, c0, c1))
        if log is None:
            # one run that counts them and one that writes them down: the twin's own log also builds its whole tape
            first = tw.record(fields, ctx, cols, keep=False, log_branches=True)
            rec = tw.record(fields, ctx, cols, keep=False, log_branches=True,
                            replay={"bcap": first["bcap"], "icap": first["icap"], "br": _NoLog, "il": _NoLog})
            self.logs[(at, c0, c1)] = {
                "bcap": int(first["bcap"]), "icap": int(first["icap"]),
                "br": _pack_columns(rec["br"], (np.asarray(rec["counts"])[:, 1] + 31) // 32),
                "il": _pack_columns(rec["il"], np.asarray(rec["counts"])[:, 2])}
            return rec
        rec = tw.record(fields, ctx, cols, keep=False, log_branches=True, replay={
            "bcap": log["bcap"], "icap": log["icap"],
            "br": cp.asarray(_unpack_columns(log["br"], (log["bcap"] + 31) // 32 + 1)),
            "il": cp.asarray(_unpack_columns(log["il"], log["icap"] + 1))})
        good = cp.isfinite(rec["yout"]).all(axis=0)
        lost = np.flatnonzero(~(good if isinstance(good, np.ndarray) else cp.asnumpy(good)))
        if lost.size:
            rec["yout"][:, cp.asarray(lost)] = tw.record(fields, ctx, cols[lost], keep=False)["yout"]
            self.own += int(lost.size)
        return rec


def _pack_columns(a, words: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(words, columns) as the words each column uses, column after column."""
    a = np.asarray(a if isinstance(a, np.ndarray) else _cp().asnumpy(a))
    return a.T[np.arange(a.shape[0]) < words[:, None]], words.astype(np.int32)


def _unpack_columns(packed: tuple[np.ndarray, np.ndarray], rows: int) -> np.ndarray:
    data, words = packed
    out = np.zeros((words.size, rows), data.dtype)
    out[np.arange(rows) < words[:, None]] = data
    return np.ascontiguousarray(out.T)


class HeldCloudDraw:
    """The radiation's random cloud sub-columns as the first run inside :meth:`kept` took them, handed to every later one.

    A sub-column is cloudy where a fixed random number is under the cloud fraction, so a forward that draws again is a
    staircase in everything that moves the cloud fraction. The tangent and the reverse hold the sub-columns, and this is
    the forward they are the derivative of (woof.ad.gfs_v17.radiation.step.HeldSampling says the same of the one step).
    Kept on the host by mesh cell: a later run may work in chunks of another width.

    What it changes, measured (240 km, 2 steps, 19 Dec 2026): at 1e-3 K the forward gives 0.984 of the gradient's prediction
    with them held and 0.975 drawn again; from 1e-9 to 1e-4 K the two read the same."""

    def __init__(self):
        self.masks: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    @contextlib.contextmanager
    def kept(self):
        from woof.ad.gfs_v17.radiation import step as RSM
        draw = RSM.run_forward

        def run_forward(f, *, ctx, radii, **kw):
            if kw.get("sampling") is None:
                kw["sampling"] = _CloudDrawOfAChunk(self, ctx, int(f[RSM.TRC].shape[2]))
            return draw(f, ctx=ctx, radii=radii, **kw)
        RSM.run_forward = run_forward
        try:
            yield self
        finally:
            RSM.run_forward = draw


class _CloudDrawOfAChunk:
    """One chunk's radiation step of a :class:`HeldCloudDraw`, with the three calls the engine makes of a HeldSampling."""

    def __init__(self, held: HeldCloudDraw, ctx: Mapping[str, Any], ncol: int):
        cells = ctx.get("cells")
        self.cells = np.arange(ncol) if cells is None else np.asarray(cells, np.int64)
        self.mesh, self.valid, self.held, self.at = int(ctx.get("nmesh") or ncol), str(ctx["valid"]), held, 0

    def _begin(self) -> None:
        self.at = 0

    def _end(self) -> None:
        pass

    def _launch(self, fn, grid, block, args) -> None:
        out, key = args[-1], (self.valid, self.at)
        self.at += 1
        words = int(out.size) // self.cells.size
        masks, have = self.held.masks.setdefault(
            key, (np.zeros((self.mesh, words), out.dtype), np.zeros(self.mesh, bool)))
        if have[self.cells].all():
            kept = masks[self.cells].reshape(out.shape)
            out[...] = kept if isinstance(out, np.ndarray) else _cp().asarray(kept)
            return
        fn(grid, block, args)
        masks[self.cells] = (out if isinstance(out, np.ndarray) else _cp().asnumpy(out)).reshape(-1, words)
        have[self.cells] = True


class F64ComparisonShadow:
    """Lazy binary64 shadow of a :class:`woof.hex.ad.gfs_v17_window.Window` for comparison forwards."""

    def __init__(self, window, built: Mapping[str, Any] | None = None):
        """``built``: the window as :func:`hold_window` kept it, when a forward has been recorded since."""
        cp = _cp()
        self.window = window
        made = built or {name: getattr(window, name) for name in ("dycore", "phys_geom", "prep_geom")}
        dyc = made["dycore"]
        bc = getattr(dyc, "cache", None)
        f64_cache = F64ShadowKernelCache(
            getattr(bc, "base_options", ("-std=c++17", "--fmad=false")),
            getattr(bc, "_compile_manifest", None),
        )
        memo: dict[int, Any] = {}
        for c in (
            bc,
            getattr(getattr(dyc, "horizontal", None), "kernel_cache", None),
            getattr(getattr(dyc, "horizontal", None), "cache", None),
        ):
            if c is not None:
                memo[id(c)] = f64_cache

        self.dycore64 = promote_tree_f64(dyc, memo)
        self.cache64 = f64_cache
        self.dycore64.cache = f64_cache
        cp_proxy = _ModuleFloat64Proxy(cp, cp.float64)
        if getattr(self.dycore64, "cp", None) is cp:
            self.dycore64.cp = cp_proxy
        # Clear every per-instance kernel/geometry cache dict on dycore64 and sub-operators
        # so no f32 RawKernel compiled during record_forward() can ever run on float64 buffers.
        for obj in (
            self.dycore64,
            getattr(self.dycore64, "horizontal", None),
            getattr(self.dycore64, "acoustic", None),
            getattr(self.dycore64, "transport", None),
            getattr(self.dycore64, "dynamics", None),
        ):
            if obj is None:
                continue
            for cname in ("cache", "kernel_cache", "_cache"):
                if hasattr(obj, cname):
                    setattr(obj, cname, f64_cache)
            if getattr(obj, "cp", None) is cp:
                obj.cp = cp_proxy
            for kattr in list(getattr(obj, "__dict__", ())):
                val = getattr(obj, kattr, None)
                if isinstance(val, dict) and (
                    kattr.endswith("kernels") or kattr == "_w_filter_geometry_v841"
                ):
                    val.clear()

        # Bind pure binary64 w-filter geometry allocation (24 bytes = struct WFilterFactor64)
        # on the cloned horizontal operator only (zero edits to shipped forecast files).
        horiz64 = getattr(self.dycore64, "horizontal", None)
        if horiz64 is not None and hasattr(horiz64, "_w_mixing_geometry_v841"):
            def _w_mixing_geometry_f64(h=horiz64):
                key = h.kernel_cache
                factors = h._w_filter_geometry_v841.get(key)
                if factors is None:
                    factors = h.cp.empty((h.max_edges, h.ncells, 6), dtype=h.cp.int32)
                    h._launch_v841(
                        "w_filter_geometry_v841_f32", h.max_edges * h.ncells,
                        (h.mesh.edges_on_cell, h.mesh.n_edges_on_cell,
                         h.mesh.cells_on_edge, h.mesh.dc_edge, h.mesh.dv_edge,
                         h.mesh.area_cell, np.int32(h.ncells),
                         np.int32(h.max_edges), factors),
                    )
                    h._w_filter_geometry_v841[key] = factors
                return factors
            horiz64._w_mixing_geometry_v841 = _w_mixing_geometry_f64

        self.phys_geom64 = promote_tree_f64(made["phys_geom"], memo)
        self.prep_geom64 = promote_tree_f64(made["prep_geom"], memo)
        if hasattr(self.prep_geom64, "sealed_device_bytes"):
            sbytes = sum(
                int(getattr(self.prep_geom64, f"_sealed_{nm}").nbytes)
                for nm in ("edges_on_cell", "n_edges_on_cell", "coeffs_reconstruct", "lat_cell", "lon_cell")
                if hasattr(self.prep_geom64, f"_sealed_{nm}")
            )
            object.__setattr__(self.prep_geom64, "sealed_device_bytes", sbytes)
            if hasattr(self.prep_geom64, "h2d"):
                object.__setattr__(self.prep_geom64.h2d, "bytes", 2 * sbytes)

        self.phase2_64 = TempoPhase2F64(window.phase2) if window.phase2 is not None else None
        self._step0_cache: dict[str, dict[str, Any]] = {}
        self.forward_columns_found: int | None = None    # a physics chunk the card had room for, once one did not fit

    @staticmethod
    def _state_fingerprint(snap: Mapping[str, Any]) -> str:
        h = hashlib.sha256()
        for key in ("rho", "rho_theta", "rho_u", "rho_w", "scalars"):
            arr = np.ascontiguousarray(np.asarray(snap[key], dtype=np.float64))
            h.update(key.encode("ascii"))
            h.update(str(arr.shape).encode("ascii"))
            h.update(arr.tobytes())
        if "time_seconds" in snap:
            h.update(b"time_seconds=present:")
            h.update(repr(float(snap["time_seconds"])).encode("ascii"))
        else:
            h.update(b"time_seconds=absent")
        return h.hexdigest()

    def _restore_state(self, snap: Mapping[str, Any]) -> None:
        cp = _cp()
        st = self.dycore64.atmosphere.state
        for key in ("rho", "rho_theta", "rho_u", "rho_w", "scalars"):
            getattr(st, key)[...] = cp.asarray(snap[key], dtype=cp.float64)
        if "time_seconds" in snap:
            st.time_seconds = float(snap["time_seconds"])
        self.dycore64._pending_v841_physics_candidate = None

    def forward_from(
        self,
        x_start: Mapping[str, Any],
        nsteps: int,
        *,
        tendency_transform: Callable[[dict], dict] | None = None,
        cache_step0_phase1: bool = False,
        branch_record=None,
    ) -> dict[str, np.ndarray]:
        """Run ``nsteps`` coupled gfs_v17 steps end-to-end in pure binary64, the physics in chunks as wide as the card
        has room for.  A branch record and the kept first step are by chunk, so those runs keep the window's own."""
        run = lambda: self._forward_from(x_start, nsteps, tendency_transform=tendency_transform,
                                         cache_step0_phase1=cache_step0_phase1, branch_record=branch_record)
        if branch_record is not None or cache_step0_phase1:
            return run()
        from .gfs_v17_window import in_wide_chunks
        return in_wide_chunks(self.window.physics_op, int(self.dycore64.atmosphere.state.rho.shape[1]), self, run)

    def _forward_from(
        self,
        x_start: Mapping[str, Any],
        nsteps: int,
        *,
        tendency_transform: Callable[[dict], dict] | None = None,
        cache_step0_phase1: bool = False,
        branch_record=None,
    ) -> dict[str, np.ndarray]:
        cp = _cp()
        from ..cuda_physics_v841 import (
            CudaPhaseOneExecutionProvenanceV841,
            CudaRawColumnPhysicsV841,
            _launch as _p_launch,
            clamp_wsm6_scalars_in_place_v841,
            couple_raw_column_physics_v841,
        )
        from ..cuda_physics_prep_v841 import prepare_mpas_to_phys_cuda_v841
        from ..lagged_heating_v841 import lagged_theta_m_rate

        win = self.window
        op = win.physics_op
        scalar_names = win.scalar_names
        dt = float(win.dt)
        nlev, ncells = tuple(self.dycore64.atmosphere.state.rho.shape)
        _MISSING = object()
        if self.phase2_64 is not None:
            self.phase2_64.call = 0
        kept = (
            op.keep, op.ck_atm, op.ck_scal, op.ck_pool,
            dict(op.carried), op.sigma, op._record_radii,
            getattr(op, "after_atm", _MISSING),
            getattr(op, "radii", _MISSING),
            getattr(op, "_radii_rec", _MISSING),
            getattr(op, "ncol", _MISSING),
            getattr(op, "_branch_recorder", _MISSING),
        )
        op.keep = False
        op._branch_recorder = branch_record
        # THE BREAKAGE THIS PREVENTS (releases 0.7.6 to 0.7.12): the window calls its radii with keep_record, this
        # stand-in did not take it, and every --check-precision f64 run over land radii stopped with a TypeError at its
        # first comparison forward.  It keeps no tape either way.
        op._record_radii = lambda k, ac, sc, dt_, *, keep_record=False: _record_radii_f64(op, k, ac, sc, dt_)
        lagged64 = None
        s0_key = self._state_fingerprint(x_start) if cache_step0_phase1 else None
        try:
            with binary64_dycore_mode():
                self._restore_state(x_start)
                self.dycore64.atmosphere.saved = self.dycore64._rebuild_saved_diagnostics()
                offset = getattr(win, "start_offset", None)
                if offset:
                    sv = self.dycore64.atmosphere.saved
                    for key, val in offset.items():
                        cur = getattr(sv, key, None)
                        if isinstance(cur, cp.ndarray):
                            cur[...] = cur + cp.asarray(val, dtype=cp.float64)

            for k in range(int(nsteps)):
                if k == 0 and s0_key is not None and s0_key in self._step0_cache:
                    entry = self._step0_cache[s0_key]
                    tend = {tk: cp.asarray(tv, dtype=cp.float64) for tk, tv in entry["tend0"].items()}
                    op.ncol = ncells
                    if entry.get("sigma") is not None:
                        op.sigma = entry["sigma"].copy()
                    op.carried = _deep_copy_host_chunks(entry["carried0"])
                    op.after_atm = _deep_copy_host_chunks(entry["after_atm0"])
                    if branch_record is not None and entry.get("branch0") is not None:
                        branch_record.restore_step_entries(entry["branch0"])
                else:
                    with binary64_dycore_mode():
                        prep = prepare_mpas_to_phys_cuda_v841(
                            self.dycore64.atmosphere,
                            scalar_names=scalar_names,
                            geometry=self.prep_geom64,
                            kernel_cache=self.cache64,
                            post_rk_wsm6=False,
                        )
                        atm = {
                            "temperature": prep.th_p * prep.pi_p,
                            "u": prep.u_p, "v": prep.v_p,
                            "pressure": prep.pres_hyd_p, "p_interface": prep.pres2_hyd_p,
                            "z_interface": prep.z_p, "exner": prep.pi_p,
                            "w": prep.w_p, "rho_dry": prep.rho_dry,
                        }
                        scal = {nm: prep.species_p[nm] for nm in scalar_names}
                    # When caching step-0 Phase-1 for subsequent branch-recorded runs, also capture step-0 switches
                    _s0_br = None
                    if k == 0 and s0_key is not None and s0_key not in self._step0_cache and branch_record is None:
                        from .gfs_v17_branches import BranchRecord
                        _s0_br = BranchRecord(ncells)
                        op._branch_recorder = _s0_br
                    try:
                        tend = op.forward_step(k, atm, scal, dt)
                    finally:
                        if _s0_br is not None:
                            op._branch_recorder = branch_record
                    if k == 0 and s0_key is not None and s0_key not in self._step0_cache:
                        src_br = branch_record if branch_record is not None else _s0_br
                        self._step0_cache[s0_key] = {
                            "tend0": {tk: cp.asnumpy(tv).copy() for tk, tv in tend.items()},
                            "sigma": op.sigma.copy() if op.sigma is not None else None,
                            "carried0": _deep_copy_host_chunks(op.carried),
                            "after_atm0": _deep_copy_host_chunks(op.after_atm),
                            "branch0": src_br.copy_step_entries(0) if src_br is not None else None,
                        }

                if tendency_transform is not None:
                    tend = tendency_transform(tend)

                with binary64_dycore_mode():
                    ext = {
                        f: cp.ascontiguousarray(tend[C.EXT_TO_TEND_KEY[f]], dtype=cp.float64)
                        for f in ET.FIELDS
                        if C.EXT_TO_TEND_KEY[f] in tend
                    }
                    st = self.dycore64.atmosphere.state
                    du = cp.zeros((nlev, ncells), dtype=cp.float64)
                    dv = cp.zeros((nlev, ncells), dtype=cp.float64)
                    dtheta = cp.zeros((nlev, ncells), dtype=cp.float64)
                    dscalars = {
                        nm: cp.zeros((nlev, ncells), dtype=cp.float64)
                        for nm in scalar_names
                        if C.FIELD_OF_SCALAR.get(nm, nm) in ET.FIELDS
                    }
                    targets = {
                        "u": du, "v": dv, "theta": dtheta,
                        **{C.FIELD_OF_SCALAR.get(nm, nm): arr for nm, arr in dscalars.items()},
                    }
                    ekern = self.cache64.raw_kernel(ET.KIND, ET.SOURCE, module_key=ET.MODULE_KEY)
                    n = nlev * ncells
                    grid = ((n + ET.THREADS - 1) // ET.THREADS,)
                    block = (ET.THREADS,)
                    for fname, earr in ext.items():
                        if fname in targets:
                            ekern(grid, block, (np.int32(n), earr, targets[fname]))
                    raw = CudaRawColumnPhysicsV841(
                        du=du, dv=dv, dtheta=dtheta, dscalars=dscalars,
                        time_seconds=float(st.time_seconds),
                        execution_provenance=CudaPhaseOneExecutionProvenanceV841.arwen_gwd_off(aggregate_executed=True),
                        scalar_names=scalar_names,
                    )
                    ef = self.dycore64.horizontal.recover_edge_fields(st.rho, st.rho_u)
                    held = couple_raw_column_physics_v841(
                        raw, state=st, scalar_names=scalar_names, geometry=self.phys_geom64,
                        rho_edge=ef.rho_edge, kernel_cache=self.cache64,
                    )
                    if lagged64 is not None:
                        held = dataclasses.replace(held, diabatic_theta=lagged64)
                    cand = self.dycore64.step_device_with_physics(held)
                    self.dycore64.atmosphere = cand.atmosphere
                    self.dycore64._pending_v841_physics_candidate = None

                    if self.phase2_64 is not None:
                        clamp_wsm6_scalars_in_place_v841(
                            self.dycore64.atmosphere.state.scalars,
                            scalar_names=scalar_names,
                            kernel_cache=self.cache64,
                        )
                        theta_m_before = self.dycore64.atmosphere.saved.theta_m
                        prep2 = prepare_mpas_to_phys_cuda_v841(
                            self.dycore64.atmosphere,
                            scalar_names=scalar_names,
                            geometry=self.prep_geom64,
                            kernel_cache=self.cache64,
                            post_rk_wsm6=True,
                            phase2_only=True,
                        )
                        view = prep2.wsm6_input_view()
                        from woof.ad.tempo_gfs.phase2 import SPECIES as T_SPECIES
                        sp_in = {kk: view.species[kk] for kk in T_SPECIES}

                if branch_record is not None:
                    branch_record.record_dycore_step(int(k), self.dycore64.atmosphere.state.scalars, scalar_names)
                if self.phase2_64 is not None:
                    if branch_record is not None:
                        rec2 = self.phase2_64.forward(
                            prep2.th_p, prep2.pres_p, prep2.z_p, prep2.w_p, sp_in, log_branches=True,
                        )
                        branch_record.record_tempo_step(int(k), rec2, ncells, int(self.phase2_64.tile))
                    else:
                        rec2 = C.in_wide_tiles(
                            self.phase2_64, getattr(win, "phase2_forward_tile", 0) or self.phase2_64.tile,
                            lambda: self.phase2_64.forward(prep2.th_p, prep2.pres_p, prep2.z_p, prep2.w_p, sp_in))
                    with binary64_dycore_mode():
                        prep2.th_p[...] = rec2["theta"]
                        for kk in T_SPECIES:
                            sp_in[kk][...] = rec2["species"][kk]
                        st2 = self.dycore64.atmosphere.state
                        rvord64 = _RV_OVER_RD_F64
                        lagged64 = lagged_theta_m_rate(
                            theta_m_before=theta_m_before, theta_after=prep2.th_p,
                            qv_after=sp_in["qv"], dt=dt, rvord=rvord64, kernel_cache=self.cache64,
                        )
                        count = nlev * ncells
                        water_names = tuple(nm for nm in scalar_names if nm in sp_in)
                        water_ptrs = cp.asarray([sp_in[nm].data.ptr for nm in water_names], dtype=cp.uint64)
                        dummy_rad = cp.zeros((1,), dtype=cp.uint64)
                        cand_rt = cp.empty_like(st2.rho_theta)
                        cand_sc = cp.empty((len(water_names), nlev, ncells), dtype=cp.float64)
                        invalid = cp.zeros((1,), dtype=cp.int32)
                        _p_launch(self.cache64, "recover_wsm6_v841_f32", count, (
                            np.int32(count), np.int32(len(water_names)), np.int32(0), np.float64(rvord64),
                            st2.rho, prep2.th_p, water_ptrs, dummy_rad, cand_rt, cand_sc, invalid,
                        ))
                        if int(invalid.get().item()) != 0:
                            raise FloatingPointError(
                                f"binary64 Phase-2 recovery refused non-finite candidate at step {k} (invalid={int(invalid.get().item())})"
                            )
                        _p_launch(self.cache64, "commit_wsm6_state_v841_f32", count, (
                            np.int32(count), np.int32(len(water_names)), cand_rt, cand_sc, st2.rho_theta, st2.scalars,
                        ))
                        self.dycore64.atmosphere.saved = self.dycore64._rebuild_saved_diagnostics()
                    self.phase2_64.release()
                    op.after_microphysics(k, rec2["surface"], dt)

            cp.cuda.Stream.null.synchronize()
            st_end = self.dycore64.atmosphere.state
            out = {
                k: cp.asnumpy(getattr(st_end, k)).copy()
                for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")
            }
            for k, arr in out.items():
                nonfinite = int((~np.isfinite(arr)).sum())
                if nonfinite > 0:
                    raise FloatingPointError(
                        f"binary64 comparison forward produced {nonfinite} non-finite entries in {k!r}"
                    )
            return out
        finally:
            (
                op.keep, op.ck_atm, op.ck_scal, op.ck_pool,
                op.carried, op.sigma, op._record_radii,
                orig_after_atm, orig_radii, orig_radii_rec, orig_ncol, orig_br,
            ) = kept
            for attr_name, orig_val in (
                ("after_atm", orig_after_atm),
                ("radii", orig_radii),
                ("_radii_rec", orig_radii_rec),
                ("ncol", orig_ncol),
                ("_branch_recorder", orig_br),
            ):
                if orig_val is _MISSING:
                    if hasattr(op, attr_name):
                        delattr(op, attr_name)
                else:
                    setattr(op, attr_name, orig_val)


def same_model_parity(x_f32: Mapping[str, Any], x_f64: Mapping[str, Any],
                      j_f32: float, j_f64: float) -> dict:
    """Summarize binary64 vs binary32 same-model parity for receipt provenance."""
    if not np.isfinite(float(j_f32)):
        raise FloatingPointError(f"binary32 reference objective is non-finite: J0_f32={j_f32!r}")
    if not np.isfinite(float(j_f64)):
        raise FloatingPointError(f"binary64 comparison objective is non-finite: J0_f64={j_f64!r}")
    fields = {}
    for key in ("rho", "rho_theta", "rho_u", "rho_w", "scalars"):
        a = np.asarray(x_f32[key], np.float64)
        b = np.asarray(x_f64[key], np.float64)
        ref_nonfinite = int((~np.isfinite(a)).sum())
        if ref_nonfinite > 0:
            raise FloatingPointError(
                f"binary32 reference field {key!r} contains {ref_nonfinite} non-finite entries"
            )
        nans = int(np.isnan(b).sum())
        nonfinite = int((~np.isfinite(b)).sum())
        if nonfinite > 0:
            raise FloatingPointError(
                f"binary64 comparison field {key!r} contains {nonfinite} non-finite entries (nans={nans})"
            )
        rel_l2 = float(np.linalg.norm(b - a) / max(np.linalg.norm(a), 1e-300))
        scale = max(float(np.max(np.abs(a))), 1e-300)
        max_rel = float(np.max(np.abs(b - a)) / scale)
        fields[key] = {"nans": nans, "nonfinite": nonfinite, "rel_l2": rel_l2, "max_abs_over_max": max_rel}
    return {
        "J0_f32": float(j_f32),
        "J0_f64": float(j_f64),
        "abs_diff_J0": abs(float(j_f64) - float(j_f32)),
        "rel_diff_J0": abs(float(j_f64) - float(j_f32)) / max(abs(float(j_f32)), 1e-300),
        "fields": fields,
    }

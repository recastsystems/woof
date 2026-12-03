# SPDX-License-Identifier: Apache-2.0
"""The GFS v17 surface twins as slots of the gfs_v17 step twin (woof.ad.gfs_v17.step; experimental, opt-in).

Each class wraps one bound slot of woof.core.gfs_v17_bind: it moves the recorded pre-slot pool into the
kernel's arguments exactly as the binding does (``GfsV17Bindings._sfc`` through ``surface_map()``, ``nsst``,
``sfc_sice``), runs the generated tangent-linear or adjoint of the kernel (woof.ad.gfsv17.surface) and moves the
derivatives back.  The pool bookkeeping of the binding is linear (copies, row views); its adjoint here is the
transpose of those copies: a scheme argument the binding writes back (intent out or inout) is overwritten in the
pool, so its pool adjoint is replaced by the adjoint the kernel gives its input; an intent-in argument keeps its pool
adjoint and receives the kernel's.  Integer and logical arguments carry no derivative.

``GFS_surface_generic_post``'s lssav buckets of the land model (``_generic_post_land``: sums of Noah-MP outputs times
dtf, and a copy) are written here as their transpose (HAND: bookkeeping with no kernel).
"""
from __future__ import annotations

import numpy as np

from woof.ad.gfs_v17.interstitials import SlotTwin
from woof.core import gfs_v17_bind as B

_KERNEL_FILES = ("file:core/kernels/gfs_surface.cu", "file:core/kernels/satmedmf_common.cuh",
                 "file:core/kernels/gfs_physcons.cuh")


def _settings():
    from woof.core.gfs_surface import GfsSurfaceSettings
    return GfsSurfaceSettings(precision="double")


def _ad_prec():
    from woof.ad.gfs_v17.pool import default_ad_dtype
    import numpy as _np
    return "float32" if _np.dtype(default_ad_dtype()) == _np.float32 else "float64"



# Static grid / land-sea mask / integer-flag fields carried as reals in the CCPP pool:
# they have no derivative and must not be perturbed as active inputs (surface twin fix, 1 Dec 2026).
_FIXED_INPUTS = frozenset({
    "land_area_fraction",
    "lake_area_fraction",
    "sea_area_fraction",
    "land_area_fraction_for_microphysics",
    "area_type",
    "sine_of_latitude",
    "cell_area",
    "vegetation_area_fraction",
    "max_vegetation_area_fraction",
    "perturbation_of_momentum_roughness_length",
    "perturbation_of_heat_to_momentum_roughness_length_ratio",
    "precipitation_type",
    "control_for_diurnal_thermocline_calculation",
    "surface_roughness_length_from_wave_model",
    "x_ocean_current",
    "y_ocean_current",
})

def _real(a) -> bool:
    return a.get("type", "real") == "real"


def _dv(pool, std):
    """The derivative array of ``std`` in a derivative pool, or None where the recorded forward pool has no
    array for it (no derivative exists to carry)."""
    try:
        return pool(std)
    except KeyError:
        return None


class _SurfaceSlot(SlotTwin):
    stem = ""
    scheme = ""
    switches = ("the branches of the forward's trajectory: stability regimes, the surface-loop flags, limiters, "
                "fpvs bins; surface fractions exactly at 0 or 1 sit on their switch")

    # --------------------------------------------------------------------------------------- layout
    @classmethod
    def smap(cls) -> dict:
        return B.surface_map()[cls.scheme]

    @classmethod
    def _names(cls):
        m = cls.smap()
        reads = [a["standard_name"] for a in m.values()]
        ins = [a["standard_name"] for a in m.values() if _real(a) and a["standard_name"] not in _FIXED_INPUTS]
        outs = [a["standard_name"] for a in m.values() if _real(a) and a["intent"] in ("out", "inout") and a["standard_name"] not in _FIXED_INPUTS]
        return tuple(dict.fromkeys(reads)), tuple(dict.fromkeys(ins)), tuple(dict.fromkeys(outs))

    def __init__(self):
        self._twin = None

    force_fp64 = False

    def _slot_prec(self):
        return "float64" if self.force_fp64 else _ad_prec()

    def _surface_twin(self, n):
        import threading
        import cupy as cp
        from .surface import SurfaceTwin
        prec = self._slot_prec()
        cache = getattr(self, "_twin_cache", None)
        if cache is None:
            cache = self._twin_cache = {}
        _sptr = int(cp.cuda.get_current_stream().ptr) if hasattr(cp.cuda, "get_current_stream") else 0
        _tid = threading.get_ident() if _sptr <= 2 else 0
        key = (int(cp.cuda.Device().id), _sptr, _tid, int(n), prec)
        tw = cache.get(key)
        if tw is None:
            tw = SurfaceTwin(n, precision=prec)
            if len(cache) >= 8:
                cache.clear()
            cache[key] = tw
        return tw

    def _n(self, f):
        for a in self.smap().values():
            v = B.get(f, a["standard_name"])
            if v is not None and getattr(v, "ndim", 0) == 1:
                return int(v.shape[0])
        raise KeyError(f"{self.slot}: the recorded pool holds none of the slot's column arrays")

    def _build(self, f):
        """The surface buffer the binding hands the kernel (rows not argued stay as the twin found them: zeros)."""
        import cupy as cp
        from woof.core.gfs_surface import FIELDS, INDEX
        n = self._n(f)
        dt = cp.float32 if self._slot_prec() == "float32" else cp.float64
        S = cp.zeros((len(FIELDS), n), dtype=dt)
        for fld, a in self.smap().items():
            v = B.get(f, a["standard_name"])
            if v is not None:
                S[INDEX[fld]] = cp.asarray(v, dtype=dt)
        self._extra_in(f, S, INDEX)
        return S, n

    def _extra_in(self, f, S, INDEX):
        pass

    def args(self, f) -> tuple:
        raise NotImplementedError

    # --------------------------------------------------------------------------------------- tl / ad
    def tl(self, f, d):
        if not self.outputs:
            return
        import cupy as cp
        from woof.core.gfs_surface import INDEX
        S, n = self._build(f)
        dS = cp.zeros_like(S)
        for fld, a in self.smap().items():
            v = _dv(d, a["standard_name"]) if _real(a) and a["standard_name"] not in _FIXED_INPUTS and B.get(f, a["standard_name"]) is not None else None
            if v is not None:
                dS[INDEX[fld]] = v
        self._extra_tl_in(f, d, dS, INDEX)
        _, dY = self._surface_twin(n).tl(self.stem, S, dS, self.args(f))
        for fld, a in self.smap().items():       # in .meta order; the binding's last write of a name wins
            if _real(a) and a["intent"] in ("out", "inout"):
                v = _dv(d, a["standard_name"])
                if v is not None:
                    v[...] = dY[INDEX[fld]]
        self._extra_tl_out(f, d, dY, INDEX)

    def ad(self, f, a):
        if not self.outputs:
            return
        import cupy as cp
        from woof.core.gfs_surface import INDEX
        S, n = self._build(f)
        m = self.smap()
        Yb = cp.zeros_like(S)
        last = {}
        for fld, arg in m.items():
            if _real(arg) and arg["intent"] in ("out", "inout"):
                last[arg["standard_name"]] = fld
        self._extra_ad_out(f, a, Yb, INDEX, last)
        for std, fld in last.items():
            v = _dv(a, std)
            if v is not None:
                Yb[INDEX[fld]] += v
        _, Xb = self._surface_twin(n).ad(self.stem, S, Yb, self.args(f))
        for std in last:                           # overwritten in the pool by the slot
            v = _dv(a, std)
            if v is not None:
                v[...] = 0.0
        for fld, arg in m.items():
            if _real(arg) and arg["standard_name"] not in _FIXED_INPUTS and B.get(f, arg["standard_name"]) is not None:
                v = _dv(a, arg["standard_name"])
                if v is not None:
                    v[...] += Xb[INDEX[fld]]
        self._extra_ad_in(f, a, Xb, INDEX)

    def _extra_tl_in(self, f, d, dS, INDEX):
        pass

    def _extra_tl_out(self, f, d, dY, INDEX):
        pass

    def _extra_ad_out(self, f, a, Yb, INDEX, last):
        pass

    def _extra_ad_in(self, f, a, Xb, INDEX):
        pass


def _slot(name, stem, method, args_fn, base=_SurfaceSlot, **extra):
    reads, ins, outs = (), (), ()
    cls = type(name, (base,), dict(
        slot=name, scheme=name, stem=stem,
        forward=_KERNEL_FILES + ("GfsV17Bindings._sfc", "GfsV17Bindings.bindings", f"file:core/gfs_surface.py"),
        args=lambda self, f: args_fn(f), **extra))
    reads, ins, outs = cls._names()
    cls.reads = reads + tuple(extra.get("extra_reads", ()))
    cls.inputs = ins + tuple(extra.get("extra_inputs", ()))
    cls.outputs = outs + tuple(extra.get("extra_outputs", ()))
    return cls


def _i(v):
    return np.int32(v)


def _iteration(f):
    return int(f.get("__iteration__", 1))


def _kdt(f):
    return int(B.scalar(f, "index_of_timestep"))


def _dtf(f):
    return float(B.scalar(f, "timestep_for_dynamics"))


def _table():
    from woof.core.gfs_surface import _fpvs_table
    return _fpvs_table()


def _err():
    import cupy as cp
    return cp.zeros(1, dtype=cp.int32)


s = _settings()


class _GenericPre(_SurfaceSlot):
    def _extra_in(self, f, S, INDEX):
        import cupy as cp
        S[INDEX["phil1"]] = B.need(f, "geopotential", self.slot)[0]
        S[INDEX["vegtype"]] = cp.asarray(B.need(f, "vegetation_type_classification", self.slot), dtype=S.dtype)

    def _extra_tl_in(self, f, d, dS, INDEX):
        dS[INDEX["phil1"]] = d("geopotential")[0]

    def _extra_ad_in(self, f, a, Xb, INDEX):
        a("geopotential")[0] += Xb[INDEX["phil1"]]


class _SfcDiff(_SurfaceSlot):
    """sfc_diff reads the vegetation type from the surface buffer as GFS_surface_generic_pre recoded it (the land
    branch's roughness by type): the binding keeps that row in the pool (gfs_v17_bind.SURFACE_VEGTYPE) and the twin
    reads it there, so its branches are the forward's.  A pool without it is refused by name (a zero type would take
    the roughness of another branch)."""

    def _extra_in(self, f, S, INDEX):
        import cupy as cp
        vt = B.get(f, B.SURFACE_VEGTYPE)
        if vt is None:
            raise KeyError(f"{self.slot}: the recorded pool has no {B.SURFACE_VEGTYPE} (the surface buffer's "
                           "vegetation type after GFS_surface_generic_pre), so the twin cannot take the forward's branch")
        S[INDEX["vegtype"]] = cp.asarray(vt, dtype=S.dtype)


_DIAG = (("air_temperature_at_lowest_model_layer_for_diag", "t1"),
         ("water_vapor_specific_humidity_at_lowest_model_layer_for_diag", "q1"),
         ("x_wind_at_lowest_model_layer_for_diag", "u1"),
         ("y_wind_at_lowest_model_layer_for_diag", "v1"))


_BUCKETS = (("evbsa", ("evbs",)), ("evcwa", ("evcw",)), ("transa", ("trans",)), ("sbsnoa", ("sbsno",)),
            ("snowca", ("snowc",)), ("snohfa", ("snohf",)), ("srunoff", ("runof",)), ("tecan", ("ecan",)),
            ("tetran", ("etran",)), ("tedir", ("edir",)), ("paha", ("pah",)), ("runoff", ("drain", "runof")))


def _land_buckets(f):
    """HAND twin of gfs_v17_bind._generic_post_land (pinned by its source): acc += sum(rates) * dtf for each lssav
    bucket the pool holds, and twa = waxy.  Returns (dtf, [(acc, [rates])], copy or None) or None."""
    if not bool(B.scalar(f, "flag_for_diagnostics")):
        return None
    n = B.local_to_standard("GFS_surface_generic_post")
    dtf = float(B.scalar(f, "timestep_for_dynamics"))
    out = []
    for acc, rates in _BUCKETS:
        if B.get(f, n[acc]) is not None and all(B.get(f, n[r]) is not None for r in rates):
            out.append((n[acc], [n[r] for r in rates]))
    cpy = (n["twa"], n["waxy"]) if B.get(f, n["waxy"]) is not None else None
    return dtf, out, cpy


def _bucket_reads():
    n = B.local_to_standard("GFS_surface_generic_post")
    names = ["flag_for_diagnostics", "timestep_for_dynamics", n["twa"], n["waxy"]]
    for acc, rates in _BUCKETS:
        names += [n[acc]] + [n[r] for r in rates]
    return tuple(names)


class _GenericPost(_SurfaceSlot):
    """Also the step-start copies to the *_for_diag names (GFS_surface_generic_post.F90:114-117) and the land
    model's lssav buckets (gfs_v17_bind._generic_post_land; HAND: sums and a copy, no kernel)."""

    def _extra_tl_out(self, f, d, dY, INDEX):
        for diag, start in _DIAG:
            d(diag)[...] = dY[INDEX[start]]
        lb = _land_buckets(f)
        if lb is not None:
            dtf, buckets, cpy = lb
            for acc, rates in buckets:
                d(acc)[...] = d(acc) + sum(d(r) for r in rates) * dtf
            if cpy is not None:
                d(cpy[0])[...] = d(cpy[1])

    def _extra_ad_out(self, f, a, Yb, INDEX, last):
        lb = _land_buckets(f)
        if lb is not None:                      # reverse of the forward: the copy, then the buckets
            dtf, buckets, cpy = lb
            if cpy is not None:
                g = a(cpy[0]).copy()
                a(cpy[0])[...] = 0.0
                a(cpy[1])[...] += g
            for acc, rates in reversed(buckets):
                g = a(acc)
                for r in rates:
                    a(r)[...] += g * dtf
        for diag, start in _DIAG:
            Yb[INDEX[start]] += a(diag)
            a(diag)[...] = 0.0


_SPECS = [
    ("GFS_surface_generic_pre", "gfs_generic_pre", lambda f: (_i(s.ivegsrc), _i(s.isot)), _GenericPre,
     dict(extra_reads=("geopotential", "vegetation_type_classification"), extra_inputs=("geopotential",))),
    ("GFS_surface_composites_pre", "gfs_composites_pre",
     lambda f: (_i(s.frac_grid), _i(0), _i(0), _i(_kdt(f)), np.float64(s.min_lakeice), np.float64(s.min_seaice)),
     _SurfaceSlot, dict(extra_reads=("index_of_timestep",))),
    ("GFS_surface_composites_inter", "gfs_composites_inter", lambda f: (), _SurfaceSlot, {}),
    ("sfc_diff", "gfs_sfc_diff",
     lambda f: (_i(s.ivegsrc), _i(s.sfc_z0_type), _i(s.redrag), _i(0), _i(s.thsfc_loc), _err()), _SfcDiff,
     dict(extra_reads=(B.SURFACE_VEGTYPE,))),
    ("GFS_surface_loop_control_part1", "gfs_loop_part1", lambda f: (_i(_iteration(f)),), _SurfaceSlot, {}),
    ("GFS_surface_loop_control_part2", "gfs_loop_part2",
     lambda f: (_i(_iteration(f)), _i(s.lsm_is_noahmp), _i(s.nstf_name1)), _SurfaceSlot, {}),
    ("GFS_surface_composites_post", "gfs_composites_post",
     lambda f: (_i(s.frac_grid), _i(s.thsfc_loc), _i(s.lheatstrg), np.float64(s.h0facu), np.float64(s.h0facs)),
     _SurfaceSlot, {"force_fp64": True}),
    ("sfc_diag", "gfs_sfc_diag", lambda f: (_i(0), _i(s.thsfc_loc), _table()), _SurfaceSlot, {}),
    ("sfc_diag_post", "gfs_sfc_diag_post", lambda f: (_i(s.lsm_is_noahmp), _i(s.opt_diag), _i(1)), _SurfaceSlot, {}),
    ("GFS_surface_generic_post", "gfs_generic_post",
     lambda f: (_i(1), _i(s.lheatstrg), np.float64(_dtf(f)), np.float64(s.h0facu), np.float64(s.h0facs)),
     _GenericPost, dict(extra_reads=("timestep_for_dynamics",) + _bucket_reads(),
                        extra_outputs=tuple(dg for dg, _ in _DIAG))),
]

TWINS = {}
for _name, _stem, _args, _base, _extra in _SPECS:
    TWINS[_name] = _slot(_name, _stem, None, _args, base=_base, **_extra)


# ------------------------------------------------------------------------------------------------ NSST
class SfcNst(SlotTwin):
    """sfc_nst_pre + sfc_nst + sfc_nst_post as one pass (gfs_v17_bind FUSED), as GfsV17Bindings.nsst calls it."""
    slot = "sfc_nst_pre"
    forward = ("file:ocean/nsst/nsst.cu", "file:core/kernels/glibc_flt64.cuh", "GfsV17Bindings.nsst")
    switches = ("warm-layer onset (ifd) and the Richardson-number onset, convective depth branches, the warm-layer "
                "depth limits, cool-skin limits, fpvs bins: the trajectory's branches")

    @staticmethod
    def _std():
        names = {}
        for sch in ("sfc_nst_post", "sfc_nst", "sfc_nst_pre"):
            names.update(B.local_to_standard(sch))
        return names

    def __init__(self):
        self._twin = None

    @classmethod
    def _rows(cls):
        from woof.ocean import nsst
        nm = cls._std()
        return [nm[k] for k in nsst.INPUTS], [nm[k] for k in nsst.STATE], nm

    def _setup(self, f):
        import cupy as cp
        from woof.ocean import nsst
        from .surface import NsstTwin
        ins, sts, nm = self._rows()
        prec = _ad_prec()
        dt = cp.float32 if prec == "float32" else cp.float64
        X = cp.stack([cp.asarray(B.need(f, k, "sfc_nst"), dtype=dt) for k in ins + sts])
        lake = B.get(f, nm.get("use_lake_model", "flag_for_using_lake_model"))
        flags = nsst.flags(B.need(f, "flag_nonzero_wet_surface_fraction", "sfc_nst"),
                           B.need(f, "flag_for_iteration", "sfc_nst"), B.need(f, "flag_for_guess_run", "sfc_nst"),
                           None if lake is None else (lake > 0))
        n = X.shape[1]
        cache = getattr(self, "_twin_cache", None)
        if cache is None:
            cache = self._twin_cache = {}
        import threading
        _sptr = int(cp.cuda.get_current_stream().ptr) if hasattr(cp.cuda, "get_current_stream") else 0
        _tid = threading.get_ident() if _sptr <= 2 else 0
        key = (int(cp.cuda.Device().id), _sptr, _tid, int(n), prec)
        tw = cache.get(key)
        if tw is None:
            tw = NsstTwin(n, precision=prec)
            if len(cache) >= 8:
                cache.clear()
            cache[key] = tw
        scal = NsstTwin.scalars(flags, timestep=float(B.scalar(f, nm["timestep"])),
                                kdt=int(B.scalar(f, "index_of_timestep")), solhr=float(B.scalar(f, "forecast_utc_hour")))
        return X, scal, ins, sts, tw

    def tl(self, f, d):
        import cupy as cp
        X, scal, ins, sts, tw = self._setup(f)
        dX = cp.stack([d(k) for k in ins + sts]).astype(X.dtype)
        _, dY = tw.tl(X, dX, scal)
        for k, std in enumerate(sts):
            d(std)[...] = dY[k]

    def ad(self, f, a):
        import cupy as cp
        X, scal, ins, sts, tw = self._setup(f)
        Yb = cp.stack([a(k) for k in sts]).astype(X.dtype)
        _, Xb = tw.ad(X, Yb, scal)
        for std in sts:
            a(std)[...] = 0.0
        for k, std in enumerate(ins + sts):
            a(std)[...] += Xb[k]


def _nsst_names():
    ins, sts, nm = SfcNst._rows()
    reads = tuple(dict.fromkeys(ins + sts + ["flag_nonzero_wet_surface_fraction", "flag_for_iteration",
                                             "flag_for_guess_run", nm.get("use_lake_model", "flag_for_using_lake_model"),
                                             nm["timestep"], "index_of_timestep", "forecast_utc_hour"]))
    return reads, tuple(k for k in dict.fromkeys(ins + sts) if k not in _FIXED_INPUTS), tuple(k for k in dict.fromkeys(sts) if k not in _FIXED_INPUTS)


SfcNst.reads, SfcNst.inputs, SfcNst.outputs = _nsst_names()
TWINS["sfc_nst_pre"] = SfcNst


# ------------------------------------------------------------------------------------------------ sea ice
class SfcSice(SlotTwin):
    """sfc_sice_run, kice 2, as GfsV17Bindings.sfc_sice calls gfs_sice_ocean.sfc_sice."""
    slot = "sfc_sice"
    forward = ("file:core/kernels/gfs_sice_ocean.cu", "file:core/gfs_sice_ocean.py", "GfsV17Bindings.sfc_sice")
    switches = "ice skin capped at melting, snow melting out, ice thickness limits, fpvs bins: the trajectory's branches"

    def __init__(self):
        self._twin = None

    @staticmethod
    def _rows():
        from woof.core import gfs_sice_ocean as so
        nm = B.local_to_standard("sfc_sice")
        return [(k, nm["tiice"] if k in ("tiice1", "tiice2") else nm[k.lower()]) for k in so.SICE_IN + so.SICE_INOUT], nm

    @staticmethod
    def _view(pool, k, std):
        v = pool(std) if callable(pool) else B.get(pool, std)
        if k == "tiice1":
            return v[0]
        if k == "tiice2":
            return v[1]
        return v

    def _setup(self, f):
        import cupy as cp
        from .surface import SiceTwin
        rows, nm = self._rows()
        prec = _ad_prec()
        dt = cp.float32 if prec == "float32" else cp.float64
        X = cp.stack([cp.asarray(self._view(f, k, std), dtype=dt) for k, std in rows])
        n = X.shape[1]
        cache = getattr(self, "_twin_cache", None)
        if cache is None:
            cache = self._twin_cache = {}
        import threading
        _sptr = int(cp.cuda.get_current_stream().ptr) if hasattr(cp.cuda, "get_current_stream") else 0
        _tid = threading.get_ident() if _sptr <= 2 else 0
        key = (int(cp.cuda.Device().id), _sptr, _tid, int(n), prec)
        tw = cache.get(key)
        if tw is None:
            tw = SiceTwin(n, precision=prec)
            if len(cache) >= 8:
                cache.clear()
            cache[key] = tw
        scal = tw.scalars(B.need(f, nm["flag_iter"], "sfc_sice"), B.need(f, nm["use_lake_model"], "sfc_sice"),
                          B.need(f, nm["islmsk"], "sfc_sice"), delt=float(B.scalar(f, nm["delt"])),
                          thsfc_loc=bool(B.scalar(f, nm["thsfc_loc"])))
        return X, scal, rows, tw

    def forward_difference_hp(self, f, name, v, sizes=(1e-6, 1e-8), side=0):
        """Centred differences of the slot's forward along ``v`` in the input ``name`` (a CCPP standard name), from
        the forward kernel's own source evaluated in binary128 on the processor: {size: {output standard name:
        host array}}.  For a gate to consult where a binary64 difference cannot show the forward's shape at the
        state: a few parts in 1e12 of a 270 K ice temperature (sice_host_probe's docstring).  ``side`` +1 or -1:
        the forward or backward one-sided slopes instead.  Raises host_probe.HostProbeUnavailable, with the
        reason, where the probe cannot be built; it never answers in binary64."""
        import cupy as cp
        import numpy as np
        from . import sice_host_probe as SP
        if name not in self.inputs:
            raise KeyError(f"{name} is not an active input of {self.slot}")
        rows, nm = self._rows()

        def host(a):
            return cp.asnumpy(a) if isinstance(a, cp.ndarray) else np.asarray(a)

        X = np.stack([np.asarray(host(self._view(f, k, std)), dtype=np.float64) for k, std in rows])
        v = np.asarray(host(v), dtype=np.float64).reshape(host(B.get(f, name)).shape)
        dX = np.zeros_like(X)
        for j, (k, std) in enumerate(rows):
            if std == name:
                dX[j] = v[0] if k == "tiice1" else v[1] if k == "tiice2" else v
        flags = tuple(host(B.need(f, nm[key], "sfc_sice")) for key in ("flag_iter", "use_lake_model", "islmsk"))
        delt, thsfc = float(B.scalar(f, nm["delt"])), bool(B.scalar(f, nm["thsfc_loc"]))
        probe = SP.SiceHostProbe()
        out = {}
        for h in sizes:
            Y = probe.difference(X, flags, dX, h, delt=delt, thsfc_loc=thsfc, side=side)
            r = {}
            for j, (k, std) in enumerate(rows[15:]):
                if std in _FIXED_INPUTS:
                    continue
                if k in ("tiice1", "tiice2"):
                    r.setdefault(std, np.zeros(host(B.get(f, std)).shape))[0 if k == "tiice1" else 1] = Y[j]
                else:
                    r[std] = Y[j]
            out[h] = r
        return out

    def tl(self, f, d):
        import cupy as cp
        X, scal, rows, tw = self._setup(f)
        dX = cp.stack([self._view(d, k, std) for k, std in rows]).astype(X.dtype)
        _, dY = tw.tl(X, dX, scal)
        for j, (k, std) in enumerate(rows[15:]):
            self._view(d, k, std)[...] = dY[j]

    def ad(self, f, a):
        import cupy as cp
        X, scal, rows, tw = self._setup(f)
        Yb = cp.stack([self._view(a, k, std) for k, std in rows[15:]]).astype(X.dtype)
        _, Xb = tw.ad(X, Yb, scal)
        for k, std in rows[15:]:
            self._view(a, k, std)[...] = 0.0
        for j, (k, std) in enumerate(rows):
            self._view(a, k, std)[...] += Xb[j]


def _sice_names():
    rows, nm = SfcSice._rows()
    stds = list(dict.fromkeys(std for _, std in rows))
    outs = list(dict.fromkeys(std for _, std in rows[15:]))
    reads = tuple(dict.fromkeys(stds + [nm["flag_iter"], nm["use_lake_model"], nm["islmsk"], nm["delt"], nm["thsfc_loc"]]))
    return reads, tuple(k for k in stds if k not in _FIXED_INPUTS), tuple(k for k in outs if k not in _FIXED_INPUTS)


SfcSice.reads, SfcSice.inputs, SfcSice.outputs = _sice_names()
TWINS["sfc_sice"] = SfcSice


def _generic_post_buckets():
    gp = TWINS["GFS_surface_generic_post"]
    n = B.local_to_standard("GFS_surface_generic_post")
    gp.forward = gp.forward + ("GfsV17Bindings._generic_post_land",)
    accs = tuple(n[acc] for acc, _ in _BUCKETS)
    rates = tuple(n[r] for _, rs in _BUCKETS for r in rs)
    gp.inputs = tuple(dict.fromkeys(gp.inputs + accs + rates + (n["waxy"],)))
    gp.outputs = tuple(dict.fromkeys(gp.outputs + accs + (n["twa"],)))


_generic_post_buckets()

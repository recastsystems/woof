# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 step after the microphysics, with its tangent-linear and adjoint (experimental, opt-in).

In a gfs_v17 forecast the column route runs TEMPO after the dynamics and then hands its surface precipitation to
the GFS host: :meth:`woof.core.gfs_v17_host.GfsV17Host.after_microphysics` runs GFS_MP_generic_post and
maximum_hourly_diagnostics on the host's pool.  That is where the step's rain reaches the land surface: the
precipitation amount and type (``tprcp``, ``srflag``) and the amounts and rates Noah-MP reads on the NEXT step
(``*prv``, ``d*prv``) are written there, with the accumulations, the buckets, precipitable water and the hourly
maxima.

THE BREAKAGE THIS PREVENTS: a coupled gfs_v17 step without this piece leaves the land surface of every later step
on the start file's precipitation, in the forward and in the derivative: no sensitivity of soil moisture or of the
surface fluxes to the moisture that rained out one step earlier.

FORWARD.  :meth:`AfterMicrophysics.record` calls the host's own method on the pool it is given (the forecast's
code, not a copy of it), after forming the method's arguments from TEMPO's surface amounts exactly as the forecast
does (:func:`host_arguments`: woof.core.tempo.apply's float32 step amounts, then
woof.core.mpas_column_suite's metres).

DERIVATIVE.  The two kernels' tangent-linear and adjoint are GENERATED from the forward kernel source
(``woof/core/kernels/gfs_mp_post.cu``) by ``tools/ad/gfsv17/mp_post_gen.py`` with ``tools/ad/cuda-ad-gen``
(``woof/ad/gfs_v17/mp_post/``), compiled with the forward module's options and the forward's own glibc-equal exp
and pow in front, from which the kernels take their values: the derivative kernels' values are the forward's words.
The forecast's
host passes no reflectivity, so the convective-reflectivity merge of GFS_MP_generic_post does not run; the
derivative kernels are launched with the cloud-top index at 0, which skips the same block.

The Python lines around the kernels are GENERATED too, from their forward source, by
:mod:`woof.ad.gfs_v17.gen_bookkeeping` (``generated/after_microphysics_gen.py``; ``--check`` fails when a forward
line changes):

* the hand-over of TEMPO's amounts (woof.core.tempo.apply's step scratch, MpasColumnPhysics.run_phase2's binary64
  metres): sums, a factor 1e-3 and the scratch's float32 rounding (taken as the identity, the house rule);
* GfsV17Host.after_microphysics's ``max(x, 0)`` of the three amounts and ``rain0 = max(rain1 - snow0 - graupel0 -
  ice0, 0)`` (the branch of the trajectory is held, at a tie the zero side) and its pool writes;
* GfsV17Bindings.mp_generic_post's tendencies applied to the state (tend_opt_mp = 1) and its copy of the vapour
  tendency for the prognostic area.

What this module does by itself is pass arrays: the record's values to the generated functions and kernels, and
their results to the derivative pool.

Switches held along the trajectory by the generated kernels: the wet-bulb iteration's count and clamps, the
freezing-rain test and its three ice-to-liquid branches, ``max(0, .)`` of the precipitation, the snow-ratio tests
(``tsfc >= 273.15``, ``total > rainmin``), the hourly maxima's comparisons and the reset.

Nothing in a forecast imports this module.  All arrays are binary64 CuPy arrays.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from woof.core import gfs_mp_post as mp_post
from woof.core import gfs_v17_bind as B

from .generated import after_microphysics_gen as G

HERE = Path(__file__).resolve().parent
GENERATED = HERE / "mp_post"
STEM = "gfs_mp_post"
K_POST, K_MAX = "gfs_mp_generic_post_tempo", "gfs_maximum_hourly"
_KDIR = HERE.parents[1] / "core" / "kernels"
GLIBC64 = _KDIR / "glibc_flt64.cuh"
FORWARD_KERNEL = _KDIR / "gfs_mp_post.cu"

#: TEMPO's surface outputs of a step (mm; the frozen fraction of its last inner call), as
#: woof.ad.tempo_gfs.phase2.SURFACE and woof.core.tempo_runtime name them.
SURFACE = ("rain_precip", "ice_liquid_equiv_precip", "snow_liquid_equiv_precip", "graupel_liquid_equiv_precip",
           "frozen_fraction")
_S, _M = "GFS_MP_generic_post", "maximum_hourly_diagnostics"
#: the host method's first writes: (pool field, the argument written)
LWE = (("lwe_thickness_of_explicit_precipitation_amount", "rain1"),
       ("lwe_thickness_of_explicit_rain_amount", "rain0"),
       ("lwe_thickness_of_snow_amount", "snow0"),
       ("lwe_thickness_of_graupel_amount", "graupel0"),
       ("lwe_thickness_of_ice_amount", "ice0"),
       ("ratio_of_snowfall_to_rainfall", "sr"))
#: GFS_MP_generic_post's active inputs the host reads from its pool (the kernel's argument names)
POOL_IN = ("rainc", "tsfc", "t2m", "dpt2m", "u10m", "v10m", "prsl", "del")
OUT1 = ("rain", "tprcp", "ice", "snow", "graupel", "srflag", "pwat")
#: maximum_hourly_diagnostics' active inputs from the pool
MAX_IN = ("u10m", "v10m", "pgr", "t2m", "q2m", "rain")
#: The pool fields of the atmosphere (made fresh from the column state at every step) that the host method reads
#: as phase one left them: a coupled step that keeps only the carried fields between its phases hands these too.
ATMOSPHERE_READS = ("air_temperature", "tracer_concentration", "geopotential", "air_pressure",
                    "air_pressure_difference_between_midlayers", "air_pressure_at_interface",
                    "surface_air_pressure")
#: sub-chunk of columns for one adjoint launch (the tape is per column)
_AD_COLUMNS = 4096

#: What the twin is pinned to (woof.ad.gfs_v17.pins): the kernel, its Python wrapper, the host method, and the two
#: functions whose lines form the method's arguments.
FORWARD = ("file:core/kernels/gfs_mp_post.cu", "file:core/gfs_mp_post.py",
           "py:woof.core.gfs_v17_host:GfsV17Host.after_microphysics",
           "py:woof.core.tempo:apply", "py:woof.core.mpas_column_suite:MpasColumnPhysics.run_phase2")


class ForwardChanged(RuntimeError):
    """The forward kernel changed after its tangent-linear and adjoint were generated."""


def forward_source_matches() -> bool:
    manifest = json.loads((GENERATED / "MANIFEST.json").read_text(encoding="utf-8"))
    return hashlib.sha256(FORWARD_KERNEL.read_bytes()).hexdigest() == manifest["forward_sha256"]


def host_arguments(surface: dict) -> dict:
    """TEMPO's surface amounts of the step as the forecast hands them to the host: woof.core.tempo.apply writes
    the float32 step amounts (``rainncv`` = rain + ice + snow + graupel, ``snowncv`` = snow + ice, ``graupelncv``,
    ``sr`` = the frozen fraction) and woof.core.mpas_column_suite.run_phase2 passes them in metres, binary64."""
    import cupy as cp
    v = {k: cp.asarray(surface[k], dtype=cp.float64).reshape(-1) for k in SURFACE}
    rain, ice, snow, graupel = (v[k] for k in SURFACE[:4])
    total = rain + ice + snow + graupel
    f32 = lambda a: a.astype(cp.float32)
    return {"rain_m": cp.asarray(f32(total), cp.float64) * 1.0e-3,
            "snow_m": cp.asarray(f32(snow + ice), cp.float64) * 1.0e-3,
            "graupel_m": cp.asarray(f32(graupel), cp.float64) * 1.0e-3,
            "frozen_fraction": cp.asarray(f32(v["frozen_fraction"]), cp.float64)}


def _kernels():
    from woof.ad.kernels import DerivativeKernels
    if not forward_source_matches():
        raise ForwardChanged("woof/core/kernels/gfs_mp_post.cu changed after its tangent-linear and adjoint were "
                             "generated: run python tools/ad/gfsv17/mp_post_gen.py and its gates")
    # the forward module's own options (woof.core.kernels: plain C++17; the kernel's arithmetic is explicit
    # round-to-nearest operations), with the forward's glibc-equal exp and pow in front
    from woof.ad.kernels import forward_options
    options = tuple(forward_options("gfs_mp_post")) + ("-diag-suppress=177,550,549", f"--pre-include={GLIBC64}")
    return DerivativeKernels(STEM, options=options, precision="float64", generated_dir=GENERATED,
                             column_local=(K_POST, K_MAX), route="rawmodule")


class AfterMicrophysics:
    """Forward (the host's own method), tangent-linear and adjoint of the gfs_v17 step after the microphysics."""

    slot = "after_microphysics"
    forward = FORWARD
    switches = ("precipitation exactly 0 (the zero side is held), the freezing-rain test and its branches, the "
                "wet-bulb iteration count and clamps, the snow-ratio tests, the hourly maxima's comparisons")

    def __init__(self):
        self.dk = None
        self.stats = {"peak_nodes": 0}

    def _dk(self):
        if self.dk is None:
            self.dk = _kernels()
        return self.dk

    # ------------------------------------------------------------------------------------------------ forward
    @staticmethod
    def _host(f: dict, kdt: int, dt: float):
        import cupy as cp
        from woof.core.gfs_v17_host import GfsV17Host
        host = GfsV17Host.__new__(GfsV17Host)
        host.cp, host.f, host.kdt, host.dt = cp, f, int(kdt), float(dt)
        host.ncol = int(B.need(f, B.local_to_standard(_S)["tsfc"], _S).shape[-1])
        return host

    def record(self, f: dict, surface: dict, *, kdt: int, dt: float, keep: bool = True):
        """Run the host's after_microphysics on pool ``f`` for TEMPO's ``surface`` amounts of physics step ``kdt``
        (1-based, the host's count).  With ``keep`` returns the record the derivative needs (the method's inputs
        as they were before the call), else None."""
        import cupy as cp
        from .pool import OWN, pool_shapes
        args = host_arguments(surface)
        host = self._host(f, kdt, dt)
        snap = None
        if keep:
            n, nm = B.local_to_standard(_S), B.local_to_standard(_M)
            ncol = host.ncol
            c = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=cp.float64)).copy()
            gq0 = B.need(f, "tracer_concentration", _S)
            ntcw = int(B.scalar(f, "index_of_cloud_liquid_water_mixing_ratio_in_tracer_concentration_array", 2))
            nncl = int(B.scalar(f, "number_of_condensate_species", 5))
            rows = [0] + [ntcw - 1 + i for i in range(nncl)]
            cnv_b = B.need(f, n["cnvprcpb"], _S)
            nbuckets = int(cnv_b.shape[0]) if cnv_b.ndim == 2 else 1
            snap = {
                "ncol": ncol, "levs": int(gq0.shape[1]), "dt": float(dt), "kdt": int(kdt), "q_rows": rows,
                "nbuckets": nbuckets, "bucket_shape": tuple(cnv_b.shape),
                "con_g": float(B.scalar(f, "gravitational_acceleration", 9.80665)),
                "con_t0c": float(B.scalar(f, "temperature_at_zero_celsius", 273.15)),
                "rainmin": float(B.scalar(f, "lwe_thickness_of_minimum_rain_amount", 1.0e-13)),
                "lssav": bool(B.scalar(f, "flag_for_diagnostics", True)),
                "reset": bool(mp_post.hourly_reset_due(int(kdt), float(dt))),
                "args": {k: c(v) for k, v in args.items()},
                "surface": {k: cp.ascontiguousarray(cp.asarray(surface[k])).copy() for k in SURFACE},
                "in": {k: c(B.need(f, n[k], _S)) for k in POOL_IN},
                "lsmask": c(B.need(f, n["lsmask"], _S)),
                "q": cp.ascontiguousarray(cp.stack([cp.asarray(gq0[r], cp.float64) for r in rows])),
                "acc": cp.stack([c(B.need(f, n[k], _S)) for k in mp_post.ACC]),
                "buckets": cp.stack([c(cnv_b).reshape(nbuckets, ncol),
                                     c(B.need(f, n["totprcpb"], _S)).reshape(nbuckets, ncol)]),
                "pgr": c(B.need(f, nm["pgr"], _M)), "q2m": c(B.need(f, nm["q2m"], _M)),
                "gt0_lowest": c(B.need(f, nm["gt0"], _M)[0]),
                "mx": cp.stack([c(B.need(f, nm[k], _M)) for k in mp_post.MAX]),
            }
        host.after_microphysics(**args)
        if snap is not None:
            # maximum_hourly_diagnostics reads `rain` without modifying it; storing the exact post-kernel
            # `rain` eliminates the FP64 zero-direction K_POST tangent call during ad() (1.25 MiB/step at 60 km).
            n = B.local_to_standard(_S)
            snap["rain_post"] = cp.ascontiguousarray(cp.asarray(B.need(f, n["rain"], _S), dtype=cp.float64)).copy()
            lay = pool_shapes(f)
            lay.pop(OWN, None)
            snap["shapes"] = lay
        return snap

    @staticmethod
    def pool_read_write_names() -> tuple[frozenset[str], frozenset[str]]:
        """Exact (read_names, write_names) of carried CCPP pool arrays touched by GfsV17Host.after_microphysics."""
        n, nm = B.local_to_standard(_S), B.local_to_standard(_M)
        reads = set(ATMOSPHERE_READS)
        writes = {std for std, _ in LWE}
        for k in POOL_IN:
            reads.add(n[k])
        for k in ("lsmask", "htop", "cnvprcpb", "totprcpb", "phil", "gt0"):
            reads.add(n[k])
        for k in mp_post.ACC:
            reads.add(n[k])
            writes.add(n[k])
        for k in ("cnvprcpb", "totprcpb"):
            writes.add(n[k])
        for k in OUT1:
            writes.add(n[k])
        for k in mp_post.PRV:
            writes.add(n[k])
        for k in MAX_IN:
            reads.add(nm[k])
        reads.add(nm["gt0"])
        for k in mp_post.MAX:
            reads.add(nm[k])
            writes.add(nm[k])
        writes.add("flag_reset_maximum_hourly_fields")
        reads.update((
            "index_of_cloud_liquid_water_mixing_ratio_in_tracer_concentration_array",
            "number_of_condensate_species",
            "gravitational_acceleration",
            "temperature_at_zero_celsius",
            "lwe_thickness_of_minimum_rain_amount",
            "flag_for_diagnostics",
        ))
        return frozenset(reads), frozenset(writes)

    # ---------------------------------------------------------------------------------------- kernel arguments
    @staticmethod
    def _amounts(snap: dict) -> dict:
        """The host method's six arguments of the kernel, from its clamps (the forward's own lines)."""
        import cupy as cp
        a = snap["args"]
        rain1 = cp.maximum(a["rain_m"], 0.0)
        snow0 = cp.maximum(a["snow_m"], 0.0)
        graupel0 = cp.maximum(a["graupel_m"], 0.0)
        ice0 = cp.zeros_like(rain1)
        rain0 = cp.maximum(rain1 - snow0 - graupel0 - ice0, 0.0)
        return {"rain1": rain1, "snow0": snow0, "graupel0": graupel0, "ice0": ice0, "rain0": rain0,
                "sr": a["frozen_fraction"]}

    @staticmethod
    def _handover_pool(snap: dict):
        """The derivative pool of the generated hand-over: TEMPO's amounts, the host's arguments and its writes."""
        from .pool import OWN, DerivPool
        ncol = snap["ncol"]
        shapes = {k: tuple(snap["surface"][k].shape) for k in G.SURFACE}
        shapes.update({k: (ncol,) for k in G.ARGUMENTS + G.HOST_WRITES})
        shapes[OWN] = tuple(shapes)
        return DerivPool(shapes)

    @staticmethod
    def _post_values(snap: dict, am: dict) -> tuple[dict, dict]:
        import cupy as cp
        ncol, levs = snap["ncol"], snap["levs"]
        z1 = cp.zeros(ncol, cp.float64)
        values = {k: am[k] for k in ("rain1", "rain0", "snow0", "ice0", "graupel0")}
        values.update(snap["in"])
        values.update({
            "lsmask": snap["lsmask"], "q": snap["q"],
            # the reflectivity merge does not run in the forecast's call (no reflectivity is handed over): the
            # cloud-top index 0 skips it, so its geopotential, temperature and reflectivity arguments are not read
            "phil": cp.zeros((levs, ncol), cp.float64), "gt0": cp.zeros((levs, ncol), cp.float64),
            "htop": cp.zeros(ncol, cp.int32), "refl_10cm": cp.zeros((levs, ncol), cp.float64),
            "rain": z1, "tprcp": z1, "ice": z1, "snow": z1, "graupel": z1, "srflag": z1, "pwat": z1,
            "prv": cp.zeros((len(mp_post.PRV), ncol), cp.float64), "acc": snap["acc"], "buckets": snap["buckets"],
        })
        scalars = {"ncol": ncol, "levs": levs, "nncl": len(snap["q_rows"]) - 1, "nbuckets": snap["nbuckets"],
                   "dtp": snap["dt"], "dtf": snap["dt"], "frain": 1.0, "rainmin": snap["rainmin"],
                   "con_g": snap["con_g"], "con_t0c": snap["con_t0c"]}
        return values, scalars

    @staticmethod
    def _max_values(snap: dict, rain) -> tuple[dict, dict]:
        values = {"u10m": snap["in"]["u10m"], "v10m": snap["in"]["v10m"], "pgr": snap["pgr"],
                  "gt0": snap["gt0_lowest"], "t2m": snap["in"]["t2m"], "q2m": snap["q2m"], "rain": rain,
                  "mx": snap["mx"]}
        return values, {"ncol": snap["ncol"], "reset": 1 if snap["reset"] else 0, "dtp": snap["dt"]}

    @staticmethod
    def _grid(ncol: int):
        return ((ncol + 127) // 128,), (128,)

    @staticmethod
    def _dv(pool, std: str):
        """The derivative array of ``std``, or None where the recorded forward pool has no such field."""
        try:
            return pool(std)
        except KeyError:
            return None

    # ------------------------------------------------------------------------------------------ tangent-linear
    def tl(self, snap: dict, d, dsurface: dict | None) -> None:
        """Tangent: ``d`` (the derivative pool after phase one, updated in place) and TEMPO's surface tangents
        ``dsurface`` (mm; missing ones are zero) -> the derivative pool after the step."""
        import cupy as cp
        n, nm = B.local_to_standard(_S), B.local_to_standard(_M)
        ncol = snap["ncol"]
        d.shapes.update({k: v for k, v in snap["shapes"].items() if k not in d.shapes})
        zero = cp.zeros(ncol, cp.float64)
        ds = {k: (zero if not dsurface or dsurface.get(k) is None
                  else cp.asarray(dsurface[k], dtype=cp.float64).reshape(-1)) for k in SURFACE}
        am = self._amounts(snap)
        # GENERATED: the hand-over and the host's argument lines
        hp = self._handover_pool(snap)
        for k in SURFACE:
            hp(k)[...] = ds[k].reshape(hp(k).shape)
        G.handover_tl(snap["surface"], hp)
        G.host_arguments_tl(snap["args"], hp)
        din = {key: hp(std) for std, key in LWE}
        for std, key in LWE:
            dv = self._dv(d, std)
            if dv is not None:
                dv[...] = din[key]
        # GENERATED: GFS_MP_generic_post
        values, scalars = self._post_values(snap, am)
        tang = {k: din[k] for k in ("rain1", "rain0", "snow0", "ice0", "graupel0")}
        for k in POOL_IN:
            dv = self._dv(d, n[k])
            if dv is not None:
                tang[k] = dv
        dq = self._dv(d, "tracer_concentration")
        if dq is not None:
            tang["q"] = cp.ascontiguousarray(cp.stack([dq[r] for r in snap["q_rows"]]))
        dacc = [self._dv(d, n[k]) for k in mp_post.ACC]
        tang["acc"] = cp.stack([zero if a is None else a for a in dacc])
        dcb, dtb = self._dv(d, n["cnvprcpb"]), self._dv(d, n["totprcpb"])
        nb = snap["nbuckets"]
        tang["buckets"] = cp.stack([cp.zeros((nb, ncol)) if a is None else a.reshape(nb, ncol) for a in (dcb, dtb)])
        g, b = self._grid(ncol)
        outs, douts = self._dk().tangent(K_POST, g, b, values, tang, scalars)
        for k in OUT1:
            dv = self._dv(d, n[k])
            if dv is not None:
                dv[...] = douts[k]
        for j, k in enumerate(mp_post.PRV):
            dv = self._dv(d, n[k])
            if dv is not None:
                dv[...] = douts["prv"][j]
        if snap["lssav"]:
            for j, a in enumerate(dacc):
                if a is not None:
                    a[...] = douts["acc"][j]
            if dcb is not None:
                dcb[...] = douts["buckets"][0].reshape(dcb.shape)
            if dtb is not None:
                dtb[...] = douts["buckets"][1].reshape(dtb.shape)
        # GENERATED: maximum_hourly_diagnostics (use exact recorded post-kernel rain when present, matching ad())
        rain_post = (cp.ascontiguousarray(cp.asarray(snap["rain_post"], dtype=cp.float64))
                     if "rain_post" in snap else outs["rain"])
        values2, scalars2 = self._max_values(snap, rain_post)
        tang2 = {}
        for k in MAX_IN:
            dv = self._dv(d, nm[k])
            if dv is not None:
                tang2[k] = dv
        dt0 = self._dv(d, nm["gt0"])
        if dt0 is not None:
            tang2["gt0"] = cp.ascontiguousarray(dt0[0])
        dmx = [self._dv(d, nm[k]) for k in mp_post.MAX]
        tang2["mx"] = cp.stack([zero if a is None else a for a in dmx])
        _, douts2 = self._dk().tangent(K_MAX, g, b, values2, tang2, scalars2)
        for j, a in enumerate(dmx):
            if a is not None:
                a[...] = douts2["mx"][j]

    # ------------------------------------------------------------------------------------------------- adjoint
    def _adjoint(self, kernel: str, values: dict, seeds: dict, scalars: dict, ncol: int):
        """The generated adjoint over ``ncol`` columns, swept in sub-chunks (the tape is per column); the tape is
        grown and the launch repeated on overflow."""
        import cupy as cp
        from woof.ad.tape import TapeOverflow
        out_grads = {}
        for c0 in range(0, ncol, _AD_COLUMNS):
            c1 = min(ncol, c0 + _AD_COLUMNS)
            sub = lambda a: (cp.ascontiguousarray(a[..., c0:c1])
                             if hasattr(a, "ndim") and a.ndim > 0 and a.shape[-1] == ncol else a)
            v = {k: sub(a) for k, a in values.items()}
            sd = {k: sub(a) for k, a in seeds.items()}
            s = dict(scalars)
            s["ncol"] = c1 - c0
            g, b = self._grid(c1 - c0)
            nodes = self.stats.get(kernel, 2048)
            while True:
                try:
                    _, grads, info = self._dk().adjoint(kernel, g, b, v, sd, s, scatter="direct", max_nodes=nodes)
                    break
                except TapeOverflow:
                    if nodes >= (1 << 20):
                        raise
                    nodes *= 2
            self.stats[kernel] = nodes
            self.stats["peak_nodes"] = max(self.stats["peak_nodes"], int(info["peak_nodes"]))
            for k, a in grads.items():
                if k not in out_grads:
                    out_grads[k] = cp.zeros(values[k].shape, cp.float64)
                out_grads[k][..., c0:c1] = a
        return out_grads

    def ad(self, snap: dict, a) -> dict:
        """Adjoint: ``a`` (the adjoint pool after the step, updated in place to the adjoint pool after phase one)
        -> the adjoints of TEMPO's surface amounts (mm)."""
        import cupy as cp
        n, nm = B.local_to_standard(_S), B.local_to_standard(_M)
        ncol = snap["ncol"]
        a.shapes.update({k: v for k, v in snap["shapes"].items() if k not in a.shapes})
        zero = lambda: cp.zeros(ncol, cp.float64)
        am = self._amounts(snap)
        values, scalars = self._post_values(snap, am)
        # the forward's outputs the second kernel reads (rain): reuse exact recorded post-kernel rain when present
        if "rain_post" in snap:
            rain_post = cp.ascontiguousarray(cp.asarray(snap["rain_post"], dtype=cp.float64))
        else:
            g, b = self._grid(ncol)
            outs, _ = self._dk().tangent(K_POST, g, b, values, {}, scalars)
            rain_post = outs["rain"]

        def take(std):
            """An overwritten field's adjoint, consumed."""
            av = self._dv(a, std)
            if av is None:
                return None
            seed = av.copy()
            av[...] = 0.0
            return seed

        def add(std, grad, row=None):
            av = self._dv(a, std)
            if av is not None:
                if row is None:
                    av += grad
                else:
                    av[row] += grad

        # GENERATED: maximum_hourly_diagnostics, reversed
        values2, scalars2 = self._max_values(snap, rain_post)
        amx = [self._dv(a, nm[k]) for k in mp_post.MAX]
        seeds2 = {"mx": cp.stack([zero() if v is None else v for v in amx])}
        g2 = self._adjoint(K_MAX, values2, seeds2, scalars2, ncol)
        for j, v in enumerate(amx):
            if v is not None:
                v[...] = g2["mx"][j]
        for k in MAX_IN:
            add(nm[k], g2[k])
        add(nm["gt0"], g2["gt0"], row=0)
        # GENERATED: GFS_MP_generic_post, reversed
        seeds = {}
        for k in OUT1:
            s = take(n[k])
            if s is not None:
                seeds[k] = s
        prv = [take(n[k]) for k in mp_post.PRV]
        seeds["prv"] = cp.stack([zero() if s is None else s for s in prv])
        aacc = [self._dv(a, n[k]) for k in mp_post.ACC]
        acb, atb = self._dv(a, n["cnvprcpb"]), self._dv(a, n["totprcpb"])
        nb = snap["nbuckets"]
        if snap["lssav"]:
            seeds["acc"] = cp.stack([zero() if v is None else v for v in aacc])
            seeds["buckets"] = cp.stack([cp.zeros((nb, ncol)) if v is None else v.reshape(nb, ncol)
                                         for v in (acb, atb)])
        g1 = self._adjoint(K_POST, values, seeds, scalars, ncol)
        if snap["lssav"]:
            for j, v in enumerate(aacc):
                if v is not None:
                    v[...] = g1["acc"][j]
            if acb is not None:
                acb[...] = g1["buckets"][0].reshape(acb.shape)
            if atb is not None:
                atb[...] = g1["buckets"][1].reshape(atb.shape)
        for k in POOL_IN:
            add(n[k], g1[k])
        aq = self._dv(a, "tracer_concentration")
        if aq is not None:
            for j, r in enumerate(snap["q_rows"]):
                aq[r] += g1["q"][j]
        # GENERATED, reversed: the host's argument lines and the hand-over.  A written field's adjoint is what its
        # later readers left in the pool plus the kernel's adjoint of the argument it read.
        hp = self._handover_pool(snap)
        for std, key in LWE:
            s = take(std)
            hp(std)[...] = (0.0 if s is None else s) + (g1[key] if key in g1 else 0.0)
        G.host_arguments_ad(snap["args"], hp)
        G.handover_ad(snap["surface"], hp)
        return {k: hp(k).reshape(-1) for k in SURFACE}


_PN, _MN = B.local_to_standard(_S), B.local_to_standard(_M)
#: tend_opt_mp = 1 in the bound GFS_MP_generic_post: (state, its microphysics tendency)
_STATE = (("air_temperature", "tendency_of_air_temperature"), ("x_wind", "tendency_of_x_wind"),
          ("y_wind", "tendency_of_y_wind"), ("tracer_concentration", "tendency_of_tracer_concentration"))
#: the bound GFS_MP_generic_post's active pool inputs under the kernel's argument names (the state it updates first,
#: the tracers and the reflectivity apart)
_POST_IN = ("rainc", "rain1", "rain0", "snow0", "ice0", "graupel0", "tsfc", "t2m", "dpt2m", "u10m", "v10m", "prsl",
            "del", "phil")


class _Piece:
    """The name the doors' coverage gives this piece: each of the two schemes the host method runs.  In a forecast
    they run after the dynamics, on the host's pool, and their derivative there is :class:`AfterMicrophysics`,
    applied by the coupled step after phase two.  Replayed as a slot on a pool (the bound call a slot gate runs:
    ``GfsV17Bindings.mp_generic_post`` / ``GfsV17Bindings.maximum_hourly_diagnostics``) each answers as every slot
    twin does (``reads``, ``inputs_for``, ``outputs_for``, ``tl``, ``ad`` over the pool's fields) with the SAME
    generated kernels; the bound call's own lines around the kernel (the tendencies applied to the state, the
    prognostic area's copy) are generated from its source too (``generated/after_microphysics_gen.py``).

    THE BREAKAGE THIS PREVENTS: with these two names refusing ``tl`` / ``ad`` and declaring no fields, no gate
    but the step's own could read the generated tangent: the independent slot gate stopped at the first of them
    ('MpGenericPost' object has no attribute 'inputs_for', 2 December)."""

    slot = ""
    forward = FORWARD
    reads = inputs = outputs = ()
    switches = AfterMicrophysics.switches
    held_inputs: tuple = ()
    discrete_outputs: tuple = ()

    def __init__(self):
        self._am = AfterMicrophysics()

    def inputs_for(self, snap):
        return self.inputs

    def outputs_for(self, snap):
        return self.outputs

    @staticmethod
    def _f64(a):
        import cupy as cp
        return cp.ascontiguousarray(cp.asarray(a, dtype=cp.float64))


class MpGenericPost(_Piece):
    slot = "GFS_MP_generic_post"
    forward = FORWARD + ("GfsV17Bindings.mp_generic_post",)
    reads = tuple(dict.fromkeys(
        [x for pair in _STATE for x in pair] + [_PN[k] for k in _POST_IN]
        + [_PN["lsmask"], _PN["htop"], _PN["refl_10cm"]] + [_PN[k] for k in mp_post.ACC]
        + [_PN["cnvprcpb"], _PN["totprcpb"]]))
    inputs = tuple(dict.fromkeys(
        [x for pair in _STATE for x in pair] + [_PN[k] for k in _POST_IN] + [_PN["refl_10cm"]]
        + [_PN[k] for k in mp_post.ACC] + [_PN["cnvprcpb"], _PN["totprcpb"]]))
    outputs = tuple(dict.fromkeys(
        [st for st, _ in _STATE] + [_PN["refl_10cm"]] + [_PN[k] for k in OUT1] + [_PN[k] for k in mp_post.PRV]
        + [_PN[k] for k in mp_post.ACC] + [_PN["cnvprcpb"], _PN["totprcpb"], _PN["dqdt_qmicro"]]))
    switches = (AfterMicrophysics.switches + "; the convective reflectivity merge's tests (convective rain above 0, "
                "a cloud-top index above 0) and its floor at -20 dBZ")

    @staticmethod
    def _flags(snap: dict) -> dict:
        return {"has_refl": snap.get(_PN["refl_10cm"]) is not None,
                "lssav": bool(B.scalar(snap, "flag_for_diagnostics", True)),
                "progsigma": bool(B.scalar(snap, "do_prognostic_updraft_area_fraction", False))}

    def inputs_for(self, snap):
        if self._flags(snap)["has_refl"]:
            return self.inputs
        # no reflectivity in the pool: the merge does not run, and its geopotential is not read
        return tuple(x for x in self.inputs if x not in (_PN["refl_10cm"], _PN["phil"]))

    def outputs_for(self, snap):
        fl = self._flags(snap)
        skip = set()
        if not fl["has_refl"]:
            skip.add(_PN["refl_10cm"])
        if not fl["lssav"]:
            skip.update([_PN[k] for k in mp_post.ACC] + [_PN["cnvprcpb"], _PN["totprcpb"]])
        if not fl["progsigma"]:
            skip.add(_PN["dqdt_qmicro"])
        return tuple(o for o in self.outputs if o not in skip)

    def _values(self, snap: dict):
        """The kernel's arguments as ``GfsV17Bindings.mp_generic_post`` forms them from the pool before the call."""
        import cupy as cp
        n, f64 = _PN, self._f64
        dtp = float(B.scalar(snap, "timestep_for_physics"))
        dtf = float(B.scalar(snap, "timestep_for_dynamics", dtp))
        frain = float(B.scalar(snap, "dynamics_to_physics_timestep_ratio", dtf / dtp))
        # values (not a derivative): tend_opt_mp = 1, the kernel reads the state the tendencies were applied to
        gt0 = snap["air_temperature"] + dtp * snap["tendency_of_air_temperature"]
        gq0 = snap["tracer_concentration"] + dtp * snap["tendency_of_tracer_concentration"]
        levs, ncol = (int(x) for x in snap[n["del"]].shape)
        ntcw = int(B.scalar(snap, "index_of_cloud_liquid_water_mixing_ratio_in_tracer_concentration_array", 2))
        nncl = int(B.scalar(snap, "number_of_condensate_species", 5))
        rows = [0] + [ntcw - 1 + i for i in range(nncl)]
        cnv_b = snap[n["cnvprcpb"]]
        nb = int(cnv_b.shape[0]) if cnv_b.ndim == 2 else 1
        fl = self._flags(snap)
        z1 = cp.zeros(ncol, cp.float64)
        values = {k: f64(snap[n[k]]) for k in _POST_IN}
        values.update({
            "lsmask": f64(snap[n["lsmask"]]),
            "q": cp.ascontiguousarray(cp.stack([cp.asarray(gq0[r], cp.float64) for r in rows])),
            "gt0": f64(gt0),
            # without a reflectivity field the forward hands the kernel a null pointer and the merge does not run:
            # the derivative kernels get the cloud-top index 0, which skips the same block
            "htop": (cp.ascontiguousarray(cp.asarray(snap[n["htop"]], dtype=cp.int32)) if fl["has_refl"]
                     else cp.zeros(ncol, cp.int32)),
            "refl_10cm": (f64(snap[n["refl_10cm"]]) if fl["has_refl"] else cp.zeros((levs, ncol), cp.float64)),
            "rain": z1, "tprcp": z1, "ice": z1, "snow": z1, "graupel": z1, "srflag": z1, "pwat": z1,
            "prv": cp.zeros((len(mp_post.PRV), ncol), cp.float64),
            "acc": cp.stack([f64(snap[n[k]]) for k in mp_post.ACC]),
            "buckets": cp.stack([f64(cnv_b).reshape(nb, ncol), f64(snap[n["totprcpb"]]).reshape(nb, ncol)]),
        })
        scalars = {"ncol": ncol, "levs": levs, "nncl": nncl, "nbuckets": nb, "dtp": dtp, "dtf": dtp / frain,
                   "frain": frain, "rainmin": float(B.scalar(snap, "lwe_thickness_of_minimum_rain_amount", 1.0e-13)),
                   "con_g": float(B.scalar(snap, "gravitational_acceleration", 9.80665)),
                   "con_t0c": float(B.scalar(snap, "temperature_at_zero_celsius", 273.15))}
        fl.update({"dtp": dtp, "rows": rows, "nb": nb, "ncol": ncol})
        return values, scalars, fl

    def tl(self, snap: dict, d) -> None:
        import cupy as cp
        n, dv = _PN, AfterMicrophysics._dv
        values, scalars, m = self._values(snap)
        ncol, nb = m["ncol"], m["nb"]
        zero = cp.zeros(ncol, cp.float64)
        # GENERATED: tend_opt_mp = 1, state = state + dtp * tendency
        G.mp_post_state_tl(snap, d)
        tang = {}
        for k in _POST_IN:
            a = dv(d, n[k])
            if a is not None:
                tang[k] = a
        dq = dv(d, "tracer_concentration")
        if dq is not None:
            tang["q"] = cp.ascontiguousarray(cp.stack([dq[r] for r in m["rows"]]))
        dgt = dv(d, "air_temperature")
        if dgt is not None:
            tang["gt0"] = dgt
        drefl = dv(d, n["refl_10cm"]) if m["has_refl"] else None
        if drefl is not None:
            tang["refl_10cm"] = drefl
        dacc = [dv(d, n[k]) for k in mp_post.ACC]
        tang["acc"] = cp.stack([zero if a is None else a for a in dacc])
        dcb, dtb = dv(d, n["cnvprcpb"]), dv(d, n["totprcpb"])
        tang["buckets"] = cp.stack([cp.zeros((nb, ncol)) if a is None else a.reshape(nb, ncol) for a in (dcb, dtb)])
        # GENERATED: GFS_MP_generic_post
        g, b = self._am._grid(ncol)
        _, douts = self._am._dk().tangent(K_POST, g, b, values, tang, scalars)
        for k in OUT1:
            a = dv(d, n[k])
            if a is not None:
                a[...] = douts[k]
        for j, k in enumerate(mp_post.PRV):
            a = dv(d, n[k])
            if a is not None:
                a[...] = douts["prv"][j]
        if m["lssav"]:
            for j, a in enumerate(dacc):
                if a is not None:
                    a[...] = douts["acc"][j]
            if dcb is not None:
                dcb[...] = douts["buckets"][0].reshape(dcb.shape)
            if dtb is not None:
                dtb[...] = douts["buckets"][1].reshape(dtb.shape)
        if drefl is not None:
            drefl[...] = douts["refl_10cm"]
        # GENERATED: the prognostic-area diagnostic, a copy of the vapour tendency
        G.mp_post_after_tl(snap, d)

    def ad(self, snap: dict, a) -> None:
        import cupy as cp
        n, dv = _PN, AfterMicrophysics._dv
        values, scalars, m = self._values(snap)
        ncol, nb = m["ncol"], m["nb"]
        zero = lambda: cp.zeros(ncol, cp.float64)

        def take(std):
            """An overwritten field's adjoint, consumed."""
            av = dv(a, std)
            if av is None:
                return None
            seed = av.copy()
            av[...] = 0.0
            return seed

        # GENERATED, reversed: the prognostic-area diagnostic
        G.mp_post_after_ad(snap, a)
        # GENERATED: GFS_MP_generic_post, reversed
        seeds = {}
        for k in OUT1:
            s = take(n[k])
            if s is not None:
                seeds[k] = s
        prv = [take(n[k]) for k in mp_post.PRV]
        seeds["prv"] = cp.stack([zero() if s is None else s for s in prv])
        aacc = [dv(a, n[k]) for k in mp_post.ACC]
        acb, atb = dv(a, n["cnvprcpb"]), dv(a, n["totprcpb"])
        if m["lssav"]:
            seeds["acc"] = cp.stack([zero() if v is None else v for v in aacc])
            seeds["buckets"] = cp.stack([cp.zeros((nb, ncol)) if v is None else v.reshape(nb, ncol)
                                         for v in (acb, atb)])
        arefl = dv(a, n["refl_10cm"]) if m["has_refl"] else None
        if arefl is not None:
            seeds["refl_10cm"] = arefl.copy()
        g1 = self._am._adjoint(K_POST, values, seeds, scalars, ncol)
        if m["lssav"]:
            for j, v in enumerate(aacc):
                if v is not None:
                    v[...] = g1["acc"][j]
            if acb is not None:
                acb[...] = g1["buckets"][0].reshape(acb.shape)
            if atb is not None:
                atb[...] = g1["buckets"][1].reshape(atb.shape)
        if arefl is not None:
            arefl[...] = g1["refl_10cm"]
        for k in _POST_IN:
            av = dv(a, n[k])
            if av is not None:
                av += g1[k]
        agt = dv(a, "air_temperature")
        if agt is not None:
            agt += g1["gt0"]
        aq = dv(a, "tracer_concentration")
        if aq is not None:
            for j, r in enumerate(m["rows"]):
                aq[r] += g1["q"][j]
        # GENERATED, reversed: state = state + dtp * tendency
        G.mp_post_state_ad(snap, a)


class MaximumHourly(_Piece):
    slot = "maximum_hourly_diagnostics"
    forward = FORWARD + ("GfsV17Bindings.maximum_hourly_diagnostics",)
    reads = tuple(dict.fromkeys([_MN[k] for k in MAX_IN] + [_MN["gt0"]] + [_MN[k] for k in mp_post.MAX]))
    inputs = reads
    outputs = tuple(_MN[k] for k in mp_post.MAX)

    def _values(self, snap: dict):
        """The kernel's arguments as ``GfsV17Bindings.maximum_hourly_diagnostics`` forms them from the pool."""
        import cupy as cp
        n, f64 = _MN, self._f64
        values = {k: f64(snap[n[k]]) for k in MAX_IN}
        values["gt0"] = f64(snap[n["gt0"]][0])
        values["mx"] = cp.stack([f64(snap[n[k]]) for k in mp_post.MAX])
        ncol = int(values["u10m"].shape[-1])
        scalars = {"ncol": ncol, "dtp": float(B.scalar(snap, "timestep_for_physics")),
                   "reset": 1 if bool(B.scalar(snap, "flag_reset_maximum_hourly_fields", False)) else 0}
        return values, scalars, ncol

    def tl(self, snap: dict, d) -> None:
        import cupy as cp
        n, dv = _MN, AfterMicrophysics._dv
        values, scalars, ncol = self._values(snap)
        zero = cp.zeros(ncol, cp.float64)
        tang = {}
        for k in MAX_IN:
            a = dv(d, n[k])
            if a is not None:
                tang[k] = a
        dt0 = dv(d, n["gt0"])
        if dt0 is not None:
            tang["gt0"] = cp.ascontiguousarray(dt0[0])
        dmx = [dv(d, n[k]) for k in mp_post.MAX]
        tang["mx"] = cp.stack([zero if a is None else a for a in dmx])
        # GENERATED: maximum_hourly_diagnostics
        g, b = self._am._grid(ncol)
        _, douts = self._am._dk().tangent(K_MAX, g, b, values, tang, scalars)
        for j, a in enumerate(dmx):
            if a is not None:
                a[...] = douts["mx"][j]

    def ad(self, snap: dict, a) -> None:
        import cupy as cp
        n, dv = _MN, AfterMicrophysics._dv
        values, scalars, ncol = self._values(snap)
        amx = [dv(a, n[k]) for k in mp_post.MAX]
        seeds = {"mx": cp.stack([cp.zeros(ncol, cp.float64) if v is None else v for v in amx])}
        # GENERATED: maximum_hourly_diagnostics, reversed
        g2 = self._am._adjoint(K_MAX, values, seeds, scalars, ncol)
        for j, v in enumerate(amx):
            if v is not None:
                v[...] = g2["mx"][j]
        for k in MAX_IN:
            av = dv(a, n[k])
            if av is not None:
                av += g2[k]
        at0 = dv(a, n["gt0"])
        if at0 is not None:
            at0[0] += g2["gt0"]


TWINS = {"GFS_MP_generic_post": MpGenericPost, "maximum_hourly_diagnostics": MaximumHourly}

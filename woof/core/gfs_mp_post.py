"""GFS v17 interstitials after the microphysics, on the card (experimental; used by the gfs_v17 order only).

``mp_generic_post_tempo``: GFS_MP_generic_post for TEMPO with Noah-MP (ccpp-physics 8b1a0085):
surface precipitation of the step, the land model's precipitation inputs (tprcp, srflag, the
per-species amounts and the rates noahmpdrv reads on the next step), the freezing-rain,
snow and graupel accumulations, the precipitation buckets and precipitable water, and the
convective reflectivity merge.  ``maximum_hourly``: maximum_hourly_diagnostics for TEMPO
(10 m wind, 2 m T and RH, precipitation rate; reset every avg_max_length = 3600 s).

All arrays are CuPy binary64 on the card; columns are independent; nothing goes to the host.
Graded word for word against the Fortran (tools/gfs_mp_post_oracle).
"""
from __future__ import annotations
import numpy as np

#: prv rows, acc rows, max rows (the order of the kernel's packed outputs).
PRV = ("raincprv", "rainncprv", "iceprv", "snowprv", "graupelprv",
       "draincprv", "drainncprv", "diceprv", "dsnowprv", "dgraupelprv")
ACC = ("frzr", "frzrb", "frozr", "frozrb", "tsnowp", "tsnowpb", "cnvprcp", "totprcp",
       "totice", "totsnw", "totgrp", "toticeb", "totsnwb", "totgrpb")
MAX = ("spd10max", "u10max", "v10max", "t02max", "t02min", "rh02max", "rh02min", "pratemax")


def _kernel(name):
    from woof.core.kernels import get_kernel
    return get_kernel("gfs_mp_post", name)


def mp_generic_post_tempo(*, dtp, rainc, rain1, rain0, snow0, ice0, graupel0, tsfc, t2m, dpt2m,
                          u10m, v10m, lsmask, prsl, dell, q, phil, gt0, htop, refl_10cm=None,
                          acc=None, buckets=None, nbuckets=1, con_g=9.80665, con_t0c=273.15,
                          rainmin=1.0e-13, frain=1.0):
    """One call after TEMPO.  ``q`` is a list of (levs, ncol) arrays: qv, then the condensates in
    GFS's tracer order (liquid, ice, rain, snow, graupel).  ``acc`` (14, ncol) and ``buckets``
    (2, nbuckets, ncol) are the running accumulations, updated in place."""
    import cupy as cp
    levs, n = dell.shape
    f8 = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=cp.float64))
    qs = [f8(a) for a in q]
    qptr = cp.asarray(np.array([a.data.ptr for a in qs], dtype=np.uint64))
    out = {k: cp.empty(n, cp.float64) for k in ("rain", "tprcp", "ice", "snow", "graupel", "srflag", "pwat")}
    prv = cp.empty((len(PRV), n), cp.float64)
    acc = cp.zeros((len(ACC), n), cp.float64) if acc is None else acc
    buckets = cp.zeros((2, nbuckets, n), cp.float64) if buckets is None else buckets
    refl_ptr = refl_10cm if refl_10cm is not None else np.uint64(0)
    _kernel("gfs_mp_generic_post_tempo")(((n + 127) // 128,), (128,), (
        np.int32(n), np.int32(levs), np.int32(len(qs) - 1), np.int32(buckets.shape[1]),
        np.float64(dtp), np.float64(dtp / frain), np.float64(frain), np.float64(rainmin),
        np.float64(con_g), np.float64(con_t0c),
        f8(rainc), f8(rain1), f8(rain0), f8(snow0), f8(ice0), f8(graupel0), f8(tsfc), f8(t2m), f8(dpt2m),
        f8(u10m), f8(v10m), f8(lsmask), f8(prsl), f8(dell), qptr, f8(phil), f8(gt0),
        cp.ascontiguousarray(cp.asarray(htop, dtype=cp.int32)), refl_ptr,
        out["rain"], out["tprcp"], out["ice"], out["snow"], out["graupel"], out["srflag"],
        prv, acc, buckets, out["pwat"]))
    out.update({k: prv[j] for j, k in enumerate(PRV)})
    out["acc"] = acc; out["buckets"] = buckets
    return out


def maximum_hourly(*, dtp, reset, u10m, v10m, pgr, gt0_lowest, t2m, q2m, rain, maxima=None):
    """maximum_hourly_diagnostics for TEMPO; ``maxima`` (8, ncol) is updated in place."""
    import cupy as cp
    n = int(u10m.size)
    f8 = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=cp.float64))
    maxima = cp.zeros((len(MAX), n), cp.float64) if maxima is None else maxima
    _kernel("gfs_maximum_hourly")(((n + 127) // 128,), (128,), (
        np.int32(n), np.int32(1 if reset else 0), np.float64(dtp), f8(u10m), f8(v10m), f8(pgr),
        f8(gt0_lowest), f8(t2m), f8(q2m), f8(rain), maxima))
    return maxima


def hourly_reset_due(kdt, dtp, avg_max_length=3600.0):
    """The reset flag of the hourly maxima on physics step ``kdt`` (1-based), as GFS sets it:
    ufsatm ccpp/data/CCPP_typedefs.F90 ``max_hourly_reset = mod(kdt-1, nint(avg_max_length/dtp)) == 0``
    (Fortran nint rounds half away from zero)."""
    import math
    n = int(math.floor(avg_max_length / dtp + 0.5))
    return (int(kdt) - 1) % n == 0


def interface_tke(tke):
    """The interface TKE (level, column) SA-TKE-EDMF hands SAMF in GFS v17, from the PBL's input TKE
    (the start-of-step TKE tracer, as GFS's process split gives it).  Binary64 on the card."""
    import cupy as cp
    tke = cp.ascontiguousarray(cp.asarray(tke, dtype=cp.float64))
    km = int(tke.shape[0]); n = int(tke.size // km)
    out = cp.empty((km, n), cp.float64)
    _kernel("gfs_interface_tke")(((n + 127) // 128,), (128,), (np.int32(n), np.int32(km), tke.reshape(km, n), out))
    return out

"""GFS v17 sea ice (``sfc_sice``) and open-water fluxes (``sfc_ocean``) on the GPU column route.

Suite ``gfs_v17`` (experimental, opt-in).  Port of ufs-community/ccpp-physics 8b1a00854f (Apache-2.0):

* ``sfc_sice``: the GFS three-layer thermodynamic sea ice (Winton 2000, J. Atmos. Oceanic Technol.
  17, 525-531): a zero-heat-capacity snow layer over two equal ice layers, surface temperature from the
  linearised surface energy balance, surface melt, basal growth/melt against a 2 W m-2 ocean heat
  flux, snow-to-ice conversion below the water line and layer re-equalisation.  Prognostic state per
  column: ``hice`` (m), ``fice`` (fraction, not changed by the scheme), ``tice`` (ice/snow surface
  temperature, K), ``tiice1``/``tiice2`` (layer mid-point temperatures, K), ``weasd`` (snow water
  equivalent on ice, mm).  It also writes the open-water part of an ice cell (``tsfc_wat`` = tgice,
  ``qss_w``, ``evapw``, ``hflxw``), as GFS does.
* ``sfc_ocean``: the GFS open-water bulk fluxes with the sea-spray terms (``lseaspray``), used where
  ``nstf_name(1) == 0``.  GFS v17 runs NSST over open water (``nstf_name 2,1,0,0,0``): there NSST
  (``woof.ocean.nsst``) writes the ``_wat`` fluxes and ``sfc_ocean`` is not called; it is the open-water
  route of the suite with NSST off.

BINDING.  Every array is 1-D over columns and is named by the scheme's Fortran argument; the surface
composite (``woof.core.gfs_surface``, the surface layer) supplies them from its ``_ice``/``_wat``
views (``sfc_sice``: ``sfcemis=semis_ice``, ``dlwflx=gabsbdlw_ice``, ``sfcnsw=adjsfcnsw``,
``sfcdsw=adjsfcdsw``, ``cm=cm_ice``, ``ch=ch_ice``, ``tice=tisfc``, ``weasd=weasd_ice``,
``tprcp=tprcp_ice``, ``ep=ep1d_ice``, ``snwdph=snowd_ice``, ``qss_i=qss_ice``, ``qss_w=qss_wat``,
``gflux=gflx_ice``, ``cmm=cmm_ice``, ``chh=chh_ice``, ``evapi=evap_ice``, ``evapw=evap_wat``,
``hflxi=hflx_ice``, ``hflxw=hflx_wat``, ``islmsk=islmsk_cice``; ``sfc_ocean``: ``tskin=tsfc_wat``,
``cm=cm_wat`` ... ``qsurf=qss_wat``, ``ep=ep1d_wat``).  The surface loop calls them inside its two
passes exactly where the suite definition file places them.

NUMERICS.  float64 arrays run the strict binary64 module (``--fmad=false``; each expression in
Fortran's evaluation order, every literal binary64 as UFS's ``-fdefault-real-8`` build makes it);
float32 arrays run the fast module.  The saturation table is funcphys ``gpvs`` built on the host with
the C library's ``pow``/``exp`` (the calls gfortran makes), 7501 points on 180-330 K.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

# physcons.F90 (ccpp-physics 8b1a00854f), kind_phys
CON_G = 9.80665e+0
CON_RD = 2.8705e+2
CON_RV = 4.6150e+2
CON_CP = 1.0046e+3
CON_CVAP = 1.8460e+3
CON_CLIQ = 4.1855e+3
CON_CSOL = 2.1060e+3
CON_HVAP = 2.5000e+6
CON_HFUS = 3.3358e+5
CON_PSAT = 6.1078e+2
CON_T0C = 2.7315e+2
CON_TTP = 2.7316e+2
CON_TICE = 2.7120e+2
CON_SBC = 5.670400e-8
CON_FVIRT = CON_RV / CON_RD - 1.0
CON_EPS = CON_RD / CON_RV
CON_EPSM1 = CON_RD / CON_RV - 1.0

NXPVS = 7501

SICE_IN = ("ps", "t1", "q1", "sfcemis", "dlwflx", "sfcnsw", "sfcdsw", "srflag", "cm", "ch",
           "prsl1", "prslki", "prsik1", "prslk1", "wind")
SICE_FLAGS = ("flag_iter", "use_lake_model", "islmsk")
SICE_INOUT = ("hice", "fice", "tice", "weasd", "tsfc_wat", "tprcp", "tiice1", "tiice2", "ep",
              "snwdph", "qss_i", "qss_w", "snowmt", "gflux", "cmm", "chh", "evapi", "evapw",
              "hflxi", "hflxw")
#: the prognostic sea-ice state that restart and history carry (GFS names; the gfs_v17 output)
SICE_PROGNOSTIC = ("hice", "fice", "tice", "tiice1", "tiice2", "weasd")

OCEAN_IN = ("ps", "u1", "v1", "t1", "q1", "tskin", "cm", "ch", "fm", "fm10", "usfco", "vsfco",
            "prsl1", "prslki", "wind")
OCEAN_FLAGS = ("wet", "use_lake_model", "flag_iter")
OCEAN_OUT = ("qsurf", "cmm", "chh", "gflux", "evap", "hflx", "ep")


def _fpvsx(t: float) -> float:
    """funcphys fpvsx: saturation vapour pressure over liquid above con_ttp, ice below ttp-20,
    a linear blend between (Pa)."""
    tliq = CON_TTP
    tice = CON_TTP - 20.0
    dldtl = CON_CVAP - CON_CLIQ
    xponal = -dldtl / CON_RV
    xponbl = -dldtl / CON_RV + CON_HVAP / (CON_RV * CON_TTP)
    dldti = CON_CVAP - CON_CSOL
    heati = CON_HVAP + CON_HFUS
    xponai = -dldti / CON_RV
    xponbi = -dldti / CON_RV + heati / (CON_RV * CON_TTP)
    tr = CON_TTP / t
    if t >= tliq:
        return CON_PSAT * math.pow(tr, xponal) * math.exp(xponbl * (1.0 - tr))
    if t < tice:
        return CON_PSAT * math.pow(tr, xponai) * math.exp(xponbi * (1.0 - tr))
    w = (t - tice) / (tliq - tice)
    pvl = CON_PSAT * math.pow(tr, xponal) * math.exp(xponbl * (1.0 - tr))
    pvi = CON_PSAT * math.pow(tr, xponai) * math.exp(xponbi * (1.0 - tr))
    return w * pvl + (1.0 - w) * pvi


@lru_cache(maxsize=None)
def fpvs_table_host() -> tuple[np.ndarray, float, float]:
    """funcphys gpvs: (tbpvs, c1xpvs, c2xpvs) in binary64."""
    xmin, xmax = 180.0, 330.0
    xinc = (xmax - xmin) / (NXPVS - 1)
    c2 = 1.0 / xinc
    c1 = 1.0 - xmin * c2
    tb = np.array([_fpvsx(xmin + (jx - 1) * xinc) for jx in range(1, NXPVS + 1)], dtype=np.float64)
    return tb, c1, c2


def fpvs_host(t: np.ndarray) -> np.ndarray:
    """funcphys fpvs on the host (binary64), for tests."""
    tb, c1, c2 = fpvs_table_host()
    t = np.asarray(t, dtype=np.float64)
    xj = np.minimum(np.maximum(c1 + c2 * t, 1.0), float(NXPVS))
    jx = np.minimum(xj, NXPVS - 1.0).astype(np.int64)
    return tb[jx - 1] + (xj - jx) * (tb[jx] - tb[jx - 1])


_SRC = Path(__file__).resolve().parent / "kernels" / "gfs_sice_ocean.cu"


@lru_cache(maxsize=None)
def _module(dtype_name: str, device_id: int):
    import cupy as cp
    src = _SRC.read_text()
    if dtype_name == "float64":
        opts = ("-std=c++14", "--fmad=false", "-DSIO_T=double")
    else:
        opts = ("-std=c++14", "-DSIO_T=float")
    from woof.certify.kernel_manifest import record_module
    _mod = cp.RawModule(code=src, options=opts)
    record_module('gfs_v17:gfs_sice_ocean:_module', source=src, options=opts, module=_mod)
    return _mod


@lru_cache(maxsize=None)
def _table(dtype_name: str, device_id: int):
    import cupy as cp
    tb, c1, c2 = fpvs_table_host()
    dt = np.dtype(dtype_name)
    return cp.asarray(tb.astype(dt)), dt.type(c1), dt.type(c2)


def _const(dt) -> np.ndarray:
    rec = np.dtype([(n, dt) for n in ("hvap", "cp", "rd", "eps", "epsm1", "rvrdm1", "sbc", "tgice", "t0c")])
    return np.array((CON_HVAP, CON_CP, CON_RD, CON_EPS, CON_EPSM1, CON_FVIRT, CON_SBC, CON_TICE,
                     CON_T0C), dtype=rec)


def _prep(arrays: dict, names, dt, n, kind):
    import cupy as cp
    out = []
    for name in names:
        a = arrays[name]
        if kind == "real":
            if a.dtype != dt or a.shape != (n,) or not a.flags.c_contiguous:
                raise ValueError(f"{name}: need a contiguous {dt} array of shape ({n},), "
                                 f"got {a.dtype} {a.shape}")
            out.append(a)
        elif kind == "bool":
            out.append(cp.ascontiguousarray(a).astype(cp.uint8, copy=False))
        else:
            out.append(cp.ascontiguousarray(a).astype(cp.int32, copy=False))
    return out


def _launch(kernel, n, args):
    import cupy as cp
    block = 128
    grid = (n + block - 1) // block
    if n:
        kernel((grid,), (block,), args)


def sfc_sice(arrays: dict, *, delt: float, thsfc_loc: bool) -> None:
    """Run sfc_sice_run (kice = 2) in place on the arrays named in SICE_IN/SICE_FLAGS/SICE_INOUT."""
    import cupy as cp
    dt = arrays["hice"].dtype
    n = int(arrays["hice"].shape[0])
    dev = cp.cuda.Device().id
    mod = _module(dt.name, dev)
    tb, c1, c2 = _table(dt.name, dev)
    ins = _prep(arrays, SICE_IN, dt, n, "real")
    fl = _prep(arrays, ("flag_iter",), dt, n, "bool") + _prep(arrays, ("use_lake_model", "islmsk"), dt, n, "int")
    io = _prep(arrays, SICE_INOUT, dt, n, "real")
    args = (np.int64(n), _const(dt)[()], dt.type(delt), np.int32(bool(thsfc_loc)), tb, c1, c2,
            *ins, *fl, *io)
    _launch(mod.get_function("gfs_sfc_sice"), n, args)


def sfc_ocean(arrays: dict, *, lseaspray: bool, use_oceanuv: bool = False) -> None:
    """Run sfc_ocean_run (use_med_flux false) in place."""
    import cupy as cp
    dt = arrays["ps"].dtype
    n = int(arrays["ps"].shape[0])
    dev = cp.cuda.Device().id
    mod = _module(dt.name, dev)
    tb, c1, c2 = _table(dt.name, dev)
    ins = _prep(arrays, OCEAN_IN[:12], dt, n, "real") + _prep(arrays, ("prsl1", "prslki"), dt, n, "real")
    fl1 = _prep(arrays, ("wet",), dt, n, "bool") + _prep(arrays, ("use_lake_model",), dt, n, "int")
    wind = _prep(arrays, ("wind",), dt, n, "real")
    fl2 = _prep(arrays, ("flag_iter",), dt, n, "bool")
    outs = _prep(arrays, OCEAN_OUT, dt, n, "real")
    args = (np.int64(n), _const(dt)[()], np.int32(bool(lseaspray)), np.int32(bool(use_oceanuv)), tb, c1, c2,
            *ins, *fl1, *wind, *fl2, *outs)
    _launch(mod.get_function("gfs_sfc_ocean"), n, args)


def initial_ice_state(cice, hice_analysis, tisfc_analysis, weasd_analysis, *, min_seaice: float = 0.15,
                      hice_default: float = 1.0):
    """The sea-ice start from the GFS analysis' ice fields (numpy, host).

    ``cice`` (ICEC), ``hice_analysis`` (ICETK, m), ``tisfc_analysis`` (ICETMP, K) and ``weasd``
    (WEASD, mm) remapped to the mesh.  Ice where ``cice >= min_seaice`` (GFS_surface_composites_pre
    drops smaller fractions).  Thickness: the analysis, ``hice_default`` m where the analysis has none
    (sfc_sice clamps it to [0.1, 8] m on its first call).  Surface temperature: the analysis, capped at
    0 C.  The GFS GRIB2 analysis carries no interior temperature, so ``tiice1``/``tiice2`` start from
    steady conduction between the surface and the -1.8 C base at the layer mid-points (h/4, 3h/4).
    Returns a dict of SICE_PROGNOSTIC arrays (zero where there is no ice).
    """
    cice = np.asarray(cice, dtype=np.float64)
    ice = cice >= min_seaice
    h = np.asarray(hice_analysis, dtype=np.float64)
    h = np.where(np.isfinite(h) & (h > 0.0), h, hice_default)
    ts = np.asarray(tisfc_analysis, dtype=np.float64)
    ts = np.where(np.isfinite(ts) & (ts > 150.0), np.minimum(ts, CON_T0C), CON_TICE)
    tfw = CON_T0C - 1.8
    we = np.asarray(weasd_analysis, dtype=np.float64)
    we = np.where(np.isfinite(we), np.maximum(we, 0.0), 0.0)
    z = np.zeros_like(cice)
    return {
        "fice": np.where(ice, cice, z),
        "hice": np.where(ice, h, z),
        "tice": np.where(ice, ts, z),
        "tiice1": np.where(ice, ts + 0.25 * (tfw - ts), z),
        "tiice2": np.where(ice, ts + 0.75 * (tfw - ts), z),
        "weasd": np.where(ice, we, z),
    }

"""GFS v17 gravity-wave drag (``gwd_opt = 2``, CCPP ``ugwpv1_gsldrag``) on the device: EXPERIMENTAL, opt-in.

WHAT IT IS.  The drag NOAA's GFS v17 runs, in its own call order (ccpp-physics ``ugwpv1_gsldrag_run``):

1. the NOAA-GSL orographic drag suite in its PSL form (``drag_suite_psl``, chosen by ``do_gwd_opt_psl``):
   large-scale gravity-wave drag and low-level flow blocking from the large-scale statistics, small-scale
   gravity-wave drag (off in GFS v17) and turbulent orographic form drag (Beljaars et al. 2004) from the
   small-scale ones;
2. UGWP v1 non-stationary gravity-wave drag: the GEOS-5/MERRA-2 2020 latitude source (``slat_geos5_2020``)
   modulated by the previous step's precipitation (``ngwflux_update``), propagated, saturated and dissipated
   by the CIRES solver (``cires_ugwpv1_ngw_solv2``, 25 phase speeds by 4 azimuths, launch at 275 hPa), with
   GW heating and eddy mixing of u, v and T (``knob_ugwp_doheat = 1``, ``knob_ugwp_dokdis = 2``);
3. the sum ``dudt_gw = Pdudt + dudt_ngw`` (and v, T), which GFS adds to the physics tendencies after the PBL.

WHAT GFS v17 SETS (public: NOAA-EMC/global-workflow develop be3c205, dev/parm/config/gfs/config.fcst.j2
lines 90-134 and config.ufs per resolution; ush/parsing_namelists_fv3.sh lines 190-385):
``gwd_opt = 2``, ``do_ugwp_v1 = T``, ``do_gsl_drag_ls_bl = T``, ``do_gsl_drag_ss = F``,
``do_gsl_drag_tofd = T``, ``do_gwd_opt_psl = T``, ``alpha_fd = 12``, cires_ugwp_nml solver 2, source
(1,1,0,0), wvspec (1,25,25,25), azdir (2,4,4,4), dokdis 2, ndx4lh 4, version 1, palaunch 275 hPa, nslope 1,
lzmax 15.75 km, lzmin 0.75 km, lzstar 2 km, taumin 0.25 mPa, lhmet 200 km; ``knob_ugwp_tauamp`` and
``psl_gwd_dx_factor`` by resolution (:data:`GFS_RESOLUTION_LADDER`).  ``cdmbgwd`` is read only by
``drag_suite_run``; with ``do_gwd_opt_psl`` the PSL routine runs and never reads it.

THE ONE ADAPTATION.  ``cires_ugwpv1_init`` forms the NGW background dissipation from FV3's ak/bk; MPAS has
none, so the nominal level pressure is ``pref*exp(-zu/7000)`` and ``zkm = zu/1000`` from the nominal zeta
levels (NOAA-GSL/UGWP's own MPAS init; the inverse of GFS's ``zkm = -7*log(pmb/pref)``).  The launch level
is found per column from the column's own pressure, as GFS does.  The limb climatology (``tau_amf``) has
weight 0 in GFS v17 (``w_merra = 1``), so no table is read.

PRECISION.  ``precision="double"`` is GFS's 64-bit physics, operation for operation (strict: the reference
test holds it to the Fortran built with -fdefault-real-8); ``"single"`` is the fast path.

Source: ufs-community/ccpp-physics ufs/dev 8b1a00854f8355ce8860c5081c7e1e3bd5370834 (Apache-2.0;
NOAA-GSL drag suite also US government code).  Kernel: ``kernels/ugwpv1_gsldrag.cu``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import numpy as np

MODULE_KEY = "woof.core.ugwpv1_gsldrag"
CCPP_PHYSICS_COMMIT = "8b1a00854f8355ce8860c5081c7e1e3bd5370834"
GLOBAL_WORKFLOW_COMMIT = "be3c20508cea6e57beb9523dd1e36081ddb02b41"

#: GFS physcons (ccpp-physics physics/hooks/physcons.F90 lines 49-97).
GFS_PHYSCONS = {
    "pi": 4.0 * math.atan(1.0), "rerth": 6.3712e6, "g": 9.80665, "omega": 7.2921e-5, "p0": 1.01325e5,
    "rd": 2.8705e2, "rv": 4.6150e2, "cp": 1.0046e3,
}
GFS_PHYSCONS["fvirt"] = GFS_PHYSCONS["rv"] / GFS_PHYSCONS["rd"] - 1.0

#: global-workflow config.ufs per atmosphere resolution: (CRES, knob_ugwp_tauamp Pa, psl_gwd_dx_factor,
#: cdmbgwd_gsl [recorded; not read on the PSL path]).
GFS_RESOLUTION_LADDER = (
    ("C48", 6.0e-3, 6.0, (40.0, 1.77, 1.0, 1.0)),
    ("C96", 3.0e-3, 6.0, (20.0, 2.5, 1.0, 1.0)),
    ("C192", 1.5e-3, 6.0, (10.0, 3.5, 1.0, 1.0)),
    ("C384", 0.8e-3, 6.0, (5.0, 5.0, 1.0, 1.0)),
    ("C768", 0.5e-3, 6.0, (2.5, 7.5, 1.0, 1.0)),
    ("C1152", 0.35e-3, 2.0, (1.67, 8.8, 1.0, 1.0)),
    ("C3072", 0.13e-3, 2.0, (0.625, 14.1, 1.0, 1.0)),
)


def cube_sphere_dx(cres: str) -> float:
    """sqrt(mean cell area) of an FV3 cubed sphere: 4 pi R^2 / (6 N^2)."""
    n = int(cres[1:])
    return math.sqrt(4.0 * math.pi * GFS_PHYSCONS["rerth"] ** 2 / (6.0 * n * n))


def gfs_resolution_row(mean_dx_m: float):
    """The ladder row whose cubed-sphere spacing is nearest ``mean_dx_m`` (sqrt of the mean cell area) in
    log distance: the knobs GFS would run at that spacing."""
    return min(GFS_RESOLUTION_LADDER, key=lambda row: abs(math.log(cube_sphere_dx(row[0]) / float(mean_dx_m))))


#: A mesh is variable-resolution when its widest cell spacing (sqrt of the cell area) is at least this many times its
#: narrowest. Each row of GFS's ladder halves the spacing, so a quasi-uniform mesh (every x1 mesh: its cells differ by
#: about 1.2 in spacing, as the cubed sphere's own cells do) is one resolution and keeps one row, exactly as before.
#: THE BREAKAGE THIS PREVENTS: on a 60-15 km mesh the whole-mesh mean area picked one row (C192 or C384) for every
#: cell, so the 15 km cells launched C192's non-stationary wave flux (1.5 mPa where GFS at 15 km uses 0.5 mPa), or the
#: 60 km cells C384's; GFS picks the row from the grid's spacing, and on a variable mesh that is the cell's own.
VARIABLE_MESH_SPACING_RATIO = 2.0


def ladder_index(dx_m) -> np.ndarray:
    """:func:`gfs_resolution_row` for each spacing (m): the index of its row in :data:`GFS_RESOLUTION_LADDER` (the
    nearest in log distance; a tie takes the first row, as ``min`` does)."""
    dx = np.asarray(dx_m, dtype=np.float64).reshape(-1)
    ref = np.array([cube_sphere_dx(row[0]) for row in GFS_RESOLUTION_LADDER], dtype=np.float64)
    return np.argmin(np.abs(np.log(ref[None, :] / dx[:, None])), axis=1)


@dataclass(frozen=True)
class ColumnRows:
    """The ladder row of each of a host's columns on a variable-resolution mesh: the launch flux
    (``knob_ugwp_tauamp``) and the PSL length factor (``psl_gwd_dx_factor``) per column."""
    index: np.ndarray
    tauamp: np.ndarray
    dx_factor: np.ndarray
    spacing_ratio: float
    mesh_rows: tuple
    per_column_dx_factor: bool

    def receipt(self) -> dict:
        names = [GFS_RESOLUTION_LADDER[i][0] for i in range(len(GFS_RESOLUTION_LADDER))]
        counts = np.bincount(self.index, minlength=len(names))
        return {"rule": "GFS ladder row per cell from the cell's own spacing (sqrt of its area); variable-resolution "
                        f"mesh (widest / narrowest spacing {self.spacing_ratio:.3f} >= {VARIABLE_MESH_SPACING_RATIO})",
                "mesh_rows": list(self.mesh_rows),
                "host_columns_per_row": {names[i]: int(c) for i, c in enumerate(counts) if c},
                "per_column": ["knob_ugwp_tauamp"] + (["psl_gwd_dx_factor"] if self.per_column_dx_factor else [])}


def column_rows(local_area_m2, whole_area_m2, overrides: Mapping | None = None) -> "ColumnRows | None":
    """The per-column rows of a host whose columns have ``local_area_m2``, on a mesh whose cells have
    ``whole_area_m2``; None where one row holds for the whole mesh (a quasi-uniform mesh, or both knobs named in
    ``overrides``), and the caller keeps :meth:`GfsV17DragSettings.for_mesh` of the mean, byte for byte as before.
    Decided on the whole mesh, so every rank and every local-time-step class of one mesh decides alike."""
    whole = np.sqrt(np.asarray(whole_area_m2, dtype=np.float64).reshape(-1))
    if whole.size == 0 or not np.all(whole > 0):
        return None
    ratio = float(whole.max() / whole.min())
    overrides = dict(overrides or {})
    if ratio < VARIABLE_MESH_SPACING_RATIO or "knob_ugwp_tauamp" in overrides:
        return None
    mesh_index = np.unique(ladder_index(whole))
    if mesh_index.size < 2:
        return None
    index = ladder_index(np.sqrt(np.asarray(local_area_m2, dtype=np.float64).reshape(-1)))
    tauamp = np.array([GFS_RESOLUTION_LADDER[i][1] for i in index], dtype=np.float64)
    factors = {GFS_RESOLUTION_LADDER[i][2] for i in mesh_index}
    per_factor = len(factors) > 1 and "psl_gwd_dx_factor" not in overrides
    if per_factor:
        dx_factor = np.array([GFS_RESOLUTION_LADDER[i][2] for i in index], dtype=np.float64)
    else:
        one = float(overrides.get("psl_gwd_dx_factor", next(iter(factors))))
        dx_factor = np.full(index.shape, one, dtype=np.float64)
    return ColumnRows(index=index, tauamp=tauamp, dx_factor=dx_factor, spacing_ratio=ratio,
                      mesh_rows=tuple(GFS_RESOLUTION_LADDER[i][0] for i in mesh_index),
                      per_column_dx_factor=per_factor)


#: The source edits that give the PSL and NGW kernels one launch-flux and length-factor value per column (pointer
#: arguments after the scalar they replace). The kernel files stay as they are on disk (their sha256 is pinned by the
#: derivative twins); a uniform mesh compiles and launches the untouched source.
PER_COLUMN_EDITS = (
    ("real_t alpha_fd, real_t psl_gwd_dx_factor,", "real_t alpha_fd, real_t psl_gwd_dx_factor, const real_t *dxf_col,"),
    ("const real_t cleff = psl_gwd_dx_factor * (delx + dely) * R(0.5);",
     "const real_t cleff = dxf_col[c] * (delx + dely) * R(0.5);"),
    ("real_t dtp, const real_t *kc,", "real_t dtp, const real_t *kc, const real_t *tamp_col,"),
    ("tau_ngw = k_.tamp_mpa * flat_gw;", "tau_ngw = tamp_col[j] * flat_gw;"),
)


def per_column_source(source: str, edits=PER_COLUMN_EDITS) -> str:
    """``source`` with every edit of ``edits`` made exactly once (a source that does not hold one is refused)."""
    for old, new in edits:
        found = source.count(old)
        if found != 1:
            raise RuntimeError(f"per-column drag rows: expected 1 occurrence of {old!r} in the drag source, found "
                               f"{found}")
        source = source.replace(old, new, 1)
    return source


@dataclass(frozen=True)
class GfsV17DragSettings:
    """The namelist values the drag runs with (defaults: GFS v17)."""
    knob_ugwp_tauamp: float = 1.5e-3
    psl_gwd_dx_factor: float = 6.0
    alpha_fd: float = 12.0
    do_gsl_drag_ls_bl: bool = True
    do_gsl_drag_ss: bool = False
    do_gsl_drag_tofd: bool = True
    do_ugwp_v1: bool = True
    knob_ugwp_palaunch: float = 275.0e2
    knob_ugwp_nslope: int = 1
    knob_ugwp_lzmax: float = 15.750e3
    knob_ugwp_lzmin: float = 0.75e3
    knob_ugwp_lzstar: float = 2.0e3
    knob_ugwp_taumin: float = 0.25e-3
    knob_ugwp_lhmet: float = 200.0e3
    knob_ugwp_wvspec: int = 25
    knob_ugwp_azdir: int = 4
    knob_ugwp_effac: float = 1.0
    resolution: str = "C192"
    pref: float = 1.01325e5

    @classmethod
    def for_mesh(cls, mean_dx_m: float, **overrides) -> "GfsV17DragSettings":
        cres, tauamp, factor, _ = gfs_resolution_row(mean_dx_m)
        values = {"knob_ugwp_tauamp": tauamp, "psl_gwd_dx_factor": factor, "resolution": cres}
        values.update(overrides)
        return cls(**values)

    def receipt(self) -> dict:
        out = dict(self.__dict__)
        out.update({"gwd_opt": 2, "do_gwd_opt_psl": True, "knob_ugwp_version": 1, "knob_ugwp_solver": 2,
                    "knob_ugwp_dokdis": 2, "knob_ugwp_doheat": 1, "knob_ugwp_ndx4lh": 4,
                    "ccpp_physics": CCPP_PHYSICS_COMMIT, "global_workflow": GLOBAL_WORKFLOW_COMMIT})
        return out


#: The order of the NGW constant vector (kernel struct NgwConst).
NGW_CONST_NAMES = (
    "grav", "rgrav", "cpd", "rd", "fv", "rdi", "rcpd", "gor", "rcpdl", "grav2cpd", "omega2", "pi", "deg_to_rad",
    "bnv2min", "bnv2max", "dw2min", "rhp", "rh4", "mkzmin", "mkz2min", "v_kxw", "rv_kxw", "tau_min", "tamp_mpa",
    "zms", "nslope", "gw_eff", "ucrit", "psrc", "maxdudt", "maxdtdt", "max_eps", "dked_min", "dked_max",
    "iPr_ktgw", "sc2", "rain_max", "rain_lat", "rain_lim", "w_merra", "w_nomerra", "w_rain", "mtau_rain",
    "ft_min", "ft_max")


@dataclass
class NgwTables:
    """ugwp_common + initsolv_wmsdis (version 1) + init_global_gwdis, in binary64 as the Fortran forms them
    (scalar libm calls, the Fortran's operation order)."""
    constants: np.ndarray
    zci: np.ndarray
    zdci: np.ndarray
    zcosang: np.ndarray
    zsinang: np.ndarray
    kvg: np.ndarray
    kion: np.ndarray
    launch_level: int
    named: dict = field(default_factory=dict)


def ngw_tables(nominal_zu: np.ndarray, settings: GfsV17DragSettings, physcons=GFS_PHYSCONS) -> NgwTables:
    zu = [float(z) for z in np.asarray(nominal_zu, dtype=np.float64)]
    levs = len(zu)
    pi = physcons["pi"]
    grav, omega1, cpd, rd, rv = physcons["g"], physcons["omega"], physcons["cp"], physcons["rd"], physcons["rv"]
    fv = rv / rd - 1.0
    rgrav = 1.0 / grav
    rdi = 1.0 / rd
    rcpd = 1.0 / cpd
    gor = grav / rd
    grcp = grav * rcpd
    rcpdl = cpd * rgrav
    grav2cpd = grav * grcp
    pi2 = 2.0 * pi
    pih = 0.5 * pi
    deg_to_rad = pi / 180.0
    bnv2min = (pi2 / 1800.0) * (pi2 / 1800.0)
    bnv2max = (pi2 / 30.0) * (pi2 / 30.0)
    dw2min = 1.0
    omega2 = 2.0 * omega1
    hpscale = 7000.0
    rhp = 1.0 / hpscale
    rh4 = 0.25 * rhp
    mkzmin = pi2 / 80.0e3
    mkz2min = mkzmin * mkzmin
    mkzmax = pi2 / 500.0
    cdmin = 2.0e-2 / mkzmax
    # cires_ugwpv1_init
    pref = float(settings.pref)
    zkm = [0.001 * z for z in zu]
    pmb = [pref * math.exp(-z / hpscale) for z in zu]
    k = levs
    while k >= 1 and not (pmb[k - 1] > settings.knob_ugwp_palaunch):
        k -= 1
    launch_level = max(k - 1, 5)
    # init_global_gwdis
    vusurf, hpmol, kturbo, zturbo, zturw = 2.0e-5, 7.0, 100.0, 130.0, 30.0
    kdrag = 1.0 / 86400.0 / 30.0
    pa_alp, tau_alp = 750.0, 10.0
    ptop = pmb[levs - 1]
    rtau_fv3 = 1.0 / 86400.0 / tau_alp
    pih_dlog = pih / math.log(pa_alp / ptop)
    kvg = np.zeros(levs + 1)
    kion = np.zeros(levs + 1)
    for i in range(levs):
        ae1 = zkm[i] / hpmol
        vumol = vusurf * math.exp(ae1)
        x = (zkm[i] - zturbo) / zturw
        ae2 = -(x * x)
        keddy = kturbo * math.exp(ae2)
        kvg[i] = vumol + keddy
        kion[i] = kdrag
        if pmb[i] <= pa_alp:
            s = math.sin(pih_dlog * math.log(pa_alp / pmb[i]))
            kion[i] = kion[i] + rtau_fv3 * (s * s)
    kvg[levs], kion[levs] = kvg[levs - 1], kion[levs - 1]
    # initsolv_wmsdis, version 1
    nwav, nazd = int(settings.knob_ugwp_wvspec), int(settings.knob_ugwp_azdir)
    kxw = pi2 / settings.knob_ugwp_lhmet
    zang = pi2 / float(nazd)
    zcosang = np.array([math.cos((i - 1) * zang) for i in range(1, nazd + 1)])
    zsinang = np.array([math.sin((i - 1) * zang) for i in range(1, nazd + 1)])
    zms = pi2 / settings.knob_ugwp_lzstar
    bnfix = 6.28 / 300.0
    dlzmet = (settings.knob_ugwp_lzmax - settings.knob_ugwp_lzmin) / float(nwav - 1)
    zci = np.array([(settings.knob_ugwp_lzmin + (inc - 1) * dlzmet) / (pi2 / bnfix) for inc in range(1, nwav + 1)])
    zdx = (zci[nwav - 1] - zci[0]) / float(nwav - 1)
    zdci = np.full(nwav, zdx)
    max_kdis = 450.0
    max_eps = max_kdis * 4.0e-4
    named = {
        "grav": grav, "rgrav": rgrav, "cpd": cpd, "rd": rd, "fv": fv, "rdi": rdi, "rcpd": rcpd, "gor": gor,
        "rcpdl": rcpdl, "grav2cpd": grav2cpd, "omega2": omega2, "pi": pi, "deg_to_rad": deg_to_rad,
        "bnv2min": bnv2min, "bnv2max": bnv2max, "dw2min": dw2min, "rhp": rhp, "rh4": rh4, "mkzmin": mkzmin,
        "mkz2min": mkz2min, "v_kxw": kxw, "rv_kxw": 1.0 / kxw, "tau_min": settings.knob_ugwp_taumin,
        "tamp_mpa": settings.knob_ugwp_tauamp, "zms": zms, "nslope": float(settings.knob_ugwp_nslope),
        "gw_eff": float(settings.knob_ugwp_effac), "ucrit": cdmin, "psrc": settings.knob_ugwp_palaunch,
        "maxdudt": 450.0e-5, "maxdtdt": max_eps * 1.0e-3, "max_eps": max_eps, "dked_min": 0.01,
        "dked_max": max_kdis, "iPr_ktgw": 1.0 / 3.0, "sc2": 30.0 * 30.0, "rain_max": 8.0e-5, "rain_lat": 41.0,
        "rain_lim": 1.0e-5, "w_merra": 1.0, "w_nomerra": 1.0 - 1.0, "w_rain": 1.0, "mtau_rain": 1.0e-3,
        "ft_min": 0.5, "ft_max": 2.0,
    }
    constants = np.array([named[n] for n in NGW_CONST_NAMES], dtype=np.float64)
    return NgwTables(constants=constants, zci=zci, zdci=zdci, zcosang=zcosang, zsinang=zsinang, kvg=kvg,
                     kion=kion, launch_level=launch_level, named=named)


def module_source() -> str:
    return (Path(__file__).parent / "kernels" / "ugwpv1_gsldrag.cu").read_text(encoding="utf-8")


def module_options(precision: str) -> tuple[str, ...]:
    if precision == "double":
        return ("-std=c++17", "-fmad=false", "--ftz=false", "-DREAL_T=double", "-DREAL_IS_DOUBLE=1")
    if precision == "single":
        return ("-std=c++17", "-fmad=false", "--ftz=false", "-DREAL_T=float", "-DREAL_IS_DOUBLE=0")
    raise ValueError(f"precision must be 'double' or 'single', got {precision!r}")


@lru_cache(maxsize=None)
def _module(device: int, precision: str, per_column: bool = False):
    """NVRTC directly (CuPy's RawModule appends -ftz=true; see terrain_drag._module), one per device and
    precision (and per-column rows: :func:`per_column_source`)."""
    import cupy as cp
    from woof import nvrtc_ptx_cache as compiler

    source = per_column_source(module_source()) if per_column else module_source()
    options = module_options(precision)
    tag = "_rows" if per_column else ""
    with cp.cuda.Device(device):
        ptx, _ = compiler.compile_using_nvrtc(source, options, None, f"ugwpv1_gsldrag_{precision}{tag}.cu")
        module = cp.cuda.function.Module()
        module.load(ptx.encode() if isinstance(ptx, str) else ptx)
    try:
        from woof.certify.kernel_manifest import record_module
        record_module(f"{MODULE_KEY}:{precision}{tag}", source=source, options=options, module=None)
    except Exception:  # noqa: BLE001 - the manifest is a record, never a gate on the launch
        pass
    return module


def _kernel(name: str, precision: str, per_column: bool = False):
    import cupy as cp
    return _module(cp.cuda.Device().id, precision, bool(per_column)).get_function(name)


MASS_FIELDS = ("u", "v", "t", "q", "prsl", "prslk", "phil")
INTERFACE_FIELDS = ("prsi", "phii")
SURFACE_FIELDS = ("hpbl", "br1", "slmsk", "dx", "xlat_d", "sinlat", "rain")
STATIC_FIELDS = ("var", "oc1", "varss", "oc1ss", "elvmax")
STATIC_PLANES = ("oa4", "ol4", "oa4ss", "ol4ss")
_BLOCK = 128
NGW_ARRAYS = 29


class GfsV17Drag:
    """One mesh's drag: the settings, the NGW tables on the card, the scratch, the kernels."""

    def __init__(self, nominal_zu, settings: GfsV17DragSettings, *, precision: str = "double",
                 threads: int | None = None, rows: "ColumnRows | None" = None):
        import cupy as cp
        self.settings = settings
        self.rows = rows
        self.precision = precision
        self.dtype = np.float64 if precision == "double" else np.float32
        self.levels = int(len(nominal_zu))
        self.tables = ngw_tables(nominal_zu, settings)
        self.threads = threads
        dt = self.dtype
        t = self.tables
        self._dev = {name: cp.asarray(getattr(t, name).astype(dt)) for name in
                     ("constants", "zci", "zdci", "zcosang", "zsinang", "kvg", "kion")}
        self._scratch = None
        self.calls = 0
        if rows is not None:
            self._dev["tamp_col"] = cp.asarray(np.ascontiguousarray(rows.tauamp, dtype=dt))
            self._dev["dxf_col"] = cp.asarray(np.ascontiguousarray(rows.dx_factor, dtype=dt))

    def _scratch_for(self, nthr: int):
        import cupy as cp
        L = self.levels
        lp = L + 2
        nwav, nazd = len(self.tables.zci), len(self.tables.zcosang)
        per_thread = max(7 * lp, NGW_ARRAYS * lp + 4 * nazd * lp + 3 * nwav * nazd)
        need = per_thread * nthr
        if self._scratch is None or self._scratch.size < need:
            self._scratch = cp.zeros(need, dtype=self.dtype)
        return self._scratch

    def run(self, columns: Mapping[str, object], statics: Mapping[str, object], *, dtp: float,
            components: bool = False) -> dict:
        """Every output of ``ugwpv1_gsldrag_run`` this port forms, as device arrays [level, column]."""
        import cupy as cp
        dt = self.dtype
        L = self.levels
        nc = int(cp.asarray(columns["u"]).shape[1])

        def arr(x, shape):
            a = cp.ascontiguousarray(cp.asarray(x, dtype=dt))
            if a.shape != shape:
                raise ValueError(f"expected {shape}, got {a.shape}")
            return a

        c = {n: arr(columns[n], (L, nc)) for n in MASS_FIELDS}
        c.update({n: arr(columns[n], (L + 1, nc)) for n in INTERFACE_FIELDS})
        c.update({n: arr(columns[n], (nc,)) for n in SURFACE_FIELDS})
        kpbl = cp.ascontiguousarray(cp.asarray(columns["kpbl"], dtype=cp.int32))
        vtype = cp.ascontiguousarray(cp.asarray(columns["vtype"], dtype=cp.int32))
        s = {n: arr(statics[n], (nc,)) for n in STATIC_FIELDS}
        s.update({n: arr(statics[n], (4, nc)) for n in STATIC_PLANES})
        nthr = int(min(nc, self.threads or nc))
        scr = self._scratch_for(nthr)
        out = {n: cp.zeros((L, nc), dtype=dt) for n in
               ("du_oro", "dv_oro", "dt_oro", "du_ngw", "dv_ngw", "dt_ngw", "kdis_ngw")}
        out.update({n: cp.zeros((nc,), dtype=dt) for n in ("dusfc", "dvsfc", "rdxzb", "tau_ngw", "zngw")})
        diag3 = cp.zeros((8, L, nc), dtype=dt) if components else None
        diag2 = cp.zeros((8, nc), dtype=dt) if components else None
        null = np.uintp(0)
        pc = GFS_PHYSCONS
        st = self.settings
        grid = ((nthr + _BLOCK - 1) // _BLOCK,)
        scal = dt
        rows = self.rows is not None
        if rows and int(self._dev["tamp_col"].size) != nc:
            raise ValueError(f"per-column drag rows hold {int(self._dev['tamp_col'].size)} columns, the call {nc}")
        _kernel("gfs_drag_suite_psl", self.precision, rows)(grid, (_BLOCK,), (
            np.int32(nc), np.int32(L), np.int32(nthr),
            c["u"], c["v"], c["t"], c["q"], c["prsl"], c["prslk"], c["phil"], c["prsi"],
            kpbl, s["var"], s["oc1"], s["oa4"], s["ol4"], s["varss"], s["oc1ss"], s["oa4ss"], s["ol4ss"],
            s["elvmax"], c["slmsk"], c["br1"], c["hpbl"], vtype, c["dx"],
            scal(dtp), scal(pc["g"]), scal(pc["cp"]), scal(pc["rd"]), scal(pc["fvirt"]), scal(pc["pi"]),
            scal(st.alpha_fd), scal(st.psl_gwd_dx_factor), *((self._dev["dxf_col"],) if rows else ()),
            np.int32(st.do_gsl_drag_ls_bl), np.int32(st.do_gsl_drag_ss), np.int32(st.do_gsl_drag_tofd),
            out["du_oro"], out["dv_oro"], out["dt_oro"], out["dusfc"], out["dvsfc"], out["rdxzb"],
            diag3 if diag3 is not None else null, diag2 if diag2 is not None else null, scr))
        if st.do_ugwp_v1:
            rgrav = scal(self.tables.named["rgrav"])
            zmet = c["phil"] * rgrav
            zmeti = c["phii"] * rgrav
            d = self._dev
            _kernel("gfs_ugwpv1_ngw", self.precision, rows)(grid, (_BLOCK,), (
                np.int32(nc), np.int32(L), np.int32(nthr), np.int32(len(self.tables.zci)),
                np.int32(len(self.tables.zcosang)),
                c["u"], c["v"], c["t"], c["q"], c["prsl"], c["prslk"], zmet, c["prsi"], zmeti,
                c["xlat_d"], c["sinlat"], c["rain"], d["zci"], d["zdci"], d["zcosang"], d["zsinang"],
                d["kvg"], d["kion"], scal(dtp), d["constants"], *((d["tamp_col"],) if rows else ()),
                out["du_ngw"], out["dv_ngw"], out["dt_ngw"], out["kdis_ngw"], out["zngw"], out["tau_ngw"], scr))
        out["du_gw"] = out["du_oro"] + out["du_ngw"]
        out["dv_gw"] = out["dv_oro"] + out["dv_ngw"]
        out["dt_gw"] = out["dt_oro"] + out["dt_ngw"]
        out["kdis_gw"] = out["kdis_ngw"].copy()
        if components:
            for i, name in enumerate(("ls_x", "ls_y", "bl_x", "bl_y", "fd_x", "fd_y", "ss_x", "ss_y")):
                out[f"dtau_{name}"] = diag3[i]
                out[f"dsfc_{name}"] = diag2[i]
        self.calls += 1
        return out


# ---------------------------------------------------------------------------------------------------------------
# The gfs_v17 physics-group slots (woof.core.gfs_group): ugwpv1_gsldrag and ugwpv1_gsldrag_post.
# ---------------------------------------------------------------------------------------------------------------
#: CCPP standard names the slot reads from the GFS state (woof.core.gfs_state.GfsState.fields).
SLOT_READS = {
    "u": "x_wind", "v": "y_wind", "t": "air_temperature", "q": "specific_humidity",
    "prsl": "air_pressure", "prslk": "dimensionless_exner_function", "phil": "geopotential",
    "prsi": "air_pressure_at_interface", "phii": "geopotential_at_interface",
    "kpbl": "vertical_index_at_top_of_atmosphere_boundary_layer",
    "hpbl": "atmosphere_boundary_layer_thickness", "br1": "bulk_richardson_number_at_lowest_model_level",
    "slmsk": "area_type", "vtype": "vegetation_type_classification",
    "rain": "nonnegative_lwe_thickness_of_precipitation_amount_on_dynamics_timestep",
}
#: What the slot writes (ugwpv1_gsldrag_run's outputs by their standard names).
SLOT_WRITES = {
    "du_gw": "tendency_of_x_wind", "dv_gw": "tendency_of_y_wind", "dt_gw": "tendency_of_air_temperature",
    "kdis_gw": "atmosphere_momentum_diffusivity_due_to_gravity_wave_drag",
    "kdis_ngw": "atmosphere_momentum_diffusivity_due_to_nonorographic_gravity_wave_drag",
    "du_ngw": "tendency_of_x_wind_due_to_nonorographic_gravity_wave_drag",
    "dv_ngw": "tendency_of_y_wind_due_to_nonorographic_gravity_wave_drag",
    "dt_ngw": "tendency_of_air_temperature_due_to_nonorographic_gravity_wave_drag",
    "dusfc": "instantaneous_x_stress_due_to_gravity_wave_drag",
    "dvsfc": "instantaneous_y_stress_due_to_gravity_wave_drag",
    "tau_ngw": "instantaneous_momentum_flux_due_to_nonstationary_gravity_wave",
    "zngw": "height_of_launch_level_of_nonorographic_gravity_waves",
    "rdxzb": "level_of_dividing_streamline",
}


class GfsV17DragSlot:
    """``ugwpv1_gsldrag`` as a gfs_v17 group binding: ``slot(state, ctx)``.

    ``geometry`` holds the per-column fixed inputs on the card: ``dx`` (m, sqrt of the cell area, GFS's
    characteristic_grid_lengthscale), ``xlat_d`` (degrees) and ``sinlat``; ``statics`` the GSL statistics by
    :data:`STATIC_FIELDS`/:data:`STATIC_PLANES` (``elvmax`` above the cell's mean surface, as GFS's is).
    Geopotential is taken relative to the surface (GFS's ``phii(:,1) = 0``): the slot subtracts the
    lowest interface value, which is 0 already when the state follows get_phi_fv3.  ``kpbl`` is the
    Fortran (1-based) index satmedmfvdifq writes.  The outputs go into the state under
    :data:`SLOT_WRITES` for GFS_GWD_generic_post (tend_opt_gwd 3) to apply.
    """

    def __init__(self, drag: GfsV17Drag, statics: Mapping[str, object], geometry: Mapping[str, object]):
        self.drag = drag
        self.statics = dict(statics)
        self.geometry = dict(geometry)

    def __call__(self, state, ctx) -> None:
        import cupy as cp
        f = state.fields
        missing = [name for name in SLOT_READS.values() if name not in f]
        if missing:
            raise KeyError("ugwpv1_gsldrag (woof.core.ugwpv1_gsldrag) needs the GFS state field(s) "
                           + ", ".join(missing) + " in state.fields (woof.core.gfs_v17_host provides them)")
        cols = {k: f[name] for k, name in SLOT_READS.items()}
        phii = cp.asarray(f["geopotential_at_interface"])
        base = phii[0:1]
        cols["phii"] = phii - base
        cols["phil"] = cp.asarray(f["geopotential"]) - base
        cols.update({k: self.geometry[k] for k in ("dx", "xlat_d", "sinlat")})
        record = getattr(ctx, "extra", {}).get("record_drag")   # a derivative's recorder (woof.ad); absent in a forecast
        if record is not None:
            record(self.drag, cols, self.statics, float(ctx.dt))
        out = self.drag.run(cols, self.statics, dtp=float(ctx.dt))
        for key, name in SLOT_WRITES.items():
            f[name] = out[key]

    def post(self, state, ctx) -> None:
        """``ugwpv1_gsldrag_post``: diagnostics accumulation only under ldiag_ugwp (False in GFS v17)."""
        return None


def mesh_statics(oro_ls_ss: Mapping[str, np.ndarray], elvmax_msl, terrain, *, dtype=np.float64) -> dict:
    """The drag's statistics from the mesh's own files: the GSL large- and small-scale sets
    (``var2dls conls oa1ls..oa4ls ol1ls..ol4ls`` and the ``ss`` twins, woof.hex.ugwp_oro) and the maximum
    sub-grid elevation (m above sea level, woof.hex.kim_gwd_static) taken above the cell's mean terrain, as
    GFS's elvmax is (gwdps.f compares G*ELVMAX with the geopotential above the surface)."""
    g = {k: np.asarray(v, dtype=np.float64).reshape(-1) for k, v in oro_ls_ss.items()}
    out = {
        "var": g["var2dls"], "oc1": g["conls"],
        "oa4": np.stack([g[f"oa{i}ls"] for i in range(1, 5)]),
        "ol4": np.stack([g[f"ol{i}ls"] for i in range(1, 5)]),
        "varss": g["var2dss"], "oc1ss": g["conss"],
        "oa4ss": np.stack([g[f"oa{i}ss"] for i in range(1, 5)]),
        "ol4ss": np.stack([g[f"ol{i}ss"] for i in range(1, 5)]),
        "elvmax": np.maximum(np.asarray(elvmax_msl, dtype=np.float64).reshape(-1)
                             - np.asarray(terrain, dtype=np.float64).reshape(-1), 0.0),
    }
    return {k: np.ascontiguousarray(v, dtype=dtype) for k, v in out.items()}

"""The GFS v17 surface group on the column route (suite ``gfs_v17``; experimental, opt-in).

What runs, in the GFS v17 suite's order (ufs-community/ccpp-physics 8b1a00854f, Apache-2.0):
``GFS_surface_generic_pre``, ``GFS_surface_composites_pre``, ``GFS_surface_composites_inter``,
then the two-pass surface loop ``sfc_diff``, ``GFS_surface_loop_control_part1``, the water model
(NSST in GFS v17; ``sfc_ocean`` when ``nstf_name1 = 0``), the land model (Noah-MP),
``sfc_sice``, ``GFS_surface_loop_control_part2``; then ``GFS_surface_composites_post``,
``sfc_diag``, ``sfc_diag_post`` and ``GFS_surface_generic_post``.  Kernels:
``kernels/gfs_surface.cu`` (one thread a column, binary64 strict or binary32 fast).  Literals
without a kind are binary64, as the UFS 64-bit build compiles the schemes (-fdefault-real-8).

Every field lives in one structure-of-arrays device buffer ``S[field, column]``; the field names
are the Fortran argument names of the schemes (``cm_wat``, ``ch_lnd``, ``tsurf_ice``,
``uustar_wat``, ``zorlo``...), the list is ``GFS_SFC_FIELDS`` in the .cu file.  The water and
land schemes read and write their ``_wat`` / ``_lnd`` views between ``sfc_diff`` and ``sfc_sice``.

Nothing here runs unless a ``gfs_v17`` suite selects it; every other suite is untouched.
"""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np

_KDIR = Path(__file__).resolve().parent / "kernels"
#: Model%huge, the netCDF float fill value CCPP writes into absent surface types.
HUGE = 9.9692099683868690e36
#: physcons con_tice: freezing temperature of sea water (K).
TGICE = 271.2


def field_names(source: str | None = None) -> tuple[str, ...]:
    """The GFS_SFC_FIELDS X-macro of gfs_surface.cu, in order."""
    text = source if source is not None else (_KDIR / "gfs_surface.cu").read_text(encoding="utf-8")
    m = re.search(r"#define GFS_SFC_FIELDS\(X\)(.*?)\n\n", text, re.S)
    if m is None:
        raise ValueError("gfs_surface.cu has no GFS_SFC_FIELDS list")
    return tuple(re.findall(r"X\((\w+)\)", m.group(1)))


FIELDS = field_names()
INDEX = {name: k for k, name in enumerate(FIELDS)}


@dataclasses.dataclass(frozen=True)
class GfsSurfaceSettings:
    """GFS v17's values (UFS input.nml / GFS_typedefs defaults, see the suite row)."""
    frac_grid: bool = True
    ivegsrc: int = 1
    isot: int = 1
    sfc_z0_type: int = 0
    redrag: bool = True
    thsfc_loc: bool = True
    lseaspray: bool = True
    nstf_name1: int = 2
    lheatstrg: bool = False
    h0facu: float = 0.25
    h0facs: float = 0.25
    min_seaice: float = 0.15
    min_lakeice: float = 0.15
    opt_diag: int = 2
    lsm_is_noahmp: bool = True
    precision: str = "double"

    def __post_init__(self):
        if self.precision not in ("double", "single"):
            raise ValueError(f"gfs_surface precision must be 'double' or 'single', not {self.precision!r}")
        if self.sfc_z0_type not in (-1, 0, 6, 7):
            raise ValueError(f"sfc_diff has no ocean roughness option sfc_z0_type={self.sfc_z0_type}")


#: Interstitial values GFS_interstitial_reset writes each physics step (CCPP_typedefs.F90:1407-1783).
_RESET_HUGE = tuple(f"{base}_{sfx}" for sfx in ("wat", "lnd", "ice") for base in (
    "cm", "ch", "chh", "cmm", "ep1d", "evap", "fh", "fh2", "fm", "fm10", "hflx", "qss", "rb",
    "stress", "tprcp", "tsurf", "uustar")) + ("tsfc_wat", "wind")
_RESET_ZERO = ("ztmax_wat", "ztmax_lnd", "ztmax_ice", "gflx_wat", "gflx_lnd", "gflx_ice", "gflx",
               "ep1d", "cd", "cdq", "rb", "stress", "zvfun", "frland", "flag_guess", "flag_cice",
               "flag_lakefreeze", "dry", "icy", "wet", "islmsk", "islmsk_cice", "gabsbdlw_ice")
_RESET_ONE = ("flag_iter",)


class GfsSurface:
    """The GFS surface group for ``n`` columns on the current CUDA device."""

    def __init__(self, n: int, settings: GfsSurfaceSettings | None = None):
        import cupy as cp
        self.cp = cp
        self.n = int(n)
        self.settings = settings or GfsSurfaceSettings()
        self.dtype = cp.float64 if self.settings.precision == "double" else cp.float32
        self.sfx = "f64" if self.settings.precision == "double" else "f32"
        self.S = cp.zeros((len(FIELDS), self.n), dtype=self.dtype)
        self._err = cp.zeros(1, dtype=cp.int32)
        self.table = _fpvs_table()

    # -- views ---------------------------------------------------------------------------------
    def view(self, name: str):
        return self.S[INDEX[name]]

    def load(self, values) -> None:
        for name, value in values.items():
            self.S[INDEX[name]] = self.cp.asarray(value, dtype=self.dtype)

    def _launch(self, func: str, *args) -> None:
        from woof.core.kernels import get_kernel
        block = 128
        grid = ((self.n + block - 1) // block,)
        get_kernel("gfs_surface", f"{func}_{self.sfx}")(grid, (block,), (self.S, np.int64(self.n)) + args)

    # -- the schemes ---------------------------------------------------------------------------
    def interstitial_reset(self) -> None:
        for name in _RESET_HUGE:
            self.S[INDEX[name]] = HUGE
        for name in _RESET_ZERO:
            self.S[INDEX[name]] = 0
        for name in _RESET_ONE:
            self.S[INDEX[name]] = 1

    def generic_pre(self) -> None:
        s = self.settings
        self._launch("gfs_generic_pre", np.int32(s.ivegsrc), np.int32(s.isot))

    def composites_pre(self, kdt: int) -> None:
        s = self.settings
        self._launch("gfs_composites_pre", np.int32(s.frac_grid), np.int32(0), np.int32(0), np.int32(kdt),
                     np.float64(s.min_lakeice), np.float64(s.min_seaice))

    def composites_inter(self) -> None:
        self._launch("gfs_composites_inter")

    def sfc_diff(self) -> None:
        s = self.settings
        self._err[...] = 0
        self._launch("gfs_sfc_diff", np.int32(s.ivegsrc), np.int32(s.sfc_z0_type), np.int32(s.redrag),
                     np.int32(0), np.int32(s.thsfc_loc), self._err)

    def loop_part1(self, iteration: int) -> None:
        self._launch("gfs_loop_part1", np.int32(iteration))

    def sfc_ocean(self) -> None:
        s = self.settings
        self._launch("gfs_sfc_ocean", np.int32(s.lseaspray), np.int32(0), self.table)

    def sfc_sice(self, delt: float) -> None:
        self._launch("gfs_sfc_sice", np.float64(delt), np.int32(self.settings.thsfc_loc), self.table)

    def loop_part2(self, iteration: int) -> None:
        s = self.settings
        self._launch("gfs_loop_part2", np.int32(iteration), np.int32(s.lsm_is_noahmp), np.int32(s.nstf_name1))

    def composites_post(self) -> None:
        s = self.settings
        self._launch("gfs_composites_post", np.int32(s.frac_grid), np.int32(s.thsfc_loc),
                     np.int32(s.lheatstrg), np.float64(s.h0facu), np.float64(s.h0facs))

    def sfc_diag(self) -> None:
        self._launch("gfs_sfc_diag", np.int32(0), np.int32(self.settings.thsfc_loc), self.table)

    def sfc_diag_post(self, lssav: bool = True) -> None:
        s = self.settings
        self._launch("gfs_sfc_diag_post", np.int32(s.lsm_is_noahmp), np.int32(s.opt_diag), np.int32(lssav))

    def generic_post(self, dtf: float, lssav: bool = True) -> None:
        s = self.settings
        self._launch("gfs_generic_post", np.int32(lssav), np.int32(s.lheatstrg), np.float64(dtf),
                     np.float64(s.h0facu), np.float64(s.h0facs))

    def sfc_diff_error(self) -> bool:
        return bool(int(self._err.get()[0]))

    # -- one physics step ----------------------------------------------------------------------
    def step(self, *, kdt: int, delt: float, water=None, land=None, lssav: bool = True,
             after_stage=None) -> None:
        """The surface group of one GFS physics step, in the suite's order.

        ``water(surface, iteration)`` runs the water model on the ``_wat`` views (NSST in GFS v17;
        ``None`` runs ``sfc_ocean``); ``land(surface, iteration)`` runs the land model on the
        ``_lnd`` views (``None`` leaves the land answers already loaded).  ``after_stage(k)``, when
        given, is called after each stage (the reference test dumps there).
        """
        mark = after_stage or (lambda k: None)
        stage = 0
        self.interstitial_reset(); mark(stage)
        self.generic_pre(); stage += 1; mark(stage)
        self.composites_pre(kdt); stage += 1; mark(stage)
        self.composites_inter(); stage += 1; mark(stage)
        for iteration in (1, 2):
            self.sfc_diff()
            self.loop_part1(iteration); stage += 1; mark(stage)
            if water is None:
                self.sfc_ocean()
            else:
                water(self, iteration)
            stage += 1; mark(stage)
            if land is not None:
                land(self, iteration)
            self.sfc_sice(delt)
            self.loop_part2(iteration); stage += 1; mark(stage)
        if self.sfc_diff_error():
            raise ValueError(f"sfc_diff: no ocean roughness option sfc_z0_type={self.settings.sfc_z0_type}")
        self.composites_post(); stage += 1; mark(stage)
        self.sfc_diag(); stage += 1; mark(stage)
        self.sfc_diag_post(lssav); stage += 1; mark(stage)
        self.generic_post(delt, lssav); stage += 1; mark(stage)


_TABLE = {}


def _fpvs_table():
    """funcphys's 7501-point saturation table, built once a device (the SA-TKE-EDMF table)."""
    import cupy as cp
    dev = cp.cuda.Device().id
    if dev not in _TABLE:
        from woof.core.satmedmf import build_table
        _TABLE[dev] = build_table()
    return _TABLE[dev]

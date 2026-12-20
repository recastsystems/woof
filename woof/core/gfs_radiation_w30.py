"""WOOF_GFS_RRTMGP_W30=1: another cloud form for GFS v17's RRTMGP (experimental, opt-in, off by default).

The GFS v17 radiation group is NOAA's ccpp-physics at UFS's flags, graded against that Fortran
(tests/test_gfs_radiation.py), and the default runs stay that.  This switch changes what NOAA's
code does with fractional cloud, on both the ordinary unit (gfs_rrtmgp.cu) and the binary32 one
(gfs_rrtmgp_fast.cu):

* McICA sampling.  GFS draws its second random stream from the seed of the first, so the two are
  one stream and the draw that decides the overlap also decides the cloud: a layer of 50% cloud
  under cloud at overlap 0.5 is sampled cloudy on 75% of the g-points.  Here each g-point carries
  a rank, kept with the overlap probability of the interface above the layer and redrawn
  otherwise, from a counter-based generator (Philox4x32-10, keyed by the same mesh seeds), so
  every layer is sampled at its own fraction.
* Cloud water.  GFS hands McICA the grid mean water path, which a cloudy subcolumn then carries in
  place of the water in cloud, so a layer of fraction f is radiated with f times its water.  Here
  the four paths are divided by the fraction, the fraction has no detection threshold (water
  always has a fraction), and the top layer keeps its cloud.
* Shortwave layers.  Cloud, rain and snow are combined first and delta-scaled once; the PIFM
  coefficients are written in 1 - single scattering albedo.

The kernel files are not edited: woof/core/kernels/w30/ holds a unified diff per unit, applied
in memory when the switch is on, and an ordinary file edited under it refuses the composition.
Refused under strict numerics and WRF-exact (the Fortran-graded runs) and while an adjoint is
attached: the GFS v17 adjoint differentiates the ordinary unit.
"""
from __future__ import annotations

import os
from pathlib import Path

ENV = "WOOF_GFS_RRTMGP_W30"
_DIR = Path(__file__).with_name("kernels") / "w30"
#: ordinary unit -> its diff in kernels/w30/
DIFF_UNITS = {
    "gfs_rrtmgp.cu": "gfs_rrtmgp.cu.diff",
    "gfs_rrtmgp_fast.cu": "gfs_rrtmgp_fast.cu.diff",
}


def enabled() -> bool:
    """True when ``WOOF_GFS_RRTMGP_W30=1``; refused where a run promises NOAA's own arithmetic."""
    raw = os.environ.get(ENV, "").strip()
    if raw in ("", "0"):
        return False
    if raw != "1":
        raise ValueError(f"{ENV} takes 1 or 0, got {raw!r}")
    from woof.core import regional_speed
    if regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict":
        raise ValueError(f"{ENV}=1 is refused under strict numerics and WRF-exact: "
                         "those runs are NOAA's GFS v17 radiation as written")
    if regional_speed._adjoint_attached():
        raise ValueError(f"{ENV}=1 is refused with an adjoint attached: the GFS v17 adjoint "
                         "differentiates the ordinary unit, not this one")
    return True


def apply(unit: str, source: str) -> str:
    """``source`` (the ordinary ``unit``) in its w30 form."""
    from woof.core.kernel_diffs import apply_in_order
    return apply_in_order((_DIR / DIFF_UNITS[unit]).read_text(encoding="utf-8"), source,
                          label=unit, switch=ENV)


def unit_source(unit: str, source: str) -> str:
    """What a process compiles for ``unit``: ``source`` itself unless the switch is on."""
    return apply(unit, source) if enabled() else source


def attach(rad) -> None:
    """Give a built ``GfsRadiation`` this form of gfs_rrtmgp.cu, under the options it compiles with.

    gfs_radiation.py itself is unchanged: the radiation twin pins its bytes
    (woof/ad/gfs_v17/radiation/twin.py).  The binary32 unit is composed where
    gfs_radiation_fast.init_fast_backend reads it.
    """
    from woof.certify.kernel_manifest import record_module
    from woof.core import gfs_radiation
    source = apply("gfs_rrtmgp.cu", Path(gfs_radiation._SRC).read_text(encoding="utf-8"))
    options = ("-std=c++14", f"-DMAXLAY={rad.nlay}", f"-DNGPT_LW={rad.lw['ngpt']}",
               f"-DNGPT_SW={rad.sw['ngpt']}",
               *(("-DGFS_FP64", "--fmad=false") if rad.precision == "double" else ()))
    rad.mod = rad.cp.RawModule(code=source, options=options)
    record_module("gfs_v17:gfs_radiation_w30:attach", source=source, options=options, module=rad.mod)

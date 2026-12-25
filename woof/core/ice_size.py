"""What a microphysics scheme's radius is, and what the radiation tables take it for.

A radiation table gives the extinction of a mass of cloud by the size of its particles.  What has to come through is
the area the particles show: extinction is twice that area, and absorption in the long wave is close to it for all but
the smallest particles.  The size that belongs to a mass and an area is the radius of solid ice, or of water:

    r = 3 V / (4 A)        V = mass / density of solid ice (917 kg/m3) or water, A = projected area, summed over sizes

The tables are laid out in it, each in a length of its own:

    legacy RRTMG, cloud ice and snow     Fu's generalized size, Dge = 8 / (3 sqrt(3)) r = 1.5396 r   (Fu 1996)
    RTE+RRTMGP, ice                      the diameter 2 r
    both, droplets                       r

Read back from the tables themselves, extinction times size is (4/sqrt(3))/0.917 for the first, 3/0.917 for the second
and 3/2 for droplets, as it is for areas (tests/test_ice_size.py).

THE BREAKAGE.  A microphysics scheme hands over half the ratio of the third to the second moment of its particles'
diameters.  That is r for solid spheres and for nothing else, and it is a radius, while WRF, MPAS-A and NOAA's forks
look it up in the legacy table as if it were Dge.  Cloud ice is then 1.5 times too thick for sunlight and for heat.
Snow goes wrong the other way: Thompson's snow has half the moment ratio of flakes that weigh 0.069 D^2, which says
nothing about their area, and past 130 um the wrappers cut its mass by the square of the size where the area falls with
the size, so snow of 300 um is about six times too thin.  A smaller fault has the same cause: the droplet radius of WSM3,
WSM5, WSM6 and WSM7 takes the slope of drops all of one size for an exponential distribution and is 1.82 times too large.

:data:`ROWS` holds one row for each scheme that hands sizes to radiation: what its radius is in terms of r.  The
radiation codes apply their own length after it, and the bounds of their tables after that.  Ice or snow larger than
the last entry keeps its area: it is looked up at the last entry with its mass reduced in proportion to the size.

THE SWITCH.  On by default in a fast run that entered one of WOOF-ArWen's doors.  Strict numerics, ``GPUWM_WRF_EXACT=1``,
``physics.mode = "exact"``, the adjoint's tape and ``WOOF_ICE_SIZE=0`` keep WRF's words.  The GFS v17 suite is a suite
of its own with its own radiation group: there it is on in every run but a strict one (:func:`gfs_v17`).
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Mapping

import numpy as np

ENV = "WOOF_ICE_SIZE"

SOLID_ICE = 917.0
#: Fu's generalized effective size for one unit of r: (2/sqrt(3)) V/A against (3/4) V/A.
DGE_PER_RADIUS = 8.0 / (3.0 * math.sqrt(3.0))
#: Last entry of the legacy ice table (um), and the first.
DGE_MIN_UM, DGE_MAX_UM = 5.0, 140.0
#: The diameters of RTE+RRTMGP's ice table (um).
DIAMETER_MIN_UM, DIAMETER_MAX_UM = 10.0, 180.0

#: WRF's temperature table (Kristjansson and Mitchell), for layers no scheme sized, holds Ebert and Curry's radius;
#: WRF turns it into Dge with 1.0315 (module_ra_rrtmg_lw.F, iceflglw = 3), so r is 0.67 of it.
TABLE_DGE = 1.0315
TABLE_RADIUS = TABLE_DGE / DGE_PER_RADIUS


@dataclass(frozen=True)
class Radius:
    """r of solid ice from the handed radius, both in um: ``min(factor * handed**power, cap * handed)``."""

    factor: float
    power: float = 1.0
    cap: float = 0.0          # 0: no cap


def _spheres(density: float) -> Radius:
    """Half the ratio of the third to the second moment, of spheres of ``density`` kg/m3."""
    return Radius(density / SOLID_ICE)


def _discs(mass: float, exponent: float) -> Radius:
    """Particles of ``mass * D**exponent`` (SI) that show the disc pi/4 D^2, from 1.5/slope of an exponential
    distribution: r = 3 mass Gamma(b+1) / (2 pi 917) slope**(2-b).  With b = 2 the radius is the same at every size."""
    r = 3.0 * mass * math.gamma(exponent + 1.0) / (2.0 * math.pi * SOLID_ICE)
    return Radius(1.0e6 * r * (1.5e6) ** (2.0 - exponent), exponent - 2.0)


@dataclass(frozen=True)
class Sizes:
    """One scheme's row: its droplet radius, ice radius and snow radius in terms of r."""

    scheme: str
    words: str
    droplet: float
    ice: Radius
    snow: Radius


#: Flakes of 0.069 D^2 kg (Thompson et al. 2008) with the disc area their collection uses: r = 71.85 um at every size.
FLAKES = _discs(0.069, 2.0)

THOMPSON = Sizes(
    "Thompson and TEMPO",
    "Droplets: half of M3/M2.  Ice: half of M3/M2 of spheres of 890 kg/m3.  Snow: half of M3/M2 of the largest "
    "dimension of flakes that weigh 0.069 D^2 and collect with the area pi/4 D^2; mass over area is one number for them.",
    1.0, _spheres(890.0), FLAKES)

_WSM_SNOW = Radius(3.0 * 100.0 / SOLID_ICE)
WDM = Sizes(
    "WDM5, WDM6, WDM7",
    "Droplets: half of M3/M2.  Ice: 3V/(4A) of bullet rosettes (Bae et al. 2016, eq. 5).  Snow: 0.5/slope of an "
    "exponential distribution of spheres of 100 kg/m3, whose half M3/M2 is 1.5/slope.",
    1.0, Radius(1.0), _WSM_SNOW)
WSM = Sizes(
    "WSM3, WSM5, WSM6, WSM6R, WSM7",
    "Ice and snow as WDM.  Droplets: 1.5/slope of an exponential distribution, with the slope of drops all of one "
    "size, (pi rho N/(6 q))^(1/3) for (pi rho N/q)^(1/3): 6^(1/3) times too large.",
    6.0 ** (-1.0 / 3.0), Radius(1.0), _WSM_SNOW)
NSSL = Sizes(
    "NSSL two-moment",
    "Half of M3/M2 of spheres: droplets, ice of 900 kg/m3, snow of 100 kg/m3.",
    1.0, _spheres(900.0), _spheres(100.0))
P3 = Sizes(
    "P3",
    "Ice: 3 mass/(4 * 916.7 * area) from P3's own table, for every kind of ice it carries.",
    1.0, _spheres(916.7), _spheres(916.7))
ISHMAEL = Sizes(
    "Jensen ISHMAEL",
    "Ice: 3V/(4A) of its spheroids at their own density; the scheme turns it into solid ice (kernels/ishmael.cu).",
    1.0, Radius(1.0), Radius(1.0))
MORRISON = Sizes(
    "Morrison",
    "Half of M3/M2 of spheres: droplets, ice of 500 kg/m3, snow of 100 kg/m3.",
    1.0, _spheres(500.0), _spheres(100.0))
CAM_MG = Sizes(
    "CAM 5.1 (Morrison-Gettelman)",
    "Half of M3/M2 of ice spheres of 500 kg/m3, for ice and snow together.",
    1.0, _spheres(500.0), _spheres(500.0))
MILBRANDT = Sizes(
    "Milbrandt-Yau",
    "Droplets and ice: half of M3/M2, ice weighing 440 D^3.  Snow: 1.5/slope of flakes that weigh 0.1597 D^2.078.",
    1.0, _spheres(6.0 * 440.0 / math.pi), _discs(0.1597, 2.078))


def _goddard_snow() -> Radius:
    """1.5/slope of an exponential distribution of spheres whose density follows from the slope.

    Density (g/cm3) = 0.001996 (N0/(rho q))**0.2995, at most 0.9 (gsfcgce4ice.F, sgmap), and N0/(rho q) =
    slope**4/(pi density), slope in 1/cm: density = (0.001996 pi**-0.2995)**(1/1.2995) slope**(1.198/1.2995).
    """
    e = 0.2995
    a, b = (0.001996 * math.pi ** -e) ** (1.0 / (1.0 + e)), 4.0 * e / (1.0 + e)
    return Radius(a * 1.5e4 ** b * 1000.0 / SOLID_ICE, 1.0 - b, 900.0 / SOLID_ICE)


GODDARD = Sizes(
    "Goddard 4-ice",
    "Droplets: half of M3/M2.  Ice: the Goddard radiation's radius for solid ice, by temperature.  Snow: half of "
    "M3/M2 of spheres whose density follows from their size.",
    1.0, Radius(1.0), _goddard_snow())

#: ``mp_physics`` -> its row, for every scheme whose sizes any radiation code here reads.
ROWS: Mapping[int, Sizes] = {
    8: THOMPSON, 28: THOMPSON, 29: THOMPSON, 38: THOMPSON, 900: THOMPSON,
    3: WSM, 4: WSM, 6: WSM, 24: WSM, 106: WSM,
    14: WDM, 16: WDM, 26: WDM,
    18: NSSL,
    50: P3, 51: P3, 52: P3, 53: P3, 55: ISHMAEL,
    7: GODDARD, 10: MORRISON, 40: MORRISON, 11: CAM_MG, 9: MILBRANDT,
}

#: A handed snow radius (um) up to here was never computed (WRF's background is 9.99, NOAA's fork's 10.01).
UNSIZED_SNOW_UM = 10.1


def row(mp_physics) -> Sizes:
    """The row of ``mp_physics``; a scheme without one has no known size and is refused."""
    found = ROWS.get(int(mp_physics))
    if found is None:
        raise NotImplementedError(
            f"mp_physics={int(mp_physics)} hands particle sizes to radiation and has no row in woof.core.ice_size.ROWS, "
            "so what its radius means is not known; add the row from the scheme's own size distribution, or run with "
            f"{ENV}=0 to look the radius up as it is")
    return found


def enabled(cfg) -> bool:
    """Whether this run turns the schemes' radii into the tables' sizes (see THE SWITCH)."""
    from woof.core.pbl_budget import _on
    return _on(ENV, cfg)


def active_row(cfg, mp_physics) -> Sizes | None:
    """The row this run applies to the radii of ``mp_physics``, or None where it keeps WRF's words."""
    return row(mp_physics) if enabled(cfg) else None


def solid(xp, handed, rule: Radius):
    """r of solid ice (um) for the handed radii (um), as float32."""
    f32 = np.float32
    if rule.power == 0.0:
        return xp.full_like(handed, f32(rule.factor))
    if rule.power == 1.0:
        return f32(rule.factor) * handed
    r = f32(rule.factor) * xp.power(handed, f32(rule.power))
    return xp.minimum(r, f32(rule.cap) * handed) if rule.cap else r


def solid_snow(xp, handed, rule: Radius):
    """:func:`solid` for snow.  A handed radius at the background a scheme starts from (10 um) is a layer it has not
    sized yet: the first radiation call comes before the first microphysics.  Such snow takes :data:`FLAKES`."""
    return xp.where(handed > np.float32(UNSIZED_SNOW_UM), solid(xp, handed, rule), np.float32(FLAKES.factor))


def ice_and_snow(xp, qi, qs, ice, snow):
    """``(diameter, share)`` for one table that holds ice and snow together (RTE+RRTMGP).

    ``ice`` and ``snow`` are r in um.  The two masses keep the area they have apart, (qi + qs)/r = qi/r_i + qs/r_s;
    ``share`` is the part of the mass to look up where the diameter is past the table's end."""
    f32 = np.float32
    area = qi / ice + qs / snow
    diameter = xp.where(area > f32(0.0), f32(2.0) * (qi + qs) / xp.where(area > f32(0.0), area, f32(1.0)), f32(50.0))
    share = xp.minimum(f32(1.0), f32(DIAMETER_MAX_UM) / diameter)
    return xp.clip(diameter, f32(DIAMETER_MIN_UM), f32(DIAMETER_MAX_UM)), share


def column_options(cfg) -> dict:
    """What a registry-dispatched microphysics column is asked for: Jensen ISHMAEL knows the density of each of its
    ice categories only inside its kernel, so it hands over r itself."""
    return {"solid_radius": True} if ROWS.get(int(cfg.mp_physics)) is ISHMAEL and enabled(cfg) else {}


def surface_radii(xp, cfg, mp_physics, radii):
    """The microphysics' radii (um) as r, for the codes that read them with a formula for solid ice: FARMS (effective
    diameter 2 r) and the slanted cloud shadows.  ``radii`` maps effc/effi/effs to arrays or None.  It comes back as
    it is where the switch is off or the scheme has no sizes of its own, and a layer the scheme did not size keeps the
    radius those codes test for."""
    if int(mp_physics) not in ROWS or all(v is None for v in radii.values()) or not enabled(cfg):
        return radii
    f32, out, sizes = np.float32, dict(radii), row(mp_physics)
    for name, unsized, turn in (("effc", 2.5, lambda r: f32(sizes.droplet) * r),
                                ("effi", 5.1, lambda r: solid(xp, r, sizes.ice)),
                                ("effs", UNSIZED_SNOW_UM, lambda r: solid(xp, r, sizes.snow))):
        r = radii.get(name)
        if r is not None:
            out[name] = xp.where(r > f32(unsized), xp.maximum(turn(r), f32(unsized + 0.01)), r).astype(f32)
    return out


# ---- GFS v17's RRTMGP group (gfs_rrtmgp.cu, gfs_rrtmgp_fast.cu) --------------------------------------------------------
#
# NOAA's group hands TEMPO's ice radius to the ice table, whose axis is the diameter, so ice is twice as thick as its area.
# Convective cloud has no radius: TEMPO returns 0 where it has no droplets or no ice, and the group raises that to the
# first entry of each table, droplets of 2.5 um and ice 10 um across.  Snow comes with half of M3/M2, as everywhere.

#: NOAA's radius for droplets without one (GFS_rrtmgp_cloud_mp.F90, reliq_def), um.
GFS_UNSIZED_DROPLET_UM = 10.0


def gfs_v17(numerics: str | None = None) -> bool:
    """Whether the GFS v17 radiation of a run of this ``numerics`` reads its cloud in the tables' sizes."""
    from woof.core import regional_speed

    raw = os.environ.get(ENV, "").strip()
    strict = numerics == "strict" or regional_speed.strict_requested()
    if raw not in ("", "0", "1"):
        raise ValueError(f"{ENV} takes 1 or 0, got {raw!r}")
    if raw == "1" and strict:
        raise ValueError(f"{ENV}=1 is refused under strict numerics: those runs are NOAA's GFS v17 radiation as written")
    return raw == "1" if raw else not strict


def refuse_in_gfs_v17_derivative(where: str) -> None:
    """The GFS v17 radiation derivative is of NOAA's own group; it refuses the sizes when they are asked for by name."""
    if os.environ.get(ENV, "").strip() not in ("", "0"):
        raise ValueError(f"{where}: {ENV} is set; the gfs_v17 radiation derivative differentiates GFS's radiation, which "
                         "looks the ice radius up as a diameter. Unset it for derivative runs.")


#: The three statements of a radiation unit that take TEMPO's radii, and what they become.  ``(C)`` is the end of the ice
#: table; the unit's own names for the layer's temperature and ice path are kept.
_GFS_EDITS = (
    (re.compile(r"(\w+) rl = (.+?), ri = (.+?);\n"),
     r"\1 rl = size_of_drops(\2), ri = size_of_ice(\3, {t});\n"),
    (re.compile(r"if \(ri > (\S+)\) ri = \1;"),
     r"if (ri > \1) {{ {iwp} *= \1 / ri; ri = \1; }}"),
    (re.compile(r"(\S+\(\S*resnow, k\)) = (A\(in\.effs, k\)|SH\(desc->effs, k\));"),
     r"\1 = SNOW_SIZE;"),
)


def gfs_v17_source(source: str) -> str:
    """The text of ``gfs_rrtmgp.cu`` or ``gfs_rrtmgp_fast.cu`` with its cloud read in the tables' sizes.

    The files keep NOAA's statements and the radiation twin's pins; the statements that take the radii are changed in the
    text a run compiles.  THE BREAKAGE THIS PREVENTS: a file edited under them would leave a form half applied, so a
    statement that is not found is refused by name."""
    from woof.core.rrtmg_legacy_prep import _RETAB
    row_ = THOMPSON                                        # TEMPO, the suite's only microphysics
    table = ", ".join(f"{2.0 * TABLE_RADIUS * float(v):.5f}f" for v in _RETAB)
    head = f"""// GPUWM_ICE_SIZE (gpuwm/core/ice_size.py): the cloud tables are looked up in the sizes they are laid out in.
__constant__ float SIZE_OF_ICE_BY_T[{len(_RETAB)}] = {{{table}}};
#define SNOW_SIZE {row_.snow.factor:.4f}f
template <typename R_> __device__ __forceinline__ R_ size_of_drops(R_ r) {{ return r > (R_)2.5f ? r : (R_){GFS_UNSIZED_DROPLET_UM:.4f}f; }}
template <typename R_> __device__ __forceinline__ R_ size_of_ice(R_ r, R_ t) {{   // the diameter of solid ice of the same area
  if (r > (R_)2.5f) return (R_){2.0 * row_.ice.factor:.7f}f * r;
  const R_ x = t - (R_)179.0f;
  int j = (int)x; if (j < 1) j = 1; if (j > {len(_RETAB) - 1}) j = {len(_RETAB) - 1};
  R_ f = x - (R_)j; if (f < (R_)0.0f) f = (R_)0.0f; if (f > (R_)1.0f) f = (R_)1.0f;
  return (R_)SIZE_OF_ICE_BY_T[j - 1] * ((R_)1.0f - f) + (R_)SIZE_OF_ICE_BY_T[j] * f;
}}
"""
    names = {"A(in.effi, k)": ("A(w.t_lay, k)", "A(w.iwp, k)"), "SH(desc->effi, k)": ("D(sc->t_lay, k)", "D(sc->iwp, k)")}
    places = [m for m in _GFS_EDITS[0][0].finditer(source)]
    if not places or any(m[3] not in names for m in places):
        raise ValueError(f"{ENV}: the GFS v17 radiation no longer takes TEMPO's radii where this form reads them")
    for m in reversed(places):
        t, iwp = names[m[3]]
        end = source.index("resnow, k)", m.start())
        end = source.index("\n", end)
        block = source[m.start():end + 1]
        for pattern, text in _GFS_EDITS:
            block, n = pattern.subn(text.format(t=t, iwp=iwp), block)
            if n != 1:
                raise ValueError(f"{ENV}: the GFS v17 radiation no longer has the statement {pattern.pattern!r}")
        source = source[:m.start()] + block + source[end + 1:]
    return head + source


def attach_gfs_v17(rad) -> None:
    """Give a built ``GfsRadiation`` the sizes, on top of the cloud form of ``WOOF_GFS_RRTMGP_W30=1`` where that is on.

    ``gfs_radiation.py`` and ``gfs_rrtmgp.cu`` stay as they are: the radiation twin pins their bytes.  The binary32 unit is
    composed where ``gfs_radiation_fast.init_fast_backend`` reads it."""
    from pathlib import Path

    from woof.certify.kernel_manifest import record_module
    from woof.core import gfs_radiation, gfs_radiation_w30
    source = gfs_radiation_w30.unit_source("gfs_rrtmgp.cu", Path(gfs_radiation._SRC).read_text(encoding="utf-8"))
    source = gfs_v17_source(source)
    options = ("-std=c++14", f"-DMAXLAY={rad.nlay}", f"-DNGPT_LW={rad.lw['ngpt']}", f"-DNGPT_SW={rad.sw['ngpt']}",
               *(("-DGFS_FP64", "--fmad=false") if rad.precision == "double" else ()))
    rad.mod = rad.cp.RawModule(code=source, options=options)
    record_module("gfs_v17:ice_size:attach_gfs_v17", source=source, options=options, module=rad.mod)

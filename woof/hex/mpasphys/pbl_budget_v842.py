"""Correct mode PB1 and PB2: the heat and water that cross the ground reach the column of the MPAS suites' PBL schemes.

PB1.  Noah and Noah-MP return HFX as energy: rho*cp*CH times a difference of temperature referred to the ground
pressure (module_sf_noahdrv.F:819-822, SFLX's SHEAT), the W/m2 their own surface balance closes with.  With
pi_s = (psfc/1e5)**(R/cp) that is pi_s times rho*cp*CH times the difference of potential temperature.  YSU
(bl_ysu.F90, f1 = thx + hfx/cont/del*dt2) and MYNN (bl_mynn_subroutines.F90, flt = hfx/(rho*cpm)) solve for potential
temperature and take HFX/(rho*cp) as its flux, so the column warms by pi_s*HFX: 5 % of the heat is lost at 840 hPa and
14 % at 590 hPa.  Corrected, the scheme reads HFX/pi_s on land; hfx itself, its history and every other reader keep
the energy flux.  The surface layers' fluxes over water are formed from potential temperature and stay as they are.
The large-eddy mixing with varying surface fluxes (mpas_atm_dissipation_models.F:1533) and MYNN-EDMF (bl_mynnedmf:
flt = hfx/(rhosfc*cpm)) take HFX the same way.  RUC divides its own flux.

PB2.  Both schemes conserve water with the mass of the moist air of a layer (YSU: differences of pres2_hyd; MYNN: rho_p*dz
with rho_p = zz*rho_zz*(1 + qv)), and mpas_atmphys_todynamics.F:399-401 multiplies the mixing-ratio rates by the dry
rho_zz.  YSU's rates are per unit of moist mass, so the column gains sum(rate*dry) where the scheme moved
sum(rate*moist).  MYNN's specific-content rates go back to mixing ratio through q = s/(1 - s), which counts the moist
mass twice.  With W the water a layer gains, its mixing ratio changes by W/dry = (1 + qv)*(W/moist): the corrected
rate is (1 + qv) times the scheme's own rate per unit of moist mass, for vapour, cloud water, ice and snow alike.

MY6 is the same finding in the RRFS fork's MYNN-EDMF (every version through v6.1.1), whose driver returns
q_new = s_new/(1 - s_new) with s_new = q/(1 + qv) + ds.  That is (1 + qv_new) times the right change of vapour:
dq = (1 + qv)*(1 + qv_new)*ds.  With r = (1 + qv)/(1 + qv_new), a condensate returned as c_new = s_new*(1 + qv_new)
should be s_new*(1 + qv) = r*c_new.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Iterable

LAND_HEAT = "PB1"
ENERGY_FLUX_LAND = ("sf_noah", "sf_noahmp")
COLUMN_WATER = "PB2"
EDMF_COLUMN_WATER = "MY6"        # woof.hex.mpasphys.rrfs.fork_corrections


@lru_cache(maxsize=1)
def _kernels():
    import cupy as cp

    return (cp.ElementwiseKernel(
        "float32 hfx, float32 xland, float32 psfc", "float32 out",
        "out = xland < 1.5f ? hfx * powf(1.0e5f / psfc, 2.0f / 7.0f) : hfx;", "hex_pbl_land_heat_flux"),
        cp.ElementwiseKernel("float32 qv", "float32 rate", "rate *= 1.0f + qv;", "hex_pbl_dry_mass_rate"))


def land_heat_flux(hfx: Any, xland: Any, psfc: Any) -> Any:
    """HFX as a scheme that diffuses potential temperature needs it (a new plane; the inputs stay)."""
    return _kernels()[0](hfx, xland, psfc)


def mynnedmf_land_heat(call: Any, arguments: Any) -> None:
    """PB1 on a MYNN-EDMF driver call's arguments; the plane the host holds keeps the energy flux."""
    if LAND_HEAT in getattr(call, "corrections", ()):
        arguments["hfx"] = land_heat_flux(arguments["hfx"], arguments["xland"], arguments["ps"])


def mixing_takes_land_heat(config: Any) -> bool:
    """Whether the large-eddy mixing of this run reads HFX/pi_s over land."""
    return (config.mode == "correct" and config.selectors.get("land_surface") in ENERGY_FLUX_LAND
            and LAND_HEAT not in config.correct_skip)


def mixing_heat_flux(config: Any, field: Any) -> Any:
    """HFX as the large-eddy mixing reads it; ``field(pool, name)`` is the run's plane."""
    hfx = field("diag_physics", "hfx")
    if not mixing_takes_land_heat(config):
        return hfx
    return land_heat_flux(hfx, field("sfc_input", "xland"), field("diag", "surface_pressure"))


def dry_mass_rates(qv: Any, rates: Iterable[Any]) -> None:
    """Rates per unit of moist mass, in place, to mixing-ratio rates that the dry mass multiplies."""
    for rate in rates:
        _kernels()[1](qv, rate)


@lru_cache(maxsize=1)
def _edmf_kernels():
    import cupy as cp

    vapour = cp.ElementwiseKernel("float32 qv, float32 dt", "float32 rate", "rate /= 1.0f + (qv + dt * rate);",
                                  "hex_mynnedmf_vapour_rate")
    # r*c_new - c = c*(r - 1) + r*dt*rate, and r - 1 = -dt*vapour, with vapour the corrected rate.
    cloud = cp.ElementwiseKernel("float32 q, float32 vapour, float32 dt", "float32 rate",
                                 "rate = rate * (1.0f - dt * vapour) - q * vapour;", "hex_mynnedmf_condensate_rate")
    return vapour, cloud


def mynnedmf_dry_mass_rates(call: Any, arguments: Any) -> None:
    """MY6 on a MYNN-EDMF driver call's arguments, in place; nothing when the run does not apply it."""
    if EDMF_COLUMN_WATER not in getattr(call, "corrections", ()):
        return
    import numpy as np

    vapour, cloud = _edmf_kernels()
    dt = np.float32(arguments["delt"])
    vapour(arguments["qv"], dt, arguments["rqvblten"])
    for name in ("qc", "qi", "qs"):
        if arguments.get(name) is not None and arguments.get(f"r{name}blten") is not None:
            cloud(arguments[name], arguments["rqvblten"], dt, arguments[f"r{name}blten"])

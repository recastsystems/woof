"""Heat that enters the air as a source of potential temperature in each level: buildings.

A surface gives up W/m2.  A source of potential temperature worth W/(rho*cp*dz) brings (p/1000 hPa)**(R/cp) of that
into the air: 95% at 840 hPa, 90% at 700.  ``WOOF_PBL_LAND_HEAT`` (:mod:`woof.core.pbl_budget`) corrects HFX for the
boundary-layer schemes that read it; buildings do not go through HFX and are corrected by the same switch. A fire's
source is corrected by :func:`woof.core.sfire_atm.close_fire_budget`.

Buildings (``sf_urban_physics`` 2 and 3, BEP and BEM).  The coupling (kernels/urban_bep_couple.cu;
module_sf_noahdrv.F:1679-1776) turns the surface heat flux of EVERY column, open land included, into such a source, and
YSU, MYJ and BouLac read it in place of HFX.  A column with buildings is corrected level by level, by the level's own
pressure.  A column without takes its source from the surface fluxes as they stand when the boundary layer is called:
the lake model, sea spray and Noah-MP's sea ice write theirs after the coupling, and the air got the older flux.

:func:`closure_heat_flux` is HFX for a turbulence closure outside this engine that diffuses potential temperature
(woof hex's large-eddy mixing on the WOOF-ArWen column physics).
"""
from __future__ import annotations

import cupy as cp

from woof.core import pbl_budget

#: BEP and BEM, and the ``bl_pbl_physics`` that take their level sources: YSU, MYJ (module_bl_myjurb.F) and BouLac.
#: k-epsilon reads the grid cell's HFX, which ``pbl_budget.land_heat_flux`` corrects.
BUILDING_MODELS, SOURCE_SCHEMES = (2, 3), (1, 2, 8)

_LEVEL_HEAT = cp.ElementwiseKernel(
    "float32 owned, float32 p", "float32 heat",
    "if (owned > 0.0f && heat != 0.0f) heat *= powf(1.0e5f / p, 2.0f / 7.0f);", "gpuwm_level_heat")

_OPEN_GROUND = cp.ElementwiseKernel(
    "float32 frc, float32 hfx, float32 qfx, float32 xland, float32 lake, float32 psfc, float32 rho, float32 dz",
    "float32 heat, float32 water",
    """if (!(frc > 0.0f)) {
           const float flux = xland < 1.5f || lake > 0.5f ? hfx * powf(1.0e5f / psfc, 2.0f / 7.0f) : hfx;
           heat = __fdiv_rn(flux / dz / rho, 1004.5f);
           water = qfx / dz / rho;
       }""", "gpuwm_open_ground_heat")


def buildings_apply(cfg) -> bool:
    return (int(getattr(cfg, "sf_urban_physics", 0) or 0) in BUILDING_MODELS
            and int(cfg.bl_pbl_physics) in SOURCE_SCHEMES and pbl_budget._on(pbl_budget.LAND_HEAT_ENV, cfg))


def buildings(cfg, sources, fields, atmosphere) -> None:
    """Correct the heat (and, on open ground, the water) sources in place, right before the boundary layer reads them."""
    heat, frc = sources["b_t_bep"], fields["frc_urb2d"]
    _LEVEL_HEAT(frc, atmosphere["pressure"], heat[:atmosphere["pressure"].shape[0]])
    _OPEN_GROUND(frc, fields["hfx"], fields["qfx"], fields["xland"],
                 fields["lakemask"] if pbl_budget._lake_model(cfg) else cp.float32(0.0), atmosphere["p_interface"][0],
                 atmosphere["rho"][0], atmosphere["dz"][0], heat[0], sources["b_q_bep"][0])


def closure_heat_flux(cfg, fields):
    hfx = fields["hfx"]
    energy = int(cfg.sf_surface_physics) in pbl_budget.ENERGY_FLUX_LAND or pbl_budget._lake_model(cfg)
    if not (energy and pbl_budget._on(pbl_budget.LAND_HEAT_ENV, cfg)):
        return hfx
    return pbl_budget.land_heat_flux(cfg, hfx, fields["xland"], fields["lakemask"], fields["psfc"], cp.empty_like(hfx))

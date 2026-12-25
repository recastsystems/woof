"""Driver orchestration from pinned MPAS-A v8.4.2, without scheme arithmetic.

Authority: mpas_atmphys_driver.F:111-384, mpas_atmphys_manager.F:137-766,
mpas_atmphys_control.F:92-332, mpas_atmphys_init.F:83-481. The hooks own
numerical preparation, persistent MPAS pools and framework I/O. This module
never aggregates raw tendencies: physics_get_tend must run at the native RK
boundary, with separate PBL, convection, LW and SW carriers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace as _replace
from enum import StrEnum
from fractions import Fraction
import importlib.util
import re
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Protocol

from . import ice_size_v842, sunshine_v842
from ..config import parse_fortran_namelist
from ..physics_suites import load_table
from .option_words import check_cloud_words, closest

SCHEMA = "mpas-port.physics-driver-v842/v1"
_RELEASED_TENDENCIES = object()

#: The correct-mode switch: ``config_physics_mode`` in
#: &nhyd_model, "exact" (default, MPAS-A v8.4.2 word for word) or "correct".  An optional
#: ``config_physics_correct_skip`` lists finding ids to leave uncorrected inside correct mode (the
#: per-correction observation A/B).  Any other mode value is refused by name.
PHYSICS_MODES = ("exact", "correct")

#: Corrections this driver knows, by finding id (radiation, PBL, land-surface and sea-ice findings).  "driver"
#: corrections are applied here; "slots" lists the (slot, schemes) whose implementation must declare the id
#: when the correction is active, so a correct-mode run never silently executes an uncorrected scheme.  A
#: native-cpu slot is pristine MPAS v8.4.2 and declares none; a hex-cuda slot declares what its table
#: descriptor lists under "corrections".  When an active slot's implementation does not declare an active
#: finding, the run is not refused (correct mode is the default): the finding is left out
#: of the run as a whole and listed as a NAMED GAP in the receipt and on the console.  "owners" names, in a
#: user's words, the part of hex that closes each such gap: the slot implementation that would have to declare
#: the finding (a dict when it depends on the scheme).  The run record's gap rows carry it as ``owner``.
#: Where the findings that act outside the MPAS suite route are closed (rows with "hex_route" below).
_ENGINE_OWNER = "woof engine with woof.correct_mode (engine 2.9.0 and later)"
_LBC_OWNER = "woof engine rw_mpas_lbc with --physics-mode (engine 2.9.0 and later)"
_IAU_OWNER = "hex IAU door (woof.hex.iau_v842 correct kernels wired into the forecast)"
_ALBEDO_OWNER = "hex static builder and forecast start (woof.hex.albedo_place)"
#: The slot implementations named more than once in the table below.
_PBL_MYNN = "hex MYNN-EDMF boundary-layer port (bl_mynn)"
_PBL_YSU = "hex YSU boundary-layer port (bl_ysu)"
_SFCLAY_MM5 = "hex MM5 surface-layer port (sf_monin_obukhov, sf_monin_obukhov_rev)"
_LSM_NOAH = "hex Noah land-surface port (sf_noah)"
_MP_WSM6 = "hex WSM6 microphysics port (mp_wsm6)"
_GWDO_UGWP = "hex UGWP orographic drag port (bl_ugwp_gwdo)"
CORRECTIONS_V842: Mapping[str, Mapping[str, Any]] = MappingProxyType({
    # RP1: bl_mynn_post.F multiplies condensate by 1+sqv (not 1/(1-sqv)) and bl_mynn_pre.F divides snow by
    # 1+qs: with zero MYNN tendencies cloud water is lost every call (1.7 % per 900 s at dt 20 s).
    "RP1": {"slots": {"pbl": ("bl_mynn",)},
            "owners": {"pbl": _PBL_MYNN},
            "breakage": "MYNN removes cloud water, ice and snow on every call even with zero tendencies"},
    # RP3: mpas_atmphys_lsm_shared.F:42-52 feeds the blended skin temperature of a part-ice cell back as the ice's own,
    # so the ice surface starts each step from the mean of ice and water (half ice at 250 K: from 260.7 K);
    # the surface layer's ice part uses the blend too (mpas_atmphys_driver_sfclayer.F:428).
    "RP3": {"slots": {"seaice": None, "surface_layer": None},
            "owners": {"seaice": "hex sea-ice port (seaice slot)",
                       "surface_layer": {"sf_mynn": "hex MYNN surface-layer port (sf_mynn)",
                                         "sf_monin_obukhov": _SFCLAY_MM5, "sf_monin_obukhov_rev": _SFCLAY_MM5}},
            "breakage": "on cells only partly under sea ice the ice surface starts each step from the mean of ice and "
                        "water, as MPAS-A v8.4.2 does, so it is too warm in cold air; whole ice, open water and land "
                        "are not touched"},
    # RP7: mynn_tendencies (bl_mynn_subroutines.F90:3102) takes the lowest layer's pressure thickness as the full
    # surface pressure minus the hydrostatic interface pressure; a near-surface non-hydrostatic deficit makes it
    # zero or negative and moisture_check (F90:4149-4150) divides by it (bl_mynn_v842.MYNN_TEXT_CORRECTIONS).
    "RP7": {"slots": {"pbl": ("bl_mynn",)},
            "owners": {"pbl": _PBL_MYNN},
            "breakage": "MYNN's lowest-layer pressure thickness can be zero, and 0/0 in its moisture check made the "
                        "vapour tendency NaN in one column; the dycore then refused the step with ~4,100 whole "
                        "columns non-finite (x1.40962 120 km plain hex, 2021-07-01 start at day 19.2 and 2020-01-01 "
                        "start at day 77.2)"},
    # RP8: the BouLac downward length takes the wrong sign where two adjacent levels have equal theta
    # (bl_mynn_subroutines.F90:1327 and 1482; NCAR/MYNN-EDMF PR 94, bl_mynn_v842.MYNN_TEXT_CORRECTIONS).  Only
    # config_mynn_mixlength = 1 reaches it.
    "RP8": {"slots": {"pbl": ("bl_mynn",)},
            "owners": {"pbl": _PBL_MYNN},
            "breakage": "with config_mynn_mixlength = 1 (the hrrr-like profile) the BouLac downward mixing length is "
                        "short by twice the distance a parcel travels into a layer of equal theta (NCAR/MYNN-EDMF "
                        "issue 93)"},
    # PB1, PB2: pbl_budget_v842 has the derivations.
    "PB1": {"slots": {"pbl": ("bl_ysu", "bl_mynn")},
            "owners": {"pbl": {"bl_ysu": _PBL_YSU, "bl_mynn": _PBL_MYNN}},
            "breakage": "over Noah and Noah-MP land the column warms by the surface heat flux times "
                        "(psfc/1000 hPa)^0.286: 5 % of the heat is lost at 840 hPa and 14 % at 590 hPa"},
    "PB2": {"slots": {"pbl": ("bl_ysu", "bl_mynn")},
            "owners": {"pbl": {"bl_ysu": _PBL_YSU, "bl_mynn": _PBL_MYNN}},
            "breakage": "the boundary layer's water rates are per unit of moist air and are multiplied by the mass of "
                        "the dry air (YSU), or count the vapour's own mass twice (MYNN), so the column gains about 1 % "
                        "less or more water than the surface evaporated"},
    # PB3, PB4: bl_mynn_v842.MYNN_TEXT_CORRECTIONS has the derivations.
    "PB3": {"slots": {"pbl": ("bl_mynn",)},
            "owners": {"pbl": _PBL_MYNN},
            "breakage": "MYNN deletes every downward surface vapour flux: dew and frost form on the ground and never "
                        "leave the air, about half a millimetre of water in a night"},
    "PB4": {"slots": {"pbl": ("bl_mynn",)},
            "owners": {"pbl": _PBL_MYNN},
            "breakage": "MYNN gives the column 1.0 to 1.3 % more heat, water and drag than the surface scheme passed it"},
    # PB5: bl_mynn_v842.MYNN_TEXT_CORRECTIONS has the derivation.
    "PB5": {"slots": {"pbl": ("bl_mynn",)},
            "owners": {"pbl": _PBL_MYNN},
            "breakage": "MYNN warms a layer twice for the cloud water and ice it fills in: in a column that gains cloud "
                        "the layer hit most, near the top of the boundary layer, warms about 0.65 K an hour too fast, "
                        "and the heat of no surface or cloud goes into the air (24 W/m2, mean of 1,600 real columns)"},
    # PB6: bl_mynn.F90:975-978 cuts the heat of friction by exp(-100 hPa / p) at every height and adds it to theta as if it
    # were temperature, and mynn_tendencies solves for the whole of theta in 32 bits (mynn_heat_solve).
    "PB6": {"slots": {"pbl": ("bl_mynn",)},
            "owners": {"pbl": _PBL_MYNN},
            "breakage": "MYNN's heat solve warms a column by rounding (about 2 W/m2 in the first half hour), and a fifth of the "
                        "heat of friction, 1.2 to 1.9 W/m2, does not arrive"},
    # PB7: bl_mynn_v842.MYNN_TEXT_CORRECTIONS has the derivation.
    "PB7": {"slots": {"pbl": ("bl_mynn",)},
            "owners": {"pbl": _PBL_MYNN},
            "breakage": "a cloudy plume of MYNN is too heavy, by 0.22 K with 1.9 g/kg of cloud at 850 hPa and 0.72 K with 2.7 g/kg at "
                        "700 hPa, so it stops rising too low"},
    # RP9: module_ra_rrtmg_sw.F and module_ra_cam.F take the hour angle from mean solar time (gmt + xtime + longitude)
    # and leave out the equation of time, which WRF (module_radiation_driver.F calc_coszen), ArWen and NOAA's RRFS
    # MPAS add.  The sun is up to 16.4 minutes late in early November and 14.2 minutes early in mid February.
    "RP9": {"slots": {"radiation_sw": ("rrtmg_sw", "cam_sw")},
            "owners": {"radiation_sw": {"rrtmg_sw": "hex RRTMG shortwave port (rrtmg_sw)",
                                        "cam_sw": "hex CAM shortwave port (cam_sw)"}},
            "breakage": "the sun runs on mean solar time, up to 16 minutes late in early November and 14 minutes early "
                        "in mid February, so mornings warm late or early by as much"},
    # RP13: the driver scales the surface shortwave by the sun's angle every step (sunshine_v842), for either
    # shortwave scheme of the v8.4.2 suites.  WRF (swint_opt = 1) and GFS (dcyc2t3) do the same.
    "RP13": {"slots": {"radiation_sw": ("rrtmg_sw", "cam_sw")},
             "owners": {"radiation_sw": "the driver's every-step sunshine on the GPU"},
             "breakage": "the sunshine at the ground stands still between radiation calls and jumps at each one, so "
                         "the ground warms in steps of 10 to 30 minutes"},
    # RP14: radconst (mpas_atmphys_driver_radiation_sw.F:1009-1050) moves the sun along a circular orbit from a fixed
    # 22 March with a tilt of 23.5 degrees, and takes 1370 W m-2.  ArWen's default sun is the almanac's too.
    "RP14": {"slots": {"radiation_sw": ("rrtmg_sw", "cam_sw")},
             "owners": {"radiation_sw": {"rrtmg_sw": "hex RRTMG shortwave port (rrtmg_sw)",
                                         "cam_sw": "hex CAM shortwave port (cam_sw)"}},
             "breakage": "the noon sun stands up to 1.2 degrees too low in the north from late September to mid October "
                         "(2 % of the noon sunlight at 40 N, 5 % at 60 N) and too high in the south, and the sunlight "
                         "reaching the top of the air is 0.7 % too strong all year"},
    # RP15: both RRTMG drivers hold 379 ppm of carbon dioxide, 2005's air (module_ra_rrtmg_lw.F:11674,
    # module_ra_rrtmg_sw.F:10145).
    "RP15": {"slots": {"radiation_lw": ("rrtmg_lw",), "radiation_sw": ("rrtmg_sw",)},
             "owners": {"radiation_lw": "hex RRTMG longwave port (rrtmg_lw)",
                        "radiation_sw": "hex RRTMG shortwave port (rrtmg_sw)"},
             "breakage": "every forecast has the carbon dioxide of 2005, a tenth less than today's: 0.5 W m-2 more "
                         "longwave out to space and 0.3 to 0.6 W m-2 less down to the ground"},
    # RP16: radiation runs before microphysics in a step, so its first call reads the effective radii as allocated, zero
    # (mpas_atmphys_driver_radiation_lw.F:414-454), and RRTMG takes every snowflake as 10 microns.
    "RP16": {"slots": {"cloudiness": ("cld_incidence", "cld_fraction", "cld_fraction_thompson")},
             "owners": {"cloudiness": "the start state's Thompson particle sizes on the GPU (thompson_start_sizes)"},
             "breakage": "snow aloft is 20 to 50 times too opaque to radiation until the second radiation call: "
                         "23 W m-2 too little longwave out to space over a storm"},
    # RP17: the drivers hand RRTMG a radius where its ice table wants Fu's generalized size (module_ra_rrtmg_lw.F:12071-12127,
    # module_ra_rrtmg_sw.F:10444-10488), and Thompson's snow as solid spheres of its own diameter (ice_size_v842).
    "RP17": {"slots": {"radiation_lw": ("rrtmg_lw",), "radiation_sw": ("rrtmg_sw",)},
             "owners": {"radiation_lw": "hex RRTMG longwave port (rrtmg_lw)",
                        "radiation_sw": "hex RRTMG shortwave port (rrtmg_sw)"},
             "breakage": "cloud ice is 1.54 times too thick to sunshine and to the heat of the ground, and snow of 300 "
                         "microns six times too thin"},
    # RP18: module_ra_rrtmg_sw.F:10344-10376 gives its one layer above the model top the ozone found at half that layer's
    # pressure, 11 hPa under a 22.8 hPa top, where ozone is richest.
    "RP18": {"slots": {"radiation_sw": ("rrtmg_sw",)},
             "owners": {"radiation_sw": "hex RRTMG shortwave port (rrtmg_sw)"},
             "breakage": "the layer the sun solver adds above the model top holds up to a fifth too much ozone, so the ground gets "
                         "1.0 W/m2 too little sun under a clear high sun"},
    # RP4: refused at resolution, see resolve_namelist (native correct mode refuses it too).
    "RP4": {"slots": {}, "owners": {},
            "breakage": "config_mynn_tkeadvect resets TKE to the never-advected qke_adv every call"},
    # RP6: config_pbl_interval stretches dt_pbl but the surface/PBL schemes are still called every step.
    # Noah-MP steps by the model dt (mpas_atmphys_lsm_noahmpinit.F:289), so under the cadence its
    # implementation must step by dt_pbl and declare RP6; the other dt_pbl schemes already do.
    # Under the cadence the land-surface and sea-ice schemes must also receive the precipitation of every step
    # since their last call (WRF RAINBL, module_surface_driver.F); the driver does that for every
    # implementation with the surface precipitation window (accumulate/open/close glue, see begin_step).
    "RP6": {"slots": {"land_surface": ("sf_noahmp",)},
            "owners": {"land_surface": "hex Noah-MP land-surface port (sf_noahmp)"},
            "breakage": "config_pbl_interval integrates the surface and PBL schemes interval/dt times too long"},
    # RP10: SFLX gives a city cell a ground of 3.24 W/m/K, 5 % green cover and a leaf resistance of 400 s/m
    # (module_sf_noahlsm.F:437-444, DF1 and DF1N there); no soil here conducts half as well (noah_ground).
    "RP10": {"slots": {"land_surface": ("sf_noah",)},
             "owners": {"land_surface": _LSM_NOAH},
             "breakage": "a city cell's surface is tied to the warm ground below it, so cities run about 5 C too warm on "
                         "clear nights"},
    # RP11: sf_mynn.F90 lets z/L of the lowest layer go to 20 in stable air (stable_surface has the limit and its source).
    "RP11": {"slots": {"surface_layer": ("sf_mynn",)},
             "owners": {"surface_layer": "hex MYNN surface-layer port (sf_mynn)"},
             "breakage": "over calm, cold ground the MYNN surface layer lets the exchange of heat fall to almost "
                         "nothing, so the ground cools without the air above it and the 2 m temperature runs too cold"},
    # RP12: SNOPAC and its glacial twin (module_sf_noahlsm.F:3253, module_sf_noahlsm_glacial_only.F:963) set the snow
    # surface to the temperature that balances the step's fluxes; snow there has no heat capacity (noah_ground).
    "RP12": {"slots": {"land_surface": ("sf_noah",)},
             "owners": {"land_surface": _LSM_NOAH},
             "breakage": "the surface of a snow cover holds no heat, so on a calm clear night it falls to the balance of "
                         "one step's fluxes in that step (7.4 C in the first 18 s over northern New York, 3 February "
                         "2026) and swings by degrees with each change of wind or cloud"},
    # LB1: SNOPAC and its glacial twin (module_sf_noahlsm.F:3236, module_sf_noahlsm_glacial_only.F:959) subtract the heat of
    # rain and snowfall, FLX1, from a balance whose factor RR holds it already (noah_ground).
    "LB1": {"slots": {"land_surface": ("sf_noah",)},
            "owners": {"land_surface": _LSM_NOAH},
            "breakage": "rain and snowfall give a snow surface their heat twice: 6 mm/h of rain in air 1.65 C warmer than the "
                        "snow warms it by 11.6 W/m2 too much, about 0.12 mm of melt an hour, and snowfall colder than the "
                        "pack cools it twice"},
    # LB2: the same line of the sea-ice column (module_sf_noah_seaice.F:927; seaice_v842).
    "LB2": {"slots": {"seaice": None},
            "owners": {"seaice": "hex sea-ice port (seaice slot)"},
            "breakage": "rain and snowfall give the surface of sea ice their heat twice, as on Noah's snow (LB1)"},
    # SD1: SFLX_GLACIAL (module_sf_noahlsm_glacial_only.F:279-282) replaces the density SNOW_NEW has just worked out (noah_ground).
    "SD1": {"slots": {"land_surface": ("sf_noah",)},
            "owners": {"land_surface": _LSM_NOAH},
            "breakage": "any snowfall on a cold ice sheet, 0.1 mm too, sets the density of the whole pack to 200 kg/m3, so a "
                        "pack of 330 kg/m3 gets 1.65 times deeper in one step and holds back 3.2 times more heat"},
    # SD2: the same lines of SFLX_SEAICE (module_sf_noah_seaice.F; seaice_v842).
    "SD2": {"slots": {"seaice": ("sf_noah", "sf_noahmp")},
            "owners": {"seaice": "hex sea-ice port (seaice slot)"},
            "breakage": "any snowfall on snow-covered sea ice sets the density of the whole pack to 200 kg/m3, so the pack grows "
                        "deeper in one step and the surface of Antarctic ice was 0.46 K too cold after 6 hours"},
    # UG1: the small-scale drag of bl_ugwp.F:673-675 divides by 1 + var_temp2*deltim with the model's step (ugwp_oro_v842).
    "UG1": {"slots": {"gwdo": ("bl_ugwp_gwdo",)},
            "owners": {"gwdo": _GWDO_UGWP},
            "breakage": "the drag of small hills on calm nights depends on the time step: 37 % more at 12 s than at 20 s, "
                        "14 % less at 25 s"},
    # Findings that act OUTSIDE the MPAS suite route: the ArWen column route's engine corrections and the
    # IAU and boundary doors' findings.  One finding table for every route.  "slots" and "owners" stay empty
    # because no MPAS physics slot implements them, so the suite
    # route never activates them; "hex_route" says where each one acts, which woof.hex.correct_mode reads.
    "WB4": {"slots": {}, "owners": {},
            "hex_route": {"route": "arwen-column", "slot": "convection", "scheme": "ntiedtke",
                          "lives": "engine (woof.correct_mode)", "owner": _ENGINE_OWNER,
                          "what": "New Tiedtke water tendencies coupled on dry mass (ntiedtke_dry_mass_coupling)"},
            "breakage": "New Tiedtke tendencies per unit of moist frame mass are added on dry mass: about 1 per "
                        "cent of convective precipitation is never taken out of the column"},
    "IN1": {"slots": {}, "owners": {},
            "hex_route": {"route": "iau", "slot": "iau", "lives": "hexcore.iau_v842", "owner": _IAU_OWNER,
                          "what": "the IAU theta_m conversion no longer re-counts the physics vapour tendency"},
            "breakage": "the IAU theta_m conversion counts the physics vapour tendency a second time"},
    "IN2": {"slots": {}, "owners": {},
            "hex_route": {"route": "iau", "slot": "iau", "lives": "hexcore.iau_v842", "owner": _IAU_OWNER,
                          "what": "exact chain rule for a density increment (theta_m and edge momentum)"},
            "breakage": "a density increment reaches theta_m and edge momentum without its chain-rule terms"},
    "IN3": {"slots": {}, "owners": {},
            "hex_route": {"route": "iau", "slot": "iau", "lives": "hexcore.iau_v842", "owner": _IAU_OWNER,
                          "what": "one IAU dose per window: weight = overlap of the step with the window, "
                                  "position carried through restarts"},
            "breakage": "a window that does not divide by the step, or a restart inside it, doses the increment "
                        "more or less than once"},
    "IN4": {"slots": {}, "owners": {},
            "hex_route": {"route": "lbc", "slot": "lateral_boundary", "lives": "engine (rw_mpas_lbc --physics-mode)",
                          "owner": _LBC_OWNER,
                          "what": "boundary edge winds extrapolated like the initial conditions"},
            "breakage": "boundary winds below and above the first-guess column disagree with the initial "
                        "conditions at the same valid time (up to 4.7 m/s at the lowest levels)"},
    "IN5": {"slots": {}, "owners": {},
            "hex_route": {"route": "lbc", "slot": "lateral_boundary", "lives": "engine (rw_mpas_lbc --physics-mode)",
                          "owner": _LBC_OWNER,
                          "what": "every boundary file must carry its own valid time"},
            "breakage": "a first-guess file of another valid time is accepted for a boundary time"},
    "IN6": {"slots": {}, "owners": {},
            "hex_route": {"route": "lbc", "slot": "lateral_boundary", "lives": "engine (rw_mpas_lbc --physics-mode)",
                          "owner": _LBC_OWNER,
                          "what": "first-guess relative humidity below zero read as zero before the vertical pass"},
            "breakage": "the sixteen-point horizontal stencil returns relative humidity below zero beside air at "
                        "0 %, and the boundary files carry negative water vapour, with the density and theta_m "
                        "built from it"},
    "IN7": {"slots": {}, "owners": {},
            "hex_route": {"route": "lbc", "slot": "lateral_boundary",
                          "lives": "engine (rw_mpas_lbc --first-guess-hydrometeors)", "owner": _LBC_OWNER,
                          "what": "the driving model's cloud water, cloud ice, rain, snow and graupel on every "
                                  "boundary time"},
            "breakage": "every boundary file holds zero cloud and rain, so a front's cloud and precipitation stop at "
                        "the edge of the region and the air inside has to make them again"},
    # AL1: mpas_geotile_manager.F:765 lays the 3 x 3 parts of a 0.05-degree pixel from its centre towards the next one;
    # mpas_init_atm_gwd.F:730-785 counts the drag statistics' box from the pixel after the nearest pixel edge.
    "AL1": {"slots": {}, "owners": {},
            "hex_route": {"route": "start", "slot": "surface_albedo", "lives": "hexcore.albedo_place",
                          "owner": _ALBEDO_OWNER,
                          "what": "ground albedo and largest snow albedo lie on their own MODIS pixels, and the drag "
                                  "statistics are taken from terrain around their own cell"},
            "breakage": "ground albedo and largest snow albedo sit 1.85 km south-east of their place on every mesh: "
                        "up to 34 W/m2 of absorbed sun in the wrong valley of a 1 km Alpine mesh; the terrain boxes of "
                        "the drag statistics lie 0.9 to 1.4 km north and east of their cell, so in 3 km cells the "
                        "terrain's standard deviation is 26 to 31 % wrong"},
    # WB3 (cluster mpas-water-budget): precip_to_MPAS divides rho_p by (1+qv), but microphysics_from_MPAS
    # already made rho_p the DRY density (zz*rho_zz), so precipitable water is 0.6 % low on average.  Every
    # microphysics implementation computes the diagnostic, so every one must declare it.
    # WB5 (cluster mpas-water-budget): WSM6's rain-out books the below-ground part of the straddling cell at
    # the flat cell mean (mp_wsm6.F90:1984, :2254) while the remap moves it with a sloped profile; the
    # surface accounting then gains or loses water with the slope's sign.
    "WB5": {"slots": {"microphysics": ("mp_wsm6",)},
            "owners": {"microphysics": _MP_WSM6},
            # WB5 also acts on the ArWen column route, in the engine (one row).
            "hex_route": {"route": "arwen-column", "slot": "microphysics", "scheme": "wsm6",
                          "lives": "engine (woof.correct_mode)", "owner": _ENGINE_OWNER,
                          "what": "WSM6 below-ground partial cell booked with the remap's own profile "
                                  "(wsm6_conservative_surface)"},
            "breakage": "WSM6 books the below-ground part of the falling cell at the flat mean while the remap "
                        "moves it with a sloped profile, so column plus surface water is not conserved"},
    # WB13: WSM6's fall looks for the layer that holds a model layer's top in the layers below the lid only
    # (mp_wsm6.F90:1932-1940, :2202-2210).
    "WB13": {"slots": {"microphysics": ("mp_wsm6",)},
             "owners": {"microphysics": _MP_WSM6},
             "breakage": "where ice, snow or graupel reaches the lid of the model, WSM6's fall empties the top one or two "
                         "layers at every step and their water is gone, neither in the column nor on the ground"},
    # WB6: a mass-flux scheme's budget closes on its own moist layer mass dp/g; the driver adds its tendencies to
    # mixing ratios on dry mass (convection_water has the derivation).  WB4 is the ArWen column route's row.
    "WB6": {"slots": {"convection": ("cu_ntiedtke", "cu_grell_freitas", "cu_kain_fritsch", "cu_tiedtke")},
            "owners": {"convection": "hex convection slots (convection_water)"},
            "breakage": "the water a cumulus scheme takes from the column and the rain it gives differ by the "
                        "layer's vapour, 1 to 2 per cent of the convective rain in warm air, and the two Tiedtke "
                        "schemes are supplied with 1 to 2 per cent too much vapour there, Grell-Freitas's "
                        "boundary-layer closure with up to 1.8"},
    # KF1: MPAS calls Kain-Fritsch only when it is due, and the scheme then asks its own clock (kain_fritsch_v842).
    "KF1": {"slots": {"convection": ("cu_kain_fritsch",)},
            "owners": {"convection": "hex Kain-Fritsch convection (kain_fritsch_v842)"},
            "breakage": "with a convection interval of three steps or more Kain-Fritsch works at the first step and never "
                        "again, so its convective rain ends within the first hour"},
    # KF2: Kain-Fritsch checks its column's water and never its heat (kain_fritsch_heat has the derivation).
    "KF2": {"slots": {"convection": ("cu_kain_fritsch",)},
            "owners": {"convection": "hex Kain-Fritsch convection (kain_fritsch_heat)"},
            "breakage": "Kain-Fritsch loses 5 W/m2 of heat where it rains, 29 W/m2 and more in one raining column of twenty: "
                        "the air under a storm's downdraft ends up too cold"},
    # TK1: the older Tiedtke's rain, snow and heat of freezing (tiedtke_budget has the derivation).
    "TK1": {"slots": {"convection": ("cu_tiedtke",)},
            "owners": {"convection": "hex Tiedtke convection (tiedtke_budget)"},
            "breakage": "the older Tiedtke scheme's downdrafts evaporate more rain than its clouds make, which adds 3 to 4 "
                        "per cent to its convective rain from nothing, and the freezing of its lifted cloud water cools "
                        "the column by 2 W/m2 where deep convection runs"},
    # CF1: the dynamics forms the winds' moistening and heating for Grell-Freitas and New Tiedtke only
    # (convection_forcing has the derivation).
    "CF1": {"slots": {"convection": ("cu_tiedtke",)},
            "owners": {"convection": "hex convection forcing (convection_forcing)"},
            "breakage": "the older Tiedtke scheme is never told what vapour the winds bring, so its test for deep "
                        "convection is hardly ever met and the tropics rain from shallow and mid-level clouds only"},
    # WB7: Grell-Freitas's plumes book what crosses each layer's faces (gf_plume_budget has the derivation).
    "WB7": {"slots": {"convection": ("cu_grell_freitas",)},
            "owners": {"convection": "hex Grell-Freitas convection (gf_plume_budget)"},
            "breakage": "shallow convection makes 0.1 mm/h of water and 57 W/m2 of heat where it runs, deep convection "
                        "30 to 51 W/m2: the layers under cloud base are charged with other air than the plume is given"},
    "CU2": {"slots": {"convection": ("cu_grell_freitas",)},
            "owners": {"convection": "hex Grell-Freitas convection (gf_plume_budget)"},
            "breakage": "the cloud a storm leaves in air colder than 258 K is handed over as ice without the heat its "
                        "freezing gives, which the air pays when that ice melts: 0.2 to 0.3 W/m2 over the globe"},
    "WB1": {"slots": {"microphysics": ("mp_thompson", "mp_thompson_aerosols")},
            "owners": {"microphysics": "hex Thompson cloud sedimentation"},
            "breakage": "cloud droplets fall through the lowest face without a separate surface record"},
    "WB9": {"slots": {"microphysics": ("mp_thompson", "mp_thompson_aerosols")},
            "owners": {"microphysics": "hex Thompson freezing of cloud droplets below -38 C"},
            "breakage": "the number of a cloud that evaporated below -38 C is minus the whole droplet number, and freezing "
                        "the trace of water that rounding leaves takes as many crystals from the ice of the layer"},
    "WB8": {"slots": {"microphysics": ("mp_thompson", "mp_thompson_aerosols")},
            "owners": {"microphysics": "hex Thompson closed collection (thompson_v842)"},
            "breakage": "Thompson's depletion limiters cut one part of a collection and leave the parts it feeds, so "
                        "a step makes water and heat where rain, snow and ice compete; and cloud water that snow or "
                        "graupel collects at or above 0 C becomes ice without its heat of fusion"},
    "WB11": {"slots": {"microphysics": ("mp_thompson", "mp_thompson_aerosols")},
             "owners": {"microphysics": "hex Thompson order of the depletion limits (thompson_v842)"},
             "breakage": "at 0 C and warmer rain's limit counts the graupel it sweeps up and melts before graupel's own "
                         "limit cuts it, so rain ends below zero and is set to zero: water made just above 0 C in dry "
                         "air at steps of 90 s and more"},
    "WB12": {"slots": {"microphysics": ("mp_thompson", "mp_thompson_aerosols")},
             "owners": {"microphysics": "hex Thompson rain-snow table (thompson_v842)"},
             "breakage": "the lookup table of rain and snow collecting each other is built with another second moment of snow "
                         "than the step uses, so near 0 C they collect each other 14 per cent too fast and make 24 per "
                         "cent too much graupel (5 and 7 per cent at -10 C)"},
    "WB14": {"slots": {"microphysics": ("mp_thompson", "mp_thompson_aerosols")},
             "owners": {"microphysics": "hex Thompson melting balance (thompson_v842)"},
             "breakage": "the heat that drying takes from melting snow and graupel is worked with a mixing ratio where the "
                         "balance needs vapour per volume: a third too much drying at 600 hPa, so in dry air above 0 C they "
                         "melt too slowly there, or not at all where they should, and a fifth too little at sea level"},
    "WB15": {"slots": {"microphysics": ("mp_thompson", "mp_thompson_aerosols")},
             "owners": {"microphysics": "hex Thompson cloud sedimentation"},
             "breakage": "cloud water falls in one pass, so at steps of several minutes fog in the thin lowest layers passes on "
                         "more than it holds and the rest is made from nothing"},
    "KS1": {"slots": {"microphysics": ("mp_kessler",)},
            "owners": {"microphysics": "hex Kessler microphysics port (mp_kessler)"},
            "breakage": "the rain falling into a layer is divided by the distance between mass levels, not by the "
                        "layer's depth, so on stretched levels the water the column gives up is not the rain at the "
                        "ground"},
    "WB10": {"slots": {"microphysics": ("mp_thompson", "mp_thompson_aerosols")},
            "owners": {"microphysics": "hex Thompson fallout (thompson_v842)"},
            "breakage": "Thompson lets rain fall by a density of the air it recomputes from the new temperature while the "
                        "model keeps the layer's air, so 0.1 per cent of the rain is lost on its way down, up to 3.5 per "
                        "cent under a strong updraft"},
    "WB3": {"slots": {"microphysics": None},
            "owners": {"microphysics": {"mp_wsm6": _MP_WSM6,
                                        "mp_thompson": "hex Thompson microphysics port (mp_thompson)",
                                        "mp_thompson_aerosols": "hex aerosol-aware Thompson microphysics port "
                                                                "(mp_thompson_aerosols)",
                                        "mp_kessler": "hex Kessler microphysics port (mp_kessler)"}},
            "breakage": "precipitable water divides the dry density by (1+qv) a second time (0.6 % low, up to 1.3 %)"},
})
#: The reason every slot gap carries, and what the run does instead.
GAP_REASON = "slot does not implement it"
NATIVE_CPU_GAP_NOTE = ("native-cpu slots run pristine MPAS v8.4.2 and can never implement a correction; "
                       "a hex-cuda implementation that declares the finding closes this gap")
GAP_RUNS = "native MPAS v8.4.2 behaviour for this finding (as exact mode)"
#: RP6 under a native-file restart: the surface precipitation window lives on the device and the pristine
#: Registry restart stream cannot hold it (see runtime_v842.run_native_dynamics).
RP6_RESTART_GAP = {"slot": "restart", "scheme": None, "backend": None,
                   "reason": "the port's native-file restart cannot hold the surface precipitation window",
                   "owner": "hex restart (a checkpoint that carries the surface precipitation window)"}
#: RP6 (correct mode with config_pbl_interval): driver glue that hands the land-surface and sea-ice schemes the
#: precipitation added up since their last call, as the native correct-mode build does with rainncv_bl, raincv_bl,
#: snowncv_bl, graupelncv_bl and sr_bl (mpas_atmphys_lsm_shared.F precip_window_add/precip_window_reset).
#: accumulate runs every step before the surface group; open puts the window totals in rainncv, raincv,
#: snowncv, graupelncv and sr just before the land-surface call and close puts the step's own values back and
#: empties the window just after the sea-ice call, so the pristine slots read exactly what native correct mode
#: reads and every later reader sees the step's own precipitation.
SURFACE_PRECIPITATION_WINDOW = ("accumulate_surface_precipitation", "open_surface_precipitation_window",
                                "close_surface_precipitation_window")
_INTERVAL = re.compile(r"^(?:(\d+)_)?(\d+):(\d+):(\d+)(?:\.(\d+))?$")


class Backend(StrEnum):
    OFF = "off"
    NATIVE_CPU = "native-cpu"
    HEX_CUDA = "hex-cuda"


#: The MPAS suite routes run every slot on its GPU port by default (the table row's ``default_backend``,
#: hex-cuda for the v8.4.2 suites).  THE BREAKAGE THIS PREVENTS: with native-cpu as the route default, a run
#: that selected an MPAS suite ran MPAS's own Fortran on the CPU in every slot unless each slot was moved to
#: hex-cuda by hand, although every v8.4.2 scheme but CAM radiation has a GPU port proven bitwise against
#: native MPAS.  A slot whose scheme this install cannot run on the GPU falls back to native-cpu, and the run
#: names it at start-up (lines beginning ``PHYSICS ON CPU:``) and in its receipt (``cpu_slots``), never
#: silently.  native-cpu stays selectable per slot (config_*_backend) or for every slot
#: (``--physics-default-backend native-cpu``): the native referee.
CPU_WARNING_PREFIX = "PHYSICS ON CPU:"


@dataclass(frozen=True)
class CpuSlot:
    """An active slot that runs MPAS's own Fortran on the CPU in this run, and why."""
    slot: str
    scheme: str
    reason: str

    def as_dict(self) -> dict[str, str]:
        return {"slot": self.slot, "scheme": self.scheme, "backend": str(Backend.NATIVE_CPU),
                "reason": self.reason}


def slot_cuda_entry(config: Any, rows: Mapping[str, Any], slot: str, scheme: str) -> Mapping[str, Any] | None:
    """A slot's CUDA descriptor for this run: the table row's entry with the run's suite version laid over it.

    ``rows`` is the route row's ``slots``.  A version (``config.mynn_version``, the row's ``mynn_versions``)
    replaces only the keys it names for the slot/scheme it names; "pinned", and every other slot, return the
    row's own entry unchanged."""
    entry = (rows.get(slot, {}).get("cuda_entries") or {}).get(scheme)
    version = getattr(config, "mynn_version", "pinned")
    if entry is None or version == "pinned":
        return entry
    table = load_table()[getattr(config, "table_key", "mpasphys_v842")]
    overlay = (table["mynn_versions"]["versions"][version].get("cuda_entries", {})
               .get(slot, {}).get(scheme))
    return {**entry, **overlay} if overlay else entry


def gpu_port_absence(row_key: str, slot: str, scheme: str) -> str | None:
    """None when this install runs ``scheme`` in ``slot`` on its GPU port by default, else why it cannot."""
    row = load_table()[row_key]["slots"][slot]
    entry = row.get("cuda_entries", {}).get(scheme)
    if entry is None:
        return f"this release has no GPU slot for {scheme}"
    name = f"woof.hex.mpasphys.{entry['module']}"
    try:
        present = importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        present = False
    if not present:
        return f"its GPU port ({name}) is not in this distribution"
    if entry.get("resources"):
        from .resources_build import NOT_BUILT
        if scheme in NOT_BUILT:
            return (f"`woof hex physics-resources build` does not build its GPU packet ({NOT_BUILT[scheme]}); "
                    f"{row['backend_selector']}='hex-cuda' with a --physics-resources packet that carries "
                    f"{scheme} runs it on the GPU")
    return None


def default_slot_backends(row_key: str, selectors: Mapping[str, str],
                          default: str) -> tuple[dict[str, Backend], dict[str, str]]:
    """Each slot's backend before any explicit selection, and why each slot this leaves on native-cpu is.

    ``default`` hex-cuda puts every slot on its GPU port and falls back to native-cpu only where this install
    has none (:func:`gpu_port_absence`); native-cpu or off applies to every slot, as before."""
    default = Backend(default)
    chosen, reasons = {}, {}
    for slot, scheme in selectors.items():
        absent = (gpu_port_absence(row_key, slot, scheme)
                  if default == Backend.HEX_CUDA and scheme != "off" else None)
        chosen[slot] = Backend.NATIVE_CPU if absent else default
        if absent:
            reasons[slot] = absent
        elif default == Backend.NATIVE_CPU:
            reasons[slot] = "this run's default MPAS physics backend is native-cpu"
    return chosen, reasons


def cpu_slot_record(config: Any, row_key: str, reasons: Mapping[str, str],
                    explicit: Iterable[str]) -> tuple[CpuSlot, ...]:
    """Every active slot of ``config`` that runs on the CPU, with the reason (explicit, default or no port)."""
    rows = load_table()[row_key]["slots"]
    explicit = set(explicit)
    result = []
    for slot, backend in config.backends.items():
        if backend != Backend.NATIVE_CPU or not config.active(slot):
            continue
        reason = (f"selected with {rows[slot]['backend_selector']}='native-cpu'" if slot in explicit
                  else reasons.get(slot, "this run's default MPAS physics backend is native-cpu"))
        result.append(CpuSlot(slot, config.selectors[slot], reason))
    return tuple(result)


def interval_seconds(value: str) -> Fraction | None:
    """Fixed MPAS interval; mpas_timekeeping.F:1347-1591.

    Calendar-month intervals need the framework calendar and are rejected here
    because replacing a month by fixed seconds changes the next ring date.
    """
    value = str(value).strip()
    if value == "none":
        return None
    match = _INTERVAL.fullmatch(value)
    if match is None:
        raise ValueError(f"physics interval {value!r} requires DD_HH:MM:SS[.fraction]")
    days, hours, minutes, seconds, fraction = match.groups()
    result = Fraction(int(days or 0) * 86400 + int(hours) * 3600
                      + int(minutes) * 60 + int(seconds))
    if fraction:
        result += Fraction(int(fraction), 10 ** len(fraction))
    if result <= 0:
        raise ValueError("a recurring physics alarm requires a positive interval")
    return result


@dataclass(frozen=True)
class CorrectionGap:
    """A correction correct mode requested but this run cannot apply: a named gap, never a refusal."""
    finding: str
    slot: str
    scheme: str | None
    backend: str | None
    reason: str
    owner: str
    note: str | None = None

    def as_dict(self) -> dict[str, Any]:
        # finding / slot / reason / owner are the names downstream readers key on; the rest is detail.
        # owner names, in a user's words, the part of hex that closes the gap.
        result = {"finding": self.finding, "slot": self.slot, "reason": self.reason, "owner": self.owner,
                  "scheme": self.scheme, "backend": self.backend, "runs": GAP_RUNS,
                  "breakage": CORRECTIONS_V842[self.finding]["breakage"]}
        if self.note:
            result["note"] = self.note
        return result


@dataclass(frozen=True)
class DriverConfig:
    suite: str
    selectors: Mapping[str, str]
    options: Mapping[str, Any]
    backends: Mapping[str, Backend]
    #: "exact" or "correct" (PHYSICS_MODES); corrections are the finding ids APPLIED in this run.
    mode: str = "exact"
    corrections: frozenset[str] = frozenset()
    correct_skip: frozenset[str] = frozenset()
    #: Correct mode only: active findings this run does not apply, each a named gap (see CORRECTIONS_V842).
    gaps: tuple[CorrectionGap, ...] = ()
    service_backends: Mapping[str, Backend] = field(default_factory=dict)
    #: The active slots that run on the CPU in this run (a route resolution records them; a library
    #: resolution for module replays records none).
    cpu_slots: tuple[CpuSlot, ...] = ()
    # Engine extension; never insert these keys into the native Registry.
    tc_surface: Mapping[str, str] = field(default_factory=dict)
    #: --ocean-mode pwp on this route (woof.hex.mpasphys.ocean_pwp_v842): the PWP column table the OML slot runs.
    ocean_pwp: Mapping[str, Any] = field(default_factory=dict)
    ocean_coupled: Mapping[str, Any] = field(default_factory=dict)
    #: The selected MYNN suite version (``config_mynn_version``, the route table's ``mynn_versions``); "pinned"
    #: is the row's own CUDA entries.  Never written into the native Registry.
    mynn_version: str = "pinned"
    #: MMM-physics generation for YSU and the revised MM5 layer (mmm_version.configure); None is the a4baf7f
    #: pin.  Engine extension; never written into the native Registry.
    mmm: Mapping[str, Any] | None = None
    #: The KIM drag's choice (gwdo_version.configure: version and the MPAS PR #1409 knobs) when the run selects
    #: bl_kim_gwdo; None on every other drag (the v8.4.2 pin).  Engine extension; gwdo_version never enters the
    #: native Registry (the two knobs do, with bl_kim_gwdo, as PR #1409 adds them).
    gwdo: Mapping[str, Any] | None = None
    #: The learned or symbolic surface and boundary-layer closure the run selects (woof.hex.mpasphys.rrfs.closures
    #: .configure); None, every option off, is the plain model.  Engine extension; never written into the native
    #: Registry.
    closure: Mapping[str, Any] | None = None

    def cpu_warning(self) -> str | None:
        """The loud start-up lines naming each active slot that runs on the CPU, or None when none does."""
        if not self.cpu_slots:
            return None
        lines = [f"{CPU_WARNING_PREFIX} {len(self.cpu_slots)} active MPAS physics slot(s) run MPAS's own "
                 f"Fortran on the CPU in this run, not on the GPU:"]
        for item in self.cpu_slots:
            lines.append(f"{CPU_WARNING_PREFIX}   {item.slot}={item.scheme}: {item.reason}")
        gpu = [slot for slot, backend in self.backends.items()
               if backend == Backend.HEX_CUDA and self.active(slot)]
        lines.append(f"{CPU_WARNING_PREFIX}   on the GPU (hex-cuda): {', '.join(gpu) or 'no active slot'}")
        return "\n".join(lines)

    def correct(self, finding: str) -> bool:
        """True when correct mode applies this finding's correction in this run."""
        return finding in self.corrections

    def correct_mode_record(self) -> dict[str, Any]:
        """The run record's ``correct_mode`` block: mode, applied findings and named gaps."""
        return {"mode": self.mode, "applied": sorted(self.corrections), "skipped": sorted(self.correct_skip),
                "gaps": [gap.as_dict() for gap in self.gaps]}

    def gap_warning(self) -> str | None:
        """The loud multi-line startup warning naming each gap, or None when there is none.

        It begins ``CORRECT MODE: named gaps`` (the spelling downstream readers match) and every line carries the
        ``CORRECT MODE:`` prefix."""
        if self.mode == "exact" or not self.gaps:
            return None
        lines = [f"CORRECT MODE: named gaps ({len(self.gaps)}): WARNING, these corrections are NOT applied "
                 f"in this run, which runs {GAP_RUNS} instead:"]
        for gap in self.gaps:
            where = gap.slot if gap.scheme is None else f"{gap.slot}/{gap.scheme} ({gap.backend})"
            # The gap and its reason only; the run record's gap rows also say which part of hex closes it.
            lines.append(f"CORRECT MODE:   {gap.finding} on {where}: {gap.reason}. "
                         f"Native defect left in: {CORRECTIONS_V842[gap.finding]['breakage']}.")
        lines.append(f"CORRECT MODE:   applied corrections: {', '.join(sorted(self.corrections)) or 'none'}; "
                     f"--physics-mode exact runs native MPAS v8.4.2 bit for bit.")
        return "\n".join(lines)

    # Active native selector; mpas_atmphys_control.F:310-319.
    def active(self, slot: str) -> bool:
        row = load_table()["mpasphys_v842"]["slots"][slot]
        parent = row.get("derived_from")
        return (self.selectors[slot] != "off" and self.backends[slot] != Backend.OFF
                and (parent is None or self.active(parent))
                and all(self.selectors[key] == value and self.active(key)
                        for key, value in row.get("requires_selection", {}).items()))

    def native_embedded(self, slot: str) -> bool:
        """One native parent call contains NGW; mpas_atmphys_driver_gwdo.F:692-834."""
        parent = load_table()["mpasphys_v842"]["slots"][slot].get("embedded_in")
        return (parent is not None and self.active(slot) and self.active(parent)
                and self.backends[slot] == self.backends[parent] == Backend.NATIVE_CPU)

    @property
    def execution_options(self) -> Mapping[str, Any]:
        """Mask disabled backends at native glue; mpas_atmphys_control.F:310-319."""
        result = dict(self.options)
        for slot, row in load_table()["mpasphys_v842"]["slots"].items():
            if self.backends[slot] == Backend.OFF and row["selector"] is not None:
                result[row["selector"]] = row.get("option_values", {}).get("off", "off")
        return MappingProxyType(result)

    @property
    def moist_physics(self) -> bool:
        """mpas_atmphys_control.F:310-319; excludes cloudiness and GWDO."""
        return any(self.active(s) for s in (
            "microphysics", "convection", "land_surface", "pbl",
            "radiation_lw", "radiation_sw", "surface_layer"))

    @property
    def driver_physics(self) -> bool:
        """Pre-dynamics driver gate; mpas_atmphys_driver.F:179-184."""
        return any(self.active(s) for s in (
            "convection", "land_surface", "pbl", "radiation_lw",
            "radiation_sw", "surface_layer"))

    # Orchestration receipt of native selectors; mpas_atmphys_control.F:92-332.
    def receipt(self) -> dict[str, Any]:
        result = {"schema": SCHEMA, "suite": self.suite,
                  "selectors": dict(self.selectors), "options": dict(self.options),
                  "backends": {s: str(b) for s, b in self.backends.items()}}
        # Service backends (the surface-update glue) appear only when one is moved off its native-cpu
        # default, so default and exact receipts stay word for word what they were.
        if any(b != Backend.NATIVE_CPU for b in self.service_backends.values()):
            result["service_backends"] = {s: str(b) for s, b in self.service_backends.items()}
        if self.cpu_slots:
            result["cpu_slots"] = [item.as_dict() for item in self.cpu_slots]
        if self.tc_surface:
            result["tc_surface"] = dict(self.tc_surface)
        if self.ocean_pwp:
            result["ocean_pwp"] = dict(self.ocean_pwp)
        if self.ocean_coupled:
            result["ocean_coupled"] = {k: self.ocean_coupled[k] for k in ("grid", "init", "coupling_seconds", "sst_match", "subcells", "sea_ice") if k in self.ocean_coupled}
        if self.mmm:
            from .mmm_version import PINNED_OPTIONS
            # A pinned choice leaves the receipt word for word what it was before the option existed.
            if dict(self.mmm) != dict(PINNED_OPTIONS):
                result["mmm"] = dict(self.mmm)
        if self.gwdo:
            # Only KIM runs carry it: a v8.4.2-drag receipt is word for word what it was before the knob existed.
            result["gwdo"] = dict(self.gwdo)
        if self.closure:
            # Only runs with a closure on carry it: an off receipt is word for word what it was before the options.
            result["closure"] = dict(self.closure)
        # Exact-mode receipts stay word for word what they were before the switch existed.
        if self.mode != "exact":
            result.update(physics_mode=self.mode, corrections=sorted(self.corrections),
                          correct_skip=sorted(self.correct_skip), correct_mode=self.correct_mode_record())
        return result


def _physics_mode(groups: Mapping[str, Mapping[str, Any]], physics_mode: str | None,
                  correct_skip: Iterable[str] | None) -> tuple[str, frozenset[str]]:
    """config_physics_mode / config_physics_correct_skip from &nhyd_model, or the caller's values."""
    supplied = {k.casefold(): v for k, v in groups.get("nhyd_model", {}).items()}
    mode = supplied.get("config_physics_mode", None)
    if physics_mode is not None:
        if mode is not None and str(mode).strip() != physics_mode:
            raise ValueError("conflicting config_physics_mode in the namelist and the caller")
        mode = physics_mode
    mode = "exact" if mode is None else str(mode).strip()
    if mode not in PHYSICS_MODES:
        raise ValueError(f"config_physics_mode must be 'exact' or 'correct', not {mode!r}")
    skip = supplied.get("config_physics_correct_skip", "")
    names = {s.strip() for s in str(skip).split(",") if s.strip()} if skip else set()
    names |= {s.strip() for s in (correct_skip or ())}
    unknown = sorted(names - set(CORRECTIONS_V842))
    if unknown:
        raise ValueError(f"config_physics_correct_skip names unknown findings {unknown}; "
                         f"known: {sorted(CORRECTIONS_V842)}")
    if names and mode != "correct":
        raise ValueError("config_physics_correct_skip applies only with config_physics_mode='correct'")
    return mode, frozenset(names)


def _active_corrections(selectors: Mapping[str, str], options: Mapping[str, Any],
                        backends: Mapping[str, Backend], skip: frozenset[str]) -> frozenset[str]:
    """Finding ids whose correction changes this configuration (correct mode only)."""
    def on(slot: str) -> bool:
        return selectors[slot] != "off" and backends[slot] != Backend.OFF
    active = set()
    if on("pbl") and selectors["pbl"] == "bl_mynn":
        active.update(("PB3", "PB4"))
        active.add("RP1")
        active.add("RP7")
        active.update(("PB5", "PB6", "PB7"))
        if int(options.get("config_mynn_mixlength", 2)) == 1:
            active.add("RP8")
    if on("pbl") and selectors["pbl"] in ("bl_ysu", "bl_mynn"):
        active.add("PB2")
        if on("land_surface") and selectors["land_surface"] in ("sf_noah", "sf_noahmp"):
            active.add("PB1")
    if on("gwdo") and selectors["gwdo"] == "bl_ugwp_gwdo":
        active.add("UG1")
    if on("radiation_sw"):
        active.update(("RP9", "RP13", "RP14"))
    if on("radiation_sw") and selectors["radiation_sw"] == "rrtmg_sw":
        active.add("RP18")
    if any(on(slot) and selectors[slot] == scheme for slot, scheme in (("radiation_lw", "rrtmg_lw"),
                                                                       ("radiation_sw", "rrtmg_sw"))):
        active.add("RP15")
        # The sizes come from the CUDA Thompson's own text and constants; WSM6's first call keeps native's sizes.
        if (on("cloudiness") and selectors["microphysics"] in ("mp_thompson", "mp_thompson_aerosols")
                and backends["microphysics"] == Backend.HEX_CUDA and options.get("config_microp_re", False)):
            active.add("RP16")
        if on("microphysics") and selectors["microphysics"] in ice_size_v842.ROWS and options.get("config_microp_re", False):
            active.add("RP17")
    if on("seaice"):
        active.add("LB2")
    if on("seaice") and selectors["seaice"] in ("sf_noah", "sf_noahmp"):
        active.add("SD2")
    if on("seaice") and on("land_surface") and options.get("config_frac_seaice", False):
        active.add("RP3")
    if on("pbl") and selectors["pbl"] == "bl_mynn" and options.get("config_mynn_tkeadvect", False):
        active.add("RP4")
    if on("land_surface") and selectors["land_surface"] == "sf_noah":
        active |= {"LB1", "RP10", "RP12", "SD1"}
    if on("surface_layer") and selectors["surface_layer"] == "sf_mynn":
        active.add("RP11")
    if interval_seconds(options.get("config_pbl_interval", "none")) is not None and (
            on("pbl") or on("surface_layer") or on("land_surface")):
        active.add("RP6")
    if on("convection") and selectors["convection"] in CORRECTIONS_V842["WB6"]["slots"]["convection"]:
        active.add("WB6")
    if on("convection") and selectors["convection"] == "cu_kain_fritsch" and (
            interval_seconds(options.get("config_conv_interval", "none")) is not None):
        active.add("KF1")
    if on("convection") and selectors["convection"] == "cu_kain_fritsch":
        active.add("KF2")
    if on("convection") and selectors["convection"] == "cu_tiedtke":
        active |= {"CF1", "TK1"}
    if on("convection") and selectors["convection"] == "cu_grell_freitas":
        active |= {"WB7", "CU2"}
    if on("microphysics"):
        active.add("WB3")
        if selectors["microphysics"] in ("mp_thompson", "mp_thompson_aerosols"):
            active |= {"WB1", "WB8", "WB9", "WB10", "WB11", "WB12", "WB14", "WB15"}
    if on("microphysics") and selectors["microphysics"] == "mp_wsm6":
        active |= {"WB5", "WB13"}
    if on("microphysics") and selectors["microphysics"] == "mp_kessler":
        active.add("KS1")
    return frozenset(active - skip)


def correct_source(source: str, substitutions: Mapping[str, Iterable[tuple[str, str, int]]],
                   corrections: Iterable[str], where: str) -> str:
    """A slot's CUDA text for the run: exact text unchanged, each applied finding's lines substituted.

    ``substitutions`` maps a finding id to (exact text, corrected text, expected count) rows.  Exact mode
    passes no corrections and compiles the original text byte for byte.  Breakage the count check
    prevents: a regenerated kernel source that no longer contains the exact text would silently drop the
    fix while the receipt still names it applied."""
    for finding in sorted(set(corrections) & set(substitutions)):
        for old, new, count in substitutions[finding]:
            found = source.count(old)
            if found != count:
                raise RuntimeError(f"{where}: the correct-mode text for {finding} occurs {found} times, not "
                                   f"{count}; the source changed and the correction would be dropped")
            source = source.replace(old, new)
    return source


def slot_corrections(call: Any, substitutions: Mapping[str, Any]) -> tuple[str, ...]:
    """The applied findings a slot implementation has text for (empty in exact mode)."""
    return tuple(sorted(set(getattr(call, "corrections", ())) & set(substitutions)))


#: What a slot implementation declares it applies: (slot, scheme, backend) -> finding ids.
Declarations = Callable[[str, str, Backend], Iterable[str]]


def table_declarations(slot: str, scheme: str, backend: Backend) -> frozenset[str]:
    """The finding ids the published implementation of a slot applies (the slot-declaration contract).

    native-cpu is pristine MPAS v8.4.2 and declares none; a hex-cuda slot declares its table descriptor's
    ``corrections`` (device_pools_v842.register_cuda_slots registers exactly these)."""
    if Backend(backend) != Backend.HEX_CUDA:
        return frozenset()
    entry = load_table()["mpasphys_v842"]["slots"][slot].get("cuda_entries", {}).get(scheme) or {}
    return frozenset(entry.get("corrections", ()))


def _gap_owner(finding: str, slot: str, scheme: str | None) -> str:
    owner = CORRECTIONS_V842[finding].get("owners", {}).get(slot)
    if isinstance(owner, Mapping):
        owner = owner.get(scheme)
    if owner:
        return owner
    return f"hex {slot} port ({scheme})" if scheme else f"hex {slot} port"


def settle_corrections(config: DriverConfig, requested: Iterable[str],
                       declarations: Declarations = table_declarations,
                       restart: bool = False) -> tuple[frozenset[str], tuple[CorrectionGap, ...]]:
    """Split the requested findings into those this run applies and its named gaps.

    A finding is applied only when every active slot it lives in has an implementation that declares it;
    otherwise none of it is applied (no half-corrected finding) and each slot lacking it is a named gap.
    A gap is listed in the receipt and printed loudly, never refused."""
    applied, gaps = set(), []
    for finding in sorted(requested):
        missing = []
        for slot, schemes in CORRECTIONS_V842[finding]["slots"].items():
            scheme = config.selectors[slot]
            if not config.active(slot) or (schemes is not None and scheme not in schemes):
                continue
            backend = config.backends[slot]
            if finding not in frozenset(declarations(slot, scheme, backend)):
                missing.append(CorrectionGap(
                    finding, slot, scheme, str(backend), GAP_REASON, _gap_owner(finding, slot, scheme),
                    NATIVE_CPU_GAP_NOTE if backend == Backend.NATIVE_CPU else None))
        if finding == "RP6" and restart and config.active("land_surface"):
            # RP6 under a native-file restart (runtime_v842 keeps the refusal as its backstop).
            missing.append(CorrectionGap("RP6", **RP6_RESTART_GAP))
        if missing:
            gaps.extend(missing)
        else:
            applied.add(finding)
    return frozenset(applied), tuple(gaps)


def resolve_namelist(text: str, *, backends: Mapping[str, str] | None = None,
                     default_backend: str | None = None, physics_mode: str | None = None,
                     correct_skip: Iterable[str] | None = None,
                     declarations: Declarations = table_declarations) -> DriverConfig:
    """MPAS control resolution; mpas_atmphys_control.F:92-332.

    Only the native suite route uses this resolver. WOOF-ArWen's resolver and its
    default remain separate. All physics Registry values travel to native hooks.

    ``default_backend`` None is the library default for module replays: every slot native-cpu and no
    ``cpu_slots`` record, as before.  The routes pass their table default (hex-cuda: each slot on its GPU
    port, :func:`default_slot_backends`), and every active slot left on the CPU is named in ``cpu_slots``.
    """
    table = load_table()
    spec = table["mpasphys_v842"]
    options = {k: r["value"] for k, r in spec["registry_defaults"].items()}
    for key, row in spec["registry_defaults"].items():
        if row["type"] == "real":
            options[key] = float(options[key])
    groups = parse_fortran_namelist(text)
    supplied = groups.get("physics", {})
    for name, value in supplied.items():
        key = name.casefold()
        if key not in options:
            raise ValueError(f"MPAS v8.4.2 Registry has no physics option {name!r}.{closest(name, options)}")
        kind = spec["registry_defaults"][key]["type"]
        valid = ((kind == "character" and isinstance(value, str))
                 or (kind == "logical" and isinstance(value, bool))
                 or (kind == "integer" and type(value) is int)
                 or (kind == "real" and type(value) in (int, float)))
        if not valid:
            raise ValueError(f"{name} requires MPAS Registry type {kind}")
        options[key] = float(value) if kind == "real" else value
    # config_radt_mcica_seed: a misspelled rule refuses here, by name, before any card (mcica_seed_rule.mode).
    from .mcica_seed_rule import mode as _mcica_seed_mode
    _mcica_seed_mode(options)
    check_cloud_words(options)
    suite = options["config_physics_suite"].strip()
    if suite not in spec["suite_routes"]:
        raise ValueError(f"{suite!r} has no MPAS v8.4.2 driver suite route")
    suite_values = table["mpas_suites"]["suites"][suite]
    selectors = {}
    for slot, row in spec["slots"].items():
        key = row["selector"]
        selected = selectors[row["derived_from"]] if key is None else options[key]
        if "option_values" in row:
            selected = next((name for name, value in row["option_values"].items()
                             if type(value) is type(selected) and value == selected), None)
        else:
            selected = selected.strip()
        if selected == "suite":
            selected = suite_values[key]
        if selected not in row["schemes"]:
            raise ValueError(f"illegal MPAS v8.4.2 {key}={selected!r}")
        selectors[slot] = selected
    # Native resolves these AFTER validating the individual selectors.
    if (selectors["radiation_lw"] != "off" or selectors["radiation_sw"] != "off") \
            and selectors["cloudiness"] == "off":
        selectors["cloudiness"] = "cld_incidence"
    if selectors["pbl"] == "bl_mynn":
        selectors["surface_layer"] = "sf_mynn"
    if selectors["pbl"] == "bl_ysu" and selectors["surface_layer"] not in (
            "sf_monin_obukhov", "sf_monin_obukhov_rev"):
        raise ValueError("YSU PBL requires an MPAS Monin-Obukhov surface layer")
    if selectors["land_surface"] != "off" and selectors["surface_layer"] == "off":
        raise ValueError("MPAS land surface requires a surface layer")
    for slot, row in spec["slots"].items():
        if row["selector"] is not None:
            options[row["selector"]] = row.get("option_values", {}).get(
                selectors[slot], selectors[slot])
    library = default_backend is None
    chosen, cpu_reasons = default_slot_backends(
        "mpasphys_v842", selectors, Backend.NATIVE_CPU if library else default_backend)
    explicit = set()
    backend_names = {r["backend_selector"]: s for s, r in spec["slots"].items()}
    services = spec.get("services", {})
    chosen_services = {name: Backend(row["default_backend"])
                       for name, row in services.items()}
    # A GPU route that updates SST, sea ice, greenness and deep soil from a surface series takes the
    # surface-update service on the GPU too. Left on its native-cpu table default, config_sst_update
    # made framework_only false, so the route asked for the native MPAS library and Fortran referee
    # resources a user install does not carry (seen on a 10-day run).
    # An explicit config_surface_update_backend still wins; module replays (library) keep native-cpu.
    if (not library and options.get("config_sst_update") and "surface_update" in services
            and str(default_backend) in services["surface_update"]["backends"]):
        chosen_services["surface_update"] = Backend(str(default_backend))
    service_names = {row["backend_selector"]: name for name, row in services.items()}
    supplied_backends = groups.get(spec["backend_namelist_group"], {})
    for key, value in supplied_backends.items():
        if key in service_names:
            name = service_names[key]
            if value not in services[name]["backends"]:
                raise ValueError(f"unsupported {name} service backend {value!r}")
            chosen_services[name] = Backend(value)
            continue
        if key not in backend_names:
            raise ValueError(f"unknown MPAS slot backend option {key!r}")
        chosen[backend_names[key]] = Backend(value)
        explicit.add(backend_names[key])
    for slot, backend in (backends or {}).items():
        if slot not in selectors:
            raise ValueError(f"unknown physics backend slot {slot!r}")
        name = spec["slots"][slot]["backend_selector"]
        if name in supplied_backends and chosen[slot] != Backend(backend):
            raise ValueError(f"conflicting MPAS slot backend selections for {slot}")
        chosen[slot] = Backend(backend)
        explicit.add(slot)

    def record(config: DriverConfig) -> DriverConfig:
        if library:
            return config
        return _replace(config, cpu_slots=cpu_slot_record(config, "mpasphys_v842", cpu_reasons, explicit))

    mode, skip = _physics_mode(groups, physics_mode, correct_skip)
    if mode == "exact":
        return record(DriverConfig(suite, MappingProxyType(selectors),
                                   MappingProxyType(options), MappingProxyType(chosen),
                                   service_backends=MappingProxyType(chosen_services)))
    requested = _active_corrections(selectors, options, chosen, skip)
    if "RP4" in requested:
        # RP4 (correct mode). MPAS keeps qke_adv in diag_physics (Registry.xml:2806-2812) and its dynamics
        # never transports it, so bl_mynn.F90:766-770 resets qke to that stale field on every call.  This is
        # the correction itself (the native correct-mode referee stops the same way), not an unimplemented one.
        raise ValueError("config_mynn_tkeadvect=true is refused in correct mode (RP4): MPAS does not "
                         "transport qke_adv, so MYNN would reset TKE to a stale field on every call; "
                         "set config_mynn_tkeadvect=false or skip RP4 with config_physics_correct_skip")
    base = DriverConfig(suite, MappingProxyType(selectors), MappingProxyType(options), MappingProxyType(chosen))
    restart = {k.casefold(): v for k, v in groups.get("restart", {}).items()}.get("config_do_restart") is True
    corrections, gaps = settle_corrections(base, requested, declarations, restart=restart)
    return record(DriverConfig(suite, MappingProxyType(selectors), MappingProxyType(options),
                               MappingProxyType(chosen), mode, corrections, skip, gaps,
                               service_backends=MappingProxyType(chosen_services)))


def route_namelist(text: str, *, physics_mode: str | None = None,
                   correct_skip: Iterable[str] | None = None,
                   default_backend: str | None = None) -> DriverConfig | None:
    """Explicit native-suite door route; mpas_atmphys_control.F:92-332.

    The table selects the backend row. A missing suite retains the existing
    WOOF-ArWen default. Returning None means the caller uses its existing resolver;
    slot backend overrides require an explicitly selected native suite.
    ``default_backend`` (``--physics-default-backend``) replaces the row's default for every slot that
    names no backend of its own.
    """
    groups = parse_fortran_namelist(text)
    spec = load_table()["mpasphys_v842"]
    suite = groups.get("physics", {}).get("config_physics_suite")
    if isinstance(suite, str) and suite in spec["suite_routes"]:
        return resolve_namelist(text, default_backend=default_backend or spec["default_backend"],
                                physics_mode=physics_mode, correct_skip=correct_skip)
    if groups.get(spec["backend_namelist_group"]):
        raise ValueError("MPAS slot backend overrides require an explicit MPAS suite route")
    return None


@dataclass
class Alarm:
    period: Fraction
    next_ring: Fraction

    def ringing(self, now: Fraction, lookahead: Fraction = Fraction(0)) -> bool:
        """Forward recurring envelope; mpas_timekeeping.F:876-921."""
        return self.next_ring <= now + lookahead

    def reset(self, now: Fraction, lookahead: Fraction = Fraction(0)) -> None:
        """Skip elapsed rings, keep phase; mpas_timekeeping.F:925-985."""
        target = now + lookahead
        if self.ringing(now, lookahead):
            self.next_ring += ((target - self.next_ring) // self.period + 1) * self.period


@dataclass(frozen=True)
class StepFlags:
    radiation_lw: bool = False
    radiation_sw: bool = False
    convection: bool = False
    greeness: bool = False
    surface: bool = False
    cam_abs: bool = False
    cam_restart: bool = False
    rain_bucket: bool = False
    radiation_bucket: bool = False
    diagnostics: bool = False
    #: Not a native alarm: form the 1 km reflectivity and its running maximum on a step without ``diagnostics``.
    reflectivity_1km: bool = False


class PhysicsManager:
    """Fixed-interval manager; mpas_atmphys_manager.F:137-766."""

    # Create manager alarms; mpas_atmphys_manager.F:385-766.
    def __init__(self, config: DriverConfig, dt: float, *,
                 streams: Mapping[str, str] | None = None):
        self.config = config
        self.dt = Fraction(str(dt))
        if self.dt <= 0:
            raise ValueError("physics dynamical timestep must be positive")
        self.alarms: dict[str, Alarm] = {}
        self.scheme_dt: dict[str, Fraction] = {}
        self.last_time: Fraction | None = None
        o = config.execution_options
        streams = dict(streams or {})
        for slot, key in (("radiation_lw", "config_radtlw_interval"),
                          ("radiation_sw", "config_radtsw_interval"),
                          ("convection", "config_conv_interval"),
                          ("pbl", "config_pbl_interval")):
            period = interval_seconds(o[key])
            self.scheme_dt[slot] = self.dt if period is None else period
            if period is not None:
                self.alarms[slot] = Alarm(period, Fraction(0))
        self.scheme_dt["oml"] = self.scheme_dt["pbl"]
        # MPAS mpas_atmphys_driver_seaice.F:495-536 uses dt_pbl.
        self.scheme_dt["seaice"] = self.scheme_dt["pbl"]
        self.scheme_dt["gwdo"] = self.scheme_dt["pbl"]
        self.scheme_dt["ngw"] = self.scheme_dt["pbl"]
        #: RP6 (correct mode): False on the steps between the calls config_pbl_interval sets.
        self.pbl_due = True
        if config.correct("RP6"):
            # Noah (mpas_atmphys_driver_lsm.F:726) and the RP6-declaring Noah-MP step by dt_pbl.
            self.scheme_dt["land_surface"] = self.scheme_dt["pbl"]
        self._add("greeness", o["config_greeness_update"], required=True)
        if o["config_sst_update"]:
            self._add("surface", streams.get("surface", "none"), required=True)
        if "cam_lw" == o["config_radt_lw_scheme"] \
                or "cam_sw" == o["config_radt_sw_scheme"]:
            self._add("cam_abs", o["config_camrad_abs_update"], required=True)
        if o["config_radt_lw_scheme"] == "cam_lw":
            self._add("cam_restart", streams.get("restart", "none"), delayed=True)
        for name in ("rain_bucket", "radiation_bucket"):
            self._add(name, o["config_bucket_update"], delayed=True)
        periods = [p for s in ("output", "diagnostics")
                   if (p := interval_seconds(streams.get(s, "none"))) is not None]
        if periods:
            self.alarms["diagnostics"] = Alarm(min(periods), Fraction(0))
        #: Outside exact mode: whether the step about to run must form the microphysics' alarm fields for a stream
        #: (runtime_v842.scheme_diagnostics_due sets it before each step; advance consumes it).  Never checkpointed:
        #: the writer's own alarms decide it.
        self.stream_diagnostics = False
        #: Outside exact mode: whether a stream writes the running maximum of the 1 km reflectivity and the scheme
        #: can form that level alone (runtime_v842.reflectivity_1km_due), so the steps between files sample it.
        self.stream_reflectivity_1km = False

    def _add(self, name: str, interval: str, *, delayed: bool = False,
             required: bool = False) -> None:
        """Alarm creation; mpas_atmphys_manager.F:549-644."""
        period = interval_seconds(interval)
        if period is None:
            if required:
                raise ValueError(f"MPAS {name} alarm requires an enabled stream interval")
            return
        self.alarms[name] = Alarm(period, period if delayed else Fraction(0))

    def _ring(self, name: str, now: Fraction, *, lookahead: bool = False) -> bool:
        """Check then reset; mpas_atmphys_manager.F:263-363."""
        alarm = self.alarms.get(name)
        if alarm is None:
            return False
        ahead = self.dt if lookahead else Fraction(0)
        ringing = alarm.ringing(now, ahead)
        if ringing:
            alarm.reset(now, ahead)
        return ringing

    def advance(self, time_seconds: float) -> StepFlags:
        """Manager flags; mpas_atmphys_manager.F:137-375.

        Native creates PBL's alarm but does not query it. Bucket/CAM restart
        checks include dt lookahead; the diagnostic check resets only at now.
        """
        now = Fraction(str(time_seconds))
        if now < 0 or (self.last_time is not None and now <= self.last_time):
            raise ValueError("physics manager requires strictly increasing elapsed time")
        self.last_time = now
        c = self.config
        flags = {s: c.active(s) and (
            self._ring(s, now) if s in self.alarms else True)
                 for s in ("radiation_lw", "radiation_sw", "convection")}
        flags["greeness"] = self._ring("greeness", now)
        flags["surface"] = self._ring("surface", now)
        flags["cam_abs"] = self._ring("cam_abs", now)
        flags["cam_restart"] = self._ring("cam_restart", now, lookahead=True)
        flags["rain_bucket"] = c.active("convection") and self._ring(
            "rain_bucket", now, lookahead=True)
        flags["radiation_bucket"] = (c.active("radiation_lw") or c.active("radiation_sw")) \
            and self._ring("radiation_bucket", now, lookahead=True)
        self._ring("diagnostics", now)
        alarm = self.alarms.get("diagnostics")
        # The alarm above follows only the output and diagnostics streams, at their shortest interval and from the
        # start of the run, as native does.  THE BREAKAGE THIS FIXES: a stream of another name written more often, at
        # another period or from a later start got the reflectivity and relative humidity of the last ring (5-minute
        # radar files with 15-minute diagnostics: two files in three were copies).  Exact mode keeps native's alarm.
        flags["diagnostics"] = (alarm is not None and alarm.ringing(now, self.dt)) or (
            self.stream_diagnostics and getattr(c, "mode", "exact") != "exact")
        flags["reflectivity_1km"] = (self.stream_reflectivity_1km and not flags["diagnostics"]
                                     and getattr(c, "mode", "exact") != "exact")
        self.stream_diagnostics = self.stream_reflectivity_1km = False
        # RP6 (correct mode): config_pbl_interval is the time between calls to the surface-layer, ocean
        # mixed-layer, land-surface, sea-ice, PBL and gravity wave drag schemes, which all step by dt_pbl;
        # between calls their state and tendencies are held, as WRF does with bldt/STEPBL
        # (module_surface_driver.F, module_pbl_driver.F).  Exact mode never consults this alarm.
        self.pbl_due = self._ring("pbl", now) if c.correct("RP6") else True
        return StepFlags(**flags)

    def restart_state(self) -> dict[str, Any]:
        """Framework alarm state; mpas_timekeeping.F:739-766,925-985."""
        return {"schema": SCHEMA, "config": self.config.receipt(), "dt": str(self.dt),
                "last_time": None if self.last_time is None else str(self.last_time),
                "alarms": {k: {"period": str(a.period), "next_ring": str(a.next_ring)}
                           for k, a in self.alarms.items()}}

    def restore_restart_state(self, payload: Mapping[str, Any]) -> None:
        """Restore phase without restarting alarms; mpas_timekeeping.F:925-985."""
        if payload.get("schema") != SCHEMA or payload.get("config") != self.config.receipt() \
                or payload.get("dt") != str(self.dt):
            raise ValueError("physics restart configuration differs from live driver")
        if set(payload["alarms"]) != set(self.alarms):
            raise ValueError("physics restart alarm set differs from live driver")
        candidate = {}
        for k, item in payload["alarms"].items():
            period, next_ring = Fraction(item["period"]), Fraction(item["next_ring"])
            if period != self.alarms[k].period or next_ring < 0 or next_ring % period:
                raise ValueError(f"invalid physics restart phase for {k}")
            candidate[k] = Alarm(period, next_ring)
        last = None if payload["last_time"] is None else Fraction(payload["last_time"])
        if last is not None and last < 0:
            raise ValueError("invalid physics restart elapsed time")
        self.alarms = candidate
        self.last_time = last


@dataclass(frozen=True)
class SlotCall:
    slot: str
    scheme: str
    backend: Backend
    itimestep: int
    time_seconds: float
    dt: float
    flags: StepFlags
    pools: Any
    options: Mapping[str, Any]
    #: Finding ids correct mode applies in this run (empty in exact mode); a slot implementation that
    #: declared an id at registration applies that correction when the id is present here.
    corrections: frozenset[str] = frozenset()
    #: The run's MMM-physics choice (mmm_version.resolve: version, kim_tofd, tofd_factor) for YSU and the
    #: revised MM5 surface layer; None is the a4baf7f pin (module replays, library resolutions).
    mmm: Mapping[str, Any] | None = None
    #: False until this process has called the boundary layer once: what it leaves behind is not of this run's air yet.
    boundary_layer_ran: bool = True


class DriverHooks(Protocol):
    """Numerical/framework adapter. No Python array arithmetic in these hooks."""

    # Adapter boundary; mpas_atmphys_driver.F:209-384.
    def invoke(self, operation: str, call: SlotCall) -> Any: ...
    # Adapter persistent fields; mpas_atmphys_vars.F:24-953.
    def restart_state(self) -> Mapping[str, Any]: ...
    # Adapter persistent fields; mpas_atmphys_vars.F:24-953.
    def restore_restart_state(self, payload: Mapping[str, Any]) -> None: ...


class SlotRegistry:
    """Exact slot/scheme/backend registrations, with no implicit fallback."""

    # Dispatch table for native driver slots; mpas_atmphys_driver.F:209-384.
    def __init__(self):
        self._callbacks: dict[tuple[str, str, Backend], Callable[[SlotCall], Any]] = {}
        self._corrections: dict[tuple[str, str, Backend], frozenset[str]] = {}

    # Bind native driver slot implementation; mpas_atmphys_driver.F:209-384.
    def register(self, slot: str, scheme: str, backend: str,
                 callback: Callable[[SlotCall], Any], *,
                 corrections: Iterable[str] = ()) -> None:
        """``corrections`` are the correct-mode finding ids this implementation applies."""
        key = slot, scheme, Backend(backend)
        spec = load_table()["mpasphys_v842"]["slots"]
        if slot not in spec or scheme not in spec[slot]["schemes"] or scheme == "off":
            raise ValueError(f"unknown MPAS slot/scheme {slot}/{scheme}")
        if key[2] == Backend.OFF or not callable(callback):
            raise ValueError("register an executable native-cpu or hex-cuda slot")
        if key in self._callbacks:
            raise ValueError(f"physics slot already registered: {key}")
        unknown = sorted(set(corrections) - set(CORRECTIONS_V842))
        if unknown:
            raise ValueError(f"slot {key} declares unknown corrections {unknown}")
        self._callbacks[key] = callback
        self._corrections[key] = frozenset(corrections)

    # Check executable native driver slots; mpas_atmphys_driver.F:179-384.
    def require(self, config: DriverConfig) -> None:
        if not config.moist_physics:
            return
        missing = [(s, config.selectors[s], str(config.backends[s]))
                   for s in config.selectors if config.active(s)
                   and (s == "microphysics" or config.driver_physics)
                   and not config.native_embedded(s)
                   and (s, config.selectors[s], config.backends[s]) not in self._callbacks]
        if missing:
            raise RuntimeError(f"MPAS physics slot implementations not registered: {missing}")
        # Correct mode: a finding a slot does not implement was settled at resolution into a NAMED GAP
        # (settle_corrections, never a refusal), so config.corrections holds
        # only findings every active slot implements.  What remains to check is that the registered
        # implementations are the ones that settlement read.  Breakage this prevents: a registry whose
        # implementation contradicts the declarations would run a finding uncorrected while the receipt
        # names it applied (pristine physics under a correct label).
        contradicted = []
        for finding in sorted(config.corrections):
            for slot, schemes in CORRECTIONS_V842[finding]["slots"].items():
                if not config.active(slot) or (schemes is not None
                                               and config.selectors[slot] not in schemes):
                    continue
                key = slot, config.selectors[slot], config.backends[slot]
                if finding not in self._corrections.get(key, frozenset()):
                    contradicted.append((finding, slot, config.selectors[slot], str(config.backends[slot])))
        if contradicted:
            raise RuntimeError(
                f"the run's correct-mode record names {sorted({f for f, *_ in contradicted})} applied, but the "
                f"registered slot implementations {contradicted} do not declare them: resolve the namelist "
                "with the declarations of the implementations that run (resolve_namelist(declarations=...)) "
                "so each is listed as a named gap instead")

    def declared(self, slot: str, scheme: str, backend: Backend) -> frozenset[str]:
        """The finding ids a registered implementation declared (a Declarations callable for resolution)."""
        return self._corrections.get((slot, scheme, Backend(backend)), frozenset())

    # Invoke native driver slot; mpas_atmphys_driver.F:209-384.
    def run(self, call: SlotCall) -> Any:
        return self._callbacks[call.slot, call.scheme, call.backend](call)


_NATIVE_GLUE = {
    "MPAS_to_physics": "mpas_to_physics",
    "o3climatology_from_MPAS": "o3climatology_from_mpas",
}


class NativePoolArguments:
    """Named native driver arguments; mpas_atmphys_driver.F:209-384.

    Pool names/handles and native one-based solve extents are supplied by the
    forecast adapter. The calendar mapping must come from native timekeeping,
    and ``synchronize`` must copy the current input words to their native pools
    before returning. No field arithmetic or implicit pool creation occurs.
    """

    # Bind native pool extents; mpas_atmphys_driver.F:209-384.
    def __init__(self, native: Any, *, pools: Mapping[str, Any],
                 its: int, ite: int,
                 synchronize: Callable[[str, SlotCall], None]):
        if its < 1 or ite < its:
            raise ValueError("native physics requires one-based nonempty solve extents")
        self.native, self.pools = native, dict(pools)
        self.its, self.ite, self.synchronize = its, ite, synchronize
        self.calendar: Mapping[str, Any] = {}

    def update_calendar(self, values: Mapping[str, Any]) -> None:
        """Native manager metadata; mpas_atmphys_manager.F:204-213."""
        self.calendar = dict(values)

    def __call__(self, entry: str, call: SlotCall) -> Mapping[str, Any]:
        """Driver time levels/arguments; mpas_atmphys_driver.F:209-384."""
        micro = entry in ("pre_microphysics", "driver_microphysics", "post_microphysics",
                          "microphysics_from_mpas", "microphysics_to_mpas")
        values = dict(self.pools)
        if entry == "physics_get_tend":
            values.update(rk_step=call.pools["rk_step"],
                          dynamics_substep=call.pools["dynamics_substep"])
        values.update(its=self.its, ite=self.ite, itimestep=call.itimestep,
                      xtime_s=call.time_seconds, dt=call.dt,
                      time_lev=2 if micro else 1)
        values.update(self.calendar)
        for name in ("config_frac_seaice", "config_sfc_albedo"):
            values[name] = call.options[name]
        result = {}
        for name in self.native.abi["entries"][entry]["arguments"]:
            if name in values:
                result[name] = values[name]
            elif name in ("dminfo", "clock", "stream_manager", "domain", "block"):
                result[name] = self.native.framework_object(name)
            else:
                raise RuntimeError(f"native {entry}.{name} has no bound pool or calendar value")
        self.synchronize(entry, call)
        return result


class NativeCalendarState:
    """Strict native clock/flag glue; mpas_atmphys_manager.F:204-213,263-375.

    The shim is linked to the same strict f3 library, using MPAS timekeeping
    and its public manager/vars globals. It must export native_manager_state;
    this constructor fails immediately if that binding is absent.
    """

    # Bind native calendar shim; mpas_atmphys_manager.F:204-213.
    def __init__(self, native: Any, library: Any, arguments: NativePoolArguments):
        if getattr(native, 'framework_only', False):
            self.native, self.arguments = native, arguments
            return
        import ctypes as ct
        self.native, self.arguments, self.ct = native, arguments, ct
        self.library = library
        self.entry = library.native_manager_state
        self.entry.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), ct.c_char_p,
                              ct.POINTER(ct.c_int), ct.POINTER(ct.c_float),
                              ct.POINTER(ct.c_int)]
        self.entry.restype = None

    def __call__(self, call: SlotCall) -> Mapping[str, Any]:
        """Set calendar globals before updates; mpas_atmphys_manager.F:204-213."""
        if getattr(self.native, 'framework_only', False):
            values = self.native.calendar_state(call.flags)
            self.arguments.update_calendar(values)
            return values
        ct = self.ct
        f = call.flags
        flags = (ct.c_int * 8)(f.radiation_lw, f.radiation_sw, f.convection,
                              f.cam_abs, f.cam_restart, f.rain_bucket,
                              f.radiation_bucket, f.diagnostics)
        stamp, dates = ct.create_string_buffer(512), (ct.c_int * 5)()
        julian, status = ct.c_float(), ct.c_int()
        self.entry(self.native.framework_object("clock"), flags, stamp, dates,
                   ct.byref(julian), ct.byref(status))
        if status.value:
            raise RuntimeError(f"native calendar update failed: status={status.value}")
        values = {"current_date": stamp.value.decode("ascii"),
                  "julian": julian.value, "julian_in": julian.value,
                  "leapyear": bool(dates[4])}
        self.arguments.update_calendar(values)
        return values


class NativeDriverHooks:
    """Complete f3 driver_X calls; mpas_atmphys_driver.F:209-384.

    ``arguments`` supplies exact named ABI arguments and synchronizes input
    pools. ``after_call`` copies changed pools back. Native Fortran dimensions
    and lower bounds are preserved by the provider; this adapter does not
    transpose, convert carriers or replace missing native glue with a no-op.
    External glue implements operations absent from the native ABI, including
    the RK/halo boundary and native framework manager initialization.
    """

    # Bind native entry adapter; mpas_atmphys_driver.F:209-384.
    def __init__(self, native: Any,
                 arguments: Callable[[str, SlotCall], Mapping[str, Any]], *,
                 after_call: Callable[[str, SlotCall], Any],
                 external: Mapping[str, Callable[[SlotCall], Any]],
                 save_fields: Callable[[], Mapping[str, Any]],
                 restore_fields: Callable[[Mapping[str, Any]], None]):
        self.native, self.arguments, self.after_call = native, arguments, after_call
        self.external = dict(external)
        self.save_fields, self.restore_fields = save_fields, restore_fields
        self._execution_options = {}

    def missing_operations(self, config: DriverConfig) -> tuple[str, ...]:
        """Required native closure; mpas_atm_core.F:589-596; mpas_atmphys_driver.F:179-384."""
        if not config.moist_physics:
            return ()
        operations = {
            "physics_tables_init", "physics_registry_init", "physics_run_init",
            "physics_init", "physics_timetracker_state", "physics_update_surface",
            "physics_get_tend", "post_transport_prepare", "atmphys_finalize",
        }
        o = config.execution_options
        for key, operation in (
                ("config_sst_update", "physics_update_sst"),
                ("config_sstdiurn_update", "physics_update_sstskin"),
                ("config_deepsoiltemp_update", "physics_update_deepsoiltemp")):
            if o[key]:
                operations.add(operation)
        if config.active("microphysics"):
            operations.update(("pre_microphysics", "post_microphysics"))
        if config.driver_physics:
            operations.update(("allocate_forall_physics", "MPAS_to_physics",
                               "deallocate_forall_physics", "update_convection_step1"))
            for slot, stem in (("radiation_lw", "radiation_lw"),
                               ("radiation_sw", "radiation_sw"),
                               ("surface_layer", "sfclayer"),
                               ("pbl", "pbl"), ("gwdo", "gwdo"),
                               ("convection", "convection")):
                if config.active(slot) and (slot != "pbl" or config.active("surface_layer")):
                    operations.update(("allocate_" + stem, "deallocate_" + stem))
            if o["config_bucket_update"] != "none" and o["config_bucket_radt"] > 0:
                operations.add("update_radiation_diagnostics")
            if sunshine_v842.wanted(config):
                operations.add("scale_surface_sunshine")
            if config.active("radiation_lw") or config.active("radiation_sw"):
                operations.add("deallocate_cloudiness")
                if config.active("cloudiness"):
                    operations.add("allocate_cloudiness")
                if o["config_o3climatology"] and (
                        config.selectors["radiation_lw"] == "rrtmg_lw" or
                        config.selectors["radiation_sw"] == "rrtmg_sw"):
                    operations.add("o3climatology_from_MPAS")
            if config.active("land_surface"):
                operations.add("atmphys_sfc_diagnostics")
                if config.correct("RP6"):
                    operations.update(SURFACE_PRECIPITATION_WINDOW)
                if config.active("seaice"):
                    operations.update(("allocate_seaice", "deallocate_seaice"))
                if config.selectors["land_surface"] == "sf_noah":
                    operations.update(("allocate_lsm", "deallocate_lsm"))
            if config.active("convection"):
                operations.add("update_convection_step2")
        if config.active("ngw") and not config.native_embedded("ngw"):
            operations.add("snapshot_gwdo_tendencies")
        return tuple(sorted(op for op in operations if op not in self.external
                            and _NATIVE_GLUE.get(op, op) not in self.native.abi["entries"]))

    def preflight(self, config: DriverConfig) -> None:
        """Reject absent closure before native mutation; mpas_atmphys_init.F:83-481."""
        missing = self.missing_operations(config)
        if missing:
            raise RuntimeError(f"native physics glue is not bound: {', '.join(missing)}")

    def configure(self, config: DriverConfig) -> None:
        """Resolved Registry configs; mpas_atmphys_control.F:92-332; mpas_atmphys_init.F:83-481."""
        self._execution_options = dict(config.execution_options)
        for name, value in self._execution_options.items():
            self.native.config(name, value)

    def invoke(self, operation: str, call: SlotCall) -> Any:
        """Invoke native entry with exact ABI names; mpas_atmphys_driver.F:209-384."""
        if operation in self.external:
            return self.external[operation](call)
        if getattr(self, 'resident_operations', None) is not None and operation != 'atmphys_finalize':
            raise RuntimeError(f'resident physics has no GPU operation: {operation}')
        entry = _NATIVE_GLUE.get(operation, operation)
        if entry not in self.native.abi["entries"]:
            raise RuntimeError(f"native physics glue is not bound: {operation}")
        arguments = dict(self.arguments(entry, call))
        expected = set(self.native.abi["entries"][entry]["arguments"])
        if set(arguments) != expected:
            raise ValueError(f"native {entry} argument names differ: expected {sorted(expected)}")
        # MPAS mpas_atmphys_driver_gwdo.F:735-829: the native parent owns NGW
        # unless mixed backend dispatch masks this call's actual config pool.
        original = self._execution_options.get("config_ngw_scheme",
                                                call.options.get("config_ngw_scheme", False))
        masked = entry == "driver_gwdo" and call.options.get("config_ngw_scheme", False) != original
        if masked:
            self.native.config("config_ngw_scheme", call.options["config_ngw_scheme"])
        try:
            self.native.call(entry, **arguments)
            return self.after_call(entry, call)
        finally:
            if masked:
                self.native.config("config_ngw_scheme", original)

    def register_slots(self, registry: SlotRegistry, config: DriverConfig) -> None:
        """Register selected native drivers; mpas_atmphys_driver.F:209-365."""
        rows = load_table()["mpasphys_v842"]["slots"]
        for slot, scheme in config.selectors.items():
            if not config.active(slot) or config.backends[slot] != Backend.NATIVE_CPU:
                continue
            if config.native_embedded(slot):
                continue
            entry = rows[slot]["native_entries"][scheme]
            if entry not in self.native.abi["entries"]:
                raise RuntimeError(f"native ABI has no slot entry: {entry}")
            registry.register(slot, scheme, Backend.NATIVE_CPU,
                              lambda call, entry=entry: self.invoke(entry, call))

    def restart_state(self) -> Mapping[str, Any]:
        """Provider owns all persistent pools; mpas_atmphys_vars.F:24-953."""
        return self.save_fields()

    def restore_restart_state(self, payload: Mapping[str, Any]) -> None:
        """Provider restores transactionally; mpas_atmphys_init.F:174-396."""
        self.restore_fields(payload)


class PhysicsDriver:
    """One step's driver calls; mpas_atmphys_driver.F:111-384.

    Native assembles tendencies once before the RK/substep loops
    (mpas_atm_time_integration.F:2140-2176), then uses the held arrays in each
    stage. Microphysics follows transport.
    """

    # Bind ordered driver orchestration; mpas_atmphys_driver.F:111-384.
    def __init__(self, config: DriverConfig, manager: PhysicsManager,
                 registry: SlotRegistry, hooks: DriverHooks):
        if config != manager.config:
            raise ValueError("physics driver and manager configurations differ")
        registry.require(config)
        preflight = getattr(hooks, "preflight", None)
        if preflight is not None:
            preflight(config)
        self.config, self.manager, self.registry, self.hooks = config, manager, registry, hooks
        self.calls: list[dict[str, Any]] = []
        self._pending: tuple[int, float, StepFlags, Any] | None = None
        self._initialized = False
        self._tendencies_ready = False
        self._tendencies = None

    def _call(self, operation: str, step: int, time: float, flags: StepFlags,
              pools: Any, *, slot: str | None = None) -> Any:
        """Scheme glue invocation; mpas_atmphys_driver.F:209-365."""
        c = self.config
        options = dict(c.execution_options)
        if slot == "gwdo" and c.active("ngw") and not c.native_embedded("ngw"):
            options["config_ngw_scheme"] = False
        if slot == "oml":
            # rainncv is one dynamics step's; this slot's own dt is the boundary-layer interval
            options["dynamics_dt"] = float(self.manager.dt)
        service = next((name for name, row in load_table()["mpasphys_v842"].get("services", {}).items()
                        if slot is None and operation in row["operations"]), None)
        glue_backend = c.service_backends.get(service, Backend.NATIVE_CPU)
        if slot is None and operation in getattr(self.hooks, 'resident_operations', ()):
            glue_backend = Backend.HEX_CUDA
        call = SlotCall(operation if slot is None else slot,
                        "driver" if slot is None else c.selectors[slot],
                        glue_backend if slot is None else c.backends[slot],
                        step, time, float(self.manager.scheme_dt.get(slot, self.manager.dt)),
                        flags, pools, MappingProxyType(options), c.corrections, getattr(c, "mmm", None))
        self.calls.append({"operation": operation, "slot": call.slot,
                           "backend": str(call.backend), "itimestep": step,
                           "time_seconds": time, "flags": asdict(call.flags)})
        return self.hooks.invoke(operation, call) if slot is None else self.registry.run(call)

    def initialize(self, pools: Any) -> None:
        """Framework init glue; mpas_atmphys_init.F:83-481."""
        if self._initialized:
            raise RuntimeError("MPAS physics driver already initialized")
        if self.config.moist_physics:
            configure = getattr(self.hooks, "configure", None)
            if configure is not None:
                configure(self.config)
            # mpas_atm_core.F:589-596: native globals and input pools precede
            # scheme initialization. Packages are set before field allocation
            # by the framework adapter, using execution_options.
            for operation in ("physics_tables_init", "physics_registry_init",
                              "physics_run_init", "physics_init"):
                self._call(operation, 0, 0.0, StepFlags(), pools)
        self._initialized = True

    def begin_step(self, *, itimestep: int, time_seconds: float, pools: Any) -> StepFlags:
        """Pre-dynamics driver; mpas_atm_core.F:1036-1040; mpas_atmphys_driver.F:111-384."""
        if not self._initialized or self._pending is not None or itimestep < 1:
            raise RuntimeError("physics step requires initialization and no pending step")
        c = self.config
        flags = self.manager.advance(time_seconds) if c.moist_physics else StepFlags()
        self.calls = []
        self._pending = itimestep, time_seconds, flags, pools
        self._tendencies_ready = False
        self._tendencies = None
        if not c.moist_physics:
            return flags
        # Named glue in driver order; mpas_atmphys_driver.F:209-384.
        def glue(op):
            self._call(op, itimestep, time_seconds, flags, pools)
        # Named slot in driver order; mpas_atmphys_driver.F:209-384.
        def run(slot):
            self._call(slot, itimestep, time_seconds, flags, pools, slot=slot)
        glue("physics_timetracker_state")
        # Manager boundary updates precede all physics preparation.
        if flags.greeness:
            glue("physics_update_surface")
        if flags.surface:
            glue("physics_update_sst")
        if c.options["config_sstdiurn_update"]:
            glue("physics_update_sstskin")
        if c.options["config_deepsoiltemp_update"]:
            glue("physics_update_deepsoiltemp")
        if c.options["config_o3climatology"] and (
                flags.radiation_lw and c.selectors["radiation_lw"] == "rrtmg_lw"
                or flags.radiation_sw and c.selectors["radiation_sw"] == "rrtmg_sw"):
            glue("o3climatology_from_MPAS")
        if not c.driver_physics:
            return flags
        glue("allocate_forall_physics")
        glue("MPAS_to_physics")
        if flags.radiation_lw or flags.radiation_sw:
            if c.active("cloudiness"):
                glue("allocate_cloudiness")
                run("cloudiness")
        if flags.radiation_sw:
            glue("allocate_radiation_sw")
            run("radiation_sw")
        if flags.radiation_lw:
            glue("allocate_radiation_lw")
            run("radiation_lw")
        # RP13, SW3 (correct mode): the surface shortwave follows the sun between radiation calls.
        if sunshine_v842.wanted(c):
            glue("scale_surface_sunshine")
        if c.options["config_bucket_update"] != "none" and c.options["config_bucket_radt"] > 0:
            glue("update_radiation_diagnostics")
        if c.active("radiation_sw") or c.active("radiation_lw"):
            glue("deallocate_cloudiness")
        for slot in ("radiation_sw", "radiation_lw"):
            if c.active(slot):
                glue("deallocate_" + slot)
        # RP6: pbl_due is False only in correct mode, between the calls config_pbl_interval sets.
        due = self.manager.pbl_due
        # RP6 (correct mode with config_pbl_interval): every step's precipitation is added to the window the
        # land-surface and sea-ice schemes receive at their next call (native: physics_driver, l_precip_bl).
        window = c.correct("RP6") and c.active("land_surface")
        if window:
            glue("accumulate_surface_precipitation")
        if c.active("surface_layer") and due:
            glue("allocate_sfclayer")
            run("surface_layer")
            glue("deallocate_sfclayer")
        if c.active("oml") and due:
            run("oml")
        if c.active("land_surface") and due:
            if window:
                glue("open_surface_precipitation_window")
            if c.selectors["land_surface"] == "sf_noah":
                glue("allocate_lsm")
            run("land_surface")
            if c.selectors["land_surface"] == "sf_noah":
                glue("deallocate_lsm")
            if c.active("seaice"):
                glue("allocate_seaice")
                run("seaice")
                glue("deallocate_seaice")
            if window:
                glue("close_surface_precipitation_window")
            glue("atmphys_sfc_diagnostics")
        if getattr(c, 'tc_surface', None) and c.active("surface_layer") and due:
            glue("tc_surface_spray")
        if c.active("pbl") and c.active("surface_layer") and due:
            glue("allocate_pbl")
            run("pbl")
            glue("deallocate_pbl")
        # GWDO adds to the PBL tendencies (mpas_atmphys_driver_gwdo.F:540-547), so it follows the PBL.
        if c.active("gwdo") and due:
            glue("allocate_gwdo")
            separate_ngw = c.active("ngw") and not c.native_embedded("ngw")
            if separate_ngw:
                glue("snapshot_gwdo_tendencies")
            run("gwdo")
            if separate_ngw:
                run("ngw")
            glue("deallocate_gwdo")
        glue("update_convection_step1")
        if flags.convection:
            glue("allocate_convection")
            run("convection")
            glue("deallocate_convection")
        if c.active("convection"):
            glue("update_convection_step2")
        glue("deallocate_forall_physics")
        return flags

    def physics_get_tend(self, *, rk_step: int, dynamics_substep: int, pools: Any) -> Any:
        """Held sources; mpas_atm_time_integration.F:2140-2176; mpas_atmphys_todynamics.F:98-498."""
        if self._pending is None or rk_step not in (1, 2, 3) or dynamics_substep < 1:
            raise RuntimeError("physics tendency requested outside an active RK stage")
        # DO_PHYSICS calls this even for suite none/config_moist_physics=false;
        # (the time-integration lines cited in the docstring above). Its zero sources also make
        # the final dynamics heating available to native restart output.
        if self._tendencies_ready:
            if self._tendencies is _RELEASED_TENDENCIES:
                raise RuntimeError("physics sources were already handed to the runtime and released this step")
            return self._tendencies
        if (rk_step, dynamics_substep) != (1, 1):
            raise RuntimeError("native physics sources must be assembled before the first RK stage")
        step, time, flags, _ = self._pending
        self._tendencies = self._call("physics_get_tend", step, time, flags,
                                     {"pools": pools, "rk_step": rk_step,
                                      "dynamics_substep": dynamics_substep})
        self._tendencies_ready = True
        return self._tendencies

    def release_held_tendencies(self):
        """Hand ownership to ResidentNativeCoupling after its once-per-step assembly.

        The coupling retains sources through their last use. Keeping this second
        reference prevents release_dynamics_sources from recycling the mass,
        momentum and theta arrays during scalar transport and microphysics.
        Standalone callers retain the held-source contract until they hand off.
        """
        if self._tendencies_ready:
            self._tendencies = _RELEASED_TENDENCIES

    def finish_step(self, *, pools: Any) -> Any:
        """Post-transport microphysics; mpas_atm_time_integration.F:2770-2816."""
        if self._pending is None:
            raise RuntimeError("no physics step awaits post-transport microphysics")
        step, time, flags, _ = self._pending
        result = None
        if self.config.moist_physics:
            self._call("post_transport_prepare", step, time, flags, pools)
            if self.config.active("microphysics"):
                self._call("pre_microphysics", step, time, flags, pools)
                result = self._call("microphysics", step, time, flags, pools, slot="microphysics")
                self._call("post_microphysics", step, time, flags, pools)
        self._pending = None
        return result

    def restart_state(self) -> dict[str, Any]:
        """Persistent driver pools and alarm phase; mpas_atmphys_vars.F:24-953."""
        if self._pending is not None:
            raise RuntimeError("physics restart requires a completed timestep")
        return {"schema": SCHEMA, "manager": self.manager.restart_state(),
                "fields": dict(self.hooks.restart_state()), "initialized": self._initialized}

    def restore_restart_state(self, payload: Mapping[str, Any]) -> None:
        """Restore persistent physics pools; mpas_atmphys_init.F:174-396."""
        if self._pending is not None or payload.get("schema") != SCHEMA:
            raise ValueError("invalid physics restart boundary or schema")
        # Validate alarm payload in a private manager before touching live pools.
        old = self.manager.restart_state()
        self.manager.restore_restart_state(payload["manager"])
        try:
            self.hooks.restore_restart_state(payload["fields"])
        except BaseException:
            self.manager.restore_restart_state(old)
            raise
        self._initialized = bool(payload["initialized"])

    def finalize(self, pools: Any) -> None:
        """Native cleanup entry; mpas_atmphys_finalize.F:37-67."""
        if not self._initialized or self._pending is not None:
            raise RuntimeError("physics finalize requires a completed initialized run")
        if self.config.moist_physics:
            self._call("atmphys_finalize", 0, 0.0, StepFlags(), pools)
        self._initialized = False

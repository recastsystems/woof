"""Correct-mode fixes of defects in the pinned RRFS fork schemes (``physics.mode = 'correct'``, the default).

Each row is one defect that hex copies faithfully from the pinned fork source in exact mode, confirmed against
the upstream fix named in ``upstream``.  Exact mode never reads this table: the exact CUDA sources stay the pinned
transcription byte for byte, so exact mode is still bit for bit with native.

A row is applied when correct mode runs its slot with that scheme on hex-cuda and the slot implementation declares
the id (the suite table's ``cuda_entries[...]["corrections"]``).  The scheme module carries the source change
(``tempo_v303.corrected_sources``, ``tempo_v325.corrected_column``, ``bl_mynnedmf_*.module_cuda``).  A row whose
slot runs the native-cpu fork library is a named gap (the pinned Fortran carries no correction), printed at
start-up and in the receipt.  ``physics.correct_skip`` takes these ids like the v8.4.2 ones.

Scheme versions.  Correct mode's defaults are the latest upstream releases (TEMPO v3.2.5; on the 44c0849 pin set
MYNN-EDMF v6.1.1 and MYNN-SFC v6.1.0), and a release already carries every upstream fix older than its tag.  A
row's ``carried_by`` names the version modules whose own text has the fix: when the slot runs one of them the row
is neither applied nor a gap (``carried`` lists it for the receipt).  So a text pair is applied only where the
defect is still in the running source: the pinned schemes (TEMPO v3.0.3, MYNN-EDMF c6d08709 / c942418, MYNN-SFC
v6.0.0), which correct mode runs on the older pin set and wherever a run names the pins, and TEMPO v3.2.5 for
TP4 and TP5, whose upstream fixes are later than the tag.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping

from ..ice_size_v842 import ROWS
from ..driver_v842 import CORRECTIONS_V842

#: Owner of every row: the hex RRFS fork route (this table and the scheme modules that carry the changes).
OWNER = "hex RRFS fork corrections (woof.hex.mpasphys.rrfs.fork_corrections)"



def _shared(finding: str, schemes: tuple[str, ...], what: str, *, slot: str = "pbl", **conditions) -> Mapping[str, Any]:
    """A v8.4.2 finding on a scheme the fork's suites run from the v8.4.2 module itself: same id, same source change.

    ``needs`` (slot -> schemes), ``options`` (name -> value) and ``modules`` (the table modules that carry the change)
    are the cases the finding acts in."""
    return {"slot": slot, "schemes": schemes, "carried_by": (),
            "upstream": "the v8.4.2 route's own correction of the same module (driver_v842.CORRECTIONS_V842)",
            "what": what, "breakage": CORRECTIONS_V842[finding]["breakage"], **conditions}


#: MPAS-A's own YSU and MYNN, which rrfs_mesoscale_reference and rrfs_convection_permitting run.  THE BREAKAGE THIS
#: PREVENTS: both suites ran them without one of the corrections mesoscale_reference and convection_permitting have.
_SHARED_PBL = {
    # MYNN-EDMF, the fork's own scheme, takes the flux the same way (flt = hfx / (rhosfc * cpm)); RUC divides its own.
    "PB1": _shared("PB1", ("bl_ysu", "bl_mynn", "bl_mynnedmf"),
                   "the column over Noah and Noah-MP land gets the whole surface heat flux",
                   needs={"land_surface": ("sf_noah", "sf_noahmp")}),
    "PB2": _shared("PB2", ("bl_ysu", "bl_mynn"), "the water rates are per unit of the dry air the dynamics multiplies"),
    "PB3": _shared("PB3", ("bl_mynn",), "a downward surface vapour flux (dew, frost) stays"),
    "PB4": _shared("PB4", ("bl_mynn",), "the column gets the surface flux with the density the driver divided it by"),
    "PB5": _shared("PB5", ("bl_mynn",), "the cloud water and ice the moisture repair fills in heat their layer once"),
    "PB6": _shared("PB6", ("bl_mynn",), "the heat solve asks for the change of temperature, and the heat of friction arrives whole"),
    "PB7": _shared("PB7", ("bl_mynn",), "a plume's cloud weighs what its latent heat makes of its potential temperature"),
    "RP1": _shared("RP1", ("bl_mynn",), "cloud water, ice and snow go back to mixing ratio by the exact inverse"),
    "RP7": _shared("RP7", ("bl_mynn",), "the lowest layer's pressure thickness cannot be zero"),
    "RP8": _shared("RP8", ("bl_mynn",), "the BouLac downward length has the upstream sign",
                   options={"config_mynn_mixlength": 1}),
}

_THOMPSON = ("thompson_v842", "thompson_aero_v842", "rrfs.thompson")
_WSM6 = ("wsm6_v842", "rrfs.wsm6")
#: MPAS-A's own microphysics, which both tables run: the 44c0849 table from the v8.4.2 modules, the older one through
#: rrfs.thompson and rrfs.wsm6, which call them.  THE BREAKAGE THIS PREVENTS: a namelist that names Kessler, Thompson or
#: WSM6 ran the scheme without one of the corrections the MPAS suites have.
_SHARED_MICROPHYSICS = {
    "KS1": _shared("KS1", ("mp_kessler",), "rain falls through layers of their own depth",
                   slot="microphysics", modules=("kessler_v842",)),
    "WB1": _shared("WB1", ("mp_thompson", "mp_thompson_aerosols"), "cloud water that reaches the ground is counted",
                   slot="microphysics", modules=_THOMPSON),
    "WB3": _shared("WB3", ("mp_kessler", "mp_thompson", "mp_thompson_aerosols", "mp_wsm6"),
                   "precipitable water takes the dry density once",
                   slot="microphysics", modules=("kessler_v842", *_WSM6, *_THOMPSON)),
    "WB5": _shared("WB5", ("mp_wsm6",), "the part of a falling cell below the ground is booked with the remap's profile",
                   slot="microphysics", modules=_WSM6),
    "WB13": _shared("WB13", ("mp_wsm6",), "what falls from the layers under the lid is found again below",
                    slot="microphysics", modules=_WSM6),
    "WB8": _shared("WB8", ("mp_thompson", "mp_thompson_aerosols"), "a limited collection is cut in all its parts",
                   slot="microphysics", modules=_THOMPSON),
    "WB9": _shared("WB9", ("mp_thompson", "mp_thompson_aerosols"), "freezing the last of a cloud takes no crystals away",
                   slot="microphysics", modules=_THOMPSON),
    "WB10": _shared("WB10", ("mp_thompson", "mp_thompson_aerosols"), "rain falls through the air the layer holds",
                    slot="microphysics", modules=_THOMPSON),
    "WB11": _shared("WB11", ("mp_thompson", "mp_thompson_aerosols"), "graupel is limited before the rain it melts into",
                    slot="microphysics", modules=_THOMPSON),
    "WB12": _shared("WB12", ("mp_thompson", "mp_thompson_aerosols"), "rain and snow collect each other at the step's own snow moment",
                    slot="microphysics", modules=_THOMPSON),
    "WB14": _shared("WB14", ("mp_thompson", "mp_thompson_aerosols"), "the vapour term of the melting balance is a density",
                    slot="microphysics", modules=_THOMPSON),
    "WB15": _shared("WB15", ("mp_thompson", "mp_thompson_aerosols"), "a layer hands down no more cloud water than it holds",
                    slot="microphysics", modules=_THOMPSON),
}

#: MPAS-A's own land, surface layer and sea ice under the fork's suites.  THE BREAKAGE THIS PREVENTS:
#: rrfs_mesoscale_reference and rrfs_convection_permitting ran Noah and MYNN's surface layer without the corrections
#: mesoscale_reference and convection_permitting have, and every fork suite, hrrrv5 among them, gave part ice the mean skin
#: temperature of ice and water. RP3 is carried by the sea-ice slot and by the surface layers ``needs`` names
#: (part_ice_skin); MYJ's surface layer has no such call.
_SHARED_SURFACE = {
    "RP3": _shared("RP3", ("sf_noah", "sf_ruc"), "ice that covers part of a cell keeps its own skin temperature",
                   slot="seaice", options={"config_frac_seaice": True},
                   needs={"surface_layer": ("sf_mynn", "sf_mynnsfclay", "sf_monin_obukhov", "sf_monin_obukhov_rev")}),
    "RP10": _shared("RP10", ("sf_noah",), "a city cell is a town and not one slab", slot="land_surface"),
    "RP11": _shared("RP11", ("sf_mynn",), "the limit on z/L in stable air of NOAA's GFS", slot="surface_layer"),
    "RP12": _shared("RP12", ("sf_noah",), "the surface of a snow cover holds heat", slot="land_surface"),
    "SD1": _shared("SD1", ("sf_noah",), "the pack on land ice keeps the density its own snow and the new give", slot="land_surface"),
    "SD2": _shared("SD2", ("sf_noah",), "the pack on sea ice keeps the density its own snow and the new give", slot="seaice"),
}

FORK_CORRECTIONS: Mapping[str, Mapping[str, Any]] = MappingProxyType({
    **_SHARED_PBL,
    **_SHARED_MICROPHYSICS,
    **_SHARED_SURFACE,
    "MY1": {
        "slot": "pbl", "schemes": ("bl_mynnedmf",),
        "carried_by": ("rrfs.bl_mynnedmf_v611",),
        "upstream": "NCAR/MYNN-EDMF f3c9d9e (2026-11-04, 'bugfix for allowing negative moisture surface fluxes')",
        "what": "the surface vapour-flux limiter keeps downward fluxes (dew and frost), bounded so the lowest level "
                "keeps 10 % of its vapour: max(qvflux, min(1e-8 - 0.9 sqv, 0) / (dtz rhosfc / rho))",
        "breakage": "min(0.9 sqv - 1e-8, 0) / dtz is 0 whenever sqv > 1.1e-8 kg/kg, so max(qvflux, 0) deletes every "
                    "downward surface moisture flux: dew and frost never take vapour out of the air"},
    "MY2": {
        "slot": "pbl", "schemes": ("bl_mynnedmf",),
        "carried_by": ("rrfs.bl_mynnedmf_v611",),
        "upstream": "NCAR/MYNN-EDMF eb5029c (2026-11-04, 'bug fix of rhosfc')",
        "what": "the surface air density is psfc / (R_d T (1 + 0.608 qv)), the virtual temperature",
        "breakage": "rhosfc = psfc / (R_d (T + 0.608 qv)) adds 0.608 qv kelvin instead of scaling T, so the surface "
                    "density that multiplies every surface flux into the lowest level is about 0.608 qv too high "
                    "(1 % at 16 g/kg)"},
    "MY3": {
        "slot": "pbl", "schemes": ("bl_mynnedmf",),
        "carried_by": ("rrfs.bl_mynnedmf_v611",),
        "upstream": "NCAR/MYNN-EDMF e447691 (in v6.1.0: the theta tendency of the ice branch from the mixed condensate)",
        "what": "with ice on, dth = (thl + xlvcp/exner sqc2 + xlscp/exner sqi2 - th) / delt: the cloud water and ice "
                "after mixing, as the liquid-only branch and the condensate tendencies dqc and dqi use; and the heat of "
                "the cloud water and ice that moisture_check fills in enters theta once, through sqc2 and sqi2",
        "breakage": "the ice branch took sqc and sqi from before mixing, so the latent heat of the condensate the "
                    "scheme itself mixes and condenses never reached theta while its water did: the heat and water "
                    "tendencies of one step disagree wherever the boundary layer holds cloud"},
    "MY4": {
        "slot": "pbl", "schemes": ("bl_mynnedmf",),
        "carried_by": ("rrfs.bl_mynnedmf_v611",),
        "upstream": "NCAR/MYNN-EDMF 87af8c6 (the unified driver: condensate converted back with 1/(1 - sqv))",
        "what": "the driver returns the mixed cloud water, ice and snow to mixing ratios as sq / (1 - sqv), the "
                "inverse of its own sq = q / (1 + qv)",
        "breakage": "sq (1 + sqv) is not that inverse (1 + qv = 1 / (1 - sqv)), so every PBL call returned each "
                    "condensate about sqv^2 short: 1.25e-4 of a column's cloud water a call, up to 3.0e-4 in a "
                    "cell, about 1.8 per cent over 59 steps for a cell that keeps its cloud (model audit D19)"},
    "MY5": {
        "slot": "pbl", "schemes": ("bl_mynnedmf",),
        "carried_by": ("rrfs.bl_mynnedmf_v611",),
        "upstream": "NCAR/MYNN-EDMF 27da0f0 (in v6.1.0: PBL-height search start and the surface potential temperature)",
        "what": "th_sfc = ts / exnerg (the surface Exner function), and the second PBL-height search starts at max(kthv + 1, kts + 1), the level above the minimum virtual temperature",
        "breakage": "the second search ran from kts + 1 whatever kthv was (its k = kthv + 1 was overwritten by the loop head), and th_sfc used the lowest level's Exner function. Small and local on the 5 March 2022 12 km start: at the first call the PBL height changes in 2 of 13,808 columns (at most 60 m); the 25 columns under 30 m are under 30 m with and without it"},
    "MY6": {
        "slot": "pbl", "schemes": ("bl_mynnedmf",),
        "carried_by": (),
        "upstream": "none: MYNN-EDMF v6.1.1 has it (module_bl_mynnedmf_driver.F90:1256-1259)",
        "what": "the water rates the driver returns are the scheme's change of water over the layer's dry air, which "
                "the dynamics multiplies them by (pbl_budget_v842)",
        "breakage": "q = s / (1 - s) after mixing counts the moist mass twice, so the column gains 1 + qv times the water "
                    "that crossed the ground: 1.4 % more than the surface evaporated on 1,600 warm-season columns"},
    "MY7": {
        "slot": "pbl", "schemes": ("bl_mynnedmf",),
        "carried_by": (),
        "upstream": "NCAR/MYNN-EDMF 552f748 (19 Nov 2026)",
        "what": "a plume's condensation solves for its temperature, T = exner theta_l + (Lv/cp) qc; a downdraft's too "
                "(config_mynn_edmf_dd)",
        "breakage": "the latent heat was divided by the Exner function, so a condensing plume came out too warm with too "
                    "little cloud water: 3.8 for 4.1 g/kg at 700 hPa; in real storm-day columns plume cloud water 19 to 21 % "
                    "low and plume tops 40 to 70 m low"},
    "MY8": {
        "slot": "pbl", "schemes": ("bl_mynnedmf",),
        "carried_by": (),
        "modules": ("rrfs.bl_mynnedmf_c6d08709",),            # the older pin (c942418) has no such limit
        "upstream": "NCAR/MYNN-EDMF b7d8490 (20 Nov 2026)",
        "what": "the water-friendly aerosol keeps over the sea the upper limit it has over land",
        "breakage": "over the sea its number was cut to 6e8 per kg in the lowest 100 m at every step and what is cut is lost: "
                    "29 % of the lowest km gone in the first hour of a 3 km Florida forecast, against 8 % over land"},
    "MY9": {
        "slot": "pbl", "schemes": ("bl_mynnedmf",),
        "carried_by": (),
        "upstream": "none: MYNN-EDMF v6.1.1 and NCAR's main (module_bl_mynnedmf.F90:910-911 and mynn_tendencies)",
        "what": "the heat solve asks for the change of temperature, and the heat of friction arrives whole: cut above 100 hPa only, "
                "and divided by the Exner function where it is added to potential temperature",
        "breakage": "1 + a small mixing number was rounded one way in 32 bits, which warms a column by 1.8 to 2.0 W m-2 in the first "
                    "half hour and by up to 0.45 after it, and a fifth of the heat of friction (1.2 to 1.9 W m-2) was lost"},
    "LB1": {
        "slot": "land_surface", "schemes": ("sf_noah",),
        "carried_by": (),
        "upstream": "none: the fork's Noah is MPAS-A v8.4.2's, and WRF's has the same line (module_sf_noahlsm.F, SNOPAC, T12A)",
        "what": "the heat of rain and snowfall leaves T12A, whose factor RR holds it already, and FLX1 is formed from the new "
                "surface temperature before the melt and the residual read it (noah_ground)",
        "breakage": "rain and snowfall give a snow surface their heat twice: 6 mm/h of rain in air 1.65 C warmer than the snow "
                    "warms it by 11.6 W/m2 too much, about 0.12 mm of melt an hour"},
    "LB2": {
        "slot": "seaice", "schemes": ("sf_noah",),
        "carried_by": (),
        "upstream": "none: the fork's sea-ice column is MPAS-A v8.4.2's (module_sf_noah_seaice.F, SNOPAC, T12A)",
        "what": "LB1's change in the sea-ice column (seaice_v842)",
        "breakage": "rain and snowfall give the surface of sea ice their heat twice, as on Noah's snow (LB1)"},
    "UG1": {
        "slot": "gwdo", "schemes": ("bl_ugwp_gwdo",),
        "carried_by": (),
        "upstream": "none: bl_ugwp.F:626-633 of the fork, of MPAS-A v8.4.2 and of WRF's drag_suite divide the small-scale "
                    "drag by 1 + vtemp2*dt with the step of the model; HRRR tuned it at its 20 s step",
        "what": "the divisor holds 20 s at every time step; a 20 s step gives the same words as before "
                "(woof.hex.mpasphys.ugwp_oro_v842)",
        "breakage": "on calm nights the wind over hills depends on the time step: the drag is 37 % larger at a 12 s step than "
                    "at 20 s, 7 % larger at 18 s and 14 % smaller at 25 s (35,874 columns of a 3 km night)"},
    "SF1": {
        "slot": "surface_layer", "schemes": ("sf_mynnsfclay",),
        "carried_by": ("rrfs.sf_mynnsfc_v610",),
        "upstream": "NCAR/MYNN-SFC f0c1839 (2026-10-29, 'fix the cold start condition check')",
        "what": "the step-1 cold-start reset (pblh from ust, hfx, qfx and mol to zero) runs only on a cold start: "
                "itimestep == 1 and not (restart or DA cycling)",
        "breakage": "(.not. restart .or. .not. cycling) is true unless both are set, so a restart or a DA-cycled "
                    "start wipes the surface heat and moisture fluxes, the Obukhov scale and the PBL height it was "
                    "handed at its first step"},
    "SF2": {
        "slot": "surface_layer", "schemes": ("sf_mynnsfclay",),
        "options": {"config_frac_seaice": True},
        "carried_by": (),
        "upstream": "none: MYNN-SFC v6.0.0 and v6.1.0 (a038a9e) and the RRFS fork have the same lines (module_sf_mynnsfc_driver.F90, "
                    "the ice test; mpas_atmphys_driver_sfclayer.F, the second call, whose xice stays)",
        "what": "the open water of a cell that ice covers in part gets the water routine's exchange (part_ice_skin.open_water)",
        "breakage": "the driver takes the ice routine wherever 0.02 <= xice < 1, in the call for the cell's open water too, so the "
                    "ice routine's answer replaces the water's: at -15 C over water at -1.8 C the heat flux is 5 per cent and "
                    "the vapour flux 7 per cent too high, and the latent heat is the vapour flux times 350,000 J/kg, a seventh"},
    "TP1": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": ("rrfs.tempo_v325",),
        "upstream": "NCAR/TEMPO 881614f (TEMPO v3.0.5: RETURN -> CYCLE in cloud_condensation)",
        "what": "cloud condensation skips an exactly saturated level (|ssatw| < eps) and goes on up the column",
        "breakage": "the first exactly saturated level RETURNs from cloud_condensation, so no level above it "
                    "condenses or evaporates cloud water in that substep"},
    "TP2": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": ("rrfs.tempo_v325",),
        "upstream": "NCAR/TEMPO 92aafb9 (#42, 'Bugfixes for graupel density prefactor')",
        "what": "graupel volume from rain-ice collection is meters3_to_liters * prg_rci / rho_i, as every other "
                "graupel volume source",
        "breakage": "pbg_rci lacks the meters3_to_liters factor, so graupel made by rain-ice collection gets a "
                    "thousandth of its volume (its density pinned at the clamp)"},
    "TP4": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": (),
        "upstream": "NCAR/TEMPO 71588d1 (#62, 'Add additional depletion checks to tempo')",
        "what": "the cloud-water over-depletion limiter scales the riming graupel volume terms (pbg_scw, pbg_gcw) by "
                "the same ratio as their mass terms",
        "breakage": "the limiter cuts the riming mass (prg_scw, prg_gcw) and leaves its volume, so a cloud-limited "
                    "riming step adds graupel volume for mass it never adds (graupel density pulled down)"},
    "TP3": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": ("rrfs.tempo_v325",),
        "upstream": "NCAR/TEMPO 4b40a93 (#38, TEMPO v3.1.1, 'Bugfix for graupel and aerosol initialization')",
        "what": "the first-call initialisation (graupel number and volume from graupel mass, absent aerosols) runs "
                "in every column of the first call",
        "breakage": "first_call_main is a SAVE logical cleared after the first column, so only column 1 of each "
                    "rank gets graupel number and volume; every other column starts graupel at zero number and "
                    "volume"},
    "TP5": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": (),
        "upstream": "NCAR/TEMPO ace0eae (#59, 2026-11-13, 'Fix flipped snow moment calculation')",
        "what": "snow_moments takes the mass moment as the second moment when bm_s = 2 (TEMPO's value) and runs "
                "the temperature fit only for another bm_s, as upstream now does, with the rain-snow collection table "
                "built on the same moments (NCAR/TEMPO v3.3.0's qr_acr_qs_data_tempo_v3; woof keeps and checks it). "
                "Where that table cannot be had the run keeps the released moments and their table",
        "breakage": "the two branches are the wrong way round, so with bm_s = 2 every snow moment (number, the "
                    "fall, riming, deposition and reflectivity moments) is built on a fitted second moment "
                    "(smob / a)^(1 / b) in place of smob itself. With the moments right and the table left on the flipped "
                    "ones (hex before 0.8.0), rain and snow collected each other 14 per cent too fast "
                    "between 0 and -2.5 C and 9 per cent at -5 C, and made 24 and 14 per cent too much graupel"},
    "TP6": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": (),
        "upstream": "ufs-community/ccpp-physics Thompson module_mp_thompson.F90 (the lineage of TEMPO's activation): "
                    "activ_ncloud(temp(k), w1d(k)+rand3, nwfa(k), lsml) passes the land-sea mask; NCAR/TEMPO v3.2.5 "
                    "and main call activate_cloud_number(temp(k), w1d(k), nwfa(k)) with no land in cloud_condensation",
        "what": "droplet activation takes the cell's land mask (MPAS xland: 1 land, 2 water or sea ice), so TEMPO's own "
                "floor on the activated fraction applies: 0.15 of the aerosol number over water and sea ice, 0 over "
                "land (activate_cloud_number's lower_lim_nuc_frac)",
        "breakage": "with land absent lower_lim_nuc_frac stays 0 and the water floor never runs: where the resolved "
                    "vertical velocity sits at the activation table's floor (0.011 m/s, coarse cells) marine "
                    "stratocumulus activates about 21 droplets per cm3 from about 600 aerosol per cm3 and drizzles, a "
                    "false light-echo sheet over the oceans (18 h zoom-globe run of 19 Nov 2026: 29.7 per cent of the "
                    "cells off California at 5 dBZ or more at 18 h, 11.4 per cent with the floor)"},
    "TP7": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": (),
        "upstream": "none: NCAR/TEMPO v3.0.3 (9adf9ef), v3.2.5 (c62699f) and main (a62e2d6, 2026-11-18) all scale "
                    "one part of a collection in check_over_depletion; the woof engine carries the same fix",
        "what": "each depletion limiter scales every part of the collections it cuts, with their number and volume: "
                "the below-freezing rain-snow collection (prr_rcs, prs_rcs, prg_rcs) and the rain-ice collection "
                "(pri_rci, prr_rci, prg_rci) by one factor, and the rain-snow production by one factor in place of "
                "clipping each part to its own bound, so a collection moves water between species and creates none",
        "breakage": "the rain limiter shrank only the rain part of the rain-snow collection and the snow limiter only "
                    "the snow part, leaving the graupel (and snow) parts whole: one call created 36.8 kg m-2 of water "
                    "in a column of a T127 tempo_edmf run (gpuwm-global 0.5.0 gates, 26 Nov 2026), and that run "
                    "drained a land column for days; the rain-ice graupel gain kept both addends when either limiter "
                    "cut one"},
    "TP8": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": (),
        "upstream": "RRFS mpas_atmphys_interface.F microphysics_from_MPAS and "
                    "mpas_atmphys_driver_microphysics.F precip_to_MPAS",
        "what": "Integrate the post-microphysics vapour mixing ratio with dry air density and layer depth.",
        "breakage": "The driver divided dry density by one plus the vapour mixing ratio a second time, "
                    "underreporting precipitable water in moist columns."},
    "TP9": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": (),
        "upstream": "MPAS registry volg and TEMPO graupel_check_and_update meters3_to_liters",
        "what": "Convert graupel volume from m^3/kg to L/kg entering TEMPO, then back on return.",
        "breakage": "Passing a volume in m^3/kg directly to TEMPO clips the implied graupel density "
                    "to its upper limit. Storing L/kg in the model exaggerates volume a thousandfold."},
    "TP10": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": (),
        "upstream": "none: NCAR/TEMPO v3.0.3, v3.2.5 and main (a62e2d6) all leave it out; the woof engine carries the "
                    "same fix",
        "what": "at or above 0 C the cloud water that snow, graupel and hail collect gives its heat of fusion, as it "
                "does below 0 C",
        "breakage": "the collected water is counted as ice and its melting is charged in full, but its freezing never "
                    "gave heat: snow that collected 2.0 g/kg of cloud water at 3 C left the layer 0.7 K too cold in one "
                    "20 s call, just under the melting level where riming snow and cloud water meet"},
    "TP11": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": (),
        "upstream": "none: NCAR/TEMPO v3.2.5 and main (a62e2d6) join hail to graupel under `if (ngten(k) >= 0)`; "
                    "v3.0.3 has no hail split; the woof engine carries the same fix",
        "what": "the hail split from graupel at the start of a call comes back at its end with its particles as well as "
                "its mass",
        "breakage": "where the graupel number fell in the call, by a rounding error or by sublimation, the hail's "
                    "particles are dropped and its mass is left on the graupel particles that remain, so graupel grows "
                    "far too few and too large (its fall speed, reflectivity and largest hail with it)"},
    "TP12": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": (),
        "upstream": "none: NCAR/TEMPO v3.0.3, v3.2.5 and main (a62e2d6) limit rain, snow and graupel in that order at "
                    "every temperature; the woof engine carries the same fix",
        "what": "the depletion limits run giver before taker (below 0 C rain, snow, graupel; at 0 C and warmer graupel, "
                "rain, snow) and each cut takes the whole process with its particles and volume, so one pass leaves no "
                "species below zero and makes no water, whatever the mix and the time step",
        "breakage": "a limit counted a gain that a later limit took back: just above 0 C in dry air rain counted the "
                    "graupel it sweeps up and melts, graupel was cut afterwards, and rain ended below zero and was set "
                    "to zero, 0.35 g/kg of water made in one level by a 120 s step and 0.8 g/kg by a 300 s step, the "
                    "steps of coarse meshes (none at 20 s)"},
    "TP13": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": (),
        "upstream": "none: NCAR/TEMPO v3.0.3, v3.2.5 and main (a62e2d6) work the density out again from the step's new "
                    "temperature and vapour, as MPAS's Thompson does (hex's WB10)",
        "what": "the column works with the density of dry air the model keeps, from its first line to its last",
        "breakage": "rain, snow, graupel and ice fall by a density worked out again from the new temperature, so rain leaves "
                    "layers that condensation warms and enters layers that its evaporation cools: the layers give up 0.06 per "
                    "cent more water than the ground receives, in every step"},
    "TP14": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": ("rrfs.tempo_v303",),
        "upstream": "NCAR/TEMPO 71588d1 (#62) and #64, on main after v3.2.5; v3.0.3 has no such weighting",
        "what": "the weight that keeps frozen drops at their density takes mass over volume in kg/m3 (the graupel volume is "
                "in litres per kg)",
        "breakage": "the weight is a thousand times too small, so drops that freeze onto graupel bring their mass and no "
                    "volume: graupel turns denser at each such step"},
    "TP15": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": ("rrfs.tempo_v303",),
        "upstream": "none: NCAR/TEMPO v3.2.5 and main; v3.0.3 has it right (rho_g(idx_bg))",
        "what": "graupel that loses vapour or splinters gives up the volume that mass had, at its own density class",
        "breakage": "the volume leaves at 50 kg/m3 whatever the graupel weighs, so graupel in dry air turns to 632 kg/m3 in 20 "
                    "minutes where it should stay at 373, and the scheme calls more of it hail"},
    "TP16": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": (),
        "upstream": "NCAR/TEMPO cbd0ab4e9 (#74, 24 Nov 2026)",
        "what": "the vapour term of the melting balance of snow, graupel and hail is a density, kg/m3, as the heat term beside "
                "it is written for",
        "breakage": "the term is a mixing ratio, too large by one over the density of air (up to a third at 3 to 4 km), so ice "
                    "in dry air melts 4 per cent too slowly in storms, snow 8 per cent"},
    "TP17": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": (),
        "upstream": "none: every TEMPO release lets cloud water fall in one pass",
        "what": "a layer hands down no more cloud water in a step than it holds",
        "breakage": "at a 300 s step fog and low cloud in the thin lowest layers pass on more than they hold: 0.004 to 0.018 mm "
                    "of water from nothing in a step in a few columns of ten thousand; none at 120 s or less"},
    "TP18": {
        "slot": "microphysics", "schemes": ("mp_tempo",),
        "carried_by": (),
        "upstream": "none: every TEMPO release, and WRF's and MPAS's Thompson, melt with the heat of fusion of 0 C",
        "what": "snow, graupel, hail and cloud ice that melt take Ls - Lv(T) from the air, the heat freezing water gives back",
        "breakage": "above 0 C the heat of fusion grows by 0.6 per cent a degree, so melting cooled the air 3.6 per cent too little: "
                    "2.9 W m-2 on average in storm columns"},
    "NS1": {
        "slot": "microphysics", "schemes": ("mp_nssl2m",),
        "carried_by": (),
        "upstream": "none: WRF v4.6.1 to v4.8.0 and the RRFS fork share the text; the woof engine carries the same fix",
        "what": "rain frozen by collecting cloud ice sweeps with the rain's and the ice's diameters: the cross term is "
                "dab1lh D_rain D_ice, as in the number rate of the same collection",
        "breakage": "module_mp_nssl_2mom.F:15764-15767 writes xdia(mgs,lh,3), the graupel's diameter, in the mass rate's "
                    "cross term, so rain freezes 2 to 3 times too fast wherever graupel shares the cell and more slowly "
                    "where there is none"},
    "NS2": {
        "slot": "microphysics", "schemes": ("mp_nssl2m",),
        "carried_by": (),
        "upstream": "none: WRF v4.6.1 to v4.8.0 and the RRFS fork share the text; the woof engine carries the same fix",
        "what": "the one-moment rain-ice rate runs for one-moment rain only (ipconc < 3)",
        "breakage": "the ELSE marked 'single-moment rain' (:15837) belongs to the test above it, iacr >= 1 and eri > 0 "
                    "and T <= 270.15 K, so two-moment rain between 270.15 K and freezing, where the scheme means no "
                    "freezing by ice contact, takes the one-moment rate"},
    "NS3": {
        "slot": "microphysics", "schemes": ("mp_nssl2m",),
        "carried_by": (),
        "upstream": "none: WRF v4.6.1 to v4.8.0 and the RRFS fork share the text; the woof engine carries the same fix",
        "what": "the density of rain frozen onto graupel is clamped to its bounds (rimc3 to rimc4) from its own value",
        "breakage": "the clamp (:15492) reads rimdn, the density of frozen cloud drops, so the rain's rime density "
                    "computed on the line above is dropped"},
    "GL1": {
        "slot": "convection", "schemes": ("cu_grell_freitas_li",),
        "carried_by": (),
        "upstream": "RRFS fork 1d6e370e, GF-Li bf6a4b0 (NOAA-GSL), MPAS/module_cu_gfl_mpas.F90: the mid-level "
                    "(congestus) plume is switched off by `dx_loc(its) < 4.5e3`, the spacing of the row's FIRST "
                    "column, for every column of the row; MPAS calls the scheme with one row per rank (its = the "
                    "partition's first owned cell). No upstream fix exists; on uniform meshes, the only ones the fork "
                    "runs, every column agrees with the first",
        "what": "each column takes the decision of its own spacing (len_disp / meshDensity**0.25, the dxcell the "
                "scheme reads): the slot launches the columns finer than 4.5 km and the others as two groups, each "
                "with a row word on its own side of 4.5 km. The scheme's CUDA text is unchanged (the row word is "
                "read only at that one test); where every column is on one side the single native launch runs",
        "breakage": "on a variable mesh the first cell of each rank's partition decides for every column. On the "
                    "gdaq globe (3 km over Iowa in a 96 km globe; cell 0 a 96 km cell at 77 S) the mid-level plume "
                    "stays on over the 3 km zone when GF-Li runs on every cell (21 May 2024: 10 per cent of the "
                    "zone's 24 h rain convective), and on several ranks each rank decides by its own first cell, so "
                    "the zone's physics depends on how the mesh is partitioned"},
    "GL2": {
        "slot": "convection", "schemes": ("cu_grell_freitas_li",),
        "carried_by": (),
        "upstream": "RRFS fork 1d6e370e, GF-Li bf6a4b0 (NOAA-GSL) module_cu_gfl_deep.F90 (melting, wind heat), "
                    "module_cu_gfl_sh.F90 (wind heat), MPAS/module_cu_gfl_mpas.F90 (rqicuten); WRF v4.8.0 ships the same "
                    "text. No upstream fix exists; WOOF-ArWen carries the same closure (gf_closed_column)",
        "what": "the heat that froze the convection's ice is given to the air, as the heat that melts it is taken; no heat "
                "is made from wind energy the wind keeps; each model layer receives what the scheme booked for it "
                "(woof.hex.mpasphys.rrfs.gfl_closed_column has the derivation)",
        "breakage": "convective columns lose 28 W/m2 on average and up to 436 W/m2 of heat, and rain 0.2 per cent more "
                    "than the water they lose"},
    "WB6": {
        "slot": "convection", "schemes": ("cu_grell_freitas_li", "cu_grell_freitas", "cu_ntiedtke", "cu_kain_fritsch",
                                          "cu_tiedtke"),
        "carried_by": (),
        "upstream": "RRFS forks 1d6e370e and 44c0849 and MPAS-A v8.4.2: mpas_atmphys_driver_convection.F couples rqvcuten, "
                    "rqccuten and rqicuten (and Kain-Fritsch's rqrcuten and rqscuten) as the scheme returns them. No "
                    "upstream fix exists",
        "what": "each water tendency of a cumulus scheme, per unit of its moist layer mass dp/g, is handed to the "
                "dynamics per unit of dry air, and the vapour the winds and the boundary layer supply is put on the scheme's "
                "own mass (woof.hex.mpasphys.convection_water has the derivation)",
        "breakage": "the water the scheme takes from the column and the rain it gives differ by the layer's vapour, "
                    "1 to 2 per cent of the convective rain in warm air, and the two Tiedtke schemes are supplied with 1 "
                    "to 2 per cent too much vapour there, Grell-Freitas's boundary-layer closure with up to 1.8"},
    "KF1": {
        "slot": "convection", "schemes": ("cu_kain_fritsch",),
        "carried_by": (),
        "upstream": "RRFS fork 44c0849 and MPAS-A v8.4.2 mpas_atmphys_driver_convection.F:517-541 (ktau = itimestep + 1, "
                    "stepcu = n_cu, called only at the alarm). No upstream fix exists",
        "what": "Kain-Fritsch works at every call and averages the trigger's ascent over two of them "
                "(woof.hex.mpasphys.kain_fritsch_v842.called_every has the derivation)",
        "breakage": "with a convection interval of three steps or more the scheme works at the first step and never again"},
    "KF2": {
        "slot": "convection", "schemes": ("cu_kain_fritsch",),
        "carried_by": (),
        "upstream": "RRFS fork 44c0849 and MPAS-A v8.4.2 module_cu_kfeta.F, WRF's scheme too: the melting charged to the "
                    "downdraft (:1437-1441) and its mixing at constant equivalent potential temperature. No upstream fix "
                    "exists; WOOF-ArWen carries the same closure",
        "what": "what the column's heat is over or short of at the end goes into the air the downdraft leaves behind "
                "(woof.hex.mpasphys.kain_fritsch_heat has the derivation)",
        "breakage": "the scheme loses 5 W/m2 of heat where it rains, 29 W/m2 and more in one raining column of twenty"},
    "TK1": {
        "slot": "convection", "schemes": ("cu_tiedtke",),
        "carried_by": (),
        "upstream": "RRFS fork 44c0849 and MPAS-A v8.4.2 module_cu_tiedtke.F (cuflx, cudtdq, tiecnv), WRF's scheme too. No "
                    "upstream fix exists; New Tiedtke limits its downdraft's evaporation and carries the freezing",
        "what": "a downdraft evaporates no more than falls through the layer, rain and snow are cut by one share, and "
                "cloud water lifted through the freezing level gives its heat of fusion to the air "
                "(woof.hex.mpasphys.tiedtke_budget has the derivation)",
        "breakage": "3 to 4 per cent of the scheme's convective rain is made from nothing, and the freezing of its lifted "
                    "cloud water cools the column by 2 W/m2 where deep convection runs"},
    "CF1": {
        "slot": "convection", "schemes": ("cu_grell_freitas_li", "cu_tiedtke"),
        "carried_by": (),
        "upstream": "RRFS forks 1d6e370e and 44c0849 (mpas_atm_time_integration.F:2786-2815) and MPAS-A v8.4.2 (:2770-2796): "
                    "the winds' vapour rate rqvdynten and the theta rate rthdynten are formed for cu_grell_freitas and "
                    "cu_ntiedtke only, though Registry.xml allocates rqvdynten for cu_grell_freitas_li too. No upstream "
                    "fix exists",
        "what": "the two rates are formed for every convection scheme that reads them "
                "(woof.hex.mpasphys.convection_forcing has the derivation)",
        "breakage": "the older Tiedtke scheme is never told what vapour the winds bring, so its test for deep convection is "
                    "hardly ever met, and Grell-Freitas-Li closes on a forced profile with no vapour from the winds and a "
                    "warming that counts the change of vapour as warmth"},
    "WB7": {
        "slot": "convection", "schemes": ("cu_grell_freitas",),
        "carried_by": (),
        "upstream": "MPAS-A v8.4.2 module_cu_gf.mpas.F, which the RRFS fork 1d6e370e carries: cup_gf and cup_gf_sh, the "
                    "dellah/dellaq/dsubt/dsubq loops. No upstream fix exists",
        "what": "each layer gains what the plumes and the air replacing them carry through its two faces, the lowest "
                "layer included (woof.hex.mpasphys.gf_plume_budget has the derivation)",
        "breakage": "shallow convection makes 0.1 mm/h of water and 57 W/m2 of heat where it runs, deep convection "
                    "30 to 51 W/m2"},
    "CU2": {
        "slot": "convection", "schemes": ("cu_grell_freitas",),
        "carried_by": (),
        "upstream": "MPAS-A v8.4.2 module_cu_gf.mpas.F, which the RRFS fork 1d6e370e carries: rqicuten = outqcs + outqc "
                    "below 258 K. No upstream fix exists",
        "what": "the layer that receives the plume's cloud as ice warms by its heat of fusion "
                "(woof.hex.mpasphys.gf_plume_budget has the derivation)",
        "breakage": "that heat is missing and the air pays it when the ice melts, 0.2 to 0.3 W/m2 over the globe"},
    "RC1": {
        "slot": "cloudiness", "schemes": ("cld_fraction_mynn",),
        "carried_by": (),
        "upstream": "none: RRFS fork 1d6e370e mpas_atmphys_driver_cloudiness.F:205 takes MYNN's cloud fraction when "
                    "itimestep > 0 and writes a first-call branch (cloud fraction 1 where qc > 1e-6, qi > 1e-9 or "
                    "qs > 1e-8 kg/kg) for the other case, but MPAS starts itimestep at 1 (mpas_atm_core.F:782), so "
                    "that branch never runs. WRF v4.6.1 (module_radiation_driver.F:1403-1429) and MPAS-A v8.4.2 keep "
                    "the diagnosed cloud at the first step and take MYNN's only after it",
        "what": "the first radiation call of a fresh start (itimestep 1, neither config_do_restart nor "
                "config_do_DAcycling) takes the fork's own first-call branch: cloud where the condensate is. Every "
                "later call, a restart, a DA-cycled start and a hex checkpoint continuation (on the straight run's "
                "clock) are native's",
        "breakage": "MYNN has not run before the first radiation call, so its cloud fraction is zero everywhere and "
                    "the first radiation interval (900 s on hrrrv5) is clear sky over every cloud the start holds: "
                    "a forecast started from a cloudy afternoon state gets clear-sky sunshine at the ground for its "
                    "first 15 minutes and heats the skin and the 2 m air under the cloud. Measured on 3 km hrrrv5 (51,761 "
                    "cells, 2026-12-06 18Z over Alabama, 78% radiation cloud cover): a start from the 18:36 state "
                    "against the straight run at 18:48 gave domain-mean surface shortwave +324 W/m2, skin +1.62 K, "
                    "2 m air +0.65 K; with RC1 +18 W/m2, +0.01 K, -0.07 K"},
    "RC2": {
        "slot": "cloudiness", "schemes": ("cld_fraction_mynn",),
        "carried_by": (),
        "upstream": "none: MYNN-EDMF (c942418, c6d08709 module_bl_mynnedmf.F90:4075-4081 and v6.1.1) sets its cloud "
                    "fraction to zero from its tropopause up, to 'eliminate subgrid clouds from CB scheme' there, and "
                    "cld_fraction_mynn (mpas_atmphys_driver_cloudiness.F:205-215) hands that fraction to RRTMG as the "
                    "only cloud fraction, resolved cloud included; WRF v4.8.0 with icloud_bl = 1 does the same",
        "what": "where MYNN's cloud fraction is zero and the grid holds condensate over the fork's own first-call "
                "thresholds (qc > 1e-6, qi > 1e-9 or qs > 1e-8 kg/kg), the radiation takes cloud fraction 1. "
                "Everywhere else MYNN's fraction stays",
        "breakage": "the part of every storm anvil above MYNN's tropopause is clear air to both radiation schemes: "
                    "14 per cent of the cloudy cells and 22 per cent of the cloud ice of a 3 km Iowa squall line "
                    "(HRRR 2024-05-21 12Z, one hour in), nine cells in ten at 12-13 km. With them the region's outgoing "
                    "longwave is 3 to 5 W/m2 lower and the sun at the ground 9 W/m2 lower of 165 after two hours, by 52 "
                    "or more in one cell of twenty"},
    "SW1": {
        "slot": "radiation_sw", "schemes": ("rrtmg_sw",),
        "carried_by": (),
        "upstream": "none: RRFS fork 1d6e370e and 44c0849 mpas_atmphys_driver_radiation_sw.F:1095-1136 (radconst) is "
                    "MPAS-A v8.4.2's and WRF's: a circular orbit from a fixed 22 March, 1370 W m-2",
        "what": "the sun's declination, its distance and the equation of time are the Astronomical Almanac's, with "
                "1361 W m-2 at one astronomical unit (woof.hex.mpasphys.almanac_sun, WOOF-ArWen's default sun); RP14 is the "
                "same finding on the MPAS-A v8.4.2 suites",
        "breakage": "the noon sun stands up to 1.2 degrees too low in the north from late September to mid October "
                    "(2 % of the noon sunlight at 40 N, 5 % at 60 N) and too high in the south, and the sunlight "
                    "reaching the top of the air is 0.7 % too strong all year"},
    "SW2": {
        "slot": "radiation_sw", "schemes": ("rrtmg_sw",),
        "carried_by": (),
        "upstream": "none: the fork's module_ra_rrtmg_sw.F:10147 holds data co2 / 379.e-6 /, as MPAS-A v8.4.2",
        "what": "carbon dioxide is NOAA GML's global mean of the forecast's year (woof.hex.mpasphys.gases_for_date); "
                "RP15 is the same finding on the MPAS-A v8.4.2 suites",
        "breakage": "every forecast has the carbon dioxide of 2005, a tenth less than today's: 0.5 W m-2 more longwave "
                    "out to space and 0.3 to 0.6 W m-2 less down to the ground"},
    "SW3": {
        "slot": "radiation_sw", "schemes": ("rrtmg_sw",),
        "carried_by": (),
        "upstream": "none: the fork holds the call's fluxes, as MPAS-A v8.4.2; WRF (swint_opt = 1, which HRRR runs) and "
                    "GFS (dcyc2t3) scale them by the sun's angle",
        "what": "every physics step the surface shortwave is scaled by the cosine of the sun's zenith angle over the one "
                "it was last given (woof.hex.mpasphys.sunshine_v842); RP13 is the same finding on the MPAS-A v8.4.2 suites",
        "breakage": "the sunshine at the ground stands still between radiation calls and jumps at each one: with 15 minute "
                    "calls up to 33 W m-2 off in clear air, with 30 minute calls up to 65"},
    "RC3": {
        "slot": "cloudiness", "microphysics": ("mp_tempo", "mp_thompson", "mp_thompson_aerosols", "mp_nssl2m"),
        "schemes": ("cld_fraction_mynn", "cld_tempo", "cld_fraction", "cld_fraction_thompson", "cld_incidence"),
        "carried_by": (),
        "upstream": "none: the fork calls radiation before microphysics, as MPAS-A v8.4.2, and allocates re_cloud, re_ice "
                    "and re_snow as zero (mpas_atmphys_driver_radiation_lw.F and _sw.F read them as they are)",
        "what": "the scheme's own effective radii of the start state are formed before the first radiation call "
                "(tempo_start_sizes, thompson_start_sizes, nssl_start_sizes); a restart or a moved region keeps the sizes it "
                "brings. RP16 is the same finding for Thompson on the MPAS-A v8.4.2 suites",
        "breakage": "the first radiation call takes every snowflake as 10 microns, 22 to 32 times too opaque over the first "
                    "radiation interval of an hrrrv5 forecast"},
    "RC4": {
        "slot": "cloudiness", "schemes": ("cld_fraction_mynn",),
        "carried_by": (),
        "upstream": "none: the fork calls radiation before the boundary layer and hands it the cloud cover of the boundary "
                    "layer's last call (mpas_atmphys_driver_cloudiness.F:205-227), also when an analysis has just replaced "
                    "the air",
        "what": "MYNN's own cover and unresolved cloud water are formed once for the air the run begins with, before the "
                "first radiation call of a fresh start and of a restart that takes an analysis (mynn_start_cover). A plain "
                "restart keeps the cover it carries",
        "breakage": "the first radiation interval after an analysis has the old cover over the new cloud (sun at the ground "
                    "83 W m-2 too strong in the mean over Florida on 2 July 2025, 33 on 20 August 2026), and a fresh start "
                    "has no unresolved cloud (193 and 54 too strong)"},
    "SW4": {
        "slot": "radiation_sw", "schemes": ("rrtmg_sw",), "needs": {"microphysics": tuple(ROWS)},
        "carried_by": (),
        "upstream": "none: the fork's module_ra_rrtmg_sw.F hands the ice table (Fu 1996) the scheme's radius, as MPAS-A v8.4.2",
        "what": "the radii of cloud ice, snow and droplets are turned into the sizes RRTMG's tables are laid out in, one row "
                "per microphysics (woof.hex.mpasphys.ice_size_v842); RP17 is the same finding on the MPAS-A v8.4.2 suites",
        "breakage": "cloud ice is 1.54 times too thick to sunshine, and snow of 300 microns six times too thin"},
    "SW5": {
        "slot": "radiation_sw", "schemes": ("rrtmg_sw",),
        "carried_by": (),
        "upstream": "none: the fork's module_ra_rrtmg_sw.F, as MPAS-A v8.4.2, reads the ozone of its one layer above the model top at half "
                    "that layer's pressure",
        "what": "the layer the sun solver adds above the model top holds the climatology's mean ozone from the top to space; RP18 is the "
                "same finding on the MPAS-A v8.4.2 suites",
        "breakage": "ozone is richest near half the top's pressure, so the sun crossed 26 Dobson units too many (9 per cent): 1.0 W m-2 "
                    "too little at the ground under a clear high sun"},
    "LW2": {
        "slot": "radiation_lw", "schemes": ("rrtmg_lw",), "needs": {"microphysics": tuple(ROWS)},
        "carried_by": (),
        "upstream": "none: the fork's module_ra_rrtmg_lw.F hands the ice table (Fu 1998) the scheme's radius, as MPAS-A v8.4.2",
        "what": "the radii of cloud ice, snow and droplets are turned into the sizes RRTMG's tables are laid out in, one row "
                "per microphysics (woof.hex.mpasphys.ice_size_v842); RP17 is the same finding on the MPAS-A v8.4.2 suites",
        "breakage": "cloud ice is 1.54 times too thick to the heat of the ground, and snow of 300 microns six times too thin"},
    "LW1": {
        "slot": "radiation_lw", "schemes": ("rrtmg_lw",),
        "carried_by": (),
        "upstream": "none: the fork's module_ra_rrtmg_lw.F:11674 holds data co2 / 379.e-6 /, as MPAS-A v8.4.2",
        "what": "carbon dioxide is NOAA GML's global mean of the forecast's year (woof.hex.mpasphys.gases_for_date); "
                "RP15 is the same finding on the MPAS-A v8.4.2 suites",
        "breakage": "every forecast has the carbon dioxide of 2005, a tenth less than today's: 0.5 W m-2 more longwave "
                    "out to space and 0.3 to 0.6 W m-2 less down to the ground"},
})


#: The module each ``config_tempo_version`` runs on hex-cuda (tempo_v303.TEMPO_VERSIONS).
TEMPO_MODULES: Mapping[str, str] = MappingProxyType({"v3.0.3": "rrfs.tempo_v303", "v3.2.5": "rrfs.tempo_v325"})


def _state(finding, row, selectors, backends, hex_backend, off_backend, skip, running, options=None, modules=None):
    """'applied', 'gap', 'carried' or None for one row in one resolved configuration."""
    slot = row["slot"]
    scheme = selectors.get(slot)
    if finding in skip or scheme not in row["schemes"] or backends.get(slot) in (None, off_backend):
        return None
    for other, schemes in row.get("needs", {}).items():
        if selectors.get(other) not in schemes or backends.get(other) in (None, off_backend):
            return None
    if any((options or {}).get(name) != value for name, value in row.get("options", {}).items()):
        return None
    if row.get("modules") and (modules or {}).get(slot) not in row["modules"]:
        return None
    if backends[slot] != hex_backend:
        return "gap"
    return "carried" if (running or {}).get(slot) in row["carried_by"] else "applied"


def active(selectors: Mapping[str, str], backends: Mapping[str, Any], hex_backend: Any,
           off_backend: Any, skip, running: Mapping[str, str] | None = None,
           options: Mapping[str, Any] | None = None,
           modules: Mapping[str, str] | None = None) -> tuple[frozenset[str], tuple[tuple[str, str, str, Any], ...]]:
    """(applied ids, gaps) for one resolved fork configuration in correct mode.

    A row is applied when its slot runs one of its schemes on hex-cuda in a source that still has the defect;
    on another live backend it is a gap (finding, slot, scheme, backend).  ``running`` maps a slot to the
    version module it runs (the MYNN version overlay, ``TEMPO_MODULES``); a row that module carries is neither
    (``carried``).  Skipped ids are neither.  With no ``running`` every slot runs its pinned scheme.
    """
    applied, gaps = set(), []
    for finding, row in FORK_CORRECTIONS.items():
        state = _state(finding, row, selectors, backends, hex_backend, off_backend, skip, running, options, modules)
        if state == "applied":
            applied.add(finding)
        elif state == "gap":
            slot = row["slot"]
            gaps.append((finding, slot, selectors.get(slot), backends[slot]))
    return frozenset(applied), tuple(gaps)


def carried(selectors: Mapping[str, str], backends: Mapping[str, Any], hex_backend: Any,
            off_backend: Any, running: Mapping[str, str] | None) -> tuple[tuple[str, str], ...]:
    """(finding, module) for each row the running scheme version already carries in its own text."""
    return tuple((finding, running[row["slot"]]) for finding, row in FORK_CORRECTIONS.items()
                 if _state(finding, row, selectors, backends, hex_backend, off_backend, frozenset(), running)
                 == "carried")

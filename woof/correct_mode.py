"""Correct mode: the switch between matched arithmetic and corrected arithmetic.

WHAT THIS IS.  ``physics.mode`` (the key shared by the engine, woof hex and
the MPAS namelist, where it is ``config_physics_mode``) takes two values:

``"correct"``
    THE DEFAULT from 2.9.0 (fixed means default).  Every registered
    correction below is applied, unless the run names it in
    ``physics.correct_skip`` (the per-correction A/B arm).
``"exact"``
    The matched arithmetic: WRF v4.6.1 / MPAS-A v8.4.2 and its pinned
    MMM-physics, defects included, byte-identical to the code before each
    correction existed.  Every strict, parity and identity proof names it
    explicitly, because the default no longer is.

Strict WRF mode (``GPUWM_WRF_EXACT=1``, :mod:`woof.wrf_exact`) is a 0 ULP
proof of WRF's own arithmetic, so it FORCES exact: a strict process resolves
an unnamed mode to exact and records ``forced_by`` in the receipt, and it
refuses a named ``correct`` (a strict label on corrected arithmetic is a proof
of nothing).  Like :mod:`woof.wrf_exact`, this is read once, at import.

Each correction is one or more mechanism-named :class:`woof.config.RunConfig`
keys (the same pattern ``woof.physics_mode``'s divergence ledger uses), so
a WOOF-ArWen TOML can also set one key alone.  The RunConfig defaults of those
keys are :data:`CORRECT_KEYS_DEFAULT`: on in a default process, off in a
strict one.  The mode is a resolver onto those keys and nothing else, and it
authors EVERY key in both modes, so a resolution never depends on a default.

WHY A REGISTRY.  A run in correct mode must say which findings it changed,
and an A/B arm must be able to drop one correction while keeping the others.
Both need the list to be data.

THE FINDINGS (all class A: unintended, the code contradicts itself):

WB1  Thompson's cloud-water sedimentation computes the flux out of the
     lowest level and books it nowhere, so that water leaves the model's
     budget (0.12 kg m-2 over 60 steps of fog on the MPAS test columns).
     Correct mode books it in its own total, CLOUDNC; rain and the
     atmosphere are unchanged (woof/core/thompson_cloud_booking.py).
     Classic (mp 8) and aerosol-aware (mp 28, the HRRR suite's scheme)
     Thompson both carry it, and both are corrected.

WB4  New Tiedtke water tendencies are per unit of the scheme's moist-air
     frame mass (dp/g) but are added to mixing ratios on fixed dry mass;
     about 1% of convective precipitation is not taken out of the column.
     The Kain-Fritsch family, Grell-Freitas, Betts-Miller-Janjic, CAM's
     Zhang-McFarlane and the original Tiedtke have the same gap
     (:data:`CUMULUS_DRY_MASS_POWER`).
WB5  WSM6 sedimentation books the below-ground part of the straddling cell
     at the flat cell mean while the remap that keeps the rest aloft uses
     the sloped piecewise-linear profile; the column + surface water budget
     is off by either sign (0.0024 kg m-2 per call measured).  WDM6 carries
     the same routine (mp_wdm6.F nislfv_rain_plm6/plmr) and the same defect;
     its key is the second key of WB5.  WSM3, WSM5 and WSM7 carry their own
     copies (module_mp_wsm3.F, module_mp_wsm5.F, module_mp_wsm7.F
     nislfv_rain_plm) and the same defect (up to 0.0082 kg m-2 per call on
     the same columns); from 2.9.1 their keys are WB5's third to fifth.

ML1  MYNN's BouLac downward length (boulac_length, used by mym_length
     CASE(1), bl_mynn_mixlength = 1) solves for the distance a parcel sinks
     into the layer where its energy runs out.  Where that layer has exactly
     constant theta (bbb = 0) the linear branch divides by
     beta*(theta(izz) - theta(iz)) where the bbb -> 0 limit of the quadratic
     branch is beta*(theta(iz) - theta(izz)): the last step comes out negative
     and the downward length is short by twice it.  NCAR/MYNN-EDMF fixed it in
     399f50f (PR 94, issue 93; v6.1.1); correct mode compiles the same sign
     into the wrf_461 and gsd_41 length kernels (kernels/mynn_pbl.cu,
     MYNN_BOULAC_DOWN_SIGN).  The WRF 4.7.1 and 4.8.0 MYNN sources carry it
     too and are listed as uncorrected (:data:`KEY_UNREAD`).  WRF's own
     BouLac (8) and k-epsilon (17) PBL schemes carry the same loop with the
     same sign (module_bl_boulac.F:606, module_bl_keps.F boulac_length;
     fixed by WRF in wrf-model/WRF PR 2431, release-v4.8.1, not yet
     released); ML1's second key, ``pbl_boulac_down_sign``, compiles the
     same sign into both kernels (kernels/boulac.cu, kernels/keps.cu,
     BOULAC_DOWN_SIGN).

HN1  A hydrometeor mass handed from one model to another (prep from a
     hex or other parent, ``woof downscale``, a specified ring) arrives
     with number concentration 0, which a two-moment scheme sizes at its
     slope limit (Morrison: 2.8 mm rain; empty first maps, NaN reflectivity,
     40-55 dBZ edge strips).  Correct mode diagnoses the number from the mass
     with the child scheme's relations and forces a ring number back with
     its mass (woof/ingest/handover_numbers.py).  TEMPO (mp 900), which
     real.exe seeds nothing for, sized such a mass at its own limits on its
     first call (100 um droplets that rained an analysed stratus out in
     minutes) and is closed the same way, as is Thompson graupel-hail
     (mp 38), whose first call left every graupel mass as 25.4 mm hail.
     Exact mode keeps
     real.exe's zeros and WRF's tendency-only scalar ring.  P3 and
     ISHMAEL are also handed mass alone every step by any convection scheme
     and size it at their largest particle (P3: 48.8 mg); correct mode
     numbers it ahead of the scheme (woof/core/fed_numbers.py), as
     Morrison and NSSL do for themselves.

MY1  WRF 4.6.1's MYNN (and every MYNN-EDMF before NCAR/MYNN-EDMF f3c9d9e,
     4 Nov 2026) limits a negative surface vapour flux with
     ``max(qvflux, min(0.9*sqv - 1e-8, 0)/dtz)``; for any sqv above 1.1e-8
     the MIN is 0, so dew and frost are deleted, not limited, which is too
     much moisture left in the lowest layer under a calm clear night (too
     much shallow nocturnal fog, upstream says).  The key is
     ``mynn_fixes_v61``: the upstream MYNN v6.1 fixes that apply to the WRF
     4.6.1 lineage (woof/core/mynn_pbl_v61.py: this dew limit, the surface
     density's virtual-temperature factor, ground-Exner surface theta, the
     PBL-height search start, and no surface-layer cold-start reset on a
     cycled start), read by the wrf_461 MYNN generation only.  WRF 4.7.1's
     and 4.8.0's MYNN (bl_mynn_version wrf_471, wrf_480) carry the same
     limiter and run it as WRF ships it, so a correct-mode run on them lists
     MY1 as uncorrected; GSD MYNN 4.1 (gsd_41) adds the flux with its sign
     and does not carry it.

MY2  MYNN's vertical transport loses or makes column water on three of its
     four generations.  GSD MYNN 4.1 (bl_mynn_version gsd_41, the HRRR
     recipes') mixes TKE, heat, water and momentum per unit volume with no air
     density in its diffusion or its plume fluxes, so what leaves a dense
     layer arrives as less mass in a thinner one.  On 8,192 real columns of a
     3 km forecast, one call lost 2.8e-4 kg m-2 of water against 1.7e-3
     evaporated (Oklahoma, 20Z May; 16%) and 2.1e-5 against 4.9e-4 (Ohio
     Valley, 18Z December; 4%).  Correct mode compiles the fork's solve with
     the layer and interface densities WRF 4.x writes, closes the interface
     under the top layer, which the solve never updates, and turns the moved
     mass into mixing ratio with the starting state's dry-air factor
     (kernels/mynn_pbl.cu, MYNN_COLUMN_MASS).  WRF 4.7.1's and 4.8.0's wrapper
     returns cloud water and ice as s*(1 + sqv) where it divided by
     1/(1 - sqv), losing sqv**2 of them every call with no mixing at all, and
     vapour with the updated sqv; correct mode uses the same dry-air factor
     (mynn471_gpu.post_run_mass).  WRF 4.6.1's closes to 0.1% of the flux and
     does not read the key.

MY3  MYNN's moisture repair (moisture_check) fills a layer's negative cloud
     water, ice or snow from its vapour and adds the latent heat of the fill
     to the ``th`` it is handed.  WRF 4.6.1 hands it thl, then builds theta
     from that thl and the filled cloud water and ice, which carry the same
     heat again: every cloud-water or ice fill heats its layer twice
     NCAR/MYNN-EDMF e4476911 (v6.1.0, 7 Oct 2026)
     builds theta before the repair and lets the repair add its heat to the
     tendency; correct mode compiles the same order into the wrf_461 and
     gsd_41 tendency kernel (kernels/mynn_pbl.cu, MYNN_FILL_HEAT_ONCE), in its
     fast and WOOF-ArWen+ forms too.  The snow fill was already counted once (the
     theta rebuild has no snow term) and still is.  WRF 4.7.1's MYNN carries
     the same order and 4.8.0's builds theta from the pre-mixing cloud (the
     other half of the same upstream fix); both are their own generated
     sources and are listed as uncorrected (:data:`KEY_UNREAD`).

GF1  Grell-Freitas does not close the heat of its column.  WRF 4.8.0's
     Grell-Freitas-Li (cu_gf_version gfl_873b414) cools the melting layer by
     the heat that melts the precipitation formed as ice and never gives the
     heat that froze it, hands ice to the model with the heat of a liquid,
     and adds the heat of a loss of wind energy that neither WRF nor this
     engine takes from the wind.  Over an 11 h, 12 km May forecast the
     column was short by 15 W m-2 of 225 on the area mean (17 of freezing
     heat missing, 2 made from wind).  WRF 4.6.1's
     generation (wrf_461) carries the last two, and adds the rain that
     evaporated to the rain that reached the ground instead of taking it
     off (module_cu_gf_deep.F:3346, 3348).  Both cut the column at the mean
     pressure of neighbouring levels and hand the rates of those layers to
     the model's.  Correct mode closes all of them
     (woof/core/gf_closed_column.py, kernels/gf.cu GF_CLOSED_BUDGET).
     Grell-Devenyi (cu_physics 93) divides the change of a layer by the air
     of the layer below it (module_cu_gd.F:2187), starts its downdraft with
     heat it takes from nowhere, removes zu times the rain it reports, and
     changes its mass flux on the way up the column; correct mode closes
     these too (kernels/gd.cu GD_CLOSED_BUDGET). Grell 3D (cu_physics 5)
     has the same text and gives its detrained cloud water a second time as
     vapour (module_cu_g3.F:1614-1628; kernels/g3.cu G3_CLOSED_BUDGET).
TK1  The original Tiedtke (cu 6) rains more than its column loses: its
     downdraft's evaporation, worked out with the first guess of the cloud
     and scaled with the mass flux afterwards, can take more rain than the
     final cloud makes, and the negative rain is set to zero.  On 27,308 real
     columns of a 120 km globe that was 3.5% of its rain, all of it in 64 of
     the 1,512 deep columns.  The heat of freezing the cloud water its
     updraft lifts through 273.16 K had the wrong sign: 2.2 W m-2 of cooling
     in the deep columns' mean, 120 at worst.  Correct mode replaces those
     statements in the compiled source (woof/core/tiedtke_budget.py); water,
     rain and heat then close to rounding.
KF2  The Kain-Fritsch schemes (cu 1, 10, 11, 99) check their column's water
     and never its heat: the heat that melts their snow is charged to the
     downdraft by the updraft's mass flux, and the downdraft's air mixes at
     constant equivalent potential temperature.  2,672 raining columns of the
     same globe lost 4.7 W m-2 of 937 on average, 29 and more in one of
     twenty.  Correct mode gives the remainder to the air the downdraft
     leaves behind (woof/core/kernels/kf_closed_heat.cuh).

SA1  The Arakawa-Schubert schemes (cu 14, 94, 96 and NCEP's shallow
     convection, shcu 4) hand the air around a plume the plume's water after
     its condensate has left, not the water that air carried: 4 to 10 % more
     water leaves the column than rains (27,308 real columns of a 120 km
     globe).  They and the old GFS scheme (95) also hand over ice without
     the heat that froze it.  Correct mode runs the closed statements of
     their kernels (woof/core/sas_budget.py); water and heat then close to
     rounding.
UW1  WRF's driver of UW shallow convection (shcu 2) takes the rain rate its
     scheme returns in m s-1 for a depth and divides it by the time step
     (module_shcu_camuwshcu.F:642): at 60 s, 1/60 of the rain the column
     paid for reaches the ground.  Correct mode keeps the rate.

FIVE MORE HAVE NO KEY (:data:`TEXT_CORRECTIONS`): the repair is in the text a
plain run compiles, on in every process that is not strict, and a strict one
(GPUWM_WRF_EXACT=1) compiles WRF's words to the byte.

WB14 Thompson melts snow and graupel by the heat the air conducts to them less
     the heat their vapour takes, and gives the second as a difference of
     mixing ratios where a vapour density belongs (delQvs,
     module_mp_thompson.F:1977; RCON the same).  At 500 hPa ice stays dry in
     air that should melt it, at 1000 hPa it melts in air too dry for it: at
     3 C the air may be 0.63 and 1.25 times as dry as the balance allows.
     NCAR repaired it in TEMPO (24 Nov 2026).
WB15 Thompson's cloud water falls in one pass however long the step is: a thin
     layer of fog hands on more water than it holds and the floor at zero
     makes water of the rest (0.001 of 0.029 mm in one step of 300 s in 10 m
     layers; none at 60 s or less).  RCON also loses the water of a lowest
     layer that empties.  The fall is held at the layer's depth in the step.
MY7  MYNN of WRF 4.8.0 makes the temperature in its plumes and downdrafts from
     exner*thl + Lv/(cp*exner)*qc, one exner too many under the cloud water:
     1 K too warm at 700 hPa with 4 g/kg, so the plume keeps 6 % too little
     cloud and 0.6 K too little buoyancy (NCAR/MYNN-EDMF 552f748, 19 Nov
     2026).
MY8  The same source cuts the water-friendly aerosol over the sea to 6e8 per
     kg, whatever the wind brought, and leaves it alone over land
     (NCAR/MYNN-EDMF b7d8490, 20 Nov 2026).  It is read only where MYNN mixes
     the aerosol (bl_mynn_mixaerosols = 1), which no 4.8.0 run of this engine
     may ask for yet.
MY10 MYNN before WRF 4.8.0 (4.6.1, NOAA's 3.9 fork that HRRR runs, 4.7.1)
     weighs the cloud of a plume with thl + Lv/cp*qc where its potential
     temperature is thl + Lv/(cp*exner)*qc: with 1.3 g/kg at 850 hPa the
     plume is 0.16 K too heavy, with 2.4 g/kg at 700 hPa 0.64 K, so cumulus
     stops too low (NCAR/MYNN-EDMF 97a1392, 20 May 2025; WRF 4.8.0 has it).

WHICH SCHEMES CARRY EACH FINDING is data too (:attr:`Correction.carriers`),
separate from which schemes a key corrects (:data:`KEY_SCOPE`).  A domain
whose schemes carry a finding that no key in scope corrects is listed as
``uncorrected`` in the run receipt and named in one run-log line
(:func:`uncorrected`, :func:`uncorrected_notice`), so a receipt can never read
as a finding applied to a scheme that still runs the defect.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

#: ``physics.mode`` values.  Anything else is refused by name: a typo must
#: never silently mean either mode.
PHYSICS_MODE_EXACT = "exact"
PHYSICS_MODE_CORRECT = "correct"
PHYSICS_MODES = (PHYSICS_MODE_EXACT, PHYSICS_MODE_CORRECT)

#: What forces exact in a strict process, as the receipt names it.
STRICT_FORCED_BY = "GPUWM_WRF_EXACT=1"


def _strict() -> bool:
    from woof import wrf_exact
    return bool(wrf_exact.ENABLED)


#: Whether this process is a strict WRF proof (read once, at import, as
#: :mod:`woof.wrf_exact` itself is).
STRICT = _strict()

#: The mode an unnamed ``physics.mode`` resolves to in this process.
PHYSICS_MODE_DEFAULT = PHYSICS_MODE_EXACT if STRICT else PHYSICS_MODE_CORRECT

#: The RunConfig default of every correction key in this process.
CORRECT_KEYS_DEFAULT = PHYSICS_MODE_DEFAULT == PHYSICS_MODE_CORRECT


@dataclass(frozen=True)
class Correction:
    """One registered correction: its finding id and the keys it sets."""

    finding: str
    keys: tuple[str, ...]
    summary: str
    #: ``((selector, values), ...)``: the scheme selections whose arithmetic
    #: carries the defect, whether or not a key corrects it there.
    carriers: tuple[tuple[str, tuple[int, ...]], ...] = ()

    @property
    def key(self) -> str:
        """The first (historically the only) key, kept for callers that
        read one key per finding."""
        return self.keys[0]


#: The cumulus schemes besides New Tiedtke whose water does not close on the
#: dry mass the engine, like WRF, carries mixing ratios on, and the power of
#: (1+qv) that closes it, measured per scheme on real columns.  Kain-Fritsch
#: (1), Grell-Freitas (3), Grell 3D (5), KF-CuP (10), multi-scale KF (11) and
#: Grell-Devenyi (93) book their
#: rates per unit of moist air, rho*dz with rho = rho_dry*(1+qv): 1 % less
#: water left the column than rained.  Betts-Miller-Janjic (2) turns specific
#: humidity into mixing ratio with 1/(1-q)^2 where the fixed dry air of the
#: layer asks for 1/(1-q): 1 % more left than rained.  The Arakawa-Schubert
#: schemes have a layer mass of their own (:data:`SAS_CUMULUS_SCHEMES`).
CUMULUS_DRY_MASS_POWER: Mapping[int, int] = {1: 1, 2: -1, 3: 1, 5: 1, 10: 1, 11: 1, 93: 1}

#: Zhang-McFarlane from CAM (7) hands its cloud water and ice over with
#: (1+qv), which is right, and its vapour with (1+qv)^2 (module_cu_camzm_
#: driver.F:545, 605), the derivative of q/(1-q) at constant moist mass: the
#: vapour alone needs the inverse, 0.85 % of its rain on real columns.
CUMULUS_VAPOUR_DRY_MASS_POWER: Mapping[int, int] = {7: -1}

#: The original Tiedtke (6) is told on the same key what the winds and the
#: boundary layer bring per unit of moist air, and hands its vapour back as
#: the change of q/(1-q): its adapter scales each (woof/core/tiedtke.py).
TIEDTKE_DRY_MASS_SCHEMES: tuple[int, ...] = (6,)

#: The Arakawa-Schubert schemes weigh a layer as p dz/(R T): the driver maps
#: their heat, wind and water onto the model's (woof/core/sas_budget.py).
SAS_CUMULUS_SCHEMES: tuple[int, ...] = (14, 94, 95, 96)

#: The shallow schemes the engine scales: UW (2) hands its vapour over with
#: (1+qv)^2 like Zhang-McFarlane, GRIMS (3) closes on the moist mass, NCEP
#: (4) on the Arakawa-Schubert schemes'.  Deng (5) and SAMF (6) hand theirs
#: over on the dry mass.
SHALLOW_DRY_MASS_SCHEMES: tuple[int, ...] = (2, 3, 4)

#: The schemes that hold an event for NCA seconds: Kain-Fritsch (1), KF-CuP
#: (10), multi-scale KF (11) and the previous Kain-Fritsch (99).
CUMULUS_HOLD_SCHEMES: tuple[int, ...] = (1, 10, 11, 99)

#: Every correction this engine carries.  Order is the receipt order.
CORRECTIONS: tuple[Correction, ...] = (
    Correction(
        finding="WB1",
        keys=("thompson_cloud_surface_booking",),
        summary=(
            "Thompson cloud water settled out of the lowest level booked in "
            "its own accumulated total (CLOUDNC) instead of vanishing; rain "
            "and the atmosphere unchanged"),
        # Classic Thompson (8) and aerosol-aware Thompson (28) both drop the
        # cloud water their fallout takes out of the lowest level.
        carriers=(("mp_physics", (8, 28, 38)),),
    ),
    Correction(
        finding="WB4",
        keys=("ntiedtke_dry_mass_coupling", "cumulus_dry_mass_coupling",
              "cumulus_rain_ends_with_hold", "shallow_dry_mass_coupling"),
        summary=(
            "New Tiedtke water tendencies mapped from the scheme's moist "
            "frame mass dp/g = m_dry*(1+qv) onto dry mass (x(1+qv)); vapour "
             "forcing given per unit of the same moist mass (/(1+qv)); the "
             "Kain-Fritsch family's, Grell-Freitas's, Betts-Miller-"
             "Janjic's, CAM's Zhang-McFarlane's, the original Tiedtke's and "
             "the Arakawa-Schubert schemes' water tendencies mapped onto dry "
             "mass; Kain-Fritsch rain stops when its tendencies do; UW, GRIMS "
             "and NCEP shallow convection's water mapped onto dry mass"),
         carriers=(("cu_physics", (16, *CUMULUS_DRY_MASS_POWER,
                                   *CUMULUS_VAPOUR_DRY_MASS_POWER,
                                   *TIEDTKE_DRY_MASS_SCHEMES,
                                   *SAS_CUMULUS_SCHEMES, 99)),
                   ("shcu_physics", SHALLOW_DRY_MASS_SCHEMES)),
    ),
    Correction(
        finding="WB5",
        keys=("wsm6_conservative_surface", "wdm6_conservative_surface",
              "wsm3_conservative_surface", "wsm5_conservative_surface",
              "wsm7_conservative_surface"),
        summary=(
            "WSM3, WSM5, WSM6, WSM7 and WDM6 below-ground partial cell booked "
            "with the remap's own piecewise-linear profile instead of the "
            "flat cell mean"),
        # Every scheme with a port of WRF's nislfv_rain_plm.  WSM6R (106)
        # falls out by explicit flux, and TEMPO books the straddling cell
        # with its own profile already: neither carries it.
        carriers=(("mp_physics", (3, 4, 6, 16, 24)),),
    ),
    Correction(
        finding="HN1",
        keys=("hydrometeor_handover_numbers",),
        summary=(
            "Hydrometeor number handed over with its mass: a number at zero "
            "(or, for Morrison, far under its limiter) beside a handed-over "
            "mass is diagnosed from the mass with the child scheme's "
            "relations, and a specified ring forces the number back with "
            "its mass; P3 and ISHMAEL get the number of the mass a "
            "convection scheme feeds them alone, too"),
        # Thompson (8, 28): the ring force-back and the downscale closure;
        # Morrison (10, 40), CAM 5.1 Morrison-Gettelman (11), Thompson
        # graupel-hail (38) and TEMPO (900): the prep, downscale and ring
        # closure; P3 (50 to 53) and ISHMAEL (55):
        # those, and the number of the mass a convection scheme feeds them
        # (woof/core/fed_numbers.py).
        carriers=(("mp_physics", (8, 10, 11, 28, 38, 40, 50, 51, 52, 53, 55,
                                  900)),),
    ),
    Correction(
        finding="SN1",
        keys=("noahmp_melt_reset_esat",),
        summary=(
            "Noah-MP land snowmelt reset (snow deeper than 5 cm, ground "
            "solved above freezing, TG set to 273.16 K) evaluates the ground "
            "evaporation, and bare-ground QSFC, at the reset temperature, as "
            "WRF's own glacier reset does, instead of at the discarded warmer "
            "TG; that stale value overstated evaporation from sunlit melting "
            "snow and drove the vegetated 2 m mixing ratio to zero or below"),
        carriers=(("sf_surface_physics", (4,)),),
    ),
    Correction(
        finding="MY1",
        keys=("mynn_fixes_v61",),
        summary=(
            "MYNN dew and frost limited, not deleted: a downward surface "
            "vapour flux is kept unless it would take the lowest layer below "
            "1e-8 kg/kg (NCAR/MYNN-EDMF v6.1.1 f3c9d9e), with the other "
            "upstream MYNN v6.1 fixes of the WRF 4.6.1 lineage (surface "
            "density virtual-temperature factor, ground-Exner surface theta, "
            "PBL-height search start, no surface-layer cold-start reset on a "
            "cycled start)"),
        # Every MYNN generation but GSD 4.1 limits the flux this way
        # (CARRIER_GENERATIONS below).
        carriers=(("bl_pbl_physics", (5,)),),
    ),
    Correction(
        finding="ML1",
        keys=("mynn_boulac_down_sign", "pbl_boulac_down_sign"),
        summary=(
            "BouLac downward mixing length (MYNN, the BouLac PBL and the "
            "k-epsilon PBL): in a layer of exactly constant theta the last "
            "step of the sinking parcel takes the sign of the bbb -> 0 limit, "
            "(e - zdo_sup)/(beta*(theta(iz) - theta(izz))), as NCAR/MYNN-EDMF "
            "v6.1.1 (399f50f) and wrf-model/WRF PR 2431 do, instead of WRF's "
            "opposite sign, which made it negative and the downward length "
            "short by twice it"),
        # MYNN (5) through bl_mynn_mixlength = 1 (first key); WRF's BouLac
        # (8) and k-epsilon (17) PBL schemes carry the same downward loop
        # with the same sign (second key).
        carriers=(("bl_pbl_physics", (5, 8, 17)),),
    ),
    Correction(
        finding="MY2",
        keys=("mynn_column_mass",),
        summary=(
            "MYNN transport that keeps the column's water: GSD MYNN 4.1's "
            "diffusion and plume fluxes of TKE, heat, water and momentum "
            "carry the air density, with no exchange into the top layer the "
            "solve never updates; WRF 4.7.1's and 4.8.0's water returns to "
            "mixing ratio with the dry-air factor the solve conserves"),
        # GSD 4.1 and the two generated WRF generations (CARRIER_GENERATIONS).
        carriers=(("bl_pbl_physics", (5,)),),
    ),
    Correction(
        finding="MY3",
        keys=("mynn_fill_heat_once",),
        summary=(
            "MYNN moisture repair heats its layer once: theta is built from "
            "the mixed thl and condensate before the repair, which adds the "
            "latent heat of its own cloud-water, ice or snow fill, as "
            "NCAR/MYNN-EDMF e4476911 (v6.1.0) does, instead of after it, "
            "where the heat of a cloud-water or ice fill was in both thl and "
            "the filled condensate"),
        # Every MYNN generation (CARRIER_GENERATIONS); the key is compiled
        # into wrf_461 and gsd_41 (KEY_UNREAD names the other two).
        carriers=(("bl_pbl_physics", (5,)),),
    ),
    Correction(
        finding="GF1",
        keys=("gf_closed_column",),
        summary=(
            "Grell-Freitas closes its column: the heat that froze the "
            "convection's ice is given to the air, as the heat that melts it "
            "is taken; no heat is made from wind energy the wind keeps; the "
            "older scheme's evaporated rain is taken from the rain, not "
            "added; each model layer receives what the scheme booked for it; "
            "Grell-Devenyi and Grell 3D weigh each layer with its own air, not the layer "
            "below's, and their downdraft and rain take what they carry"),
        # Both generations of cu_physics = 3 (cu_gf_version), Grell 3D and Grell-Devenyi.
        carriers=(("cu_physics", (3, 5, 93)),),
    ),
    Correction(
        finding="TK1",
        keys=("tiedtke_closed_budget",),
        summary=(
            "The original Tiedtke rains what it takes from the column: a "
            "downdraft evaporates no more rain than there is, rain and snow "
            "that run out are supplied by each other with the heat of "
            "fusion, and cloud water lifted through the freezing level "
            "warms the layer it freezes in instead of cooling it"),
        # New Tiedtke (16) is another code (module_cu_ntiedtke.F) and closes.
        carriers=(("cu_physics", (6,)),),
    ),
    Correction(
        finding="KF2",
        keys=("kf_closed_heat",),
        summary=(
            "The Kain-Fritsch schemes keep the heat of their column: what the "
            "melting of their snow and the mixing of their downdraft lose or "
            "make goes into the air the downdraft leaves behind"),
        carriers=(("cu_physics", CUMULUS_HOLD_SCHEMES),),
    ),
    Correction(
        finding="SA1",
        keys=("sas_closed_budget", "nscv_closed_budget"),
        summary=(
            "The Arakawa-Schubert schemes and NCEP's shallow convection keep "
            "the water and heat of their column: the air a plume gives up "
            "takes its condensate along, a downdraft evaporates with its own "
            "layer's mass flux, and ice left in the air brings the heat that "
            "froze it"),
        carriers=(("cu_physics", SAS_CUMULUS_SCHEMES),
                  ("shcu_physics", (4,))),
    ),
    Correction(
        finding="UW1",
        keys=("uwshcu_surface_rain",),
        summary=(
            "UW shallow convection's rain reaches the ground whole: WRF "
            "divides its rate by the time step a second time"),
        carriers=(("shcu_physics", (2,)),),
    ),
)


def _thompson_repaired(values: Mapping) -> bool:
    """RCON and WRF 4.4's Thompson take the repair in every process that is not strict; the others with the
    closed limiter's text (woof.core.thompson_closed)."""
    if (_selector_value(values, "mp_physics") == 29
            or values.get("thompson_version") == "wrf_44"):
        return _not_strict(values)
    from woof.core import thompson_closed
    return thompson_closed.enabled()


def _not_strict(values: Mapping) -> bool:
    from woof.numerics import is_strict
    return not is_strict()


def _plume_buoyancy(values: Mapping) -> bool:
    """WOOF_MYNN_W30=1 (experimental) replaces the statement in the 4.6.1 and gsd_41 texts by one that never had the fault."""
    from woof.core import mynn_w30
    return _not_strict(values) and not (mynn_w30.enabled() and values.get("bl_mynn_version") != "wrf_471")


#: Corrections that are part of the compiled text and have no key: the row,
#: the other selections a configuration needs to reach the statement (a value,
#: or any of several), and whether this process compiles it repaired.  TEMPO (900) has WB14 in its own
#: headers; its closed limiter always held the cloud fall.
TEXT_CORRECTIONS: tuple[tuple[Correction, tuple[tuple[str, object], ...], object], ...] = (
    (Correction(
        finding="WB14", keys=(),
        summary=(
            "Thompson snow and graupel melt by the vapour density of the air "
            "around them, not its mixing ratio"),
        carriers=(("mp_physics", (8, 28, 29, 38)),)), (), _thompson_repaired),
    (Correction(
        finding="WB15", keys=(),
        summary=(
            "Thompson cloud water falls no further than its layer in one "
            "step, so a thin fog hands on no more water than it holds"),
        carriers=(("mp_physics", (8, 28, 29, 38)),)), (), _thompson_repaired),
    (Correction(
        finding="MY7", keys=(),
        summary=(
            "WRF 4.8.0's MYNN gives the cloud in its plumes and downdrafts "
            "the temperature exner * theta"),
        carriers=(("bl_pbl_physics", (5,)),)), (("bl_mynn_version", "wrf_480"),), _not_strict),
    (Correction(
        finding="MY8", keys=(),
        summary=(
            "WRF 4.8.0's MYNN leaves the water-friendly aerosol over the sea "
            "at what the wind brought, as it does over land"),
        carriers=(("bl_pbl_physics", (5,)),)),
     (("bl_mynn_version", "wrf_480"), ("bl_mynn_mixaerosols", 1)), _not_strict),
    (Correction(
        finding="MY10", keys=(),
        summary=(
            "MYNN before WRF 4.8.0 weighs the cloud of its plumes with their "
            "potential temperature, thl + Lv/(cp*exner)*qc"),
        carriers=(("bl_pbl_physics", (5,)),)),
     (("bl_mynn_version", (None, "wrf_461", "gsd_41", "wrf_471")),), _plume_buoyancy),
)


def text_corrections(cfg) -> list[str]:
    """The findings of :data:`TEXT_CORRECTIONS` whose repaired statement this configuration's schemes run here."""
    names = ("mp_physics", "bl_pbl_physics", "thompson_version", "bl_mynn_version", "bl_mynn_mixaerosols")
    values = {n: cfg[n] for n in names if n in cfg} if isinstance(cfg, Mapping) else {
        n: getattr(cfg, n) for n in names if hasattr(cfg, n)}
    return [c.finding for c, also, repaired in TEXT_CORRECTIONS
            if any(_selector_value(values, selector) in schemes for selector, schemes in c.carriers)
            and all(values.get(n) in (v if isinstance(v, tuple) else (v,)) for n, v in also) and repaired(values)]


#: Finding -> ``(selector, absent value, values)``: a carrier that is a
#: scheme generation, not a scheme number.  The finding is carried only when
#: the run's generation selector is one of ``values`` (an absent selector
#: reads as ``absent value``, its RunConfig default, since the checkpoint
#: echo drops it there).
CARRIER_GENERATIONS: Mapping[str, tuple[str, str, tuple[str, ...]]] = {
    # MY1: wrf_461 (kernels/mynn_pbl.cu), wrf_471 and wrf_480
    # (data/mynn471, data/mynn480 model.cu) all hold the limiter;
    # gsd_41 adds dtz*flqv with its sign (kernels/mynn_pbl.cu MYNN_GSD41).
    "MY1": ("bl_mynn_version", "wrf_461", ("wrf_461", "wrf_471", "wrf_480")),
    # MY2: gsd_41's transport has no air density; wrf_471's and wrf_480's
    # wrapper does not close.  wrf_461's does.
    "MY2": ("bl_mynn_version", "wrf_461", ("gsd_41", "wrf_471", "wrf_480")),
    # MY3: wrf_461 and gsd_41 (its default cloud-tendency form) and wrf_471
    # repair into thl and rebuild theta after; wrf_480 rebuilds it from the
    # pre-mixing cloud.
    "MY3": ("bl_mynn_version", "wrf_461", ("wrf_461", "gsd_41", "wrf_471", "wrf_480")),
}

#: Key -> ``(selector, absent value, values)``: a key read only under one
#: scheme generation as well as under its :data:`KEY_SCOPE` scheme.
KEY_GENERATIONS: Mapping[str, tuple[str, str, tuple[str, ...]]] = {
    # The v6.1 fixes are marked edits of the wrf_461 unit; the other
    # generations are other sources and never read the key.
    "mynn_fixes_v61": ("bl_mynn_version", "wrf_461", ("wrf_461",)),
    "mynn_column_mass": ("bl_mynn_version", "wrf_461", ("gsd_41", "wrf_471", "wrf_480")),
}

#: Key -> ``(selector, values)``: the scheme selection under which the key is
#: read at all.  Outside it the key reaches nothing, so the checkpoint echo
#: and the configuration digest drop it (woof/io/restart.py) and a run whose
#: schemes never read it echoes and digests as it did before the key.
KEY_SCOPE: Mapping[str, tuple[str, tuple[int, ...]]] = {
    "ntiedtke_dry_mass_coupling": ("cu_physics", (16,)),
    "cumulus_dry_mass_coupling": (
        "cu_physics", (*CUMULUS_DRY_MASS_POWER, *CUMULUS_VAPOUR_DRY_MASS_POWER,
                       *TIEDTKE_DRY_MASS_SCHEMES, *SAS_CUMULUS_SCHEMES)),
    "shallow_dry_mass_coupling": ("shcu_physics", SHALLOW_DRY_MASS_SCHEMES),
    "cumulus_rain_ends_with_hold": ("cu_physics", CUMULUS_HOLD_SCHEMES),
    "wsm6_conservative_surface": ("mp_physics", (6,)),
    "wdm6_conservative_surface": ("mp_physics", (16,)),
    "wsm3_conservative_surface": ("mp_physics", (3,)),
    "wsm5_conservative_surface": ("mp_physics", (4,)),
    "wsm7_conservative_surface": ("mp_physics", (24,)),
    # Classic (8), aerosol-aware (28), and graupel-hail (38) Thompson
    # all book settled cloud. Scope must include every writer so restart
    # allocates and restores the carried total before the first step.
    "thompson_cloud_surface_booking": ("mp_physics", (8, 28, 38)),
    # HN1: the schemes whose number moments the handover closure writes.
    "hydrometeor_handover_numbers": (
        "mp_physics", (8, 10, 11, 28, 38, 40, 50, 51, 52, 53, 55, 900)),
    # SN1: VEGE_FLUX/BARE_FLUX (and GECROS's VEGE_FLUX) of Noah-MP.
    "noahmp_melt_reset_esat": ("sf_surface_physics", (4,)),
    # MY1: the MYNN PBL, at the wrf_461 generation (KEY_GENERATIONS).  The
    # surface-layer part (S1) runs only beside it.
    "mynn_fixes_v61": ("bl_pbl_physics", (5,)),
    # ML1: the two mixing-length kernels of the wrf_461/gsd_41 MYNN unit.
    "mynn_boulac_down_sign": ("bl_pbl_physics", (5,)),
    # ML1's second key: the BouLac (8) and k-epsilon (17) length kernels.
    "pbl_boulac_down_sign": ("bl_pbl_physics", (8, 17)),
    # MY2: the MYNN PBL, off wrf_461 (KEY_GENERATIONS).
    "mynn_column_mass": ("bl_pbl_physics", (5,)),
    # MY3: the tendency kernel of the wrf_461/gsd_41 MYNN unit.
    "mynn_fill_heat_once": ("bl_pbl_physics", (5,)),
    # GF1: the Grell adapters (woof/core/gfl.py, woof/core/gf.py, woof/core/g3.py).
    "gf_closed_column": ("cu_physics", (3, 5, 93)),
    # TK1: the original Tiedtke's column kernel.
    "tiedtke_closed_budget": ("cu_physics", (6,)),
    # KF2: the column kernels of the four Kain-Fritsch schemes.
    "kf_closed_heat": ("cu_physics", CUMULUS_HOLD_SCHEMES),
    # SA1: the Arakawa-Schubert kernels, and the shallow one's.
    "sas_closed_budget": ("cu_physics", SAS_CUMULUS_SCHEMES),
    "nscv_closed_budget": ("shcu_physics", (4,)),
    # UW1: the rain UW shallow convection leaves at the ground.
    "uwshcu_surface_rain": ("shcu_physics", (2,)),
}

#: Key -> ``(selector, values)``: selections inside :data:`KEY_SCOPE` under
#: which the key is still not read, because that code path has no build of
#: the correction.  A finding whose carrier runs there is listed as
#: uncorrected, never as applied.
KEY_UNREAD: Mapping[str, tuple[str, tuple[str, ...]]] = {
    "mynn_boulac_down_sign": ("bl_mynn_version", ("wrf_471", "wrf_480")),
    "mynn_fill_heat_once": ("bl_mynn_version", ("wrf_471", "wrf_480")),
}


def _key_unread(key: str, values) -> bool:
    unread = KEY_UNREAD.get(key)
    if unread is None:
        return False
    selector, names = unread
    value = (values.get(selector) if isinstance(values, Mapping)
             else getattr(values, selector, None))
    return value in names


def _generation_matches(rule, values: Mapping) -> bool:
    selector, absent, allowed = rule
    value = values.get(selector, absent)
    return (absent if value is None else value) in allowed


def key_in_scope(key: str, values: Mapping) -> bool:
    """Is correction ``key`` read under the scheme selection in ``values``
    (a configuration echo or ``dataclasses.asdict`` of a RunConfig)?"""
    selector, schemes = KEY_SCOPE[key]
    try:
        if int(values.get(selector, 0) or 0) not in schemes:
            return False
    except (TypeError, ValueError):
        return True
    if _key_unread(key, values):
        return False
    rule = KEY_GENERATIONS.get(key)
    return rule is None or _generation_matches(rule, values)


#: Every selector :func:`key_in_scope` and the carrier rules read.
SCOPE_SELECTORS: tuple[str, ...] = tuple(dict.fromkeys(
    [selector for selector, _ in KEY_SCOPE.values()]
    + [rule[0] for rule in KEY_GENERATIONS.values()]
    + [rule[0] for rule in CARRIER_GENERATIONS.values()]
    + [selector for selector, _ in KEY_UNREAD.values()]))


def _scope_values(cfg) -> dict:
    """The scope selectors of a RunConfig, or of a mapping, as a mapping
    (an absent one is left out, so it reads as its absent value)."""
    if isinstance(cfg, Mapping):
        return {name: cfg[name] for name in SCOPE_SELECTORS if name in cfg}
    return {name: getattr(cfg, name) for name in SCOPE_SELECTORS
            if hasattr(cfg, name)}


#: Correction keys that change no prognostic word, only what the run books
#: (WB1 adds the CLOUDNC total; rain and the atmosphere are bit-identical).
#: They are output-only switches like woof.checkpoint_identity's
#: CONFIG_DIAGNOSTIC_FIELDS, of which they are members: a resume may change
#: them, they bind no checkpoint, digest, fingerprint or prepared cache, and
#: they leave the checkpoint echo and the public documents, so the 2.9.0
#: default moves no Thompson run's identity.  The run receipt's correct_mode
#: block still records them.
OUTPUT_ONLY_KEYS: tuple[str, ...] = ("thompson_cloud_surface_booking",)


CORRECTIONS_BY_FINDING: Mapping[str, Correction] = {
    c.finding: c for c in CORRECTIONS}
CORRECTION_KEYS: tuple[str, ...] = tuple(
    key for c in CORRECTIONS for key in c.keys)
#: Key -> the finding it belongs to.
FINDING_BY_KEY: Mapping[str, str] = {
    key: c.finding for c in CORRECTIONS for key in c.keys}


@dataclass(frozen=True)
class CorrectModeResolution:
    """The mode as one run resolved it."""

    mode: str
    skipped: tuple[str, ...]
    applied: tuple[str, ...]
    #: ``STRICT_FORCED_BY`` when a strict process forced exact; else None.
    forced_by: str | None = None
    #: The keys that are on, when read back from a configuration
    #: (:func:`resolution_of`); None means every key of every applied finding.
    keys_on: tuple[str, ...] | None = None

    @property
    def settings(self) -> dict[str, bool]:
        """RunConfig assignments for EVERY correction key: True for an
        applied finding, False otherwise.  Exact mode authors them all False,
        so the resolution is the same whatever the RunConfig defaults are."""
        return {key: c.finding in self.applied
                for c in CORRECTIONS for key in c.keys}

    def receipt(self) -> dict:
        keys_on = (self.keys_on if self.keys_on is not None else tuple(
            key for f in self.applied
            for key in CORRECTIONS_BY_FINDING[f].keys))
        receipt = {
            "schema": "gpuwm-correct-mode-v1",
            "physics.mode": self.mode,
            "physics.correct_skip": list(self.skipped),
            "applied_findings": list(self.applied),
            "keys": {key: True for key in keys_on},
        }
        if self.forced_by is not None:
            receipt["forced_by"] = self.forced_by
        return receipt


EXACT = CorrectModeResolution(mode=PHYSICS_MODE_EXACT, skipped=(), applied=())


def resolve(mode: str | None = None,
            correct_skip: Iterable[str] = (), *,
            source: str = "physics.mode") -> CorrectModeResolution:
    """Resolve ``physics.mode`` + ``physics.correct_skip``.

    ``mode=None`` is the default: correct, or exact (forced, recorded) in a
    strict process.  Refused (by name): an unknown mode, a skip list in exact
    mode (it would read as an arm that does something), an unknown finding
    id, a repeat, and a named ``correct`` in a strict process.
    """

    forced_by = None
    if mode is None:
        mode = PHYSICS_MODE_DEFAULT
        if STRICT:
            forced_by = STRICT_FORCED_BY
    if not isinstance(mode, str) or mode not in PHYSICS_MODES:
        raise ValueError(
            f"{source} = {mode!r} is not a physics mode; known modes: "
            f"{list(PHYSICS_MODES)}")
    if STRICT and mode == PHYSICS_MODE_CORRECT:
        raise ValueError(
            f"{source} = 'correct' in a strict WRF process "
            f"({STRICT_FORCED_BY}): strict mode is the 0 ULP proof of the "
            "matched arithmetic and forces physics.mode = 'exact', so a "
            "corrected run under it would carry a strict label it does not "
            "earn.  Name 'exact', or run without GPUWM_WRF_EXACT.")
    if isinstance(correct_skip, str):
        correct_skip = (correct_skip,)
    skipped: list[str] = []
    for finding in correct_skip:
        if finding in [c.finding for c, *_ in TEXT_CORRECTIONS]:
            raise ValueError(
                f"physics.correct_skip names {finding!r}, which has no key: "
                "it is part of the text every run compiles that is not "
                "strict.  GPUWM_WRF_EXACT=1 runs WRF's words"
                + ("; WOOF_THOMPSON_CLOSED=0 runs them for Thompson 8, 28 "
                   "and 38 alone" if finding in ("WB14", "WB15") else ""))
        if finding not in CORRECTIONS_BY_FINDING:
            raise ValueError(
                f"physics.correct_skip names {finding!r}, which is not a "
                "correction this engine carries; known: "
                f"{sorted(CORRECTIONS_BY_FINDING)}")
        if finding in skipped:
            raise ValueError(
                f"physics.correct_skip names {finding!r} twice")
        skipped.append(finding)
    if mode == PHYSICS_MODE_EXACT:
        if skipped:
            raise ValueError(
                "physics.correct_skip is set while physics.mode = 'exact', "
                "which applies no correction; name the skip list on a "
                "correct-mode arm")
        return (EXACT if forced_by is None else CorrectModeResolution(
            mode=PHYSICS_MODE_EXACT, skipped=(), applied=(),
            forced_by=forced_by))
    applied = tuple(c.finding for c in CORRECTIONS if c.finding not in skipped)
    return CorrectModeResolution(
        mode=mode, skipped=tuple(skipped), applied=applied)


def resolution_of(cfg) -> CorrectModeResolution:
    """The mode a :class:`woof.config.RunConfig` (or any object carrying
    the keys) resolves to, read back from its keys: the run receipt's record
    of what actually ran.  A finding with any key on is applied (``keys``
    in the receipt names exactly which keys were on, so a single-key arm of
    a finding that spans several schemes reads as what it is); a finding
    with every key off is skipped.  No finding applied is exact, with
    ``forced_by`` in a strict process."""

    applied: list[str] = []
    skipped: list[str] = []
    keys_on: list[str] = []
    for c in CORRECTIONS:
        on = [key for key in c.keys if getattr(cfg, key, False) is True]
        if on:
            applied.append(c.finding)
            keys_on.extend(on)
        else:
            skipped.append(c.finding)
    if not applied:
        return (CorrectModeResolution(
            mode=PHYSICS_MODE_EXACT, skipped=(), applied=(),
            forced_by=STRICT_FORCED_BY) if STRICT else EXACT)
    return CorrectModeResolution(
        mode=PHYSICS_MODE_CORRECT, skipped=tuple(skipped),
        applied=tuple(applied), keys_on=tuple(keys_on))


def _selector_value(cfg, selector: str) -> int | None:
    value = (cfg.get(selector, 0) if isinstance(cfg, Mapping)
             else getattr(cfg, selector, 0))
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return None


def uncorrected(cfg) -> list[str]:
    """Findings this configuration's schemes carry
    (:attr:`Correction.carriers`) that no key in scope for those schemes
    corrects, while the run is in correct mode and the finding is not
    skipped.

    Empty for every shipped scheme once each carrier has a key; a finding
    listed here ran its defect although the mode is correct.  An exact run,
    and a finding named in ``physics.correct_skip``, list nothing: there the
    defect is what the run asked for."""

    resolution = resolution_of(cfg)
    if resolution.mode != PHYSICS_MODE_CORRECT:
        return []
    out: list[str] = []
    values = _scope_values(cfg)
    for c in CORRECTIONS:
        if c.finding in resolution.skipped:
            continue
        generation = CARRIER_GENERATIONS.get(c.finding)
        if generation is not None and not _generation_matches(generation, values):
            continue
        for selector, schemes in c.carriers:
            value = _selector_value(cfg, selector)
            if value not in schemes:
                continue
            if not any(KEY_SCOPE[key][0] == selector
                       and value in KEY_SCOPE[key][1]
                       and key_in_scope(key, values) for key in c.keys):
                out.append(c.finding)
                break
    return out


def uncorrected_notice(configs: Mapping[int, object]) -> str | None:
    """One run-log line naming every correct-mode domain whose schemes carry
    a finding with no correction (:func:`uncorrected`), or None."""

    parts = []
    for grid_id, cfg in sorted(configs.items()):
        findings = uncorrected(cfg)
        if findings:
            parts.append(f"d{int(grid_id):02d} {'/'.join(findings)}")
    if not parts:
        return None
    return ("correct mode: no correction yet for " + ", ".join(parts)
            + " under the selected schemes; those findings run the matched "
            "WRF/MPAS arithmetic, and the run receipt lists them as "
            "uncorrected")


def in_effect(cfg) -> dict:
    """The corrections that reached this configuration's arithmetic or
    output: keys that are on AND read by its schemes (:data:`KEY_SCOPE`),
    with their findings.  A correct-mode run whose schemes read no key
    (no WSM3/5/6/7, WDM6, Thompson mp 8 or 28 or New Tiedtke) has none in
    effect and ran the matched arithmetic, though its mode is correct.
    The findings of :data:`TEXT_CORRECTIONS` that reached it follow."""

    selectors = {selector: getattr(cfg, selector, 0)
                 for selector, _ in KEY_SCOPE.values()}
    selectors.update({name: value for name, value in _scope_values(cfg).items()
                      if name not in selectors})
    keys = [key for c in CORRECTIONS for key in c.keys
            if getattr(cfg, key, False) is True and key_in_scope(key, selectors)]
    return {"findings": [c.finding for c in CORRECTIONS
                         if any(key in keys for key in c.keys)]
            + text_corrections(cfg),
            "keys": keys}


def run_receipt(configs: Mapping[int, object]) -> dict:
    """The run receipt's ``correct_mode`` block: per domain, the mode its
    RunConfig resolved to (:func:`resolution_of`), the corrections in
    effect under its schemes (:func:`in_effect`), plus this process's
    default.  Every forecast receipt carries it, so a run says which
    arithmetic it ran rather than leaving it to the defaults of the build
    that reads it later (and a strict run says exact was forced)."""

    return {
        "schema": "gpuwm-correct-mode-run-v2",
        "default": PHYSICS_MODE_DEFAULT,
        **({"forced_by": STRICT_FORCED_BY} if STRICT else {}),
        "domains": {str(int(grid_id)): _domain_receipt(cfg)
                    for grid_id, cfg in sorted(configs.items())},
    }


def _domain_receipt(cfg) -> dict:
    """One domain's block.  ``applied_findings`` names only the findings
    whose correction reached this domain's schemes (v2; v1 listed every
    finding with a key on, so a WSM5 domain read as WB1/WB4/WB5 applied),
    and ``uncorrected`` the findings its schemes carry with no correction."""

    effect = in_effect(cfg)
    block = {**resolution_of(cfg).receipt(), "in_effect": effect,
             "uncorrected": uncorrected(cfg)}
    block["applied_findings"] = [f for f in block["applied_findings"]
                                 if f in effect["findings"]]
    return block


__all__ = [
    "CARRIER_GENERATIONS", "CORRECTIONS", "CORRECTIONS_BY_FINDING",
    "CORRECTION_KEYS",
    "CORRECT_KEYS_DEFAULT", "Correction", "CorrectModeResolution", "EXACT",
    "FINDING_BY_KEY", "KEY_GENERATIONS", "KEY_SCOPE", "KEY_UNREAD",
    "OUTPUT_ONLY_KEYS", "PHYSICS_MODES", "SCOPE_SELECTORS",
    "PHYSICS_MODE_CORRECT",
    "PHYSICS_MODE_DEFAULT", "PHYSICS_MODE_EXACT", "STRICT",
    "STRICT_FORCED_BY", "TEXT_CORRECTIONS", "in_effect", "key_in_scope",
    "resolution_of", "resolve",
    "run_receipt", "text_corrections", "uncorrected", "uncorrected_notice",
]

"""The RUC soil column's compile-time geometry tier.

``woof/core/kernels/ruc.cu`` sizes every per-thread soil scratch array from
``RUC_NZS`` and selects its level table with the same macro.  This module is
the one place that decides what ``RUC_NZS`` a given soil geometry compiles
with, and it is the RUC analogue of the ``WPHI_MAX_LEV`` ladder that
:mod:`woof.core.acoustic` owns for the implicit w''-phi'' solve.

WHY THIS IS ITS OWN MODULE, and not three functions in
:mod:`woof.core.ruc_gpu` where the launchers that use them live:
``ruc_gpu`` imports CuPy at module scope, so importing it requires a CuPy
install.  The whole value of :func:`ruc_kernel_source` is that the string
NVRTC will receive can be digested, preprocessed and compiled to PTX on a
box with no CuPy and no card -- that is what makes the nine-level
bit-identity claim in ``tests/test_ruc_nzs_tier.py`` a measurement rather
than an assertion.  A tier helper that can only be imported next to a GPU
cannot carry that proof, so the tier lives here, beside the contract, and
``ruc_gpu`` imports it.  :mod:`woof.core.kernels` is CuPy-free to import
for the same reason (its ``import cupy`` calls are inside the loaders).
"""

from __future__ import annotations

import contextlib
import contextvars

from woof.core.kernels import (get_kernel, get_kernel_int_defines,
                                module_source, module_source_int_defines)
from woof.core.ruc_contract import (NUM_SOIL_LAYERS,
                                     WRF_SUPPORTED_NUM_SOIL_LAYERS)

#: The RUC translation unit's name in :mod:`woof.core.kernels`.
RUC_MODULE = "ruc"

#: SOILPROP's two WRF lineages, by name (``RunConfig.ruc_soilprop``).
#:
#: ``wrf_45``: WRF v4.0 to v4.5 ``phys/module_sf_ruclsm.F`` SOILPROP
#: (v4.5.2 :6154, :6213-6216, :6245), byte-identical in the operational
#: RAP/HRRR branch (:6343, :6402-6407, :6434).  Soil-water diffusivity and
#: hydraulic conductivity are normalised by the moisture above the residual,
#: ``(theta - qmin) / (theta_sat - qmin)``, and Johansen's mineral
#: conductivity is 2.0 at every quartz fraction.
#:
#: ``wrf_461``: WRF v4.6.1 (:6198-6202, :6261-6267, :6289): total moisture
#: over porosity, and 3.0 below 20 percent quartz.  In dry soil this
#: diffusivity is 2.5 to 8 times the v4.5 value.  MEASURED on a 3 km
#: afternoon cut of a native operational-HRRR start (2026-10-02 21Z, 106,671
#: land cells): the top soil level rose from 0.161 to 0.187 m3/m3 in the first
#: hour, fed from the levels below, where the operational model's own top
#: level fell to 0.157; latent heat flux 207 W/m2 against its 142.  Kept
#: selectable by name for WRF v4.6.1 column parity; it is not the default.
#:
#: Two layers, two defaults, on purpose.  The forecast runtime
#: (``ruc_lsm_step``, the fused step, every loader in this module) defaults
#: to ``wrf_45`` and is always handed ``RunConfig.ruc_soilprop``.  The
#: transcription leaves under it (``woof.core.ruc`` and ``ruc_gpu``:
#: ``soilprop``, ``soil``, ``snowsoil``, ``sfctmp``, ``LSMRUC``) default to
#: ``wrf_461``, the lineage their WRF v4.6.1 oracles were recorded with, so a
#: bare leaf call is still the oracle's arithmetic; the runtime passes the
#: name at every call it makes into them.
RUC_SOILPROP_FORMS = ("wrf_45", "wrf_461")
RUC_SOILPROP_DEFAULT = "wrf_45"

#: LSMRUC's cold start of the ground vapour and condensate (QVG, QCG) when
#: the run starts without them (``RunConfig.ruc_qvg_cold_start``).
#:
#: ``air``: the operational RAP/HRRR branch, ``module_sf_ruclsm.F:479-483``
#: there: an invalid QVG takes the lowest-level vapour and QCG becomes 0; the
#: branch has no separate QCG check.  Its comment gives the reason: QSG times
#: MAVAIL is a bad approximation where MAVAIL is very low.  No public WRF
#: carries it.
#:
#: ``wrf``: public WRF v4.6.1 ``:505-514`` (v4.5.2 ``:481`` alike): an
#: invalid QCG takes the lowest-level condensate, an invalid QVG takes
#: saturation at the skin times moisture availability.
#:
#: Generic forecasts default to ``wrf``. The operational namelist importer
#: and configuration recipe explicitly select ``air``. SOILTEMP's energy
#: balance carries the vapour storage of the constant-flux layer from OLD QVG
#: (``xlv*r210*qvg`` with ``r211 = 0.5*conflx/delt``, ten to thirty times
#: the exchange coefficient at a 12 to 20 s step), so the first steps tie
#: the skin to whatever QVG the start supplied.  The branch's fallback is
#: rarely run there (it cycles QVG); every woof forecast is a cold start.
#: MEASURED, the RUC runtime fixture (moist loam, 12 s step): ``air`` puts
#: the first-step skin at 296.3 K against 302.2 K, sensible heat at -105
#: against +58 W/m2, and after 20 steps the skin is still 2.7 K colder.
#: MEASURED, a 3 km cut of a native operational-HRRR start (106,671 land
#: cells): ``air`` moves the 2 m dewpoint by -0.013 / -0.016 K at f01 / f02
#: of a 21Z start and by +0.018 K of an 06Z start against the operational
#: model's own files.
RUC_QVG_COLD_START_FORMS = ("air", "wrf")
RUC_QVG_COLD_START_DEFAULT = "wrf"

#: How SFCDIAGS_RUCLSM writes T2, TH2 and Q2 (``RunConfig.ruc_2m_diagnostic``).
#:
#: ``flux``: public WRF ``module_sf_sfcdiags_ruclsm.F:53-146``, the flux form,
#: and the default.
#:
#: ``log_profile``: adds the block the operational RAP/HRRR branch carries at
#: ``:150-179`` there and no public WRF 3.9 to 4.7.1 has.  With dT = T1 - TSK,
#: dQ = qlev1 - QSFCmr and dz1 = half the lowest layer: where dT > 0,
#: fh = min(max(1 - dT/10, 0.01), 1) and fac = log(2.05/(0.05 + fh)) /
#: log((dz1 + 0.05)/(0.05 + fh)), T2 = TSK + fac*(T1 - TSK) and TH2 from it;
#: where dQ > 0, the same with fh from dQ/0.003, Q2 = QSFCmr + fac*(qlev1 -
#: QSFCmr), with no saturation cap.  Elsewhere the flux values stand.
#:
#: MEASURED on a 3 km cut of a native operational-HRRR start (106,671 land
#: cells), against the operational model's own files: on an 06Z start (97
#: percent of land stable) it lowers T2 by 0.33 to 0.36 K, which moves the
#: mean from -0.03 / +0.03 / +0.04 K to -0.39 / -0.32 / -0.29 K at f01 to
#: f03, and moves the 2 m dewpoint by -0.008 to -0.011 K; on a 21Z start it
#: lowers T2 by 0.06 / 0.14 K and leaves Q2 unchanged.
#: MEASURED from the operational files alone (HRRR 14 Dec 2026 15Z, f00 to
#: f03, off and over Washington and Oregon): this block, fed HRRR's own
#: skin, lowest-level temperature and lowest mass level height, gives
#: HRRR's own TMP:2 m to a median within 0.01 K over the sea and 0.025 K
#: over land, counted where the lowest level is warmer than the skin
#: (5,298-5,393 of 5,705 sea cells and 6,776-9,926 of 10,165 land cells
#: per lead; elsewhere the block leaves T2 as the flux form wrote it;
#: tests/test_ruc_2m_log_profile_matches_hrrr.py repeats it on 24
#: columns).  So HRRR's 2 m temperature is this block, and the match
#: above is between our flux-form T2 and HRRR's on a different land
#: state.  The flux default stands on station
#: evidence from two cases around Portland, Oregon, run on an unreleased
#: 3.0.15-based tree (not a product claim): with everything else the same,
#: log_profile scored T2 RMSE 1.54 against 1.50 K (106-112 stations, HRRR
#: 14 Dec 2026 15Z start, 2 km, +1 to +6 h) and 1.09 against 1.01 K (41-45
#: stations, HRRR 11 Dec 2026 12Z night start, 1 km), the night bias -0.26
#: against -0.05 K, and about even against 11 moored buoys (0.71 against
#: 0.69 K); 2 m dewpoint within 0.01 K.  Generic forecasts
#: keep the flux default; the operational namelist importer and
#: configuration recipe explicitly select log_profile to reproduce the
#: fork diagnostic block.
RUC_2M_DIAGNOSTIC_FORMS = ("flux", "log_profile")
RUC_2M_DIAGNOSTIC_DEFAULT = "flux"

#: The RUC snow scheme's two WRF lineages (``RunConfig.ruc_snow``).
#:
#: ``wrf_45``: WRF v4.0 to v4.5 SFCTMP, SNOWSOIL and SNOWTEMP, which the
#: operational RAP/HRRR branch carries line for line apart from dead code.
#: Constant snow conductivity 0.265 W/m/K (4.6.1's ``isncond_opt = 1``);
#: snow cover ``min(1, snhei/(2*snhei_crit))`` with the critical depth taken
#: after compaction and new-snow density (4.6.1's ``isncovr_opt = 1``
#: formula, at the branch's position), and not rebuilt after the snow
#: column; fresh-snow albedo kept from the depth on the ground; melt cap
#: independent of the step; melt bookkeeping scaled by cover under the
#: snow mosaic; SNOWFALLAC grown by new snow less its melt; the
#: ``ktau = 1`` snow cover default from snow water; and LSMRUC's MYJ test on
#: CHKLOWQ (the branch's :1083-1087, v4.5.2 :1066), which leaves CHKLOWQ at 1
#: on every land point here because this port's RUC is fail-closed on MYJ.
#: MEASURED against the branch's own LSMRUC (tools/ruc_lsm_gpu_oracle,
#: ``--lineage fork``): before the gate the GPU step wrote 0 on 175 of the
#: 816 CHKLOWQ words (102 columns x 8 steps) where the branch writes 1.
#:
#: ``wrf_461``: WRF v4.6.1 (``isncond_opt = 2``, ``isncovr_opt = 2``), the
#: form every earlier woof build ran and the WRF v4.6.1 oracle pins.
#:
#: The generic forecast and transcription leaves default to ``wrf_461``.
#: The operational namelist importer and configuration recipe select
#: ``wrf_45`` explicitly. The two differ only where there is snow.
RUC_SNOW_FORMS = ("wrf_45", "wrf_461")
RUC_SNOW_DEFAULT = "wrf_461"


def ruc_snow_form(value) -> str:
    """The snow lineage name, or refuse an unknown one by name."""
    if type(value) is not str or value not in RUC_SNOW_FORMS:
        raise ValueError(
            f"RUC ruc_snow={value!r} must be one of {RUC_SNOW_FORMS}: "
            "'wrf_45' is the WRF v4.0-4.5 snow scheme the operational "
            "RAP/HRRR branch carries and 'wrf_461' the WRF v4.6.1 rewrite; "
            "the two differ in snow conductivity, cover, melt and albedo, so "
            "an unknown name cannot select either")
    return value


def ruc_soilprop_form(value) -> str:
    """The SOILPROP lineage name, or refuse an unknown one by name."""
    if type(value) is not str or value not in RUC_SOILPROP_FORMS:
        raise ValueError(
            f"RUC ruc_soilprop={value!r} must be one of {RUC_SOILPROP_FORMS}: "
            "'wrf_45' normalises soil-water diffusivity by the moisture above "
            "the residual (WRF v4.0-4.5, the operational RAP/HRRR form) and "
            "'wrf_461' by total moisture over porosity (WRF v4.6.1); the two "
            "move different water between soil levels, so an unknown name "
            "cannot select either")
    return value


def ruc_qvg_cold_start_form(value) -> int:
    """The kernel selector (1 for ``air``, 0 for ``wrf``), or refuse."""
    if type(value) is not str or value not in RUC_QVG_COLD_START_FORMS:
        raise ValueError(
            f"RUC ruc_qvg_cold_start={value!r} must be one of "
            f"{RUC_QVG_COLD_START_FORMS}: 'air' starts the ground vapour from "
            "the lowest-level air (the operational RAP/HRRR form) and 'wrf' "
            "from saturation at the skin times moisture availability (public "
            "WRF); the two start different surface humidity, so an unknown "
            "name cannot select either")
    return int(value == "air")


def ruc_2m_diagnostic_form(value) -> int:
    """The kernel selector (1 for ``log_profile``, 0 for ``flux``), or refuse."""
    if type(value) is not str or value not in RUC_2M_DIAGNOSTIC_FORMS:
        raise ValueError(
            f"RUC ruc_2m_diagnostic={value!r} must be one of "
            f"{RUC_2M_DIAGNOSTIC_FORMS}: 'flux' writes T2 and Q2 by public "
            "WRF's flux form and 'log_profile' adds the operational RAP/HRRR "
            "branch's logarithmic profile where the air is warmer or moister "
            "than the surface; the two write different 2 m values, so an "
            "unknown name cannot select either")
    return int(value == "log_profile")


#: Experimental, opt-in (``RunConfig.ruc_snow_closure``): the RUC snow
#: energy closure.  Off, the RUC unit compiles exactly the WRF transcription
#: (no define).  On, ``GPUWM_RUC_SNOW_CLOSURE`` compiles the closure arms of
#: ``ruc.cu`` and ``ruc_fused_sfctmp.cuh``: one thermodynamic skin under
#: fractional snow optics (no snow mosaic), a coupled finite-volume snow and
#: soil temperature solve whose skin cannot exceed the melting point while
#: snow is on the ground, melt energy taken from the surface balance, the
#: canopy interception budget in binary64, and a second word of SWE
#: (``ruc_swe_lo``) so the pack's mass closes step by step.  The RUC step
#: sets it for its own duration (:func:`ruc_snow_closure_scope`); every
#: compiled module is keyed by it through :func:`ruc_module_defines`.
_RUC_SNOW_CLOSURE = contextvars.ContextVar("gpuwm_ruc_snow_closure",
                                           default=False)


def ruc_snow_closure_active() -> bool:
    """Whether the RUC step running now takes the snow energy closure."""
    return bool(_RUC_SNOW_CLOSURE.get())


@contextlib.contextmanager
def ruc_snow_closure_scope(on: bool):
    """Compile and run RUC with the snow energy closure while inside."""
    token = _RUC_SNOW_CLOSURE.set(bool(on))
    try:
        yield
    finally:
        _RUC_SNOW_CLOSURE.reset(token)


def _land_fix_on(name: str) -> bool:
    """A land fix by name: ``0`` or ``1``, else on in a fast run through a WOOF-ArWen door."""
    import os
    from woof.core import regional_speed

    raw = os.environ.get(name, "").strip()
    exact = (regional_speed.wrf_exact_requested()
             or regional_speed._mode_now() == "strict")
    if raw not in ("", "0", "1"):
        raise ValueError(f"{name} takes 1 or 0, got {raw!r}")
    if raw == "1" and exact:
        raise ValueError(f"{name}=1 is refused under strict numerics "
                         "and WRF-exact: those runs are WRF's RUC word for word")
    if raw:
        return raw == "1"
    if not os.environ.get(regional_speed.FAST_DEFAULTS_ENV, "").strip():
        return False
    return not (exact or regional_speed._adjoint_attached())


#: ``0`` keeps WRF's canopy drip in a fast run, ``1`` asks for the closed one
#: outside an ArWen door.
CANOPY_DRIP_ENV = "GPUWM_RUC_CANOPY_DRIP"


def canopy_drip_closed() -> bool:
    """Whether RUC keeps the water a full canopy sheds over snow.

    ``module_sf_ruclsm.F`` :1553-1598 takes a quarter of the rain the canopy
    covers out of the infiltrating water and, once the canopy is full, calls
    the surplus drip.  With fresh snow on partial cover it then adds that
    depth (m) to a rate (m/s), which at a 20 s step returns 20 times the
    water; with no fresh snow on a pack it drops the drip.  Where the plant
    cover has fallen to 1% it drops all the leaves still hold, up to 0.5 mm
    (:1573).  On by default in a fast-numerics process that entered one of
    WOOF-ArWen's doors: both reach the ground once (``GPUWM_RUC_CANOPY_DRIP`` in kernels/ruc.cu).
    Strict numerics, ``GPUWM_WRF_EXACT=1`` and the regional adjoint's tape
    keep WRF's words.
    """
    return _land_fix_on(CANOPY_DRIP_ENV)


#: ``0`` joins RUC's skin to the soil as WRF does in a fast run, ``1`` asks for
#: the covered ground outside an ArWen door.
GROUND_COVER_ENV = "GPUWM_RUC_GROUND_COVER"


def ground_cover() -> bool:
    """Whether plants insulate the soil from RUC's skin.

    ``module_sf_ruclsm.F`` (SOILTEMP) joins the skin to the soil 1 cm down with
    the bare soil's conductivity, whatever grows on it: 30 to 100 W/m2/K.  On a
    calm clear night heat from the soil then holds the skin up, and the 2 m
    temperature stays warm.  ECMWF's land surface gives the skin over low
    vegetation a conductance of 10 W/m2/K to the soil and that vegetation a
    cover of 85 % (short grass in tables 8.1 and 8.2 of the IFS documentation,
    Part IV, CY43R1; Viterbo and Beljaars 1995); Noah thins the same path with
    its green cover.  Here 85 % of a cell of grass, crops or forest has that
    conductance in series with the soil's, half of one of shrubs or tundra (the
    same table's 50 %), and nothing of a town, of bare ground or of barren
    tundra, whose green share is the odd garden: with 85 % there too, town airports of the United
    States were 0.6 C colder on clear nights and further from their reports
    (hex, 21 to 22 May 2024, 1,931 airports).
    On by default in a fast-numerics process that entered one of WOOF-ArWen's
    doors.  Bare ground, ice and the snow-covered part of a cell keep WRF's
    path, and so do strict numerics, ``GPUWM_WRF_EXACT=1`` and the regional
    adjoint's tape.
    """
    return _land_fix_on(GROUND_COVER_ENV)


#: ``0`` keeps the snow books of the RUC form a fast run names, ``1`` asks for the closed ones outside an ArWen door.
SNOW_BOOKS_ENV = "GPUWM_RUC_SNOW_BOOKS"


def snow_books() -> bool:
    """Whether the water RUC's snow loses is the water the soil, the runoff, the melt total and the air receive.

    Losses in ``module_sf_ruclsm.F`` and its HRRR form.  Where snow covers less than three quarters of a cell, the
    covered part takes the cell's whole pack, all that melts leaves the cell, and the soil, the runoff and the melt then
    receive it times the cover: of 5 mm on a sunny 5 C day, 0.4 mm reach the ground.  The HRRR form also drops what melts
    at the base of the pack, and multiplies the accumulated melt (ACSNOM) by the cover at every step.  And the pack loses
    vapour, and gains frost, as if no plant stood in it and it covered the cell, where the flux to the air counts the part
    plants leave free: under 40 percent green cover, 1.7 mm leave the pack for each 1 mm the air receives.
    On by default in a fast-numerics process that entered one of WOOF-ArWen's doors; the pace of the melt stays the form's.
    Strict numerics, ``GPUWM_WRF_EXACT=1`` and the regional adjoint's tape keep WRF's words, and the opt-in
    ``ruc_snow_closure`` has books of its own.
    """
    return _land_fix_on(SNOW_BOOKS_ENV) and not ruc_snow_closure_active()


#: ``0`` keeps WRF's soil water in a fast run, ``1`` asks for the closed books outside an ArWen door.
SOIL_BOOKS_ENV = "GPUWM_RUC_SOIL_BOOKS"


def soil_books() -> bool:
    """Whether RUC's soil takes dew once, and gives the air the vapour the air receives.

    ``module_sf_ruclsm.F`` (soilmoist) puts the dew into the water that infiltrates and then adds the same flux again as
    vapour at the surface, so on a dewy night bare ground gains two millimetres for each one the air gives it; under snow
    that leaves some ground bare the soil takes the frost the pack also takes.  By day it takes the vapour out of bare soil
    in proportion to the soil's moisture without the limit the flux to the air has, which is whole from field capacity up,
    so wet soil dries by up to twice what the air receives.
    On by default in a fast-numerics process that entered one of WOOF-ArWen's doors.  Strict numerics,
    ``GPUWM_WRF_EXACT=1`` and the regional adjoint's tape keep WRF's words.
    """
    return _land_fix_on(SOIL_BOOKS_ENV) and not ruc_snow_closure_active()


#: ``0`` keeps WRF's heat in RUC's soil and snow in a fast run, ``1`` asks for the kept one outside an ArWen door.
HEAT_BOOKS_ENV = "GPUWM_RUC_HEAT_BOOKS"


def heat_books() -> bool:
    """Whether RUC's soil and snow gain the heat that enters them.

    ``module_sf_ruclsm.F`` (soiltemp, snowtemp, snowseaice) divides the heat that crosses a layer by that layer's own heat
    capacity, not by those of the levels it leaves and enters; takes latent heat in the middle of a layer while ice forms
    at the levels; clips temperatures at 0 C and drops the heat; and in patchy snow melts the pack of the whole cell with
    the heat of the covered part.  In five hours under air of -15 C a 1 C loam with 2 mm of snow gave up 131 W/m2 and its
    levels lost 545; bare wet ground that froze gave up 81 and lost 241; dry ground at noon gained 3 to 5 W/m2 from
    nothing with nine levels and 23 to 29 with six.
    Here the levels, up to two layers of snow and the skin are solved together (kernels/ruc_heat.cuh, the text woof hex
    runs too): every flux is taken once, ice is a state that only heat changes, along RUC's own curve of unfrozen water.
    The flux of heat to the air is that between potential temperatures; WRF's is between the temperatures as they are.
    The ground has a snow cover of its own, by depth and density (Niu and Yang 2007): RUC's counts snow water, so 22 mm of
    new snow, 33 cm deep, left 0.3 of a cell to be solved as open ground, whose heat then went to the air of a clear night.
    Levels, conductivities, evaporation and the exchange coefficients stay RUC's; ``keepfr3dflag`` holds the part of each
    level's temperature that a 32-bit kelvin drops.
    Opt-in (``1``, experimental), with nine and six levels and both snow forms.  WRF's heat step is the default: over
    freezing ground its 2 m temperature is nearer to the stations by day and on calm nights (docs/regional-fast.md).
    Strict numerics and ``GPUWM_WRF_EXACT=1`` refuse it.  A pack that loses water nobody receives cannot keep its heat, so
    it needs :func:`snow_books`.
    """
    import os
    on = _land_fix_on(HEAT_BOOKS_ENV)                 # refuses any other word, and 1 under strict numerics
    if os.environ.get(HEAT_BOOKS_ENV, "").strip() != "1" or ruc_snow_closure_active():
        return False
    if not snow_books():
        raise ValueError(f"{HEAT_BOOKS_ENV}=1 needs {SNOW_BOOKS_ENV}=1: a pack pays for the water it loses")
    return on


#: ``0`` leaves the drainage out of the runoff total in a fast run, as WRF does, ``1`` counts it outside an ArWen door.
DRAINAGE_ENV = "GPUWM_RUC_DRAINAGE"


def drainage_counted() -> bool:
    """Whether the underground runoff total (UDROFF) holds the water that leaves RUC's soil at the bottom.

    ``module_sf_ruclsm.F`` (soilmoist) keeps the moisture of the deepest level and drops the water its solve moves into it:
    wet sand loses some ten millimetres an hour that no output has.  Of a layer that would pass saturation it reports the
    surplus of the unlimited solve but not what the limited layer then gives less to the one below, and it fills a layer the
    solve would leave with less than nothing without a word.  Counted, rain equals evaporation, the two runoff totals and the
    change of the water in soil, snow and canopy.  Where water is drawn up from the deepest level, fills an empty layer or
    is put into the roots of crops by RUC's irrigation (``ruc_irrigation``, which takes it from nowhere), the total falls.
    One kind of column also gets another soil water: dry sand over wet sand.  Of what falls by weight across a layer WRF
    takes half at the lower level's rate, also out of an upper level that holds next to nothing, and then fills that level
    again: in the columns of tests/test_ruc_drainage.py up to 33 mm of water in six hours that nothing gave.  A column whose
    solve leaves a level with less than nothing is solved once more, and there the lower level draws no more than diffusion
    brings back.  In every other column no other field changes, to the last bit.
    On by default in a fast-numerics process that entered one of WOOF-ArWen's doors.  Strict numerics,
    ``GPUWM_WRF_EXACT=1`` and the regional adjoint's tape keep WRF's words.
    """
    return _land_fix_on(DRAINAGE_ENV)


#: ``0`` gives RUC's plants their land class's coefficient whatever their leaf area in a fast run, as WRF does, ``1`` takes it
#: by leaf area outside an ArWen door.
LEAF_TRANSPIRATION_ENV = "GPUWM_RUC_LEAF_TRANSPIRATION"


def leaf_transpiration() -> bool:
    """Whether RUC's crops, grass and forest transpire by their leaf area.

    ``module_sf_ruclsm.F`` (transf) lets a well-watered canopy transpire at 0.8 of the potential rate only past a leaf area
    of 4 and gives every other one the land class's coefficient: 0.40 for crops and grass, 0.55 for forest.  Maize and
    soybeans of leaf area 2 to 3 in July transpired as if they had just come up, and summer days ended too dry and too warm.
    Here the coefficient is taken times the leaf area, never below itself and never above 0.8, the form the authors left in
    a comment.  Leaf areas of 1 and less, and dry soil, are as before.  woof hex runs the same form.
    On by default in a fast-numerics process that entered one of WOOF-ArWen's doors.  Strict numerics,
    ``GPUWM_WRF_EXACT=1`` and the regional adjoint's tape keep WRF's words.
    """
    return _land_fix_on(LEAF_TRANSPIRATION_ENV)


#: ``0`` keeps WRF's saturation at RUC's ground in a fast run, ``1`` asks for the mixing ratio outside an ArWen door.
GROUND_VAPOUR_ENV = "GPUWM_RUC_GROUND_VAPOUR"


def ground_vapour() -> bool:
    """Whether RUC's ground, leaves, snow and ice hold the vapour of saturated air as the air's own is counted.

    ``module_sf_ruclsm.F`` (vilka, and QSN over the pressure) takes 0.62198 e/p for the saturated ground and sets it beside
    the mixing ratio of the lowest air, which is 0.62198 e/(p - e).  The ground is then drier than it is by 1.2 % at 10 C, 2.4
    at 20 and 4.4 at 30 (1000 hPa), and since the flux follows the difference between ground and air, moist summer days
    evaporate 4 to 6 % too little.  HRRR has the same line.  Here both are mixing ratios.
    On by default in a fast-numerics process that entered one of WOOF-ArWen's doors.  Strict numerics,
    ``GPUWM_WRF_EXACT=1`` and the regional adjoint's tape keep WRF's words.
    """
    return _land_fix_on(GROUND_VAPOUR_ENV)


#: ``0`` keeps WRF's heat between the levels of RUC's open soil in a fast run, ``1`` asks for the closed one outside an ArWen door.
LEVEL_HEAT_ENV = "GPUWM_RUC_LEVEL_HEAT"


def level_heat() -> bool:
    """Whether the heat one level of RUC's soil gives is the heat the next one gets, and the skin gets the heat of all the dew.

    ``module_sf_ruclsm.F`` (soiltemp) divides the heat that crosses a layer by that layer's heat capacity, where the level it
    enters has half of the layer above it and half of the one below.  Dry ground over wet ground so makes a few W/m2 by day and
    loses them at night.  And of the dew, which the air gives to the whole cell, the skin gets the heat of the share that the
    leaves and the drying soil would evaporate; of the frost on snow it gets the part that settles between the leaves.
    Between its levels a column with frost at any level keeps WRF's division bit for bit: the capacity holds the heat of
    freezing there, and the same change warms the skin by 0.7 to 1 C in six hours of a cold night.  The levels of snow, sea ice
    and the heat of freezing stay WRF's;
    ``GPUWM_RUC_HEAT_BOOKS=1`` closes those too, with a heat step of its own that takes this one's place.
    On by default in a fast-numerics process that entered one of WOOF-ArWen's doors.  Strict numerics,
    ``GPUWM_WRF_EXACT=1`` and the regional adjoint's tape keep WRF's words.
    """
    return _land_fix_on(LEVEL_HEAT_ENV)


def ruc_module_defines(nzs: int, soilprop: str = RUC_SOILPROP_DEFAULT,
                       snow: str = RUC_SNOW_DEFAULT,
                       ) -> tuple[tuple[str, int], ...]:
    """Integer defines the RUC module compiles with at this soil geometry.

    At nine levels geometry adds no define. Named physics forms still bind
    their defines: wrf_461 snow always compiles GPUWM_SNOW_WRF461, while the
    explicit wrf_45 form leaves it absent. This mapping is independent of the
    generic selector default. Six levels also bind RUC_NZS.
    """
    nzs = int(nzs)
    if nzs not in WRF_SUPPORTED_NUM_SOIL_LAYERS:
        raise ValueError(
            f"RUC soil geometry {nzs} is not one of "
            f"{WRF_SUPPORTED_NUM_SOIL_LAYERS}")
    lineage = (() if ruc_soilprop_form(soilprop) == RUC_SOILPROP_DEFAULT
               else (("GPUWM_SOILPROP_WRF461", 1),))
    lineage += (() if ruc_snow_form(snow) == "wrf_45"
                else (("GPUWM_SNOW_WRF461", 1),))
    if _RUC_SNOW_CLOSURE.get():
        lineage += (("GPUWM_RUC_SNOW_CLOSURE", 1),)
    if canopy_drip_closed():
        lineage += (("GPUWM_RUC_CANOPY_DRIP", 1),)
    if ground_cover():
        lineage += (("GPUWM_RUC_GROUND_COVER", 1),)
    if snow_books():
        lineage += (("GPUWM_RUC_SNOW_BOOKS", 1),)
    if soil_books():
        lineage += (("GPUWM_RUC_SOIL_BOOKS", 1),)
    if drainage_counted():
        lineage += (("GPUWM_RUC_DRAINAGE", 1),)
    if leaf_transpiration():
        lineage += (("GPUWM_RUC_LEAF_TRANSPIRATION", 1),)
    if ground_vapour():
        lineage += (("GPUWM_RUC_GROUND_VAPOUR", 1),)
    if level_heat():
        lineage += (("GPUWM_RUC_LEVEL_HEAT", 1),)
    if nzs == NUM_SOIL_LAYERS:
        return lineage
    return (("RUC_NZS", nzs),) + lineage


def _fused_defines(nzs: int, soilprop: str, snow: str, spp: bool = False) -> tuple[tuple[str, int], ...]:
    """Those of the fused kernels, which alone have the heat step: the leaf kernels of ``ruc.cu`` pass each other
    the partition's own ice (woof.core.ruc_gpu, the array form the tests compare with)."""
    return (ruc_module_defines(nzs, soilprop, snow) + ((("GPUWM_RUC_HEAT_BOOKS", 1),) if heat_books() else ())
            + ((("GPUWM_RUC_SPP", 1),) if spp else ()))


def resolve_ruc_guards(text: str, *, fused: bool = False, spp: bool = False) -> str:
    """``text`` with the arm this process runs of each RUC guard, and no guard.

    ruc.cu and ruc_fused_sfctmp.cuh hold both arms of
    ``GPUWM_RUC_SNOW_CLOSURE`` and ``GPUWM_RUC_CANOPY_DRIP``.  The arms are
    chosen here, before any consumer reads the text, so a run with neither on
    compiles the string it compiled before the guards existed, word for word
    (tests/test_mp8_frozen.py pins it).  Two arms of one ``if`` also open more
    braces than they close, and the audit that the packed ensemble RUC keeps
    every body of the ordinary source (tests/test_ensemble_batch_ruc.py) reads
    them by matching braces.  Every ``#else`` and ``#endif`` of theirs names
    its guard; any other conditional passes through.
    """
    for guard, on in (("GPUWM_RUC_CANOPY_DRIP", canopy_drip_closed()),
                      ("GPUWM_RUC_GROUND_COVER", ground_cover()),
                      ("GPUWM_RUC_SNOW_BOOKS", snow_books()),
                      ("GPUWM_RUC_SOIL_BOOKS", soil_books()),
                      ("GPUWM_RUC_HEAT_BOOKS", fused and heat_books()),
                      ("GPUWM_RUC_SPP", spp),
                      ("GPUWM_RUC_DRAINAGE", drainage_counted()),
                      ("GPUWM_RUC_LEAF_TRANSPIRATION", leaf_transpiration()),
                      ("GPUWM_RUC_GROUND_VAPOUR", ground_vapour()),
                      ("GPUWM_RUC_LEVEL_HEAT", level_heat()),
                      ("GPUWM_RUC_SNOW_CLOSURE", ruc_snow_closure_active())):
        if guard not in text:
            continue
        kept, keep = [], None
        for line in text.splitlines(keepends=True):
            word = line.strip()
            if word in (f"#ifdef {guard}", f"#ifndef {guard}"):
                if keep is not None:
                    raise ValueError(f"nested {guard}")
                keep = on == word.startswith("#ifdef")
            elif word == f"#else /* {guard} */":
                keep = not keep
            elif word in (f"#endif /* {guard} */", f"#endif /* ! {guard} */"):
                keep = None
            elif keep is not False:
                kept.append(line)
        if keep is not None:
            raise ValueError(f"unterminated {guard}")
        text = "".join(kept)
    return text


def ruc_kernel(func: str, nzs: int, soilprop: str = RUC_SOILPROP_DEFAULT,
               snow: str = RUC_SNOW_DEFAULT):
    """The RUC kernel ``func`` compiled at this geometry's tier.

    At nine levels the geometry itself adds no define. The generic snow
    form binds GPUWM_SNOW_WRF461; the explicit fork form leaves it absent.
    Each geometry and named lineage has its own compiled module key.
    """
    defines = ruc_module_defines(nzs, soilprop, snow)
    if not defines:
        return get_kernel(RUC_MODULE, func)
    return get_kernel_int_defines(RUC_MODULE, func, defines)


def ruc_kernel_source(nzs: int, soilprop: str = RUC_SOILPROP_DEFAULT,
                      snow: str = RUC_SNOW_DEFAULT) -> str:
    """The exact string NVRTC receives for RUC at ``nzs``.  CPU-only.

    Imports no CuPy and touches no device, so the identity of the nine-level
    translation unit is testable on any box.
    """
    defines = ruc_module_defines(nzs, soilprop, snow)
    if not defines:
        return module_source(RUC_MODULE)
    return module_source_int_defines(RUC_MODULE, defines)


# ---------------------------------------------------------------------------
# The fused RUC translation unit.
# ---------------------------------------------------------------------------

#: The fused column kernels' manifest name.
RUC_FUSED_MODULE = "ruc_fused"

#: The fused kernels' own sources, appended in this order after ``ruc.cu``.
#: They are ``.cuh`` fragments, not ``.cu`` modules: neither compiles alone,
#: because both call the leaf bodies ``ruc.cu`` defines.
RUC_FUSED_SOURCES = ("ruc_fused_sfctmp.cuh", "ruc_fused_driver.cuh")

#: What kernels/ruc_heat.cuh asks of the engine around it; woof hex gives it its own.
_RUC_HEAT_WORDS = """
#define RUCDEV __device__
#define RUC_HEAT_LEVELS RUC_NZS
#define RUC_HEAT_POW(x, y) gfk_pow(x, y)
struct RucHeatRow { real* at; int apart; __device__ real& operator()(int k) const { return at[(k - 1) * apart]; } };
#define RUC_HEAT_ROW RucHeatRow
#define RUC_HEAT_TABLE_ARG const real* __restrict__ tbq
#define RUC_HEAT_TABLE_PASS tbq
#define RUC_HEAT_TABLE(i) tbq[(i) - 1]
"""
#: With :func:`ground_vapour` the entry is the mixing ratio times the pressure (kernels/ruc.cu ruc_vapour_entry).
_RUC_HEAT_VAPOUR = """
#undef RUC_HEAT_TABLE
#define RUC_HEAT_TABLE(i) ruc_vapour_entry(tbq[(i) - 1], h.pressure)
"""

#: ``ruc.cu``'s leaves are ``extern "C" __global__`` functions whose body
#: finds its column as ``blockIdx.x * blockDim.x + threadIdx.x`` and returns
#: past ``n``.  Compiled once more with ``__global__`` spelled ``__device__``,
#: the SAME text becomes a set of column functions a fused kernel calls from
#: the thread that owns that column, so the leaf arithmetic has one source
#: and ``ruc.cu`` does not change by a byte.  Every FP operation in it is an
#: explicit round-to-nearest intrinsic, so the calling context cannot
#: contract or reorder it.
#:
#: NVRTC does not honour ``#pragma push_macro``/``pop_macro`` (measured: a
#: kernel declared after the pop is still a device function), so the close
#: restores the spelling CUDA's host_defines.h gives ``__global__``.
_RUC_AS_DEVICE_OPEN = (
    "#undef __global__\n"
    "#define __global__ __device__\n")
_RUC_AS_DEVICE_CLOSE = (
    "\n#undef __global__\n"
    "#define __global__ __location__(global)\n")


def ruc_fused_source(nzs: int, *, kernel_dir=None,
                     soilprop: str = RUC_SOILPROP_DEFAULT,
                     snow: str = RUC_SNOW_DEFAULT,
                     fast_libm: bool | None = None,
                     spp: bool = False) -> str:
    """The exact string NVRTC receives for the fused RUC unit.  CPU-only.

    The preamble, then the tier define exactly where
    :func:`woof.core.kernels.module_source_int_defines` places it for
    ``ruc.cu`` (before its text, so the ladder sees it), then ``ruc.cu``
    with ``__global__`` read as ``__device__``, then the fused sources.
    ``kernel_dir`` composes it from another tree's kernel files (the A146
    census gates the tree it scans, A193).  ``spp`` adds the perturbed conductivity of an ensemble member
    (woof.core.ruc_spp).
    """
    from pathlib import Path

    from woof.core.kernels import _ENCODING, _KDIR, _preamble

    kdir = _KDIR if kernel_dir is None else Path(kernel_dir)
    defines = _fused_defines(nzs, soilprop, snow, spp)
    prefix = "".join(f"#define {key} {value}\n" for key, value in defines)
    if fast_libm is None:
        from woof.core import regional_speed
        fast_libm = regional_speed.fast_libm_enabled()
    fast_defines = ""
    if fast_libm:
        from woof.core import regional_speed
        fast_defines = (
            regional_speed.fast_libm_defines_for_header("ruc", "glibc_flt32.cuh")
            + regional_speed.fast_libm_defines_for_header("ruc", "glibc_trig_flt32.cuh")
        )
    parts = [_preamble(kdir), prefix,
             (kdir / "glibc_flt32.cuh").read_text(encoding=_ENCODING),
             (kdir / "glibc_trig_flt32.cuh").read_text(encoding=_ENCODING),
             fast_defines,
             _RUC_AS_DEVICE_OPEN,
             resolve_ruc_guards(
                 (kdir / f"{RUC_MODULE}.cu").read_text(encoding=_ENCODING), fused=True),
             _RUC_AS_DEVICE_CLOSE]
    if heat_books():
        parts += [_RUC_HEAT_WORDS, *((_RUC_HEAT_VAPOUR,) if ground_vapour() else ()),
                  (kdir / "ruc_heat.cuh").read_text(encoding=_ENCODING)]
    parts += [resolve_ruc_guards((kdir / name).read_text(encoding=_ENCODING), fused=True, spp=spp)
              for name in RUC_FUSED_SOURCES]
    return "".join(parts)


def _ruc_fused_module_key(nzs: int, soilprop: str = RUC_SOILPROP_DEFAULT,
                          snow: str = RUC_SNOW_DEFAULT, *,
                          fast_libm: bool = False, spp: bool = False) -> str:
    from woof.core.kernels import MODULE_KEY_ROOT

    defines = _fused_defines(nzs, soilprop, snow, spp)
    key = f"{MODULE_KEY_ROOT}:{RUC_FUSED_MODULE}"
    if defines:
        key += "[" + ",".join(f"{k}={v}" for k, v in defines) + "]"
    if fast_libm:
        key += ":fwd_speed_libm"
    return key


_RUC_FUSED_MODULES: dict[tuple[int, int, str, str, bool, bool, bool, bool], object] = {}


def ruc_fused_kernel(func: str, nzs: int, soilprop: str = RUC_SOILPROP_DEFAULT,
                     snow: str = RUC_SNOW_DEFAULT, *, spp: bool = False):
    """A kernel of the fused RUC unit at this soil geometry.

    One compile per geometry per process, recorded in the kernel manifest
    under its own key like every other translation unit.
    """
    import cupy as cp
    from woof.core import regional_speed

    nzs = int(nzs)
    soilprop = ruc_soilprop_form(soilprop)
    snow = ruc_snow_form(snow)
    fast_libm = regional_speed.fast_libm_enabled()
    # ARWEN_PLUS (experimental, opt-in): the same source at half the registers, so more columns run at once.
    from woof.core import arwen_plus
    narrow = arwen_plus.on("ARWEN_PLUS_LAND")
    options = ("-std=c++17", *(("--maxrregcount=128",) if narrow else ()))
    owner = (int(cp.cuda.Device().id), nzs, soilprop, snow, fast_libm,
             ruc_snow_closure_active(), canopy_drip_closed(), ground_cover(), snow_books(), soil_books(), heat_books(),
             drainage_counted(), leaf_transpiration(), ground_vapour(), level_heat(), narrow, spp)
    module = _RUC_FUSED_MODULES.get(owner)
    if module is None:
        import cupy as cp

        from woof.certify.kernel_manifest import record_module
        from woof.core.kernels import _compile_observed

        source = ruc_fused_source(nzs, soilprop=soilprop, snow=snow,
                                  fast_libm=fast_libm, spp=spp)
        key = _ruc_fused_module_key(nzs, soilprop, snow, fast_libm=fast_libm, spp=spp)
        if narrow:
            key += ":arwen_plus"
        module = cp.RawModule(code=source, options=options,
                              name_expressions=None)
        _compile_observed(module, key)
        record_module(key, source=source, options=options,
                      module=module)
        _RUC_FUSED_MODULES[owner] = module
    return module.get_function(func)

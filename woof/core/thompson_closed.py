"""Closed mass limiting in Thompson (mp_physics 8, 28 and 38): on by default in fast numerics.

THE BREAKAGE.  WRF's Thompson bounds each process rate on its own (``prg_rcs`` at rain plus
snow, ``prr_rcs`` at rain, ``prs_rcs`` at snow, ``prg_rcg`` at rain, ...) and then rescales
only the members WRF lists for each species, so when a sink is cut its paired source is not:
a collection can put more graupel into a cell than it took from rain and snow.  Measured on
the 3.0.16 release (E1 1294b517d3, fast numerics, RTX 5090, 3 km 192 x 160 x 49, HRRR start
2025-05-19 18Z, 2 h): every call's column water budget (change of vapour and condensate plus
surface precipitation) created up to 0.87 kg m-2 in one call with mp_physics=28 and
0.72 kg m-2 with mp_physics=8; summed over the run, 446 and 606 kg m-2 column-calls of water
appeared from nothing, about 1.5 percent of the surface precipitation.  TEMPO's default
closed limiter on the same case stays below 1.3e-6 kg m-2.

WHAT THIS DOES.  Every source network bounds all of its mass sinks together: one factor per
process, applied to that process's mass and number rates alike, chosen so no species goes
below zero, and the new mixing ratios are the old ones plus exactly what the scaled processes
moved.  It also books one heat WRF leaves out: at or above 0 C cloud water collected by snow and
graupel (``prs_scw``, ``prg_gcw``) joins the frozen mass, and the temperature tendency now adds its
heat of fusion beside the melting it already took out.  The kernels are the ordinary ones with the
unified diffs in ``woof/core/kernels/closed/`` applied in memory (each hunk at its own line, old
text checked), so the files themselves are unchanged.

SPEED.  The closure picks every bound with fmax(0.0, x) and "fmax(0.0, x) > 0".  On GeForce cards
each is a double-precision compare at 1/64 rate, and the cold network ran out of its 128 registers and
spilled, so scheme 8's call took 1.2 to 1.7 times as long as with WRF's limiter.  On sm_120 the two
forecast networks (``thompson_warm_frozen_source_network``, ``thompson_frozen_vapor_cloud_network``)
take those selections on the integer pipe, written as inline PTX so the
compiler cannot fold them back or re-form a multiply-add (``thc_pos``, ``thc_posn``, ``thc_ispos``,
``thc_isposn``: equal to fmax on every input, tests/test_thompson_closed_selections_gpu.py).  The
arithmetic is the closed form's instruction for instruction, so forecasts are byte for byte the same.
There too, where no species' bound binds (every bound factor exactly 1.0), both networks skip the
process factors and the leftover products, which are then exactly 1.0 and +0.
On sm_89 the same selections changed which products the assembler fused (9 of 35 fields moved by
round-off on a scheme 8 call), so sm_89, like every other target, compiles the closed form as before.
These sm_120 hunks are a diff of their own, ``kernels/closed/thompson_sm120.cu.diff``, which the forward
applies on top of the closed diff (:data:`SM120_UNITS`).  THE BREAKAGE THIS PREVENTS (3.0.17 cut, 17 Dec
2026): carried inside the closed diff, they reached the regional adjoint's generator
(tools/ad/regional/gen_thompson.py), which put ``thc_posn`` on the adjoint's dual and tape types, where no
header defines it, and the sm_120 skip branch into the derivative, so the closed twin no longer compiled.
The generator reads the closed diff alone: the adjoint differentiates the closed form, whose values the
sm_120 form gives on every input.

THE RAIN-SNOW TABLE (3.0.20).  The same switch chooses the table of rain and snow collecting each other: with it, one made with
the snow moment the column steps with (woof.table_kernels.rain_snow, thompson_runtime.snow_moment_table); without it, WRF's.

THE FALL (3.0.20).  With the switch on, every fall uses the dry air the layer had when the step began (kernels/thompson_fall.cu), so
the ground gets what the layers lose.

THE MELTING AND THE FOG (24 Dec 2026; WB14 and WB15 of woof.correct_mode).  Snow and graupel melt by the heat the air conducts
to them less the heat their vapour takes, ``K (T - T0) - Lv D (rho_vs(T0) - rho_v)``.  WRF writes the last bracket as a
difference of mixing ratios: the vapour's heat was too large by 1/rho, so at 500 hPa ice stayed dry in air that should melt it,
and too small near sea level.  The closed form multiplies it by the air's density, as TEMPO's does.  And cloud water falls in
one pass however long the step is: a thin layer handed on more than it held, and the floor at zero made water of the rest
(0.001 to 0.015 mm in one step of 300 or 600 s).  Its fall is held at the layer's depth in the step.

THE SWITCH.  On in a fast-numerics process that entered one of WOOF-ArWen's doors (``woof``, the
prepared runners; :func:`woof.core.regional_speed.arwen_door_scope`).  Off, without a word,
under strict numerics and ``GPUWM_WRF_EXACT=1``: those runs keep WRF's limiter word for word,
which is what the strict port promises.  The regional adjoint's tape does not change it: a
forecast recorded by the adjoint runs the limiter the same forecast runs without it, and the
adjoint differentiates that limiter (its closed twin, generated from this form by
tools/ad/regional/gen_thompson.py).  ``WOOF_THOMPSON_CLOSED=0`` keeps WRF's limiter in a fast
run; ``=1`` asks for the closed limiter outside a door (refused under strict numerics and WRF-exact).
``WOOF_THOMPSON_F32`` (experimental) rewrites its binary32 units from this form where it holds, so a
run with that switch runs the same limiter as the run without it (woof.core.thompson_f32).
"""
from __future__ import annotations

import os
from pathlib import Path

ENV = "WOOF_THOMPSON_CLOSED"
_DIR = Path(__file__).with_name("kernels") / "closed"
#: ordinary file name -> its diff in kernels/closed/
DIFF_UNITS = {
    "thompson.cu": "thompson.cu.diff",
    "thompson_aerosol_cold.cu": "thompson_aerosol_cold.cu.diff",
    "thompson_aerosol_warm.cu": "thompson_aerosol_warm.cu.diff",
    "thompson_aerosol_common.cuh": "thompson_aerosol_common.cuh.diff",
    "thompson_aerosol_sed.cu": "thompson_aerosol_sed.cu.diff",
}
#: ordinary file name -> its sm_120 speed diff in kernels/closed/, applied by the forward on top of the
#: closed form (SPEED above); the regional adjoint's generator does not read it
SM120_UNITS = {
    "thompson.cu": "thompson_sm120.cu.diff",
}


def enabled() -> bool:
    """Whether this process compiles Thompson with the closed limiter (see the module doc)."""
    from woof.core import regional_speed
    raw = os.environ.get(ENV, "").strip()
    if raw == "0":
        return False
    if raw == "1":
        if regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict":
            raise ValueError(f"{ENV}=1 is refused under strict numerics and WRF-exact: "
                             "those runs are WRF's Thompson word for word")
        return True
    if raw:
        raise ValueError(f"{ENV} takes 1 or 0, got {raw!r}")
    return door_fix_holds()


def door_fix_holds() -> bool:
    """Whether a fix that is on by default holds in this process, whatever is attached to it: the
    process entered a WOOF-ArWen door (which marks it ``WOOF_FAST_DEFAULTS``) under fast numerics, and
    is not strict or WRF-exact.  ``WOOF_FAST_DEFAULTS=0`` turns the fast arithmetic off inside a door
    and leaves the fixes on.

    THE BREAKAGE THIS PREVENTS (3.0.16 cut, 15 Dec 2026): the closed limiter also asked whether the
    regional adjoint's tape was attached and kept WRF's limiter under it, so the forward the adjoint
    recorded was not the forecast the same run gives without it.  The adjoint's G1 gate compares the
    two across processes and failed for every Thompson case (storm32-radstep, 6 steps: 354,737 bytes
    differing).  The closed limiter now runs alike with and without the tape, and the adjoint
    differentiates it."""
    from woof.core import regional_speed
    if not os.environ.get(regional_speed.FAST_DEFAULTS_ENV, "").strip():
        return False
    return not (regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict")


def default_fix_holds() -> bool:
    """Whether a microphysics fix with no derivative in any adjoint holds in this process:
    :func:`door_fix_holds`, and not under an adjoint's tape or seams.  The transported ice number
    fix of TEMPO (woof.core.microphysics) reads it; no adjoint differentiates that kernel."""
    from woof.core import regional_speed
    return door_fix_holds() and not regional_speed._adjoint_attached()


def patched(file_name: str, source: str) -> str:
    """The closed form the forward compiles of ordinary ``file_name``: its closed diff, then its sm_120 speed
    diff where it has one (``source`` unchanged for a file with no diff)."""
    diff_name = DIFF_UNITS.get(file_name)
    if diff_name is None:
        return source
    from woof.core import micro_w30
    if file_name == "thompson_aerosol_cold.cu" and enabled() and micro_w30.enabled():
        # only mp_physics 28 and 38 compile this unit
        from woof.core.regional_speed import note_not_read
        note_not_read(micro_w30.ENV, "Thompson 28 and 38 have no wave-30 rewrite beyond the closed limiter "
                                     "they run by default")
    out = micro_w30.apply_unified_diff(source, (_DIR / diff_name).read_text(encoding="utf-8"),
                                       label=file_name, directory="closed", switch=ENV)
    speed_name = SM120_UNITS.get(file_name)
    if speed_name is not None:
        out = micro_w30.apply_unified_diff(out, (_DIR / speed_name).read_text(encoding="utf-8"),
                                           label=speed_name[:-len(".diff")], directory="closed", switch=ENV)
    return out

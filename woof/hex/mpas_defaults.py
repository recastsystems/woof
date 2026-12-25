"""MPAS-A v8.4.2 Registry defaults, the defaults a bare hex run gets.

A bare run uses MPAS's actual defaults.
A bare ``woof hex forecast`` integrates the dycore schedule, the physics
cadences and the timestep MPAS-Atmosphere v8.4.2 itself defaults to.  Every
value below cites the line of the upstream source it is read from
(MPAS-Model tag ``v8.4.2``, ``src/core_atmosphere/Registry.xml`` SHA-256
``c2eff7d95ec3867af69a945908955076d5f97dfe943f2d25ad756d98b94d86b3``; the
cited lines are kept in ``verification/mpas-v8.4.2-registry/``).  Every
value stays overridable from the CLI (``--dt``,
``--time-integration-order``, ``--acoustic-substeps``,
``--radiation-seconds``, ``--pbl-cadence``, ``--no-monotonic``) and from a
``--physics-namelist``.

Re-pinned from v8.4.1 on 2026-10-11 (:data:`UPSTREAM_PIN`).  One default
moved with the pin: ``config_number_of_sub_steps`` went from 2 to 4, because
two acoustic sub-steps can put noise in the jet streams of
convection-permitting runs and unphysical kinetic energy at the highest
wavenumbers (v8.4.2 release notes).  Two stays selectable
(``--acoustic-substeps 2``) and is what every earlier bare hex run took.

The configuration the native x4 reference was integrated at (RK3, six
acoustic sub-steps, 120 s, radiation every 600 s) is NOT a default any more.
It is :data:`X4_RECORDED_SCHEDULE`, which the hex self-reproducibility tests and the x4
proof pass explicitly; a run that matches it says so in its receipt.
"""

from __future__ import annotations

from fractions import Fraction
import math
from types import MappingProxyType
from typing import Any, Iterator, Mapping

#: Where the cited lines come from.
REGISTRY_SOURCE = (
    "MPAS-Model v8.4.2 src/core_atmosphere/Registry.xml "
    "(sha256 c2eff7d95ec3867af69a945908955076d5f97dfe943f2d25ad756d98b94d86b3)"
)

#: The upstream release the dycore is pinned to, and the one it was pinned to
#: before.  ``changed_files`` is every file of ``src/core_atmosphere`` whose
#: bytes differ between the two tags, with what the difference is; every other
#: file the port cites has matching source hashes at both tags, so a citation of it
#: holds at either.  Native v8.4.1 and v8.4.2, built alike and run from one
#: namelist, wrote matching numerical arrays at 2 and at 4 acoustic sub-steps
#: (verification/mpas-842-repin-20261011/).
UPSTREAM_PIN: Mapping[str, Any] = MappingProxyType({
    "repository": "https://github.com/MPAS-Dev/MPAS-Model",
    "tag": "v8.4.2",
    "tag_object": "2eee75b147d83d67835cecfb30c6fb3793e3042b",
    "commit": "f34984b2c89353cf31c235b08d3b4acd96b37bb3",
    "archive_sha256": "03e2d518c2f32eccbfa84a48d2c7efa223967819f4f72856f36b87c3b1a796f5",
    "pinned_on": "2026-10-11",
    "previous": MappingProxyType({
        "tag": "v8.4.1",
        "tag_object": "2a934b5008a7446df96d550bf2e21466feaec686",
        "commit": "91c5eac175eebeaf4206bacd5cb50c39dff3c152",
        "archive_sha256": "772f565c2bd66999492085eff8ffa0b9aa9a2edd1e7f2c0e5d1a8bedc1160861",
    }),
    "changed_files": MappingProxyType({
        "src/core_atmosphere/Registry.xml": MappingProxyType({
            "sha256": "c2eff7d95ec3867af69a945908955076d5f97dfe943f2d25ad756d98b94d86b3",
            "previous_sha256": "0731a09dd5c258cc510edfa90fbcf963e126e2f5ae1d09ae7cbe9e3b8eecde28",
            "change": (
                "version string; config_number_of_sub_steps default 2 -> 4; "
                "lbc_ni declared before lbc_nr; no line moved"),
        }),
        "src/core_atmosphere/dynamics/mpas_atm_time_integration.F": MappingProxyType({
            "sha256": "579acb2819b565760822194401d5af9e33c129a4114ac03e6882d7abdbabc757",
            "previous_sha256": "937e3191a646b0f3f14aaf1678f57b0d6880574f06e402a5053ff6ed12ab706b",
            "change": (
                "line 597, one OpenACC directive (rho_zz copied to the device "
                "instead of created there); no arithmetic, no line moved"),
        }),
        "src/core_atmosphere/dynamics/mpas_atm_dissipation_models.F": MappingProxyType({
            "sha256": "cc6e6b3b211270b7affc81fa44720e9fb6c8e39f9a42ab32c57e7c4d9bb6bcbf",
            "previous_sha256": "9771c6552582475dc01fa6d80f6678460e00fe3fdbb144f2b4fd0c2464bb4dcd",
            "change": (
                "two lines added after 409: a 0.01 floor on the eddy "
                "viscosities of the 1.5-order prognostic-TKE LES closure, "
                "which hex ports with the floor (woof.hex.mixing_v842_les, "
                "run on the MPAS route); lines after 409 move down by two"),
        }),
    }),
})

#: Each default with the upstream line that sets it.
REGISTRY_DEFAULTS: Mapping[str, Mapping[str, Any]] = MappingProxyType({
    "config_time_integration_order": MappingProxyType({
        "value": 2, "citation": "Registry.xml:69"}),
    "config_dt": MappingProxyType({
        "value": 720.0,
        "citation": (
            "Registry.xml:74 -- 720 s for the default 120 km x1.40962 mesh, "
            "i.e. 6 s per km of grid spacing")}),
    "config_split_dynamics_transport": MappingProxyType({
        "value": True, "citation": "Registry.xml:99"}),
    "config_number_of_sub_steps": MappingProxyType({
        "value": 4,
        "citation": (
            "Registry.xml:104 -- 4 from v8.4.2 (commit 0f57f834); v8.4.1 and "
            "earlier defaulted to 2")}),
    "config_dynamics_split_steps": MappingProxyType({
        "value": 3, "citation": "Registry.xml:109"}),
    "config_monotonic": MappingProxyType({
        "value": True, "citation": "Registry.xml:239"}),
    "config_coef_3rd_order": MappingProxyType({
        "value": 0.25, "citation": "Registry.xml:244"}),
    "config_radtlw_interval": MappingProxyType({
        "value": "00:30:00", "citation": "Registry.xml:2316"}),
    "config_radtsw_interval": MappingProxyType({
        "value": "00:30:00", "citation": "Registry.xml:2321"}),
    "config_conv_interval": MappingProxyType({
        "value": "none",
        "citation": (
            "Registry.xml:2326; 'none' means every step: "
            "mpas_atmphys_manager.F:522-523 sets dt_cu = dt")}),
    "config_pbl_interval": MappingProxyType({
        "value": "none",
        "citation": (
            "Registry.xml:2331; 'none' means every step: "
            "mpas_atmphys_manager.F:541-542 sets dt_pbl = dt")}),
})

DEFAULT_TIME_INTEGRATION_ORDER: int = 2
DEFAULT_ACOUSTIC_SUBSTEPS: int = 4
#: The Registry default of v8.4.1 and earlier, and of every bare hex run before
#: the 2026-10-11 re-pin.  Still a legal ``--acoustic-substeps`` value.
PREVIOUS_ACOUSTIC_SUBSTEPS: int = 2
DEFAULT_DYNAMICS_SPLITS: int = 3
DEFAULT_MONOTONIC: bool = True
DEFAULT_COEF_3RD_ORDER: float = 0.25
#: config_radtlw_interval = config_radtsw_interval = 00:30:00.
DEFAULT_RADIATION_SECONDS: float = 1800.0
#: The rule config_dt = 720 s at 120 km states: 6 s of model time per km of
#: the mesh's finest nominal spacing.
SECONDS_PER_KM: float = 6.0

#: The configuration the one native MPAS-A v8.4.1 reference (x4.163842, 24
#: ranks, 30 steps) was integrated at.  The hex self-reproducibility tests and the x4
#: proof pass it explicitly; it is evidence, not a default.
X4_RECORDED_SCHEDULE: Mapping[str, Any] = MappingProxyType({
    "config_dt": 120.0,
    "config_time_integration_order": 3,
    "config_number_of_sub_steps": 6,
    "config_dynamics_split_steps": 3,
    "config_radt_seconds": 600.0,
    "config_monotonic": False,
})


#: A default step is a whole number of these parts of a second.  THE BREAKAGE THIS PREVENTS: MPAS's clock reads the
#: step as a binary32 number (mpas_timekeeping.F, framework_calendar_v842.interval_from_rkind), so 3.6 s is 3.59999990
#: there and a thousand of them end at 00:59:59.99: the hour's file is named one second early and its alarms ring a
#: step late.  A step on this grid is exact in binary32, and so is every sum of it for the first 72 hours and more.
STEP_PARTS_PER_SECOND: int = 64
#: What every default step divides: checkpoints, boundary files and a plain run's history stand on the hour.
HOUR_SECONDS: float = 3600.0


def steps_under(limit_seconds: float, interval_seconds: float) -> Iterator[float]:
    """Every step at or under ``limit_seconds`` that divides ``interval_seconds`` into whole steps, largest first."""
    interval = Fraction(str(float(interval_seconds)))
    count = max(1, math.ceil(float(interval_seconds) / float(limit_seconds) - 1.0e-9))
    parts = interval * STEP_PARTS_PER_SECOND
    while parts / count >= 1:
        if (parts / count).denominator == 1:
            yield float(interval / count)
        count += 1


def output_interval_seconds(history_every_minutes: Any = None, history_from_minutes: Any = None,
                            hours: Any = None, *others: Any) -> float:
    """The longest interval whose multiples hold every time a run must stand on: the hour, each history time, the
    first of them, the run's end and any ``others`` in seconds (a coupling window)."""
    seconds = [Fraction(str(float(value))) * scale
               for value, scale in ((history_every_minutes, 60), (history_from_minutes, 60), (hours, 3600),
                                    *((value, 1) for value in others)) if value]
    shared = Fraction(int(HOUR_SECONDS))
    for value in seconds:
        if value > 0:
            shared = Fraction(math.gcd(shared.numerator * value.denominator, value.numerator * shared.denominator),
                              shared.denominator * value.denominator)
    return float(shared)


def fit_output(selection: Mapping[str, Any], interval_seconds: float) -> dict[str, Any]:
    """A step nobody named, moved down to one that divides the run's own output times (``output_interval_seconds``).

    THE BREAKAGE THIS PREVENTS: ``--history-every-minutes 5`` at 15 km was refused, because 300 s is not a whole
    number of the mesh's 90 s steps; the run now takes 75 s and says so.  An explicit ``--dt`` or a namelist
    ``config_dt`` is the user's and is not moved, and a step is never cut below half: an output interval that short
    is refused by the door's schedule in its own words, not paid for in steps nobody asked for."""
    out = dict(selection)
    step, interval = float(out["dt_seconds"]), float(interval_seconds)
    ratio = interval / step
    if out.get("source") in ("explicit", "namelist") or abs(ratio - round(ratio)) <= 1.0e-9 * max(ratio, 1.0) \
            and round(ratio) >= 1:
        return out
    fitted = next(steps_under(step, interval), None)
    if fitted is None or fitted < step / 2.0:
        return out
    out.update(dt_seconds=fitted, output_fit={
        "default_step_seconds": step, "interval_seconds": interval,
        "rule": f"the largest step at or under {step:g} s that divides the run's {interval:g} s output times"})
    return out


def output_fit_line(selection: Mapping[str, Any]) -> str | None:
    """What a run prints when :func:`fit_output` moved its step, else None."""
    fit = selection.get("output_fit")
    if not fit:
        return None
    return (f"woof hex: timestep {float(selection['dt_seconds']):.9g} s, under the {fit['default_step_seconds']:.9g} s "
            f"default step: every output time of this run is a multiple of {fit['interval_seconds']:g} s and has to "
            "fall on a step; --dt SECONDS runs a step of your choosing")


def default_dt_seconds(
    nominal_dx_m: float,
    *,
    radiation_seconds: float = DEFAULT_RADIATION_SECONDS,
    whole_radiation: bool = False,
) -> dict[str, Any]:
    """The timestep a bare run takes on a mesh, and how it was derived.

    ``6 s per km`` of the mesh's ``nominalMinDc`` (MPAS's own "nominal
    minimum distance between cell centers", which the bind checks against
    the static file FP32-exactly), rounded down to the largest step that
    divides the hour (:data:`STEP_PARTS_PER_SECOND` says which fractions of
    a second it may hold).  120 km -> 720 s (the Registry's own value),
    60 km -> 360 s, 30 km -> 180 s, 15 km -> 90 s, 3.75 km -> 22.5 s,
    3 km -> 18 s, 937.5 m -> 5.625 s, 750 m -> 4.5 s, 250 m -> 1.5 s.  The
    door then moves it onto the run's own output times
    (:func:`fit_output`).

    THE COST THIS REMOVES: until 0.7.15 the step was the largest whole
    second that divided the 1800 s radiation interval, so a 250 m run took
    1 s (half as many steps again), 400 m 2 s, 750 m 4 s, 3.75 km 20 s and
    120 km 600 s.  Radiation does not need it: MPAS's alarm rings on the
    first step at or after its time (mpas_timekeeping.F:876-985), and the
    ArWen-physics route calls it every MAX(NINT(interval/dt), 1) steps, as
    WRF does.

    ``whole_radiation`` keeps the step a divisor of the radiation interval
    as well, for a caller whose window has to start on a radiation call (the
    derivative doors).  The stability check at bind
    (woof.hex.timestep_admission) then measures the result against the
    mesh's real dcEdge.
    """

    dx = float(nominal_dx_m)
    if not math.isfinite(dx) or dx <= 0.0:
        raise ValueError(f"nominal_dx_m={nominal_dx_m!r} must be finite and positive")
    cadence = float(radiation_seconds)
    if not math.isfinite(cadence) or cadence <= 0.0:
        raise ValueError(
            f"radiation_seconds={radiation_seconds!r} must be finite and positive")
    target = SECONDS_PER_KM * dx / 1000.0
    interval = output_interval_seconds(None, None, None, cadence) if whole_radiation else HOUR_SECONDS
    chosen = next(steps_under(min(target, cadence), interval), None)
    if chosen is None:
        raise ValueError(f"no timestep of at least 1/{STEP_PARTS_PER_SECOND} s divides {interval:g} s below {target:g} s")
    calls = cadence / chosen
    return {
        "dt_seconds": float(chosen),
        "source": "mesh",
        "rule": (
            f"{SECONDS_PER_KM:g} s per km of nominalMinDc ({dx:g} m -> "
            f"{target:g} s), rounded down to divide {interval:g} s "
            f"({int(round(interval / chosen))} steps); radiation every {cadence:g} s "
            + (f"is {int(round(calls))} steps" if abs(calls - round(calls)) <= 1.0e-9 * max(calls, 1.0)
               else f"runs on the step nearest it ({calls:.4g} steps)")
        ),
        "nominal_dx_m": dx,
        "target_seconds": target,
        "radiation_seconds": cadence,
        "citation": REGISTRY_DEFAULTS["config_dt"]["citation"],
    }


#: From this finest spacing up a run keeps MPAS-A's 30 minutes between radiation calls.
RADIATION_COARSE_FROM_M: float = 5000.0
#: The class ladder's ceiling of the full-step local time steps (``--fullstep-lts-max-rate``'s default).
_LTS_MAX_RATE = 8


def radiation_seconds_for(nominal_dx_m: float | None, dt_seconds: float | None = None) -> float:
    """The seconds between radiation calls a run that names none takes on a mesh of this finest spacing.

    30 minutes, MPAS-A's Registry default, at 5 km and coarser.  Finer cells carry clouds that form and move within
    minutes: 15, 12 or 10 minutes from 2 km to 5 km (the longest that fits), 10, 12 or 15 minutes under 2 km (the
    shortest that fits), as NOAA's own decks do (rrfs-workflow config.meshdep: 15 min at 3 km, 10 min at 1.25 km).
    An interval fits when the run's step divides it, and the coarsest class step of a local-time-step run does too,
    and when it leaves the default step what it is at 30 minutes; 3 km takes 12 minutes with its 18 s step.

    THE BREAKAGE THIS PREVENTS (0.7.14 and earlier): a 1 km region recomputed its sunshine twice an hour, so ground
    under a cloud that had moved on stayed in its shade for up to half an hour."""

    dx = None if nominal_dx_m is None else float(nominal_dx_m)
    if dx is None or not math.isfinite(dx) or dx <= 0.0 or dx >= RADIATION_COARSE_FROM_M:
        return DEFAULT_RADIATION_SECONDS
    base = float(dt_seconds) if dt_seconds else float(default_dt_seconds(dx)["dt_seconds"])
    top = _LTS_MAX_RATE * float(lts_class_clock_dt(
        {"dt_seconds": base, "source": "mesh"}, max_rate=_LTS_MAX_RATE,
        events={"radiation": DEFAULT_RADIATION_SECONDS})["dt_seconds"])

    def whole(seconds: float, unit: float) -> bool:
        return abs(seconds / unit - round(seconds / unit)) <= 1.0e-9 * (seconds / unit)

    candidates = [seconds for seconds in ((900.0, 720.0, 600.0) if dx >= 2000.0 else (600.0, 720.0, 900.0))
                  if whole(seconds, base) and (dt_seconds or
                                               default_dt_seconds(dx, radiation_seconds=seconds)["dt_seconds"] == base)]
    return next((seconds for seconds in candidates if whole(seconds, top)),
                candidates[0] if candidates else DEFAULT_RADIATION_SECONDS)


def named_step_seconds(requested: Any) -> float | None:
    """The seconds a ``--dt`` request names, or None when the run takes the default or its row's step."""
    try:
        value = float(str(requested).strip())
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0.0 else None


def lts_class_clock_dt(selection: dict[str, Any], *, max_rate: int, events: dict[str, float]) -> dict[str, Any]:
    """The default step moved down so full-step LTS's coarsest class step lands on every event.

    THE BREAKAGE THIS PREVENTS (multi-zoom run3, 2026-10-26, 60 km globe with 3.75/7.5/15 km zones): the default
    step for the 3.75 km cells was 20 s, the coarsest class steps 8 x 20 = 160 s, which does not divide the 1800 s
    radiation interval, so full-step LTS refused every bare run on that mesh ("not a whole number of the coarsest
    class step") and the user had to find 18.75 s by hand.  Only a DEFAULT step is moved (an explicit ``--dt``
    or a namelist ``config_dt`` is the user's and is still refused by the class clock if it misses): the largest
    step on the eighth-second grid, at most the default, for which ``step * max_rate`` divides every event.  The
    cap ``max_rate`` is the class ladder's ceiling, so any class top the mesh grades to (a power of two at most
    the cap) divides the events too.
    """

    if selection.get("source") not in ("mesh", "physics cap"):
        return selection
    base = float(selection["dt_seconds"])
    values = [float(v) for v in events.values() if v and float(v) > 0.0]

    def fits(step: float) -> bool:
        unit = step * int(max_rate)
        return all(abs(v / unit - round(v / unit)) <= 1.0e-9 * max(v / unit, 1.0) and v / unit >= 1.0 - 1.0e-9
                   for v in values)

    if fits(base):
        return selection
    for eighths in range(int(math.floor(base * 8 + 1.0e-9)), 0, -1):
        step = eighths / 8.0
        if fits(step):
            return {**selection, "dt_seconds": step, "source": "lts class clock",
                    "default_dt_seconds": base, "lts_max_rate": int(max_rate),
                    "rule": (f"{selection.get('rule', '')}; moved to {step:g} s so the coarsest LTS class step "
                             f"({int(max_rate)} x {step:g} s) divides every event {sorted(set(values))}")}
    return selection


def resolve_dt(
    requested: Any,
    *,
    nominal_dx_m: float | None,
    row_dt_seconds: float | None,
    radiation_seconds: float = DEFAULT_RADIATION_SECONDS,
) -> dict[str, Any]:
    """The run's timestep from a ``--dt`` request.

    ``None`` or ``"auto"`` is the default (:func:`default_dt_seconds`);
    ``"row"`` is the timestep the mesh row was registered with; a number is
    an explicit selection.  The answer says which, so the receipt does.  A
    row that offers no nominal spacing (a constructed double) has no rule to
    apply, so ``auto`` takes its registered timestep and says so.
    """

    text = None if requested is None else str(requested).strip().lower()
    if text in (None, "", "auto"):
        if nominal_dx_m is None:
            if row_dt_seconds is None:
                raise ValueError("the mesh row offers neither a nominal spacing nor a timestep")
            return {"dt_seconds": float(row_dt_seconds), "source": "row",
                    "rule": "the row offers no nominal spacing, so its registered timestep"}
        return default_dt_seconds(nominal_dx_m, radiation_seconds=radiation_seconds)
    if text == "row":
        if row_dt_seconds is None:
            raise ValueError("--dt row: this mesh row declares no timestep")
        return {"dt_seconds": float(row_dt_seconds), "source": "row",
                "rule": "the timestep the mesh row was registered with"}
    try:
        value = float(text)
    except ValueError:
        raise ValueError(
            f"--dt {requested!r} is not 'auto', 'row' or a number of seconds"
        ) from None
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"--dt {requested!r} must be a finite positive number of seconds")
    return {"dt_seconds": value, "source": "explicit", "rule": "--dt"}


def x4_recorded_match(config: Any) -> dict[str, Any]:
    """Whether a configuration is the native x4 reference's own schedule.

    Recorded in receipts as evidence.  It admits and refuses nothing.
    """

    differences = {}
    for knob, recorded in X4_RECORDED_SCHEDULE.items():
        actual = getattr(config, knob, None)
        same = (
            isinstance(actual, (int, float)) and not isinstance(actual, bool)
            and not isinstance(recorded, bool)
            and float(actual) == float(recorded)
        ) or (isinstance(recorded, bool) and bool(actual) is recorded)
        if not same:
            differences[knob] = {"run": actual, "recorded": recorded}
    return {
        "matched": not differences,
        "recorded_schedule": dict(X4_RECORDED_SCHEDULE),
        "differences": differences,
        "meaning": (
            "the native MPAS-A v8.4.1 x4.163842 reference was integrated at "
            "the recorded schedule; x4 tests broad full-physics consistency and "
            "hex self-reproducibility. Native dry-step agreement is measured "
            "separately by verify-dycore; a run elsewhere is not refused"
        ),
    }


__all__ = [
    "DEFAULT_ACOUSTIC_SUBSTEPS",
    "PREVIOUS_ACOUSTIC_SUBSTEPS",
    "UPSTREAM_PIN",
    "DEFAULT_COEF_3RD_ORDER",
    "DEFAULT_DYNAMICS_SPLITS",
    "DEFAULT_MONOTONIC",
    "DEFAULT_RADIATION_SECONDS",
    "DEFAULT_TIME_INTEGRATION_ORDER",
    "REGISTRY_DEFAULTS",
    "REGISTRY_SOURCE",
    "SECONDS_PER_KM",
    "X4_RECORDED_SCHEDULE",
    "default_dt_seconds",
    "resolve_dt",
    "x4_recorded_match",
]

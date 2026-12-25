"""The forecast's step from its start's own strongest wind, and the words a plan says about a step's limit.

THE BREAKAGE THIS PREVENTS (row 697 of the 20 Dec 2026 list): on a mesh with pinched cells the plan stated a 12.45 s
limit (the advective estimate at an assumed 125 m/s) and the forecast then ran MPAS's 18 s rule, which holds only for
winds up to 86 m/s; nothing read the case's own winds. The forecast now reads the strongest wind of its start, allows
it room to grow (:data:`WIND_HEADROOM`), takes the default step where that wind is inside it and the largest step that
holds it where it is not, and says which. A plan never prints a limit its step breaks (:func:`step_words`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

#: How much stronger than its start's strongest wind a run's wind may grow inside the step's estimate.
WIND_HEADROOM = 1.25
#: Edges read at once from a start's ``u`` (about 240 MB of 59 levels).
EDGE_CHUNK = 1_000_000


def strongest_wind(init: Any) -> float | None:
    """The largest horizontal wind speed (m/s) on any edge and level of a start's ``u``, or None without one."""
    if init is None or not Path(init).is_file():
        return None
    import numpy as np
    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF
    try:
        with NETCDF, Dataset(str(init)) as start:
            if "u" not in start.variables:
                return None
            u = start.variables["u"]
            edges = u.shape[1] if u.ndim == 3 else u.shape[0]
            strongest = 0.0
            for first in range(0, edges, EDGE_CHUNK):
                part = u[0, first:first + EDGE_CHUNK] if u.ndim == 3 else u[first:first + EDGE_CHUNK]
                part = np.abs(np.ma.filled(np.asarray(part, dtype=np.float64), 0.0))
                part = part[np.isfinite(part)]
                if part.size:
                    strongest = max(strongest, float(part.max()))
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None
    return strongest


def wind_step(dt_seconds: float, *, init: Any, static: Any, radiation_seconds: float | None,
              order: int | None = None, substeps: int | None = None) -> dict[str, Any] | None:
    """The step a forecast takes for its start's winds: ``dt_seconds`` where the start's strongest wind with
    :data:`WIND_HEADROOM` is inside its advective estimate, else the largest step that divides the radiation interval
    and holds it. ``bound_m_s`` is the wind the stability check then assumes (never above its default 125 m/s).

    A step inside the estimate at the default 125 m/s reads no wind (``strongest_wind_m_s`` None): every mesh without
    pinched edges at its default step. None when the start or the static cannot be read (the forecast's own checks
    speak for those) or the acoustic bound refuses the step (the mesh binding refuses it with its remedies)."""
    import contextlib
    import io

    from .timestep_admission import (CourantPolicy, SplitExplicitSchedule, TimestepAdmissionError, admit_timestep,
                                     largest_schedulable_dt)

    if static is None or not Path(static).is_file():
        return None
    try:
        from .drivers.mpas_mesh_binding import _static_edge_authority

        authority = _static_edge_authority(Path(static))
    except Exception:       # a static with no dcEdge is refused by the mesh binding, by name
        return None
    schedule = SplitExplicitSchedule(**{key: int(value) for key, value in
                                        (("time_integration_order", order), ("acoustic_substeps", substeps))
                                        if value is not None})

    def admitted_at(policy):
        with contextlib.redirect_stdout(io.StringIO()):
            return admit_timestep(float(dt_seconds), authority, policy=policy, schedule=schedule,
                                  cadence_seconds=radiation_seconds)

    default = CourantPolicy()
    try:
        admitted = admitted_at(default)
    except TimestepAdmissionError:
        return None
    holds = admitted.admitted_courant * authority.minimum_m / float(dt_seconds)
    out = {"dt_seconds": float(dt_seconds), "holds_m_s": round(holds, 1), "strongest_wind_m_s": None,
           "bound_m_s": None, "changed": False}
    if holds >= default.max_characteristic_speed_m_s:
        return out
    wind = strongest_wind(init)
    if wind is None:
        return None
    bound = min(float(default.max_characteristic_speed_m_s), max(1.0, wind * WIND_HEADROOM))
    out.update(strongest_wind_m_s=round(wind, 1), bound_m_s=round(bound, 1))
    if holds >= bound:
        return out
    admitted = admitted_at(CourantPolicy(
        max_characteristic_speed_m_s=bound,
        max_characteristic_speed_source=f"the start's strongest wind {wind:.0f} m/s x {WIND_HEADROOM:g}"))
    step = largest_schedulable_dt(admitted.maximum_admitted_dt_seconds, radiation_seconds)
    if step <= 0.0:
        return None
    return {**out, "dt_seconds": float(step), "changed": True, "asked_dt_seconds": float(dt_seconds)}


def wind_step_words(chosen: dict[str, Any]) -> str:
    """One line for the forecast's log about the step and its start's winds."""
    if chosen["changed"]:
        return (f"woof hex: timestep {chosen['dt_seconds']:g} s: the start's strongest wind is "
                f"{chosen['strongest_wind_m_s']:.0f} m/s, and {chosen['asked_dt_seconds']:g} s holds only to "
                f"{chosen['holds_m_s']:.0f} m/s on this mesh's shortest edge (--dt SECONDS runs a step of your "
                "choosing)")
    return (f"woof hex: timestep {chosen['dt_seconds']:g} s holds for winds up to {chosen['holds_m_s']:.0f} m/s; "
            f"the start's strongest is {chosen['strongest_wind_m_s']:.0f} m/s")


def step_words(dt_seconds: float, limit_seconds: float, *, assumed_wind_m_s: float = 125.0) -> str:
    """What a plan says about a step beside its mesh's limit: ``limit 22.4 s, 1.12x`` where the step is inside it,
    else the wind the step holds for (``holds for winds up to 86 m/s``), never a limit the step breaks. The limit a
    plan has is the advective estimate at ``assumed_wind_m_s`` or the acoustic bound, and a step the mesh admitted is
    inside the acoustic one, so a step over the limit is over the advective estimate."""
    dt, limit = float(dt_seconds), float(limit_seconds)
    if limit >= dt:
        return f"limit {limit:.3g} s, {limit / dt:.2f}x"
    return (f"holds for winds up to {assumed_wind_m_s * limit / dt:.0f} m/s; the forecast takes a shorter step if "
            "its start's winds need one")


__all__ = ["WIND_HEADROOM", "step_words", "strongest_wind", "wind_step", "wind_step_words"]

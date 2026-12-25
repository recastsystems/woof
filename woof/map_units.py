"""The units of a run's maps and soundings: by place, or as the user says.

BY PLACE (the default).  A run whose main region lies in the United States or
a US territory is drawn in US units (degrees F, inches) and every other run in
metric units (degrees C, mm of precipitation and precipitable water, cm of
snow).  Wind is in knots on every map.  The renderer applies the rule
(``rustwx_products::plot_design::UnitSystem``); this module names the place,
so the outer grid, its nests, a zoomed view and a sounding of one run are all
drawn in one system: the run's outermost grid's centre (:func:`run_place`).

SET BY THE USER.  ``--units us`` or ``--units metric`` on ``woof render``,
``go``, ``run`` and ``downscale``; ``RUSTWX_UNITS=us|metric`` is the
environment spelling and reaches every other command that draws (ensemble
maps, soundings, comparisons).

THE DEFECT THIS CLOSES: every map of a run over Europe, Asia or Australia was
drawn in degrees Fahrenheit and inches, with no way to ask for anything else.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

#: The renderer's units switch (``rustwx_products::plot_design::UNITS_ENV``).
UNITS_ENV = "RUSTWX_UNITS"

#: The place the renderer's default judges by, ``<lat>,<lon>``
#: (``rustwx_products::plot_design::UNITS_PLACE_ENV``).
UNITS_PLACE_ENV = "RUSTWX_UNITS_PLACE"

#: The vocabulary of ``--units``.
UNIT_SYSTEMS = ("auto", "us", "metric")

HELP = ("the units of every map: us (F, inches), metric (C, mm, cm of snow), "
        "or auto (default): US units for a run in the United States and "
        "metric units everywhere else.  Wind stays in knots")


def add_argument(parser) -> None:
    """``--units`` on a door that draws maps."""

    parser.add_argument("--units", choices=UNIT_SYSTEMS, default=None, help=HELP)


def environment_error() -> str | None:
    """Why :data:`UNITS_ENV` in this process's environment is refused, or None.

    Breakage it prevents: the renderer reads a word it does not know as
    ``auto``, so ``RUSTWX_UNITS=celsius`` drew a US run in degrees F and said
    nothing.
    """

    value = os.environ.get(UNITS_ENV, "").strip().lower()
    if value in ("", *UNIT_SYSTEMS):
        return None
    return f"{UNITS_ENV}={os.environ[UNITS_ENV]!r} is refused: give us, metric or auto"


def install(args) -> None:
    """A door's ``--units`` into this process's environment, for every map it draws.

    No ``--units`` leaves the environment as it is; on a door that has the
    option, a value of :data:`UNITS_ENV` the renderer would not know is
    refused by name, exit 2, before anything runs.
    """

    if not hasattr(args, "units"):
        return
    if args.units in UNIT_SYSTEMS:
        os.environ[UNITS_ENV] = args.units
        return
    problem = environment_error()
    if problem is not None:
        import sys

        command = getattr(args, "command", None)
        print(f"woof {command}: {problem}" if command else f"woof: {problem}",
              file=sys.stderr)
        raise SystemExit(2)


def active_term() -> str | None:
    """The unit system this process's renders are told, or None for the default."""

    value = os.environ.get(UNITS_ENV, "").strip().lower()
    return value if value in ("us", "metric") else None


def _centre(path: Path) -> tuple[int | None, float, float] | None:
    """``(GRID_ID, CEN_LAT, CEN_LON)`` of a history file, or None."""

    from woof.render import _netcdf_read

    try:
        with _netcdf_read(path) as dataset:
            lat = float(getattr(dataset, "CEN_LAT"))
            lon = float(getattr(dataset, "CEN_LON"))
            grid = getattr(dataset, "GRID_ID", None)
    except Exception:  # noqa: BLE001 - the renderer judges by the map's own centre
        return None
    if not (math.isfinite(lat) and math.isfinite(lon)) or abs(lat) > 90.0:
        return None
    return (None if grid is None else int(grid)), lat, lon


def run_place(frames) -> str | None:
    """``lat,lon`` of the outermost grid of the run that wrote ``frames``.

    A nest's own file gives way to its run's ``d01`` file beside it, so a
    nest over a border is drawn in the units of the run it belongs to.  None
    when no file says where it is: the renderer then judges by each map's own
    centre.
    """

    for frame in frames or ():
        path = Path(frame)
        if not path.is_file():
            continue
        centre = _centre(path)
        if centre is None:
            continue
        grid, lat, lon = centre
        if grid is not None and grid > 1:
            # Beside it, or above a nest that is filed by its lifetime (``d05/episode-002``).
            for folder in list(path.parents)[:3]:
                outer = next(iter(sorted(folder.glob("wrfout_d01_*"))), None)
                found = _centre(outer) if outer is not None else None
                if found is not None:
                    _, lat, lon = found
                    break
        return f"{lat:.4f},{lon:.4f}"
    return None


def environment(env: dict, frames) -> dict:
    """``env`` with the place the maps of ``frames`` take their units from.

    A unit system or a place already in ``env`` is kept.
    """

    env = dict(env)
    named = env.get(UNITS_ENV, "").strip().lower()
    if named in ("us", "metric") or env.get(UNITS_PLACE_ENV):
        return env
    place = run_place(frames)
    if place is not None:
        env[UNITS_PLACE_ENV] = place
    return env

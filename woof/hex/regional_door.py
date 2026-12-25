"""``woof hex regional`` -- a limited-area hex forecast at a point, in one command.

WHY THIS DOOR EXISTS.  A fine hex core at an arbitrary point, initialised and
driven at its boundary by a limited-area source, was five commands a user had
to chain by hand (``mesh-plan --point --generate``, ``intermediate``,
``init``, ``lbc``, then ``forecast --lbc-dir`` with ``$WOOF_HEX_MESH_ROWS``
set by hand).  Every one of those steps existed; nothing joined them, so a
headline regional capability had no front door.

This door composes the shipped doors in order and changes none of them:

1. ``mesh``         -- ``mesh-plan --point --generate`` (ladder spec, build,
                       admit, register the runtime rows, cull, vertical);
2. ``intermediate`` -- the source's projected-to-lat-lon intermediate door
                       over the cull's box, every hour of the run;
3. ``init``         -- the init door on the culled static and vertical, with
                       the source row's first guess and the table's run
                       switches (the same switches every global source uses);
4. ``lbc``          -- ``rw_mpas_lbc`` over the hourly intermediates;
5. ``forecast``     -- the forecast door with ``--lbc-dir``, its runtime rows
                       and contract ledger set here;
6. ``products``     -- the products door, completed before this command exits.

``contract`` (the regional contract deck on THIS cull's rings, with the class mint it needs) runs only when asked,
``--stage contract``: it is a recorded check, not a stage of the forecast.  Until 0.7.3 it ran before every forecast
and stopped the run when the deck or the mint failed, although the forecast opener stopped requiring its result on
2026-10-10 (cuda_regional_forecast_v841.open_regional_v841 records the anchor and assembles the run either way).

A SUITE WITH ITS OWN PRODUCER (hrrrv5, the rrfs_* suites: ``data/profiles/init-producers.v1.json``) takes
its producer end to end: ``init`` is the producer's case 7 on the cull (its own L60 vertical grid, RUC soil,
static built from the geography when the cull's lacks its fields), ``lbc`` the producer's case 9 on that
init's grid and fields, and the contract is keyed on the init's level count.  The first-guess level counts
are the ones the intermediate door measured on the files it wrote, so levels a source's composition adds
(a declared donor) reach both.

WHAT IS DATA.  The source is a ``limited_area`` row of the init-source table
(``data/init-sources.v1.json``) that names its intermediate row; the run
shape (fine spacing, core radius, vertical, hours, history cadence) is a
``limited_area`` row of ``data/countries.v1.json``.  Nothing below branches on
a source or case name: a second limited-area source is a row in each table.

Preparation stages reuse their outputs in ``--work-dir``. Forecast output
must have a fresh destination, as required by the forecast door.

FROM A KEPT HEX RUN.  ``--parent-grid --parent-static --parent-init
--parent-history-dir --parent-start`` cut the region from a hex forecast that
was kept as a start (its native history frames, mesh and init, as WOOF stores
them) instead of a limited-area source.  The stages are then

1. ``mesh``      -- as above, the region's own point mesh at its spacing;
2. ``analysis``  -- the parent's state at ``--parent-start`` as an analysis
                    file (``woof.hex.parent_state``: the frame rehydrated into a
                    copy of the parent's init, its clocks stamped);
3. ``init``      -- that analysis remapped onto the cull with the moving nest's
                    conservative operators (``woof.hex.analysis_remap``,
                    vertical-template kind on the cull's own vertical, the
                    parent cut to a cap around the region first);
4. ``lbc``       -- the boundaries from every parent frame through the window
                    (``woof.hex.nest_boundary``, capped parent, frames at once);
5. ``forecast``, ``products`` -- as above (``contract`` on request, as above).

The boundary interval is the parent's history interval.  Nothing here names a
case: the parent is whatever hex run wrote those files.
"""

from __future__ import annotations

from .met_names import met_glob, met_name
import argparse
from dataclasses import replace
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import MpasPortError
from .netcdf_lock import NETCDF

DATA = Path(__file__).with_name("data")
TABLE = DATA / "countries.v1.json"
ROWS_KEY = "limited_area"
DEFAULT_KEY = "limited_area_default"
STAGES = ("mesh", "intermediate", "init", "lbc", "forecast", "products")
#: The stages of a region cut from a kept hex run (``--parent-*``): the parent's state replaces the source's files.
PARENT_STAGES = ("mesh", "analysis", "init", "lbc", "forecast", "products")
#: Stages that run only when named with ``--stage``: the contract deck is a recorded check beside the forecast.
ON_REQUEST_STAGES = ("contract",)
#: Stages of a regional ensemble only (``--members``, woof.hex.regional_ensemble): --stage and --skip take them, and a
#: single region refuses them by name.
ENSEMBLE_STAGES = ("recentre", "ensemble-products")
#: A parent history frame's valid time, from its name (``cuda-history.2025-05-19_18.15.00.nc``).
_FRAME_TIME = __import__("re").compile(r"(\d{4}-\d{2}-\d{2}_\d{2}[.:]\d{2}[.:]\d{2})")
RECEIPT_SCHEMA = "gpuwm-hex.regional-run/v1"


class RegionalRefusal(MpasPortError):
    """The regional run cannot proceed, and the message names what would break."""


# ---------------------------------------------------------------------------
# the rows
# ---------------------------------------------------------------------------
def load_row(name: str | None, table: Path = TABLE) -> tuple[dict[str, Any], Path]:
    table = Path(table)
    data = json.loads(table.read_text(encoding="utf-8"))
    rows = data.get(ROWS_KEY) or []
    wanted = name or data.get(DEFAULT_KEY)
    if not wanted:
        raise RegionalRefusal(
            f"no --row was given and {table} names no {DEFAULT_KEY}; the run shape "
            "(fine spacing, core radius, vertical) has nothing to come from")
    found = [row for row in rows if row.get("id") == wanted]
    if len(found) != 1:
        known = ", ".join(row.get("id", "?") for row in rows) or "(none)"
        raise RegionalRefusal(
            f"limited-area row {wanted!r} must occur exactly once in {table}; known: {known}")
    row = found[0]
    for key in ("init_source", "fine_dx_m", "radius_km", "vertical_spec", "hours",
                "history_every_minutes"):
        if key not in row:
            raise RegionalRefusal(
                f"limited-area row {wanted!r} lacks {key}; the stage that reads it would "
                "have no value and nothing here guesses one")
    return row, table.parent


def resolve_regional_source(name: str, source_table=None) -> tuple[dict[str, Any], dict[str, Any]]:
    """A limited-area row, or a global row: a global model covers any region, so it initialises and drives a cull
    the way GFS drives a WRF domain (its Vtable intermediates, one per boundary time)."""
    from .init_sources import _norm, load_table, resolve_source

    table = source_table if source_table is not None else load_table()
    held = next((row.get("coverage", "global") for row in table["sources"]
                 if _norm(name) in {_norm(n) for n in (row["id"], *row.get("aliases", ()))}), "limited_area")
    source = resolve_source(table, name, coverage=held)
    return table, source


def _ruc_soil_row(args, table, source) -> dict[str, Any]:
    """The start's row, or the row with the deeper soil that the run's land surface needs (init_sources.ruc_soil_row)."""
    from .init_sources import ruc_soil_row
    from .physics_default import start_physics
    return ruc_soil_row(table, source, **start_physics(getattr(args, "forecast_arg", None)))


def blend_halves(blend, member, outside_member=None, source_table=None):
    """A blended start's rows and members for a region: ``(outside row, the inside row's member or None, the region's own
    member or None)``. The region runs the outside row for its start, its met and its edges; the inside source is laid over
    that start at the init stage. ``--member`` is the inside row's where that row is an ensemble (REFS), else the
    outside row's (GEFS); ``--outside-member`` names the outside row's when both are."""
    from .member_spec import MemberSpecRefusal, parse_one_member
    from .init_sources import load_table, resolve_source

    table = source_table if source_table is not None else load_table()
    halves = blend["blend"]
    _, outside = resolve_regional_source(halves["outside"], table)
    inside = resolve_source(table, halves["inside"], coverage="limited_area")
    if inside.get("members") is None:
        return outside, None, member if member is not None else outside_member
    if member is None:
        raise RegionalRefusal(f"--source {blend['id']}: its inside half {inside['id']} is an ensemble; name its member "
                              "with --member")
    if outside.get("members") is not None and outside_member is None:
        raise RegionalRefusal(f"--source {blend['id']}: both halves are ensembles; --member names {inside['id']}'s "
                              f"member and --outside-member names {outside['id']}'s")
    try:
        return outside, parse_one_member(member, inside), outside_member
    except MemberSpecRefusal as error:
        raise RegionalRefusal(str(error)) from None


def outside_run(blend, outside, cycle, lead, *, boundary_source=None, boundary_cycle=None, source_table=None):
    """The run and lead a blended region's outside half starts from: ``(cycle, lead)``. ``--boundary-cycle`` names it, with its
    lead counted to the start, as it does on the globe doors and ``init-source``; without it, and where the edges come from
    another row, it is the ordered cycle, which the outside row must have run.

    THE BREAKAGE THIS PREVENTS (0.7.13): ``regional --source hrrr-gfs --cycle 2026-12-22T21 --boundary-cycle 2026-12-22T18``
    was planned, took its edges from the 18Z run and asked GFS (or GEFS) for a 21Z run for the start: HTTP 404 after the mesh."""
    own = boundary_source is None or resolve_regional_source(boundary_source, source_table)[1]["id"] == outside["id"]
    if boundary_cycle and own:
        try:
            issued = datetime.strptime(boundary_cycle, "%Y-%m-%dT%H")
        except ValueError:
            raise RegionalRefusal(f"--boundary-cycle {boundary_cycle!r} is not YYYY-MM-DDTHH") from None
        admit_boundary_cycle(outside, issued)
        offset = int((cycle - issued).total_seconds() // 3600) + lead
        if offset < 0:
            raise RegionalRefusal(f"{outside['id']} boundary cycle {boundary_cycle} is later than the run's start "
                                  f"{cycle + timedelta(hours=lead):%Y-%m-%dT%H}; choose an earlier boundary cycle")
        return issued, offset
    hours = (outside.get("posting") or {}).get("cycle_hours")
    if hours and cycle.hour not in hours:
        earlier = next(when for when in (cycle - timedelta(hours=back) for back in range(1, 25)) if when.hour in hours)
        raise RegionalRefusal(
            f"--source {blend}: outside its inner source the start is {outside['id']}'s, which has no {cycle:%Y-%m-%dT%H} run. "
            f"Name an earlier one, whose forecast for the start's hour is then used there and at the edges: --boundary-cycle "
            f"{earlier:%Y-%m-%dT%H}" + ("" if own else " without --boundary-source"))
    return cycle, lead


# ---------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------
def _cycle(text: str) -> datetime:
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H")
    except ValueError as error:
        raise RegionalRefusal(
            f"--cycle {text!r} is not YYYY-MM-DDTHH; it is the source cycle the "
            "init's valid time and every boundary time are counted from") from error


def _ladder_cycle(issued: datetime) -> "datetime | int":
    """The cycle the posting ladders are read for: the cycle itself, so a dated ladder (a publisher's past range: IFS
    00/12 UTC runs stopped at f240 before 2024-11-12 06Z) decides; its UTC hour alone on an init_sources that has no
    dated ladders (no ``ladder_for``), whose ladder lookups take an hour only.

    THE BREAKAGE THIS PREVENTS (2026-11-13 walk): the regional door read the ladders by hour, so a 2024 IFS region
    past f240 passed its plan and was refused at its first table hour, after the mesh."""
    from . import init_sources

    return issued if hasattr(init_sources, "ladder_for") else issued.hour


def _boundary_step(cadence: Mapping[str, Any], cycle: "datetime | int", lead: int, hours: int,
                   requested: int | None = None) -> int:
    """The boundary step of a region driven by a table source: the finest spacing at which every boundary time is a
    lead the source posts (its ``ladders``, :func:`woof.hex.init_sources.boundary_step`), or ``--boundary-interval-hours``
    when every boundary time on it is posted; 0 when none is. The boundary times run on that step from the start
    through the first one at or past the run's end (:func:`woof.hex.init_sources.boundary_leads`, as the country door's
    endpoints do), so a run that ends between two posted hours reads the next posted hour past its end and the
    forecast's boundary pool interpolates to its end in time, as it does between any two boundary times.

    THE BREAKAGES THIS PREVENTS: (1) the plan read only ``interval_hours`` (GFS: 6), so ``--lead-hours 3`` on GFS was
    refused although GFS posts every hour to 120 h and its row's ladder says so (2026-10-28: ``woof hex regional
    --cycle 2026-10-27T18 --source gfs --lead-hours 3 --hours 12`` refused). (2) The step was ``interval_hours`` or
    its largest posted divisor, so a 6 h region from GFS, IFS, IFS 0.1 or GEFS got only its start and end boundaries
    though GFS posts hourly and IFS 3-hourly (HRDPS hex sheets, 2026-10-29: "hex from GFS 0.25 deg (6-hourly
    boundaries)" beside "HRDPS (hourly boundaries)"). (3) The step had to divide the run's length, so a region whose
    length is not a whole number of its source's posting steps was refused at plan on both doors after the site had
    quoted it (2026-11-13 walk: ICON 100 h from 00Z, 118 h from 18Z or 10 h from f090; IFS, AIFS and GEFS 25 h; GFS
    125 h): "... writes no lead at every boundary time from 0 h to 118 h ...".
    """
    from .init_sources import boundary_step

    when = cycle if isinstance(cycle, datetime) else int(cycle)
    return boundary_step(dict(cadence), when, int(lead), int(hours), requested=requested)


def history_cadence(hours: float, asked: "int | None", row_minutes: int) -> int:
    """Minutes between a region's history frames: the caller's, else the row's; when the row's does not divide a run
    that is not a whole number of them (90 min on an hourly row), the largest cadence that divides both, so the last
    frame falls at the run's end (30 min there). A caller's own cadence is the caller's, and the forecast door names one
    that does not divide the run."""
    if asked is not None:
        return int(asked)
    minutes = float(hours) * 60.0
    every = int(row_minutes)
    if minutes == int(minutes) and int(minutes) % every:
        every = math.gcd(every, int(minutes))
    return every


def _boundary_reach(cadence: Mapping[str, Any], cycle: "datetime | int", lead: int,
                    requested: int | None = None) -> tuple[int, int]:
    """``(last, most)``: the cycle's last posted hour, and the longest whole-hour run from ``lead`` that has a boundary
    step (0 when none), named in the plan's refusal so the caller can pick a length that runs."""
    from .init_sources import _lead_posted

    forecast = dict(cadence)
    top = int(forecast.get("max_hours") or 0)
    last = next((k for k in range(top, -1, -1) if _lead_posted(forecast, cycle, k)), 0)
    most = next((h for h in range(last - int(lead), 0, -1)
                 if _boundary_step(forecast, cycle, lead, h, requested)), 0)
    return last, most


def boundary_span(hours: float, step: "int | None") -> int:
    """Hours from the start to a region's last boundary time: the run's length rounded up to its boundary step (the
    first boundary time at or past the end); the length rounded up to the hour when there is no step (an intermediate
    door's hourly series, or a region cut from a kept run). A run of 6.5 h on hourly boundaries reads the 7 h one."""
    import math

    return int(math.ceil(float(hours) / int(step)) * int(step)) if step else int(math.ceil(float(hours)))


def _stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d_%H:%M:%S")


def _gfs_cycle(start: datetime) -> str:
    """The GFS cycle at or before ``start`` (00, 06, 12 or 18 UTC), as --boundary-cycle takes it."""
    return (start - timedelta(hours=start.hour % 6)).strftime("%Y-%m-%dT%H")


def region_reach_km(args, row, point, drawn, asked, geometry_two: bool, geometry_words: Sequence[str]) -> float:
    """How far from ``point`` the region's cut and its boundary rings reach, km."""
    from . import mesh_shape
    from .mesh_point import DEFAULT_BACKGROUND_KM, DEFAULT_CULL_PAD_SCALE, ladder_spec, predicted_cull_cells

    radius = float(args.radius_km if args.radius_km is not None else row["radius_km"])
    if drawn is not None:
        import numpy as np
        vertices = mesh_shape._ring(drawn)
        a, b = np.radians(vertices[:, 0]), np.radians(vertices[:, 1])
        c, d = np.radians(point)
        radius = float(6371.229 * np.arccos(np.clip(
            np.sin(a)*np.sin(c)+np.cos(a)*np.cos(c)*np.cos(b-d), -1, 1)).max())
    fine = float(args.fine_dx_m if args.fine_dx_m is not None else row["fine_dx_m"])
    background = float(getattr(args, "background_km", None) or row.get("background_km") or DEFAULT_BACKGROUND_KM)
    reach = None
    if asked is not None:
        reach = _mesh_row_reach(asked, point)
    elif geometry_two:
        # The row mesh-plan builds for these words, its rings walked at their own spacing.
        reach = _geometry_two_reach(args, point, radius, fine, background, geometry_words)
    if reach is None:
        # Geometry 2 has no ladder (any ratio of spacings is built), so the reach is read off the one
        # region it builds; the cut and its halo are the same circle either way.
        spec = ({"name": "reach", "background_km": background, "regions": [{
                    "shape": {"kind": "cap", "center_deg": [point[0], point[1]], "radius_km": radius},
                    "spacing_km": fine / 1000.0, "transition_km": 18.0 * fine / 1000.0}]}
                if geometry_two else
                ladder_spec(point, fine_dx_m=fine, radius_km=radius, background_km=background))
        cut = predicted_cull_cells(spec=spec, radius_km=radius, pad_scale=DEFAULT_CULL_PAD_SCALE)
        reach = cut["cut_radius_km"] + cut["halo_km"]
    return float(reach)


def source_reach_refusal(source, point, reach: float) -> str | None:
    """Why ``source`` does not cover a region reaching ``reach`` km from ``point``; None when it does."""
    from .hrrr_intermediate import SOURCE_ROWS, cap_coverage_refusal
    from .packaged_intermediate import coverage_refusal

    refusal = coverage_refusal(source, point, reach, margin_km=30)
    projected = (source.get("intermediate") or {}).get("row")
    if not refusal and source.get("coverage_window") is None and projected in SOURCE_ROWS:
        # A projected source (HRRR) declares no coverage window; its native grid is the window.
        refusal = cap_coverage_refusal(SOURCE_ROWS[projected], point, reach)
        blend = blend_beyond(source["id"])
        if refusal and blend and "Use --source gfs, move the point" in refusal:
            refusal = refusal.replace("Use --source gfs, move the point", f"Use --source {blend} ({source['id'].upper()} inside "
                                      "its grid and GFS outside it, at 00, 06, 12 or 18 UTC) or --source gfs, move the point")
    return refusal


def source_box_refusal(source, point, reach: float) -> str | None:
    """Why a corner of the latitude-longitude box round a circular region leaves a projected ``source``'s own grid while
    the circle itself fits; None when the box fits. The source's files are drawn on that box.

    THE BREAKAGE THIS PREVENTS (a 400 km region near the edge of HRRR's map, 16 Dec 2026): the plan passed, and after the
    mesh and a 1 GB download the start stopped with "the box ... leaves hrrr's native grid on its south side"."""
    from .hrrr_intermediate import SOURCE_ROWS
    from .regional_roster import inside_covers

    if (source.get("coverage_window") is not None or (source.get("intermediate") or {}).get("row") not in SOURCE_ROWS
            or inside_covers(source, point, reach, margin_km=0.0)):
        return None
    blend = blend_beyond(source["id"])
    return (f"the region reaches {reach:.0f} km from {float(point[0]):g},{float(point[1]):g}, and a corner of the box its "
            f"{source['id'].upper()} files are drawn on leaves that source's grid. Move the point inward, make --radius-km "
            "smaller, or use " + (f"--source {blend} ({source['id'].upper()} inside its grid and GFS outside it, at 00, 06, "
                                  "12 or 18 UTC) or " if blend else "") + "--source gfs. Nothing was built or downloaded.")


def blend_beyond(source_id: str) -> str | None:
    """The source row that keeps ``source_id`` inside its own grid and takes GFS outside it (hrrr: hrrr-gfs), or None."""
    from .init_sources import load_table

    return next((row["id"] for row in load_table(None)["sources"] if (row.get("blend") or {}).get("inside") == source_id
                 and str(row["blend"].get("outside", "")).startswith("gfs")), None)


def newest_cycle(args, source, hours) -> None:
    """``--cycle latest`` as the newest cycle of ``source`` that holds the run: its start and, where the edges are the
    same source's, every boundary hour.  A plan does not wait for one to post.

    THE BREAKAGE THIS PREVENTS (0.7.13): only a global run took ``--cycle latest``; a region refused the word, so a user
    had to know which cycle his source had posted by now."""
    if str(args.cycle).lower() != "latest":
        return
    from .global_cycle import CycleDriverError, resolve_cycle_argument

    lead = int(getattr(args, "lead_hours", None) or 0)
    if getattr(args, "boundary_source", None) in (None, source["id"]) and not getattr(args, "boundary_cycle", None):
        lead += int(math.ceil(float(hours)))
    try:
        resolve_cycle_argument(args, row=source, lead_hours=lead, wait=getattr(args, "stage", "all") != "plan",
                               say=lambda text: print(f"regional: {text}", file=sys.stderr, flush=True))
    except CycleDriverError as error:
        raise RegionalRefusal(str(error)) from error


def choose_source(args, row, point, reach: float) -> str:
    """The start's source where none is named: the row's own (HRRR) where it covers the region; HRRR inside its grid with
    GFS outside it (:func:`blend_beyond`) where the region's centre is inside and its edges are not, at a GFS cycle hour;
    else the row's ``init_source_elsewhere`` (GFS). A start time between two cycles of that source is its newest cycle at
    the forecast hour that is valid then. ``args`` gets the choice, and one line on stderr says it.

    THE BREAKAGE THIS PREVENTS (0.7.13, 18 Dec 2026): ``regional --point 48,8`` was refused because the region leaves
    HRRR's grid, in a paragraph about grid cells that named no source to use."""
    first, elsewhere = row["init_source"], row.get("init_source_elsewhere")
    if args.source or not elsewhere:
        return args.source or first
    _, source = resolve_regional_source(first)
    if source_reach_refusal(source, point, reach) is None:
        print(f"regional: no --source given: {first.upper()}, whose grid holds the whole region, gives the start",
              file=sys.stderr, flush=True)
        return first
    centre_inside = source_reach_refusal(source, point, 0.0) is None
    _, source = resolve_regional_source(elsewhere)
    latest = str(args.cycle).lower() == "latest"        # the newest cycle of whichever source is chosen here
    cycle = None if latest else _cycle(args.cycle)
    hours = (source.get("posting") or {}).get("cycle_hours")
    blend = blend_beyond(first) if centre_inside else None
    if (blend and not int(getattr(args, "lead_hours", None) or 0) and (latest or not hours or cycle.hour in hours)
            and getattr(args, "boundary_source", None) is None):
        # THE BREAKAGE THIS PREVENTS (0.7.13): a 300 km region at Miami or Seattle was refused for the few grid cells it
        # hangs over HRRR's edge, and later started from 25 km GFS throughout, though HRRR covers nearly all of it.
        args.source = blend
        print(f"regional: no --source given: {first.upper()} covers the centre of this region but not all of it, so it gives "
              f"the start inside its grid and {elsewhere.upper()} outside it (--source {blend})", file=sys.stderr, flush=True)
        return blend
    back = 0 if latest else next((h for h in range(24) if not hours or (cycle - timedelta(hours=h)).hour in hours), 0)
    args.source = elsewhere
    if back:
        args.cycle = (cycle - timedelta(hours=back)).strftime("%Y-%m-%dT%H")
        args.lead_hours = int(getattr(args, "lead_hours", None) or 0) + back
    lead = int(getattr(args, "lead_hours", None) or 0)
    print(f"regional: no --source given: {first.upper()} does not cover this region, so {elsewhere.upper()} gives the "
          f"start (cycle {args.cycle}{f', forecast hour {lead}' if lead else ''})", file=sys.stderr, flush=True)
    return elsewhere


def edges_beyond(source, cycle, lead, hours, *, requested=None, source_table=None, now=None):
    """The edges of a run its own source's cycle does not reach: ``(row id, boundary cycle)`` of the row named by
    ``boundaries.beyond``, on its newest cycle that is posted, starts no later than the run and holds every boundary
    time; None when the source's own cycle reaches the run's end, or no such cycle does.

    THE BREAKAGE THIS PREVENTS (0.7.13, 20 Dec 2026): HRRR is the default start of a region and posts 18 h on 20 of its
    24 cycles, so ``regional --cycle 2026-12-19T13 --hours 24`` was refused, though the same run with
    ``--boundary-source gfs --boundary-cycle 2026-12-19T12`` was planned."""
    from .init_sources import InitSourceRefusal, _utcnow

    beyond = (source.get("boundaries") or {}).get("beyond")
    if not beyond:
        return None
    _, own = resolve_regional_source((source.get("boundaries") or {}).get("default") or source["id"], source_table)
    try:
        admit_boundary_cycle(own, cycle)
    except (RegionalRefusal, InitSourceRefusal):
        pass
    else:
        if _boundary_step(own.get("forecast") or {}, _ladder_cycle(cycle), lead, hours, None):
            return None
    _, row = resolve_regional_source(beyond, source_table)
    start = cycle + timedelta(hours=lead)
    posting = row.get("posting") or {}
    now = (now or _utcnow()).replace(tzinfo=None)
    late = timedelta(minutes=float(posting.get("lag_minutes") or 0))
    for back in range(25):
        issued = start - timedelta(hours=back)
        if (posting.get("cycle_hours") and issued.hour not in posting["cycle_hours"]) or issued + late > now:
            continue
        try:
            admit_boundary_cycle(row, issued)
        except (RegionalRefusal, InitSourceRefusal):
            continue
        if _boundary_step(row.get("forecast") or {}, _ladder_cycle(issued), back, hours, requested):
            return row["id"], issued.strftime("%Y-%m-%dT%H")
    return None


def boundary_plan(source, cycle, lead, hours, *, name=None, boundary_cycle=None, requested=None, source_table=None):
    """Resolve boundary clocks before work starts. An older cycle must reach every endpoint.

    With no boundary row or cycle named, a run past the last hour of its source's cycle takes its edges from the row
    ``boundaries.beyond`` names (HRRR and RRFS: GFS)."""
    allowed = source.get("boundaries") or {}
    if name is None and boundary_cycle is None:
        beyond = edges_beyond(source, cycle, lead, hours, requested=requested, source_table=source_table)
        if beyond:
            name, boundary_cycle = beyond
    wanted = name or allowed.get("default") or source["id"]
    _, boundary = resolve_regional_source(wanted, source_table)
    if allowed.get("selectable") and boundary["id"] not in allowed["selectable"]:
        raise RegionalRefusal(f"{source['id']} cannot use {boundary['id']} boundaries; choose "
                              + ", ".join(allowed["selectable"]))
    text = boundary_cycle or cycle.strftime("%Y-%m-%dT%H")
    try:
        issued = datetime.strptime(text, "%Y-%m-%dT%H")
    except ValueError:
        raise RegionalRefusal(f"--boundary-cycle {text!r} is not YYYY-MM-DDTHH") from None
    admit_boundary_cycle(boundary, issued)
    start = cycle + timedelta(hours=lead)
    offset = int((start - issued).total_seconds() // 3600)
    if offset < 0:
        raise RegionalRefusal(f"{boundary['id']} boundary cycle {text} is later than the run's start "
                              f"{start:%Y-%m-%dT%H}; choose an earlier boundary cycle")
    road = boundary.get("intermediate") or {}
    if road.get("row") and road.get("backend") != "mapped-composition" and requested is not None:
        # The row's own intermediate door writes every hour it posts and the boundary producer reads every file it
        # finds, so a coarser step would be named in the receipt and not run.
        raise RegionalRefusal(f"--boundary-interval-hours {requested} would be ignored: {boundary['id']} "
                              "reads its hourly series through its own intermediate door")
    cadence = boundary.get("forecast") or {}
    from .lbc_producer import analysis_every_hours
    analyses = None if cadence else analysis_every_hours(boundary)
    step = None
    if cadence:
        posting = _ladder_cycle(issued)
        step = _boundary_step(cadence, posting, offset, hours, requested)
        if not step:
            last, most = _boundary_reach(cadence, posting, offset, requested)
            raise RegionalRefusal(
                (f"--boundary-interval-hours {requested}: " if requested is not None else "")
                + f"{boundary['id']} boundary cycle {text} writes no lead at every boundary time from "
                f"{offset} h to {offset + hours} h through the run's end "
                f"{start + timedelta(hours=hours):%Y-%m-%dT%H}: its last posted hour is f{last:03d}, and "
                + (f"the longest run from f{offset:03d} with a posted boundary hour at or past its end is {most} h"
                   if most else f"no run from f{offset:03d} has a posted boundary step")
                + "; choose a shorter run"
                + (f", or take the edges from GFS: --boundary-source gfs --boundary-cycle {_gfs_cycle(start)}"
                   if boundary["id"] != "gfs" else " or a newer boundary cycle"))
    elif analyses:
        # An analysis series (ERA5: its row's boundaries.analysis_every_hours): every boundary time is the source's
        # own analysis at that valid time, at the source's time step unless --boundary-interval-hours asks a
        # multiple of it (lbc_producer.source_endpoint_commands reads the same series for the country door).
        # THE BREAKAGE THIS PREVENTS (2026-11-13, every hex region from ERA5 on either door): both region
        # doors refused every ERA5 region at plan ("era5 declares no forecast cadence for its boundaries"), so the
        # site took and quoted the order and the box stopped before its mesh.
        if offset:
            raise RegionalRefusal(
                f"{boundary['id']} is a reanalysis with an analysis every {analyses} h and no forecast hours: its "
                f"boundaries are its analyses at each boundary time, so the run starts at one of its analysis "
                f"times (no --lead-hours, and a boundary cycle equal to the start {start:%Y-%m-%dT%H})")
        # A step that does not divide the run reads the analysis at the first boundary time past its end, as a
        # forecast row does (boundary_span).
        step = int(requested) if requested is not None else analyses
        if step < analyses or step % analyses:
            raise RegionalRefusal(
                f"--boundary-interval-hours {requested}: {boundary['id']} has an analysis every {analyses} h, so a "
                f"region's boundary step is a whole multiple of {analyses} h")
    elif not (boundary.get("intermediate") or {}).get("row"):
        raise RegionalRefusal(f"{boundary['id']} declares no forecast cadence for its boundaries")
    elif requested is not None:
        raise RegionalRefusal(f"--boundary-interval-hours {requested} would be ignored: {boundary['id']} "
                              "reads its hourly series through its own intermediate door")
    elif offset:
        raise RegionalRefusal(f"{boundary['id']} reaches the region through its own intermediate door, "
                              "which reads one cycle's lead hours from 0; its boundary cycle must match the start")
    return boundary, issued, offset, step


def boundary_member(source, boundary, member, token):
    """The member the boundary series reads: ``--boundary-member TOKEN`` of the boundary row when given (a member
    token of that row: ``m003``, ``3``, ``gep03``'s number 3; the row's own grammar, woof.hex.member_spec), else the
    start's member, which is also what one ``--member`` fed both rows before this option existed.

    A REFS start (rrfs-ens) takes its edges from a member of a global ensemble (gefs, ifs-ens, aifs-ens) or from
    another REFS member; the boundary row's members are its own numbers, so a token is read against that row."""
    if token is None:
        return member
    if boundary.get("members") is None:
        raise RegionalRefusal(f"--boundary-member {token}: {boundary['id']} boundaries declare no members, so the "
                              "member would be ignored; choose a boundary source that is an ensemble (--boundary-source)")
    from .member_spec import MemberSpecRefusal, parse_one_member, published_words

    try:
        return parse_one_member(token, boundary)
    except MemberSpecRefusal:
        raise RegionalRefusal(f"--boundary-member '{token}' is not a member of {boundary['id']} "
                              f"({published_words(boundary)})") from None


def ensemble_boundary_members(members, token, boundary):
    """``--boundary-member SPEC`` under ``--members``: the ``--boundary-member`` each member's door is given, by key.

    ``SPEC`` reads in the boundary row's grammar (woof.hex.member_spec): one member gives every member those edges;
    as many as the start members (in ``--members`` order, before ``--lagged``) pairs them one to one, a lagged copy
    taking its member's edges. Unset, every member's door reads its own member (None). Refused before any mesh.

    THE BREAKAGE THIS PREVENTS: an ensemble of REFS members could only take each member's own edges (or one
    deterministic row's), though GEFS, IFS ENS and AIFS ENS members give more spread at the edges and reach past REFS's
    f060."""
    keys = {member.key: (member.row, member.number, member.tag) for member in members}
    if token is None:
        return {key: None for key in keys}
    if boundary.get("members") is None:
        raise RegionalRefusal(f"--boundary-member {token}: {boundary['id']} boundaries declare no members, so the "
                              "member would be ignored; choose a boundary source that is an ensemble (--boundary-source)")
    from .member_spec import MemberSpecRefusal, parse_member_spec

    try:
        # No deterministic row is a boundary member: the table offered to the spec holds none.
        edges = parse_member_spec(str(token), boundary, {"sources": []})
    except MemberSpecRefusal as error:
        raise RegionalRefusal(str(error).replace("--members", "--boundary-member", 1)) from None
    bases = list(dict.fromkeys(keys.values()))
    if len(edges) == 1:
        paired = {base: edges[0].number for base in bases}
    elif len(edges) == len(bases):
        paired = {base: edge.number for base, edge in zip(bases, edges)}
    else:
        raise RegionalRefusal(f"--boundary-member '{token}' names {len(edges)} members of {boundary['id']} for "
                              f"{len(bases)} start members; name one for every member, or one per member in "
                              "--members order")
    return {key: str(paired[base]) for key, base in keys.items()}


def member_rows(source, cycle, boundary, issued, member, boundary_member=None):
    """The rows of a region's series that read a member (the start row reads ``--member``, the boundary row
    ``--boundary-member``, else the start's member), checked before the mesh: a missing member, one outside the row's
    members, or a member given to rows that declare none, is refused in the init door's own words.

    THE BREAKAGE THIS PREVENTS (2026-11-13, every GEFS region on the regional door): the door took no --member, so
    after the mesh was built each table hour's init-source refused "source 'gefs' is an ensemble; pass --member".
    """
    from .init_sources import Cycle, InitSourceRefusal, template_context

    if boundary_member is None:
        boundary_member = member
    rows = []
    for row, when, number in ((source, cycle, member), (boundary, issued, boundary_member)):
        if row.get("members") is None:
            continue
        try:
            template_context(Cycle.parse(when.strftime("%Y-%m-%dT%H")), row, number)
        except InitSourceRefusal as error:
            raise RegionalRefusal(str(error)) from None
        if row["id"] not in rows:
            rows.append(row["id"])
    if member is not None and not rows:
        raise RegionalRefusal(f"--member {member}: {source['id']}"
                              + (f" and {boundary['id']}" if boundary["id"] != source["id"] else "")
                              + " declare no members, so the member would be ignored")
    return rows


def member_number(token, source, boundary):
    """``--member`` as the GRIB member number: ``m003``, ``3``, ``003`` or the row's own tag (``gep03``), read against the
    first of the start and boundary rows that declares members (woof.hex.member_spec). An int (GEFS 0..30) is kept."""
    if token is None:
        return None
    if isinstance(token, int) or str(token).strip().isdigit():
        # A plain number is checked by member_rows in the init door's own words, as it always was.
        return int(token)
    from .member_spec import MemberSpecRefusal, parse_one_member

    row = next((r for r in (source, boundary) if r.get("members") is not None), source)
    try:
        return parse_one_member(token, row)
    except MemberSpecRefusal as error:
        raise RegionalRefusal(str(error)) from None


def takes_start_lead(source) -> bool:
    """Whether a row's own intermediate door starts its series at a later lead of the cycle (a time-lagged start): a
    packaged row (woof fetch --forecast-start-hour) or a projected row (HRRR's decoder takes any contiguous series),
    when its row declares the leads it posts (``forecast``)."""
    row = (source.get("intermediate") or {}).get("row")
    if not row or not source.get("forecast") or (source.get("intermediate") or {}).get("backend") == "mapped-composition":
        return False
    from .hrrr_intermediate import SOURCE_ROWS
    from .packaged_intermediate import handles
    return row in SOURCE_ROWS or handles(row)


def admit_boundary_cycle(source, issued):
    """Refuse a cycle the boundary row does not publish before any download is started."""
    from .init_sources import admit_cycle
    admit_cycle(source, issued)
    hours = (source.get("posting") or {}).get("cycle_hours")
    when = getattr(issued, "when", issued)
    if hours and (when.hour not in hours or when.minute or when.second):
        raise RegionalRefusal(f"{source['id']} boundary cycle {when:%Y-%m-%dT%H} is not published; "
                              f"choose UTC hours {hours}")


def _composition_requested(args) -> bool:
    return bool(getattr(args, "source_parameters", None) or getattr(args, "storm_merge", None))


def _table_road_row(source) -> bool:
    """A global row with a mapped composition (gfs): it has a table road and a composition road."""
    return ((source.get("intermediate") or {}).get("backend") == "mapped-composition"
            and source.get("coverage", "global") == "global")


def on_its_road(source, args, *, table_leads: bool):
    """``source`` as the series it feeds reads it: the road its intermediates travel and that road's first guess.

    A global source keeps its table-driven cadence unless the run requests composition selectors or a storm merge
    (or reads a table lead); otherwise adding a TC composition to a source row silently bypasses its posted leads and
    makes --boundary-interval-hours unusable. The table road decodes through the row's Vtable with the row's first
    guess (RH); the composition keeps its own humidity convention (SPECHUMD) and its own first guess.  Limited-area
    composition-only sources (HAFS) use their own door.  The start row and the boundary row both go through here.

    THE BREAKAGE THIS PREVENTS (woof hex 0.4.12 to 0.6.1 and the 0.7.0 candidate; 0.6.2 stopped these runs earlier, at
    the intermediate stage; found 29 Nov 2026 on
    ``woof hex regional --point 46.25,-93.65 --source rrfs --cycle 2026-11-25T18 --hours 3``): only the start row was
    put on its road, so the RRFS start's GFS boundaries travelled gfs's composition road (SPECHUMD, no RH) with the
    table road's ``use_spechumd: no``; rw_mpas_lbc formed qv from the absent RH, every boundary file's lbc_qv was 0,
    and the boundary zone dried out (Minneapolis 2 m dewpoint 17 -> -93 F in 3 h). The same pairing reached any
    ``--boundary-source gfs`` split from the start (another start row, or another boundary cycle), and was in the plan of
    ``--source gfs`` with a storm merge or --source-parameters (those stopped before their boundaries). The composition
    road also ignored the plan's hourly boundary step (it writes every 3 h).
    """
    if (source.get("intermediate") or {}).get("backend") != "mapped-composition":
        return source
    if _table_road_row(source) and (table_leads or not _composition_requested(args)):
        return {**source, "intermediate": {"row": None}}
    return {**source, "first_guess": source["intermediate"].get("first_guess", source["first_guess"])}


def _source_summary(source):
    return {"id": source["id"], "display_name": source.get("display_name"),
            "intermediate_row": (source.get("intermediate") or {}).get("row"),
            "first_guess": source["first_guess"]}


def parent_frames(directory: Path) -> list[tuple[datetime, Path]]:
    """A kept hex run's native history frames in ``directory``, by the valid time in their names, in time order."""
    found = []
    for path in sorted(Path(directory).glob("*history.*.nc")):
        match = _FRAME_TIME.search(path.name)
        if match:
            try:
                found.append((datetime.strptime(match.group(1).replace(".", ":"), "%Y-%m-%d_%H:%M:%S"), path))
            except ValueError:
                continue  # not a valid time: not a frame of the parent's
    return sorted(found)


def _parent(args: argparse.Namespace, hours: float) -> dict[str, Any] | None:
    """The kept hex parent (--parent-*), or None: its files, and the frames from the start through the window."""
    given = [getattr(args, name, None) for name in ("parent_grid", "parent_static", "parent_init", "parent_history_dir")]
    if not any(given) and not getattr(args, "parent_start", None):
        return None
    names = ("--parent-grid", "--parent-static", "--parent-init", "--parent-history-dir")
    missing = [flag for flag, value in zip(names, given) if value is None]
    if missing or not getattr(args, "parent_start", None):
        raise RegionalRefusal(
            f"{', '.join(missing) or '--parent-start'} was not given: a region cut from a kept hex run reads the "
            "parent's grid, static, init and history frames, and starts at one of its frames")
    for flag, value in zip(names[:3], given[:3]):
        if not Path(value).is_file():
            raise RegionalRefusal(f"{flag} {value} is not a file: the region is cut from the parent's own mesh and state")
    text = str(args.parent_start).replace("T", " ")
    try:
        start = datetime.strptime(text[:16], "%Y-%m-%d %H:%M") if len(text) > 13 else datetime.strptime(text, "%Y-%m-%d %H")
    except ValueError as error:
        raise RegionalRefusal(f"--parent-start {args.parent_start!r} is not YYYY-MM-DDTHH[:MM]") from error
    stop = start + timedelta(hours=hours)
    frames = parent_frames(Path(given[3]))
    at = [path for moment, path in frames if moment == start]
    # Through the first frame at or past the run's end: a region that ends between two of the parent's frames reads the
    # next one, and the forecast's boundary pool interpolates to its end, as on a source's posted hours.
    reach = min((moment for moment, _ in frames if moment >= stop), default=stop)
    window = [path for moment, path in frames if start < moment <= reach]
    if not at:
        raise RegionalRefusal(
            f"the parent has no history frame at {start:%Y-%m-%d %H:%M}; the region starts from the parent's state "
            f"at one of its frames ({', '.join(f'{m:%Y-%m-%d %H:%M}' for m, _ in frames[:6]) or 'none found'})")
    from .nest_boundary import ParentHistoryRefusal, require_edge_wind
    try:
        require_edge_wind(at[0])  # before the region's mesh is built
    except ParentHistoryRefusal as error:
        raise RegionalRefusal(str(error)) from None
    except OSError:
        pass  # not a readable NetCDF file: the stage that reads the parent's state names it
    if not window or max(m for m, _ in frames) < stop:
        last = max((m for m, _ in frames), default=start)
        raise RegionalRefusal(
            f"the parent's frames end at {last:%Y-%m-%d %H:%M}, before this {hours:g} h region would "
            f"({stop:%Y-%m-%d %H:%M}): its boundaries come from the parent's frames through the window")
    return {"grid": str(Path(given[0]).absolute()), "static": str(Path(given[1]).absolute()),
            "init": str(Path(given[2]).absolute()), "frame": str(Path(at[0]).absolute()),
            "history": [str(Path(p).absolute()) for p in window], "start": start.strftime("%Y-%m-%dT%H:%M")}


def _mesh_row(args: argparse.Namespace) -> dict[str, Any] | None:
    """``--mesh-spec ROW.json`` expanded (:mod:`woof.hex.mesh_ask`), with the door's own words set from it."""

    path = getattr(args, "mesh_spec", None)
    if path is None:
        return None
    from . import mesh_ask

    given = [f"--{word.replace('_', '-')}" for word in ("point", "shape", "ellipse", "fine_dx_m", "radius_km",
                                                         "background_km") if getattr(args, word, None) is not None]
    if given:
        raise RegionalRefusal(
            f"--mesh-spec names its own zones, spacing, background and rim; {', '.join(given)} would say them twice")
    try:
        asked = mesh_ask.expand(mesh_ask.load_row(path), geometry=getattr(args, "geometry", None),
                                ramp_onset=getattr(args, "ramp_onset", None))
    except mesh_ask.MeshAskRefusal as error:
        raise RegionalRefusal(str(error)) from error
    if asked["cut"] is None:
        raise RegionalRefusal(
            f"{path} is a whole globe; a region needs the row's domain to be "
            '{"kind": "region", "rim_km": KM} (a globe runs through mesh-plan --global-mesh --spec)')
    base = next(zone for zone in asked["zones"] if zone["name"] == asked["cut"]["around"])
    lat, lon = base["centre_deg"]
    args.point = f"{lat!r},{lon!r}"
    args.radius_km = (float(base["shape"]["radius_km"]) if base["shape"]["kind"] == "cap"
                      else math.sqrt(float(base["area_km2"]) / math.pi))
    args.fine_dx_m = float(asked["anchor_fine_km"]) * 1000.0
    args.background_km = float(asked["background"]["built_km"])
    return asked


def _mesh_row_reach(asked: Mapping[str, Any], point: tuple[float, float]) -> float:
    """How far from ``point`` a row's cut and its boundary rings reach, km (the source-coverage check)."""

    import numpy as np

    from . import mesh_ask, mesh_shape

    cut = asked["cut"]["region"]
    if cut["kind"] == "cap":
        centre = mesh_shape._xyz(*cut["center_deg"])
        far = (float(cut["radius_km"])
               + 6371.229 * float(np.arccos(np.clip(centre @ mesh_shape._xyz(*point), -1.0, 1.0))))
    else:
        vertices = mesh_shape._xyz(*mesh_shape._ring(cut).T)
        far = 6371.229 * float(np.arccos(np.clip(vertices @ mesh_shape._xyz(*point), -1.0, 1.0)).max())
    rim = asked["cut"]["rim_spacing_km"]
    # Past the cut each ring is wider than the one inside it where the spacing still grows
    # (mesh_ask.boundary_ring_reach_km); a row's own rim spacing, when it names one, is the floor. (It read the
    # background's spacing for a row that names none, which put a geometry-2 800 km region from HRRR 1,640 km out
    # where its rings end near 1,300 km.)
    floor = mesh_ask.BOUNDARY_RINGS * float(rim) if rim else 0.0
    return far + max(floor, mesh_ask.boundary_ring_reach_km(asked))


def _geometry_two_reach(args: argparse.Namespace, point: tuple[float, float], radius: float, fine: float,
                        background: float, words: Sequence[str]) -> float | None:
    """How far from ``point`` a geometry-2 region's cut and rings reach, from the row the mesh stage will build
    (mesh-plan's own request for the same words); None when that request cannot be read here."""

    from . import mesh_point
    from .cli import build_parser

    if getattr(args, "shape", None) is not None:
        core = ["--shape", str(args.shape)]
    elif getattr(args, "ellipse", None) is not None:
        core = [f"--ellipse={args.ellipse}"]
    else:
        core = [f"--point={point[0]},{point[1]}", "--radius-km", repr(float(radius))]
    try:
        arguments = build_parser().parse_args(["mesh-plan", *core, "--fine-dx-m", repr(float(fine)),
                                               "--background-km", repr(float(background)), *words])
        request = mesh_point.request_from_arguments(arguments)
    except (SystemExit, mesh_point.PointPlanRefusal):
        return None
    if request.ask is None or request.ask.get("cut") is None:
        return None
    return _mesh_row_reach(request.ask, point)


def _predicted_cells(point, radius_km: float, fine_dx_m: float, background_km: float) -> int | None:
    """About how many cells the region's mesh will hold, from its spacing profile, before anything is built."""

    from .mesh_point import DEFAULT_CULL_PAD_SCALE, PointPlanRefusal, predicted_cull_cells

    fine = fine_dx_m / 1000.0
    spec = {"name": "cells", "background_km": background_km, "regions": [{
        "shape": {"kind": "cap", "center_deg": [point[0], point[1]], "radius_km": radius_km},
        "spacing_km": fine, "transition_km": 18.0 * fine}]}
    try:
        return int(round(predicted_cull_cells(spec=spec, radius_km=radius_km,
                                              pad_scale=DEFAULT_CULL_PAD_SCALE)["predicted_cells"]))
    except (PointPlanRefusal, KeyError, ValueError, ZeroDivisionError):
        return None


def _forecast_levels(value: Mapping[str, Any]) -> int:
    """The levels the region's forecast will run: its start's own once built, else the producer's or the row's grid."""

    init = Path(value["paths"]["init"])
    levels = _init_levels(init) if init.is_file() else None
    if levels is None and _producer_suite(value) is None:
        from .vertical_spec import VerticalSpec
        try:
            levels = int(VerticalSpec.from_file(Path(value["paths"]["vertical_spec"])).n_vert_levels)
        except (OSError, ValueError, KeyError, MpasPortError):
            levels = None
    return int(levels or 59)


def _physics_route(value: Mapping[str, Any]) -> str:
    from .physics_suites import mpas_suite_names

    suite = _forecast_suite(value)
    return "mpas" if suite is not None and suite in mpas_suite_names() else "arwen"


def region_cards(args: argparse.Namespace, value: Mapping[str, Any], cells: int) -> dict[str, Any] | None:
    """The cards a region that names none runs on (woof.hex.card_choice.door_cards), or None where the choice is not
    this door's: cards named, no card readable here, the WOOF-ArWen route (its forecast door counts for itself), or a
    forecast word whose part runs on one card.

    THE BREAKAGE IT PREVENTS (woof hex 0.7.6 to 0.7.13): a 3 km region stepped on one card (182 s a forecast hour on
    the fast path, 1,100 km radius) while seven others of the host sat idle (32 s on eight), and a region over one
    card was refused only after its downloads, with no word of how many cards hold it."""

    from . import card_choice
    from .physics_suites import mpas_suite_names

    if any(getattr(args, key, None) is not None for key in SAMEHOST_FLAGS):
        return None
    suite = _forecast_suite(value)
    if suite is None or suite not in mpas_suite_names():
        return None
    if card_choice.one_card_word(value.get("forecast_args") or ()) is not None:
        return None
    memory = card_choice.visible_memory()
    if not memory:
        return None
    return card_choice.door_cards(int(cells), _forecast_levels(value), suite, regional=True, memory=memory)


def region_that_fits(value: Mapping[str, Any], choice: Mapping[str, Any]) -> str:
    """The largest region around this one's point that this host's cards hold, in words; empty for a drawn region, or
    where none is found."""

    from . import card_choice
    from .mesh_point import DEFAULT_BACKGROUND_KM, PointPlanRefusal, largest_point_region, largest_region_words

    memory = card_choice.visible_memory()
    if value.get("drawn_shape") or value.get("mesh_row") or not value.get("point_deg") or not memory:
        return ""

    def fits(cells: int) -> bool:
        return bool(card_choice.door_cards(cells, choice["levels"], choice["suite"], regional=True,
                                           memory=memory)["fits"])

    low, high = 0, int(choice["cells"])
    while high - low > 200:
        middle = (low + high) // 2
        low, high = (middle, high) if fits(middle) else (low, middle)
    try:
        return largest_region_words(largest_point_region(
            tuple(value["point_deg"]), fine_dx_m=float(value["fine_dx_m"]),
            background_km=float(value.get("background_km") or DEFAULT_BACKGROUND_KM),
            cells=int(low * 0.99)))                                                  # the built mesh counts within 1 %
    except (PointPlanRefusal, MpasPortError, KeyError, ValueError):
        return ""


def early_card_refusal(choice: Mapping[str, Any], region: Any = None, switch: str | None = None) -> str | None:
    """Why no count of this host's cards holds the region, in words, before anything is built or downloaded; None where
    one may. The mesh is not built yet, so only a region over its cards by more than the margin is stopped here: the
    forecast door prices the built one."""

    from . import card_choice
    from .device_admission import ROUTE_RUN_MARGIN

    if choice["fits"] or choice["required_mib"] is None:
        return None
    free = sorted(choice["free_mib"], reverse=True)[:choice["selected_cards"]]
    if choice["required_mib"] <= free[-1] * (1.0 + 2 * ROUTE_RUN_MARGIN):
        return None
    from . import host_memory
    if choice["selected_cards"] == 1 and choice.get("total_mib") and host_memory.would_take(
            choice["required_mib"] * card_choice.MIB, choice["free_mib"][0] * card_choice.MIB,
            choice["total_mib"][0] * card_choice.MIB, switch=switch):
        return None                      # the forecast door runs it with its rest in the machine's memory
    alike = card_choice.cards_that_would_do(choice["cells"], choice["levels"], choice["suite"], free[-1] * card_choice.MIB,
                                            regional=True)
    count = choice["selected_cards"]
    smaller = region() if region is not None else ""
    return (f"This region is about {choice['cells']:,} cells of {choice['levels']} levels with {choice['suite']}: on "
            f"{count} card{'s' if count != 1 else ''} it needs about {choice['required_mib']:,} MiB free on each, and "
            f"{free[-1]:,} MiB is free here. "
            + (f"{alike['cards']} cards like these hold it (about {alike['required_mib']:,} MiB each; --devices "
               f"{','.join(map(str, range(alike['cards'])))}). " if alike else "No count up to 8 cards like these holds it. ")
            + (f"{smaller} A wider --fine-dx-m also makes it fit. " if smaller else
               "A smaller --radius-km or a wider --fine-dx-m also makes it fit. ")
            + host_memory.door_words(switch).lstrip() + (" " if host_memory.door_words(switch) else "")
            + "Nothing was built or downloaded.")


def plan(args: argparse.Namespace) -> dict[str, Any]:
    from . import mesh_shape
    from .drivers.samehost_forecast_v841 import validate_partition_options
    from .mesh_point import drawn_shape, parse_point

    try:
        validate_partition_options(args)
    except ValueError as error:
        raise RegionalRefusal(str(error)) from error
    row, data_dir = load_row(args.row, args.table)
    asked = _mesh_row(args)
    from . import mesh_ask as _mesh_ask

    try:
        # The door's own geometry words, refused here in the row's words before anything is fetched.
        geometry_two = int(_mesh_ask.door_generator(args)["geometry"]) == 2
        geometry_words = _mesh_ask.door_argv(args)
    except _mesh_ask.MeshAskRefusal as error:
        raise RegionalRefusal(str(error)) from error
    # A drawn core (--shape/--ellipse) is the region; the circle is --point.
    drawn = drawn_shape(args)
    if drawn is not None and args.point is not None:
        raise RegionalRefusal("--point and a drawn core (--shape/--ellipse) were both given; name one")
    if drawn is not None and drawn["kind"] == "cap":
        point = (float(drawn["center_deg"][0]), float(drawn["center_deg"][1]))
        args.radius_km = float(drawn["radius_km"])
        drawn = None
    elif drawn is not None:
        point = mesh_shape.centroid(drawn)
    elif args.point is None:
        raise RegionalRefusal(
            "no fine core was named: pass --point LAT,LON, --shape FILE or "
            "--ellipse LAT,LON,SEMI_MAJOR_KM,SEMI_MINOR_KM[,AZIMUTH_DEG]")
    else:
        point = parse_point(args.point)
    probe_hours = args.hours if args.hours is not None else row["hours"]
    parent = _parent(args, float(probe_hours))
    if parent is not None:
        # A region cut from a kept hex run: no limited-area source; its start is the parent's frame.
        table = {"run_switches": {}}
        source = {"id": "hex-parent", "display_name": "kept hex run",
                  "intermediate": {"row": None}, "first_guess": None}
        cycle = datetime.strptime(parent["start"], "%Y-%m-%dT%H:%M")
        blend = blend_member = coverage_reach = None
        member = getattr(args, "member", None)
    else:
        blend = blend_member = None
        member = getattr(args, "member", None)
        if not getattr(args, "cycle", None):
            raise RegionalRefusal(
                "--cycle was not given: the source cycle is what the init's valid time and every boundary time "
                "are counted from (or cut the region from a kept hex run with --parent-*)")
        coverage_reach = region_reach_km(args, row, point, drawn, asked, geometry_two, geometry_words)
        source_name = choose_source(args, row, point, coverage_reach)
        table, source = resolve_regional_source(source_name)
        source = _ruc_soil_row(args, table, source)
        newest_cycle(args, source, probe_hours)
        if source.get("blend"):
            # A blend row (HRRR inside its grid over GFS) has no first guess or boundary cadence of its own: the region
            # runs its outside row for the start, the met and the boundaries, then blends the inside source over that
            # start at the init stage (blend_start, the global door's route). THE BREAKAGE THIS PREVENTS: --source
            # hrrr-gfs stopped the plan with KeyError 'first_guess' (18 Nov 2026), so no region could start from
            # the analysis the forecast work starts from.
            blend = source["id"]
            source, blend_member, member = blend_halves(source, member, getattr(args, "outside_member", None), table)
        cycle = _cycle(args.cycle)
        from .init_sources import admit_column_top, admit_cycle

        # Refused before the mesh and any download: a cycle the source never posted or posted without what
        # the init needs (the row's cycles block).
        admit_cycle(source, cycle)
        admit_column_top(source, cycle, _forecast_suite({"forecast_args": getattr(args, "forecast_arg", None)}))
    lead = int(getattr(args, "lead_hours", None) or 0)
    if lead and parent is not None:
        raise RegionalRefusal("--lead-hours applies to a source cycle; a region cut from a kept hex run starts at "
                              "--parent-start")
    inside_run = None
    if blend is not None:
        # From here on cycle and lead are the outside half's, which is the region's own start; the blend keeps the ordered ones.
        ordered = cycle, lead
        cycle, lead = outside_run(blend, source, cycle, lead, boundary_source=getattr(args, "boundary_source", None),
                                  boundary_cycle=getattr(args, "boundary_cycle", None), source_table=table)
        inside_run = ordered if ordered != (cycle, lead) else None
    # A global source keeps its table-driven boundary cadence unless the run requests composition selectors or
    # a storm merge. Otherwise adding a TC composition to a source row silently bypasses its posted leads and
    # makes --boundary-interval-hours unusable. Composition keeps its own humidity convention; ordinary table
    # decoding keeps the source's first guess. Limited-area composition-only sources still use their own door.
    if parent is None:
        if lead and _composition_requested(args) and _table_road_row(source):
            raise RegionalRefusal(
                f"--lead-hours runs {source['id']!r} from its table leads; --source-parameters and the storm "
                "merge belong to its composition door, which reads one cycle's hours from 0")
        source = on_its_road(source, args, table_leads=bool(lead))
    hours = args.hours if args.hours is not None else row["hours"]
    if not (math.isfinite(float(hours)) and float(hours) > 0):
        raise RegionalRefusal(f"--hours {hours} is not a positive length of run")
    # THE BREAKAGE THIS PREVENTS (0.7.13): a region had to run whole hours ("--hours 6.5 is not a whole number of hours
    # of at least 1"), so no 30 or 90 minute nowcast, though a run that ends between two posted hours already reads the
    # next one (boundary_span) and the forecast interpolates its edges to the end. Any length runs that is a whole
    # number of the forecast's steps (the forecast door checks that against the mesh's step); the boundary plan takes
    # the length rounded up to the hour.
    hours = int(hours) if float(hours) == int(float(hours)) else float(hours)
    edge_hours = int(math.ceil(hours))
    requested = getattr(args, "boundary_interval_hours", None)
    if parent is None:
        if lead < 0:
            raise RegionalRefusal(f"--lead-hours {lead} is negative; choose a posted start lead")
        boundary, issued, boundary_lead, interval = boundary_plan(
            source, cycle, lead, edge_hours, name=getattr(args, "boundary_source", None),
            boundary_cycle=getattr(args, "boundary_cycle", None), requested=requested)
        if boundary["id"] != source["id"] or issued != cycle:
            # The edges are made by the same start program: hrrrv5 from GFS with the edges of an IFS cycle that ends at
            # 50 hPa passed the plan and stopped at the first edge file, after mesh, download and start.
            admit_column_top(boundary, issued, _forecast_suite({"forecast_args": getattr(args, "forecast_arg", None)}))
        if (not getattr(args, "boundary_source", None) and not getattr(args, "boundary_cycle", None)
                and boundary["id"] != ((source.get("boundaries") or {}).get("default") or source["id"])):
            print(f"regional: {source['id'].upper()}'s {cycle:%Y-%m-%dT%H} cycle ends before this {hours:g} h run does, so "
                  f"the edges come from {boundary['id'].upper()} (cycle {issued:%Y-%m-%dT%H})", file=sys.stderr, flush=True)
        member = member_number(member, source, boundary)
        edges_member = boundary_member(source, boundary, member, getattr(args, "boundary_member", None))
        # Another member of the start's own row (REFS m003 with m001's edges) is a series of its own, as another row
        # or another cycle is.
        split = source["id"] != boundary["id"] or cycle != issued or edges_member != member
        members = member_rows(source, cycle, boundary, issued, member, edges_member)
        from .packaged_intermediate import engine_minimum_refusal
        for candidate in dict.fromkeys((source["id"], boundary["id"])):
            refusal = engine_minimum_refusal(source if candidate == source["id"] else boundary)
            if refusal:
                raise RegionalRefusal(refusal)
        # The boundary row travels the road the start row's rule gives it, with that road's first guess (on_its_road).
        # Unsplit, the boundaries read the start's own met directory, so they are the start row on its road.
        boundary = on_its_road(boundary, args, table_leads=False) if split else source
        cadence = ((boundary.get("intermediate") or {}).get("cadence_hours")
                   if (boundary.get("intermediate") or {}).get("backend") == "mapped-composition"
                   and (boundary.get("intermediate") or {}).get("row") else None)
        if cadence and interval != cadence:
            # THE BREAKAGE THIS PREVENTS (woof hex 0.7.0 candidate, 29 Nov 2026): a composition road writes one
            # intermediate every cadence_hours whatever the plan says, so a storm-merge region planned a 1 h boundary
            # step from the row's table cadence and got boundaries every 3 h, and the receipt said 1.
            if requested is not None:
                raise RegionalRefusal(
                    f"--boundary-interval-hours {requested}: {boundary['id']}'s composition (asked for by "
                    f"--source-parameters or the storm merge) writes a boundary every {cadence} h")
            interval = cadence
        if (source.get("intermediate") or {}).get("row") and lead:
            if not takes_start_lead(source):
                raise RegionalRefusal(f"--lead-hours needs a source that writes forecast leads through its table row; "
                                      f"{source['id']!r} reaches the region through its own intermediate door")
            # A time-lagged start through the row's own door (REFS, RRFS, HRRR): the start lead is one its cycle posts
            # (the boundary plan checked the boundary row's leads; a split start is checked here in the row's words).
            from .init_sources import Cycle, InitSourceRefusal, template_context
            try:
                template_context(Cycle.parse(cycle.strftime("%Y-%m-%dT%H")), source,
                                 member if source.get("members") is not None else None, lead)
            except InitSourceRefusal as error:
                raise RegionalRefusal(str(error)) from None
        condensate = getattr(args, "start_condensate", None) or "auto"
        if condensate == "companion":
            from .hrrr_intermediate import IntermediateRefusal
            from .packaged_intermediate import condensate_profile
            try:
                condensate_profile(source, condensate)
            except IntermediateRefusal as error:
                raise RegionalRefusal(str(error)) from None
    else:
        if (getattr(args, "boundary_source", None) or getattr(args, "boundary_cycle", None) or requested is not None
                or getattr(args, "boundary_member", None) is not None):
            raise RegionalRefusal("a region cut from a kept hex run takes its boundaries from every parent frame")
        if member is not None:
            raise RegionalRefusal(f"--member {member} names a member of an ensemble source; a region cut from a "
                                  "kept hex run starts from that run")
        if getattr(args, "start_condensate", None) == "companion":
            raise RegionalRefusal("--start-condensate companion: a region cut from a kept hex run starts from that "
                                  "run's own state, clouds included")
        members = []
        boundary, issued, boundary_lead, interval, split = source, cycle, lead, None, False
        edges_member = None
    # Before mesh generation or prefetch: case 7 cannot extrapolate beyond a finite source map.
    for candidate in ((source, boundary) if parent is None else ()):
        refusal = source_reach_refusal(candidate, point, coverage_reach)
        if not refusal and drawn is None:
            refusal = source_box_refusal(candidate, point, coverage_reach)
        if refusal:
            raise RegionalRefusal(refusal)
    predicted_cells = None
    if parent is None and asked is None:
        from .mesh_point import DEFAULT_BACKGROUND_KM
        predicted_cells = _predicted_cells(
            point, (float(args.radius_km if args.radius_km is not None else row["radius_km"]) if drawn is None
                    else float(mesh_shape.equal_area_radius_km(drawn))),
            float(args.fine_dx_m if args.fine_dx_m is not None else row["fine_dx_m"]),
            float(getattr(args, "background_km", None) or row.get("background_km") or DEFAULT_BACKGROUND_KM))
    start = cycle + timedelta(hours=lead)
    stop = start + timedelta(hours=hours)
    if args.vertical_spec:
        from .vertical_spec import missing_spec_words, resolve_spec_path
        vertical = resolve_spec_path(args.vertical_spec)        # a file, or a packaged grid's name (l127-v3)
        if not vertical.is_file():
            raise RegionalRefusal(missing_spec_words(args.vertical_spec) + ". Nothing was built or downloaded.")
    else:
        vertical = data_dir / row["vertical_spec"]
    if parent is not None and not args.vertical_spec:
        # THE BREAKAGE THIS PREVENTS (3 Dec 2026, 2 March 2012 Kentucky chain): a region cut from a hrrrv5 parent
        # (L59, top 25,878.7 m, built by the hrrrv5 producer) took the row's own capsule (tc55: L55, top 30 km), and
        # the init stage stopped after the mesh with "absolute-height prototype requires an identical physical model
        # top".  A nest's start is remapped from its parent, so its vertical grid is the parent's.
        matched = _parent_vertical_spec(getattr(args, "parent_init", None))
        if matched is not None:
            vertical = matched
    root = Path(args.work_dir).expanduser().absolute()
    first_guess = source["first_guess"]
    switches = table["run_switches"]
    from .global_door import forecast_arg_physics
    physics_flags = _physics_default_flags(args, float(args.fine_dx_m if args.fine_dx_m is not None
                                                       else row["fine_dx_m"]))
    from .mpasphys.forecast_v842 import forecast_args_slot_refusal
    from .mesh_point import DEFAULT_BACKGROUND_KM
    slot_refusal = forecast_args_slot_refusal(
        physics_flags, limited_area=True,
        nominal_dx_m=float(args.fine_dx_m if args.fine_dx_m is not None else row["fine_dx_m"]),
        coarsest_dx_m=1000.0 * float(getattr(args, "background_km", None) or row.get("background_km")
                                     or DEFAULT_BACKGROUND_KM))
    if slot_refusal is not None:
        # The forecast door's own refusal, read before the mesh and any download (forecast_args_slot_refusal).
        raise RegionalRefusal(slot_refusal + " Nothing was built or downloaded.")
    if parent is None and getattr(args, "storm_merge", None):
        from .mapped_intermediate import storm_merge_tool_refusal
        tool_refusal = storm_merge_tool_refusal()
        if tool_refusal is not None:
            raise RegionalRefusal(tool_refusal)
    producer = _producer_suite({"forecast_args": physics_flags})
    if args.vertical_spec and producer and parent is None:
        # THE BREAKAGE THIS PREVENTS (13 Nov 2026): a producer suite builds its start with
        # its producer's own vertical grid (L60 for hrrrv5) and never reads the file, so a region asked for other
        # levels ran on L60 and said nothing.
        raise RegionalRefusal(
            f"--vertical-spec {args.vertical_spec} cannot apply to the {producer} suite: its start is built by "
            f"{producer}'s own producer on that producer's vertical grid (L60 for hrrrv5), which would ignore the "
            "file. Leave --vertical-spec out to run on that grid, or choose a suite that builds its start from the "
            "row's vertical grid.")
    if parent is None and args.vertical_spec:
        _refuse_a_lid_above_the_source(vertical, row=table_row_of(source["id"]), source=source["id"])
    if parent is None:
        from .mpasphys.rrfs.cold_start_rrfs import require_boundary_producer
        require_boundary_producer(getattr(args, "boundary_recipe", None), producer)
    return {
        "schema": "gpuwm-hex.regional-plan/v1",
        "row": row,
        "source": {"id": source["id"], "display_name": source.get("display_name"),
                   "intermediate_row": (source.get("intermediate") or {}).get("row"),
                   "first_guess": first_guess},
        # A blend row named by --source: its id (the init stage blends it over the outside row's start), else None.
        "blend_source": blend,
        **({"blend_member": blend_member} if blend_member is not None else {}),
        # The inside half's own run, where the outside half starts from an earlier one (outside_run).
        **({"blend_cycle": f"{inside_run[0]:%Y-%m-%dT%H}", "blend_lead_hours": inside_run[1]} if inside_run else {}),
        "lead_hours": lead,
        # The ensemble member every series of a row in member_rows reads (init-source --member), else None.
        "member": member if members else None,
        "member_rows": members,
        # The member a split boundary series of an ensemble row reads when --boundary-member names it; absent without
        # the option (the edges then read the start's member, as before), so a plan without it is the tip's key for key:
        # a GEFS start with an earlier --boundary-cycle, or GFS / GEFS starts with ensemble edges, already split.
        **({"boundary_member": edges_member}
           if (split and boundary["id"] in members and edges_member is not None
               and getattr(args, "boundary_member", None) is not None) else {}),
        # A REFS member's start words, only when asked: the condensate the start takes (--start-condensate; unset, the
        # intermediate door lends the companion's when the row has one) and the fetch cache members share.
        **({"shared_edges": True} if getattr(args, "shared_edges", False) else {}),
        **({"start_condensate": args.start_condensate}
           if (getattr(args, "start_condensate", None) or "auto") != "auto" else {}),
        **({"source_cache": str(Path(args.source_cache).expanduser().absolute())}
           if getattr(args, "source_cache", None) else {}),
        # A sealed generated forecast the start and every boundary hour read (--earth2-input; only when asked).
        **({"earth2_input": str(Path(args.earth2_input).expanduser().absolute())}
           if getattr(args, "earth2_input", None) else {}),
        "boundary_source": _source_summary(boundary),
        "boundary_cycle": issued.strftime("%Y-%m-%dT%H"),
        "boundary_lead_hours": boundary_lead,
        "split_boundary": split,
        "boundary_interval_hours": interval,
        "point_deg": list(point),
        "drawn_shape": drawn,
        # A mesh row (woof.hex.mesh_ask) the mesh stage hands to mesh-plan --spec as written.
        "mesh_row": None if asked is None else str(Path(args.mesh_spec).expanduser().absolute()),
        # --geometry / --ramp-onset as the mesh stage passes them on (empty: the generator's default).
        **({"mesh_generator_argv": geometry_words} if geometry_words else {}),
        # --mesh-exe: another build of the generator for the mesh stage (the mesh door's own word, passed on).
        **({"mesh_exe": str(Path(args.mesh_exe).expanduser().absolute())} if getattr(args, "mesh_exe", None) else {}),
        "fine_dx_m": float(args.fine_dx_m if args.fine_dx_m is not None else row["fine_dx_m"]),
        "radius_km": (float(mesh_shape.equal_area_radius_km(drawn)) if drawn is not None else
                      float(args.radius_km if args.radius_km is not None else row["radius_km"])),
        # How far from the point the cut and its boundary rings reach, km: the source-coverage check's own reach (the
        # farthest drawn vertex or the cap, padded as the cull pads it, plus the rings). The boundary window is sized
        # from it (_regional_boundary_window).
        **({"coverage_reach_km": round(coverage_reach, 3)} if coverage_reach else {}),
        # The halving ladder the region's mesh is built on: given, the row's, or the generator's default (120 km).
        # Any spacing is a rung of some ladder, so the caller (WOOF) names the one that holds its spacing instead of
        # being limited to the 120 km ladder's 937.5 m / 1.875 km / 3.75 km.
        **({"predicted_cells": predicted_cells} if predicted_cells else {}),
        "background_km": (float(args.background_km) if getattr(args, "background_km", None) is not None
                          else (float(row["background_km"]) if row.get("background_km") is not None else None)),
        "card": args.card,
        "cycle": (parent["start"] if parent is not None else f"{cycle:%Y-%m-%dT%H}" if inside_run else args.cycle),
        "parent": parent,
        # The hex default physics (MPAS suite by mesh, woof.hex.physics_default) is written into the region's
        # forecast flags here, so the init, step and species rules below see the suite the forecast runs.
        "forecast_args": physics_flags,
        "boundary_recipe": getattr(args, "boundary_recipe", None) or "default",
        "physics": forecast_arg_physics(physics_flags),
        "hours": hours,
        "history_every_minutes": history_cadence(hours, args.history_every_minutes, row["history_every_minutes"]),
        "start_time": _stamp(start),
        "stop_time": _stamp(stop),
        # The last boundary time: the first one on the step at or past the run's end (boundary_span). The boundary
        # stages read and write the series through it; the forecast stops at stop_time, between its last two.
        "boundary_hours": boundary_span(hours, interval),
        "boundary_stop_time": _stamp(start + timedelta(hours=boundary_span(hours, interval))),
        "run_switches": {key: value for key, value in switches.items() if key != "about"},
        "paths": {
            "work": str(root),
            "mesh": str(root / "mesh"),
            "grib": str(Path(args.grib_dir).expanduser().absolute() if args.grib_dir else root / "grib"),
            "met": str(root / "met"),
            "lbc_met": str(root / "lbc-met" if split else root / "met"),
            "init": str(root / "init" / "init.nc"),
            "analysis": str(root / "parent-analysis" / "analysis.nc"),
            "contract": str(root / "contract"),
            "forecast": str(root / "forecast"),
            "scratch": str(root / "scratch"),
            "vertical_spec": str(vertical.resolve()),
        },
    }


def run_row_label(value: Mapping[str, Any]) -> str:
    """The name a run's log, events and closing line give its shape: the table row's id when the run keeps the row's
    fine spacing, else the same name at the spacing the run builds (``point-937m`` run at ``--fine-dx-m 3000`` is
    ``point-3000m``).  The receipt keeps the table row's id under ``row`` (a staged rerun matches on it).

    THE BREAKAGE THIS PREVENTS (0.7.6 walk, a 3 km Montana region): every event of a ``--fine-dx-m 3000`` run was
    tagged ``"row": "point-937m"`` and its done line read ``point-937m 2026-12-08T17 at [46.5, -111.0]``, a 937.5 m
    shape the run never built."""
    row = value["row"]
    name = str(row["id"])
    fine = value.get("fine_dx_m")
    if fine is None or float(fine) == float(row["fine_dx_m"]):
        return name
    spacing = f"{float(fine):g}m"
    if re.fullmatch(r"point-[0-9.]+m", name):
        return f"point-{spacing}"
    return f"{name}@{spacing}"


def as_it_runs(value: Mapping[str, Any]) -> dict[str, Any]:
    """The plan with its ``row`` as this run has it: the template's own spacing, radius and hours replaced by the run's.

    THE BREAKAGE THIS PREVENTS (0.7.13): the plan of a 3 km region of 150 km radius for 1 h opened with ``point-937m``,
    ``fine_dx_m 937.5``, ``radius_km 100`` and ``hours 3``, the table row the run started from, so a user could not tell
    whether the options had been taken."""
    row = dict(value["row"])
    label = run_row_label(value)
    if label != row["id"]:
        row = {"id": label, "template": row.pop("id"), **row}
    row.update({key: value[key] for key in ("fine_dx_m", "radius_km", "hours", "history_every_minutes") if key in value})
    return {**value, "row": row}


def plan_line(value: Mapping[str, Any]) -> str:
    """The run in one sentence, for a person who reads the plan."""
    lat, lon = value["point_deg"]
    spacing = float(value["fine_dx_m"])
    dx = f"{spacing / 1000:g} km" if spacing >= 1000 else f"{spacing:g} m"
    cells = f", about {int(value['predicted_cells']):,} cells" if value.get("predicted_cells") else ""
    suite = (value.get("physics") or {}).get("suite")
    lead = f" at lead {value['lead_hours']} h" if value.get("lead_hours") else ""
    start = ("a kept hex run" if value.get("parent") else f"{value['source']['id']} {value['cycle']}{lead}")
    return (f"woof hex regional: {dx} cells to {value['radius_km']:g} km from {abs(lat):.2f}{'N' if lat >= 0 else 'S'} "
            f"{abs(lon):.2f}{'W' if lon < 0 else 'E'}{cells}; {value['hours']:g} h from {start}, a frame every "
            f"{value['history_every_minutes']} min{f', {suite} physics' if suite else ''}. Nothing has run.")


# ---------------------------------------------------------------------------
# the stages
# ---------------------------------------------------------------------------
def _generated(value: Mapping[str, Any]) -> dict[str, Any]:
    receipts = sorted(Path(value["paths"]["mesh"]).glob("*.point-generate.json"))
    if not receipts:
        raise RegionalRefusal(f"{Path(value['paths']['mesh']).parent} has no mesh yet: give the same command once with "
                              "--stage mesh, or without --stage to run everything")
    if len(receipts) != 1:
        raise RegionalRefusal(
            f"{value['paths']['mesh']} holds {len(receipts)} point-generate receipts; the "
            "later stages read the cull, its rows file and its vertical from exactly one")
    own_mesh_folder(receipts[0])
    return json.loads(receipts[0].read_text(encoding="utf-8")) | {"_path": str(receipts[0])}


def say_moved_to(path: Path, before: str, now: str) -> None:
    """A JSON file's full paths under the folder ``before`` read as paths under ``now`` (a new file, renamed over the old
    one, so a copy made of hard links does not change the run it was copied from)."""
    text = path.read_text(encoding="utf-8")
    moved = text.replace(before + "/", now + "/").replace(before + '"', now + '"')
    if moved != text:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(moved, encoding="utf-8")
        temporary.replace(path)


def rows_without_an_absent_parent(rows: Path) -> None:
    """``mesh-rows.json`` without the row of the large mesh the region was cut from, when a copy left that mesh out: the
    forecast reads the region's own files, and it checks every row's file."""
    document = json.loads(rows.read_text(encoding="utf-8"))
    kept = [row for row in document.get("rows") or [] if row.get("kind") != "generated-parent-grid"
            or Path(str(row.get("grid"))).is_file()]
    if len(kept) != len(document.get("rows") or []):
        temporary = rows.with_name(rows.name + ".tmp")
        temporary.write_text(json.dumps({**document, "rows": kept}, indent=2) + "\n", encoding="utf-8")
        temporary.replace(rows)


def own_mesh_folder(record: Path) -> None:
    """The mesh records of a region whose folder was copied or moved name this folder's own files, not the first one's.

    THE BREAKAGE THIS PREVENTS (Iowa, 23 Dec 2026): the records hold full paths, so a finished region copied to try
    another setting wrote its hourly edge files into the run it was copied from, over that run's own, without a word; a
    copy on another machine stopped with "names a grid ... that is not a file".  A member of an ensemble reads the
    run's shared mesh by design; its links are made anew by regional_ensemble.link_member_mesh."""
    try:
        document = json.loads(record.read_text(encoding="utf-8"))
        before = Path(document["cull"]["grid"])
    except (OSError, ValueError, KeyError, TypeError):
        return
    here = record.parent.absolute()
    if (document.get("ensemble") or {}).get("shared_mesh") or not before.is_absolute() or before.parent == here:
        return
    try:
        if os.path.samefile(before.parent, here):
            return
    except OSError:
        pass        # the first folder is not on this machine
    names = {str(before.parent)}
    try:        # the rows may name a third folder: a copy of a copy, whose rows alone were mended by hand
        rows = json.loads((here / "mesh-rows.json").read_text(encoding="utf-8")).get("rows") or []
    except (OSError, ValueError):
        rows = []
    for grid in (Path(str(row.get("grid"))) for row in rows if row.get("kind") == "generated-cull"):
        if grid.is_absolute() and grid.parent != here and grid.name == before.name:
            names.add(str(grid.parent))
    if not (here / before.name).is_file():
        raise RegionalRefusal(f"{record} names the mesh {before}, of another run, and {here} holds no {before.name}: copy "
                              "the whole mesh folder, or give this order a --work-dir of its own")
    for path in sorted(here.glob("*.json")):
        if path != record and path.is_file() and not path.is_symlink():
            for name in sorted(names):
                say_moved_to(path, name, str(here))
    if (here / "mesh-rows.json").is_file():
        rows_without_an_absent_parent(here / "mesh-rows.json")
    for name in sorted(names):
        say_moved_to(record, name, str(here))        # last: a run stopped before this does it again
    print(f"regional: {here.parent} was copied from {before.parent.parent}; it now uses its own mesh and edge files",
          file=sys.stderr, flush=True)


def _own_edge_folder(generated: Mapping[str, Any], value: Mapping[str, Any]) -> None:
    """Refuse to write a copied ensemble member's edge files into the run it was copied from, which its record still
    names (a plain region's record is put right by own_mesh_folder).  Members of one ensemble may share one's folder."""
    shared = (generated.get("ensemble") or {}).get("shared_mesh")
    if not shared:
        return
    lbc_dir, mesh = Path(generated["cull"]["lbc_dir"]).absolute(), Path(value["paths"]["mesh"]).absolute()
    if lbc_dir.parent != mesh and not all(folder.is_relative_to(Path(shared).parent) for folder in (lbc_dir, mesh)):
        raise RegionalRefusal(f"the mesh record in {mesh} names {lbc_dir} for this run's edge files, a folder of another "
                              "run, whose files would be overwritten. Give this order a --work-dir of its own, or order "
                              "the whole ensemble again")


def _cli(argv: list[str], status) -> int:
    from . import cli

    status.note("woof hex " + " ".join(str(item) for item in argv))
    # The forecast runs in its own process, so its device memory ends with it (cli.DEVICE_COMMANDS).
    return cli.run_stage([str(item) for item in argv])


#: Source downloads running beside their run's mesh stage, by met directory; the intermediate stage joins them.
_PREFETCHES: dict[str, Any] = {}
#: Byte-range streams per source file for the download beside the mesh stage (at least; ``--workers`` if more).
PREFETCH_STREAMS = 16


def _met_series(value):
    """Views for separate receipts, downloads and decode jobs. Same-source runs keep their old view."""
    if not value.get("split_boundary"):
        return [value]
    start = dict(value, hours=_start_series_hours(value), boundary_interval_hours=1)
    if value.get("shared_edges"):
        # A roster member whose boundaries another member of its run makes (regional_ensemble): its start alone.
        return [start]
    boundary = dict(value, source=value["boundary_source"], cycle=value["boundary_cycle"],
                    lead_hours=value["boundary_lead_hours"], boundary_series=True)
    if "boundary_member" in value:
        # The boundary series reads its own member (--boundary-member): every road reads the series' "member".
        boundary["member"] = value["boundary_member"]
    boundary["paths"] = dict(value["paths"], met=value["paths"]["lbc_met"],
                              grib=str(Path(value["paths"]["grib"]) / "boundaries"))
    return [start, boundary]


def _start_series_hours(value) -> int:
    """Hours past its start a split start's own series reads: none, or one for a projected row (``hrrr``), whose native
    decoder takes no fewer than two contiguous hours (blend_start.inside_hours reads the same two).  The init reads the
    start hour's file alone.

    THE BREAKAGE THIS PREVENTS (every release to 0.7.8): a region from HRRR with another source's boundaries, or with
    boundaries from another cycle (``--source hrrr --boundary-source gfs``), asked the decoder for the start hour alone
    and stopped after its mesh with "the decoder series requires at least two contiguous hours"."""
    from .hrrr_intermediate import SOURCE_ROWS

    return 1 if (value.get("source") or {}).get("intermediate_row") in SOURCE_ROWS else 0


def _clear_cut_attempt(value, status) -> None:
    """A decode or a download that was cut off leaves the folder as if it had not begun; whole hours stay.

    THE BREAKAGE THIS PREVENTS (0.7.13 to 0.7.15, a 3 km region from HRRR, 24 Dec 2026): Ctrl-C during the download, and
    the same command again stopped at "met/fetch/f00 is not empty but carries no readable fetch-manifest.json", the
    third time at "File exists: met/admissions"; that work folder never ran again. The whole stage writes its receipt
    last, so without one nothing in the folder is read by a later stage. A table source keeps its own leads."""
    import shutil

    from .hrrr_intermediate import HOUR_FETCHED

    met, grib = Path(value["paths"]["met"]), Path(value["paths"]["grib"])
    if value.get("parent") or met.is_symlink() or not (value.get("source") or {}).get("intermediate_row") \
            or (met / "intermediate-receipt.json").is_file():
        return
    spent = [p for p in (met.iterdir() if met.is_dir() else ()) if p.name not in ("fetch", "fetch-cache")]
    spent += [p for p in sorted((met / "fetch").glob("f*")) if not (p / HOUR_FETCHED).is_file()]
    if Path(value["paths"]["work"]) in grib.parents and grib.is_dir() and not (grib / "fetch-manifest.json").is_file():
        # The run's own download folder only, never one that --grib-dir names. A split region's edges lie inside it.
        spent += [p for p in grib.iterdir() if p.name != "boundaries"]
    for path in spent:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    if spent:
        status.note("the last attempt was stopped while it fetched or decoded the source: its unfinished files are "
                    "removed and made again, the hours it had whole are kept")


def _start_source_prefetch(args, value, status) -> None:
    for series in _met_series(value):
        _start_one_prefetch(args, series, status)


def _start_one_prefetch(args, value, status) -> None:
    """Start the source's GRIB download beside the mesh stage; :func:`_stage_intermediate` joins it.

    THE BREAKAGE THIS PREVENTS (region door, 2026-10-29): a polygon region from HRRR downloaded its GRIB hours only
    after the mesh and cut had finished (MESHES.md: 21.2 s mesh + cut, then 86.3 s HRRR download and decode; the
    integrator's build host run 82 s, then 136 s), although the download needs only the source row, the cycle and the
    hours. Only the decode needs the cut. The background stage runs the intermediate stage's own fetch
    (``hrrr_intermediate._ensure_hour``) into the same ``<met>/fetch/fNN`` roots, so the stage's own call finds each
    hour complete: woof's HRRR fetch keeps a file only when it passes the completeness bar and recorded digest of a
    fresh download, and moves anything else aside. A download that fails is named in the receipt, and the stage
    fetches the missing hours itself as before.

    Every hour downloads at once, each on at least :data:`PREFETCH_STREAMS` byte-range streams: the polygon's two
    HRRR hours took 48.1 s and 69.9 s one after the other on the stage's 4 streams (6.1-6.7 MiB/s aggregate,
    build host, 2026-10-29), longer than the 72.2 s mesh stage they ran beside. The stream count changes only how the
    same bytes arrive; the fetch verifies each file as above.

    A packaged source (RRFS, a REFS member) downloads here too, with the fetch its intermediate stage runs
    (``packaged_intermediate.fetch_argv``), which then finds the fetch complete (``_fetch_complete``) and composes at
    once. THE BREAKAGE THIS PREVENTS (WOOF gate row hex-region-refs-m001, woof hex 0.7.8, 16 Dec 2026): a REFS
    member's 28 files (3.0 GB) were fetched only after the mesh stage, inside the intermediate stage that ran 141 s on
    a customer box and 250 s on a home node (161 s of it the download), while the first step waited.
    """
    row = (value.get("source") or {}).get("intermediate_row")
    met = Path(value["paths"]["met"])
    if (value.get("parent") or getattr(args, "stage", "all") != "all"
            or "intermediate" in (getattr(args, "skip", None) or [])
            or (met / "intermediate-receipt.json").is_file() or str(met) in _PREFETCHES):
        return
    from . import card_fit

    from .hrrr_intermediate import SOURCE_ROWS
    from .packaged_intermediate import handles as packaged
    if row not in SOURCE_ROWS and not (row is not None and packaged(row)):
        # A source without an intermediate row decodes beside the mesh; a packaged mapped source (RRFS, REFS) only
        # downloads there, since its compose reads the generated mesh's support.
        if row is None:
            _start_table_decode(args, value, status)
        return
    _clear_cut_attempt(value, status)
    first, last = _series_hours(value)
    hours = [str(hour) for hour in range(first, last + 1)]
    argv = [sys.executable, "-m", "woof.hex.regional_door", "--prefetch-source", row, value["paths"]["grib"],
            value["cycle"], str(met), str(max(PREFETCH_STREAMS, int(getattr(args, "workers", 4) or 4))), *hours,
            *_series_words(value, prefetch=True)]
    _PREFETCHES[str(met)] = card_fit.start_stage(argv, name="source-prefetch",
                                                 directory=Path(value["paths"]["work"]) / "logs")
    status.note(f"{row} {value['cycle']} hours {hours[0]}-{hours[-1]}: download started beside the mesh stage")


def _start_table_decode(args, value, status) -> None:
    """Start a table source's whole intermediates stage (GFS, IFS, ...) beside the mesh stage.

    THE BREAKAGE THIS PREVENTS (hrrrv5 regional region from GFS, build host, 2026-10-31): the stage table ran mesh 84 s,
    then intermediates 82 s, then init 81 s, then boundaries 40 s, although a table source's fetch and Vtable decode
    read no mesh at all (``init-source --stop-after decode`` is given the source, the cycle and the lead). The
    first map waited for the sum. The background stage writes the same files and the same receipt, so the stage only
    joins it; one that fails leaves no receipt and the stage runs as before, so its refusal is the one a user sees.
    """
    from . import card_fit

    if value.get("boundary_stream"):
        _reset_stream_state(Path(value["paths"]["met"]))
    plan = Path(value["paths"]["work"]) / "regional-plan.json"
    if value.get("split_boundary"):
        plan = plan.with_name(Path(value["paths"]["met"]).name + "-decode-plan.json")
        plan.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    argv = [sys.executable, "-m", "woof.hex.regional_door", "--decode-table-source", str(plan),
            str(_table_decode_workers(args, value))]
    _PREFETCHES[str(value["paths"]["met"])] = card_fit.start_stage(argv, name="source-decode" + ("-" + Path(value["paths"]["met"]).name if value.get("split_boundary") else ""),
                                                                   directory=Path(value["paths"]["work"]) / "logs")
    status.note(f"{value['source']['id']} {value['cycle']}: fetch and decode started beside the mesh stage")


def _table_decode_workers(args, value) -> int:
    """Leads at once beside the mesh: ``--workers`` when asked for more, else half the CPUs, at most 8.

    A lead's decode is one core and its fetch is network, so half the cores leaves the mesh its threads while every
    lead of a short run goes at once."""
    from .cpu_budget import available_cpus

    step = max(1, int(value["boundary_interval_hours"]))
    leads = 1 + boundary_span(float(value["hours"]), step) // step
    return max(1, min(leads, max(int(getattr(args, "workers", 4) or 4), min(8, available_cpus() // 2))))


def _decode_table_source(argv: list[str]) -> int:
    """``python -m woof.hex.regional_door --decode-table-source PLAN WORKERS``: the background half of
    :func:`_start_table_decode`, the stage's own function on the plan the door wrote."""
    from types import SimpleNamespace

    plan, workers = argv
    value = json.loads(Path(plan).read_text(encoding="utf-8"))

    class Notes:
        @staticmethod
        def note(text: str) -> None:
            print(text, flush=True)

    _stage_intermediate_from_table(SimpleNamespace(workers=int(workers)), value, Notes)
    return 0


def _join_source_prefetch(met: Path, status) -> dict[str, Any] | None:
    prefetch = _PREFETCHES.pop(str(met), None)
    if prefetch is None:
        return None
    row = prefetch.finish()
    joined = {key: row[key] for key in ("returncode", "wall_seconds", "cpu_seconds", "average_cpu_cores", "log")}
    if row["returncode"]:
        status.note(f"the source download beside the mesh stage exited {row['returncode']} (log {row['log']}); "
                    "the intermediate stage fetches the missing hours itself")
    return joined


def _prefetch_source(argv: list[str]) -> int:
    """``python -m woof.hex.regional_door --prefetch-source ROW GRIB CYCLE MET WORKERS HOUR...``.

    The background half of :func:`_start_source_prefetch`: the same request fields the ``intermediate`` command
    builds from the stage's own arguments, and its own per-hour fetch.
    """
    from types import SimpleNamespace

    from .hrrr_intermediate import _ensure_hour, parse_cycle, source_row

    row, grib, cycle, met, workers, *rest = argv
    words = dict(item[2:].split("=", 1) for item in rest if item.startswith("--"))
    hours = [item for item in rest if not item.startswith("--")]
    from .packaged_intermediate import (condensate_profile, fetch_argv, handles as has_packaged_intermediate,
                                        source_table_row)
    if has_packaged_intermediate(row):
        declaration = source_table_row(row)
        command = fetch_argv(declaration, datetime.strptime(cycle, "%Y-%m-%dT%H"), tuple(map(int, hours)), Path(grib),
                             member=int(words["member"]) if "member" in words else None,
                             lead_hours=int(words.get("lead-hours", 0)),
                             profile=condensate_profile(declaration, words.get("start-condensate")),
                             source_cache=Path(words["source-cache"]) if "source-cache" in words else None)
        Path(grib).mkdir(parents=True, exist_ok=True)
        return subprocess.run(command).returncode
    request = SimpleNamespace(source=source_row(row), grib_dir=Path(grib), cycle=parse_cycle(cycle),
                              out_dir=Path(met), workers=int(workers))
    from concurrent.futures import ThreadPoolExecutor

    # Each hour has its own fetch root (<met>/fetch/fNN) and its own output lock, so the hours download at once.
    with ThreadPoolExecutor(max_workers=max(1, len(hours)), thread_name_prefix="source-hour") as pool:
        list(pool.map(lambda hour: _ensure_hour(request, int(hour), lambda text: print(text, flush=True)), hours))
    return 0


def _cycle_words(text: Any) -> Any:
    """A cycle in one spelling: ``2026-12-22T6`` and ``2026-12-22T06`` are the same order."""
    try:
        return datetime.strptime(str(text), "%Y-%m-%dT%H").strftime("%Y-%m-%dT%H")
    except ValueError:
        return text


def _folder_words(plan: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """What a region folder's mesh, start and edges are made from, in the words of its regional-plan.json."""
    vertical = (plan.get("paths") or {}).get("vertical_spec")
    mesh = {**{name: plan.get(name) for name in ("point_deg", "drawn_shape", "mesh_row", "radius_km", "fine_dx_m",
                                                 "background_km")},
            "vertical grid": Path(str(vertical)).name if vertical else None}
    parent = plan.get("parent")
    if parent:      # a region cut from a kept hex run: start and edges are that run's
        run = {"kept run": parent.get("init")}
        return {"mesh": mesh, "start": {**run, "time": parent.get("start"), "frame": parent.get("frame")}, "edges": run}
    return {"mesh": mesh,
            "start": {"source": (plan.get("source") or {}).get("id"), **{name: plan.get(name) for name in (
                "blend_source", "blend_member", "member", "lead_hours", "start_condensate")},
                      "cycle": _cycle_words(plan.get("cycle")),
                      # hrrrv5 has 59 levels and nine soil levels, the MPAS suites 55 and four.
                      "made for": " ".join(_init_suite_argv(plan)) or "an MPAS suite"},
            "edges": {"source": (plan.get("boundary_source") or {}).get("id"),
                      "member": plan.get("boundary_member", plan.get("member")),
                      "cycle": _cycle_words(plan.get("boundary_cycle")), "lead_hours": plan.get("boundary_lead_hours")}}


def _as_made(plan: Mapping[str, Any], paths: Mapping[str, Any], mesh: Path) -> Mapping[str, Any]:
    """``plan`` with what the folder's own files say their mesh and start were made from.

    THE BREAKAGE THIS PREVENTS: 0.7.15 wrote the plan of a second order over the first's and kept the first's files, so in
    such a folder the plan names member 5 and the start is member 4's; the order for member 5 given again was "done in
    1 s". The mesh receipt names its point; the first decode of a table source names source, member, cycle and lead."""
    if plan.get("parent"):
        return plan
    made = dict(plan)
    try:
        point = json.loads(next(iter(sorted(mesh.glob("*.point-generate.json")))).read_text(encoding="utf-8"))["plan"]["point_deg"]
        if plan.get("point_deg") and max(abs(float(a) - float(b)) for a, b in zip(point, plan["point_deg"])) > 1e-6:
            made["point_deg"] = list(point)
    except (StopIteration, OSError, ValueError, KeyError, TypeError):
        pass
    try:
        first = sorted((Path(paths["met"]) / "leads").glob("f*/init-source-receipt.json"))[0]
        read = json.loads(first.read_text(encoding="utf-8"))
        if read["source"] != (plan.get("source") or {}).get("id"):
            made["source"] = {**(plan.get("source") or {}), "id": read["source"]}
        if read.get("member") is not None and str(read["member"]) != str(plan.get("member")):
            made["member"] = read["member"]
        cycle = datetime.strptime(read["source_cycle"], "%Y-%m-%d_%H:%M:%S").strftime("%Y-%m-%dT%H")
        # An analysis series (ERA5) reads lead 0 at the start's own time, whatever cycle and lead the order names.
        analysis = not int(read["lead_hours"]) and read["valid_time"] == plan.get("start_time")
        if not analysis and (cycle, int(read["lead_hours"])) != (_cycle_words(plan.get("cycle")), int(plan.get("lead_hours") or 0)):
            made.update(cycle=cycle, lead_hours=int(read["lead_hours"]))
    except (IndexError, OSError, ValueError, KeyError, TypeError):
        pass
    return made


def _kind_of_start(plan: Mapping[str, Any]) -> str:
    return (f"the kept run {plan['parent'].get('init')}" if plan.get("parent")
            else f"{(plan.get('source') or {}).get('id')} {plan.get('cycle')}")


def refuse_another_run(folder: Path, value: Mapping[str, Any], *, edge_cycle_named: bool = False,
                       mesh_dir: Path | None = None) -> None:
    """Refuse an order whose folder already holds a mesh, start or edges made for another place, source, member, cycle,
    lead or kept run. The same order again, a longer run and a stage given later go on as before; edges whose cycle the
    door chose itself (HRRR past its last hour: the newest GFS then) may be of the cycle chosen the first time.

    THE BREAKAGE THIS PREVENTS (0.7.15, 23 Dec 2026): GEFS member 3 ordered into member 2's folder was "done in 0 s" with
    member 2's start and edges, and the plan said member 3; an order for New Orleans kept the North Dakota mesh. Each
    stage asked only whether its file was there."""
    try:
        held = json.loads((folder / "regional-plan.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    paths = value["paths"]
    mesh = Path(mesh_dir or paths["mesh"])
    made = {"mesh": any(mesh.glob("*.point-generate.json")),
            "start": (Path(paths["init"]).is_file() or Path(paths.get("analysis") or paths["init"]).is_file()
                      or (Path(paths["met"]) / "intermediate-receipt.json").is_file()),
            "edges": any(mesh.glob("*/lbc-door-receipt.json"))}
    held = _as_made(held, paths, mesh)
    before, now = _folder_words(held), _folder_words(value)
    if not edge_cycle_named:
        for words in (before["edges"], now["edges"]):
            words.pop("cycle", None), words.pop("lead_hours", None)
    differ = []
    for part in (name for name, there in made.items() if there):
        if bool(held.get("parent")) != bool(value.get("parent")) and part != "mesh":
            differ.append(f"{part} from {_kind_of_start(held)}, asked for {_kind_of_start(value)}")
            continue
        differ += [f"{part} {name} {before[part].get(name)!r}, asked for {now[part][name]!r}" for name in now[part]
                   if before[part].get(name) != now[part][name]
                   # a plan written before the option was part of it
                   and not (name == "start_condensate" and before[part].get(name) is None)]
    if differ:
        raise RegionalRefusal(f"{folder} holds a region made for something else: {'; '.join(differ[:4])}. Give this order "
                              "a --work-dir of its own, or delete that folder")


def _clear_cut_mesh(mesh_dir: Path, status) -> None:
    """A mesh the generator had begun and not finished leaves the run's folder; the stage builds it again.

    THE BREAKAGE THIS PREVENTS (a 3 km region, 24 Dec 2026): Ctrl-C after the parent mesh was written and before the stage
    ended, and the same command again stopped at "... .grid.nc exists; pass --clobber", a word this door does not take.
    The stage's receipt is written last, and the generator's own log says that these files are its own."""
    import shutil

    if mesh_dir.is_symlink() or not (mesh_dir / "logs" / "mesh-build.log").is_file():
        return
    spent = [path for path in mesh_dir.iterdir() if path.name != "logs"]
    for path in spent:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    if spent:
        status.note(f"the last run stopped while it built the mesh: {len(spent)} unfinished files removed, building again")


def _stage_mesh(args, value, status) -> dict[str, Any]:
    from .albedo_place import builder_words
    _start_source_prefetch(args, value, status)
    mesh_dir = Path(value["paths"]["mesh"])
    if list(mesh_dir.glob("*.point-generate.json")):
        _generated(value)               # a copied folder's records name its own files from here on
        status.note(f"mesh already generated in {mesh_dir}")
        return {"returncode": 0, "reused": True}
    _clear_cut_mesh(mesh_dir, status)
    lat, lon = value["point_deg"]
    if value.get("mesh_row"):
        # The row names its zones, spacing, grading, background and rim; nothing here restates them.
        argv = ["mesh-plan", "--spec", value["mesh_row"], "--generate", "--out-dir", str(mesh_dir),
                "--vertical-spec", value["paths"]["vertical_spec"], *value.get("mesh_generator_argv", ()),
            *builder_words(value.get("forecast_args"))]
        if value.get("mesh_exe"):
            argv += ["--mesh-exe", value["mesh_exe"]]
        if value["card"]:
            argv += ["--card", value["card"]]
        if args.geog is not None:
            argv += ["--geog", str(Path(args.geog).expanduser().absolute())]
        return _generate_mesh(argv, mesh_dir, status)
    if value.get("drawn_shape"):
        # The drawn region rides to the mesh door as the row it resolved to.
        mesh_dir.mkdir(parents=True, exist_ok=True)
        drawn = Path(value["paths"]["work"]) / "drawn-shape.json"
        drawn.write_text(json.dumps(value["drawn_shape"], indent=2) + "\n", encoding="utf-8")
        core = ["--shape", str(drawn)]
    else:
        # "--point=" because argparse before Python 3.14 reads "-12.46,130.84" as an unknown option and stops a southern
        # region at this stage ("--point: expected one argument"); requires-python allows 3.11 and up.
        core = [f"--point={lat},{lon}", "--radius-km", repr(value["radius_km"])]
    argv = ["mesh-plan", *core, "--fine-dx-m", repr(value["fine_dx_m"]),
            "--generate", "--out-dir", str(mesh_dir),
            "--vertical-spec", value["paths"]["vertical_spec"], *value.get("mesh_generator_argv", ()),
            *builder_words(value.get("forecast_args"))]
    if value.get("mesh_exe"):
        argv += ["--mesh-exe", value["mesh_exe"]]
    if value.get("background_km") is not None:
        argv += ["--background-km", repr(value["background_km"])]
    if value["card"]:
        argv += ["--card", value["card"]]
    if args.geog is not None:
        argv += ["--geog", str(Path(args.geog).expanduser().absolute())]
    return _generate_mesh(argv, mesh_dir, status)


def _generate_mesh(argv, mesh_dir: Path, status) -> dict[str, Any]:
    """The mesh stage's ``mesh-plan --generate``, or the same files from the mesh cache when it holds this exact plan
    (woof.hex.mesh_cache; WOOF_HEX_MESH_CACHE=off generates every time). A fresh mesh is stored for the next run of the
    same plan."""
    from . import mesh_cache
    cache = mesh_cache.cache_dir()
    if cache is None:
        return {"returncode": _cli(argv, status)}
    try:
        key = mesh_cache.plan_key(argv, memo=cache / "memo")
    except (MpasPortError, OSError) as error:
        # No key (an engine or the geography the generator would refuse on): the generator says why in its own words.
        status.note(f"mesh cache: no key for this plan ({error}); generating")
        return {"returncode": _cli(argv, status)}
    mesh_dir.mkdir(parents=True, exist_ok=True)
    found = mesh_cache.fetch(cache, key, mesh_dir)
    if found and found.get("hit"):
        status.note(f"mesh from the cache, {found['files']} files sha256-checked in {found['seconds']:.1f} s "
                    f"({cache / found['key']})")
        return {"returncode": 0, "mesh_cache": found}
    if found:
        status.note(f"mesh cache entry refused ({found['refused']}); generating")
    record = found or {"hit": False, "key": mesh_cache.key_sha256(key)}
    code = _cli(argv, status)
    if code == 0:
        try:
            record["stored"] = mesh_cache.store(cache, key, mesh_dir)
        except OSError as error:
            record["store_error"] = str(error)
    return {"returncode": code, "mesh_cache": record}


def _stage_intermediate(args, value, status) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    series = _met_series(value)
    if len(series) == 1:
        return _stage_one_intermediate(args, series[0], status)     # the run itself, or a shared-edges start alone
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda item: _stage_one_intermediate(args, item, status), series))
    return {"returncode": next((r["returncode"] for r in results if r["returncode"]), 0),
            "start": results[0], "boundaries": results[1]}


def _stage_one_intermediate(args, value, status) -> dict[str, Any]:
    met = Path(value["paths"]["met"])
    window = (_hold_boundary_window(args, value, status) if value["source"].get("intermediate_row") is None
              else None)
    if value.get("boundary_stream") and str(met) in _PREFETCHES and value["source"].get("intermediate_row") is None:
        # STREAMED BOUNDARY TIMES: the decode beside the mesh goes on; this stage waits for the first two times only.
        return {**_join_first_boundary_times(met, value, status), "boundary_window": window}
    prefetch = _join_source_prefetch(met, status)
    _set_aside_if_short(met / "intermediate-receipt.json", _intermediate_reaches(met, value), status)
    if (met / "intermediate-receipt.json").is_file():
        if prefetch is not None:
            return {"returncode": 0, "source_prefetch": prefetch, **({"boundary_window": window} if window else {})}
        status.note(f"intermediates already written in {met}")
        return {"returncode": 0, "reused": True, **({"boundary_window": window} if window else {})}
    if value["source"]["intermediate_row"] is None:
        return {**_stage_intermediate_from_table(args, value, status),
                **({"boundary_window": window} if window else {})}
    if prefetch is None:
        _clear_cut_attempt(value, status)
    Path(value["paths"]["grib"]).mkdir(parents=True, exist_ok=True)
    argv = _intermediate_argv(args, value)
    if value.get("lead_stream"):
        return {**_start_lead_stream(value, argv, status), **({"source_prefetch": prefetch} if prefetch else {})}
    started = time.monotonic()
    result = {"returncode": _cli(argv, status), "seconds": round(time.monotonic() - started, 3)}
    if prefetch is not None:
        result["source_prefetch"] = prefetch
    return result


def _intermediate_argv(args, value) -> list[str]:
    """The ``intermediate`` command of a series with an intermediate row (HRRR, RRFS, a REFS member)."""
    met = Path(value["paths"]["met"])
    generated = _generated(value)
    # THE BREAKAGE THIS PREVENTS (0.6.2, 20 Nov 2026): a mesh row's region (3 km to 120 km, rim 300 km at
    # 12 km) cuts at 420 km and lays its seven boundary rings of 12 km cells outside that, to 505 km; the box
    # --from-plan draws is the cut radius plus a 30 km margin, so 553 of the cull's 18,320 cells lay outside the
    # HRRR intermediate and the init stage refused ("lie outside the first guess"). The box is drawn over every
    # cell of the cull itself (intermediate --grid), the remedy that refusal names; a plan with no cull grid
    # keeps --from-plan.
    cull_grid = (generated.get("cull") or {}).get("grid")
    box = ["--grid", str(cull_grid)] if cull_grid else ["--from-plan", generated["_path"]]
    first, last = _series_hours(value)
    argv = ["intermediate", "--source", value["source"]["intermediate_row"],
            *box, "--grib-dir", value["paths"]["grib"],
            "--cycle", value["cycle"], "--hours", f"{first}-{last}",
            "--out-dir", str(met),
            "--workers", str(args.workers)]
    argv += _series_words(value)
    if getattr(args, "source_parameters", None):
        argv += ["--source-parameters", args.source_parameters]
    from .mapped_intermediate import storm_merge_arguments
    argv += storm_merge_arguments(args)
    # THE BREAKAGE THIS PREVENTS (21 Nov 2026, `woof hex regional --source hrrr --forecast-arg=--physics-suite=hrrrv5`,
    # 2024-04-27T00 on a 30 km drawn region): the suite reached the intermediate only for a packaged source with more
    # than four first-guess soil levels or a split boundary, so HRRR (and RRFS, whose row declares four) wrote its soil
    # as four Noah layers, the hrrrv5 init read those four (--nfgsoillevels 4) and RUC stopped at step 1. The
    # intermediate is told the suite the init is built for, on every road, and writes the soil set that init reads
    # (hrrr_intermediate.soil_set_for_suite: the source's nine nodes for a producer suite, Noah layers otherwise);
    # its receipt's --nfgsoillevels is what _first_guess hands the init.  A producer suite whose run takes Noah
    # (physics_default.producer_land) reads the four layers, which is what an intermediate told no suite writes.
    suite_argv = _init_suite_argv(value)
    if "--physics-suite" in suite_argv and not (_producer_suite(value) and "--physics" in suite_argv):
        argv += ["--physics-suite", suite_argv[suite_argv.index("--physics-suite") + 1]]
    return argv


#: The lead publishers of this process, by met folder (woof.hex.lead_stream; stopped or joined after the forecast).
_LEADS: dict[str, Any] = {}


def _start_lead_stream(value, argv, status) -> dict[str, Any]:
    """LEAD STREAM (packaged road, woof.hex.lead_stream): the ``intermediate`` command, unchanged, runs beside the
    init, the boundaries and the forecast; this stage returns once the start's lead is published, so the init runs
    while the next lead is composed (the boundary stage waits for its own two)."""
    from . import card_fit
    from .lead_stream import LeadPublisher, valid_times

    met = Path(value["paths"]["met"])
    _reset_stream_state(met)
    status.note("woof hex " + " ".join(str(item) for item in argv))
    started = time.monotonic()
    stage = card_fit.start_stage([sys.executable, "-m", "woof.hex.cli", *[str(item) for item in argv]],
                                 name="source-leads", directory=Path(value["paths"]["work"]) / "logs")
    _PREFETCHES[str(met)] = stage
    first, last = _series_hours(value)
    publisher = LeadPublisher(stage, met, valid_times(value["cycle"], first, last),
                              support=met / "target-support.json", source=value["source"]["id"],
                              cycle=value["cycle"]).start()
    _LEADS[str(met)] = publisher
    try:
        publisher.wait_first()
    except MpasPortError as error:
        raise RegionalRefusal(str(error)) from error
    waited = round(time.monotonic() - started, 3)
    status.note(f"the start's lead is written (waited {waited:.1f} s); the other "
                f"{max(0, len(publisher.times) - 1)} are composed while the init, the boundaries and the forecast run")
    return {"returncode": 0, "streamed": True, "lead_stream": True, "leads": len(publisher.times),
            "waited_seconds": waited, "log": str(stage.log)}


def _series_hours(value) -> tuple[int, int]:
    """The first and last source lead a series' intermediate door writes: from 0 (or the start lead of a time-lagged
    start, so the cycle's earlier hours are not fetched) through the last boundary time. A start whose boundaries come
    from another source is one hour long, and HRRR's decoder takes no fewer than two: it gets the hour after it too
    (the init reads the start hour alone), as ``blend_start.inside_hours`` gives it."""
    from .hrrr_intermediate import SOURCE_ROWS

    lead = int(value["lead_hours"])
    last = lead + boundary_span(float(value["hours"]), value.get("boundary_interval_hours"))
    if last == lead and (value.get("source") or {}).get("intermediate_row") in SOURCE_ROWS:
        last += 1
    return (lead if lead else 0), last


def _series_words(value, *, prefetch: bool = False) -> list[str]:
    """The intermediate door's start words for a series: its start lead, its member (when the series' row reads
    ``--member``), the start's condensate and the shared fetch cache. Empty for a run that asks none of them, so its
    command is the command it was. ``prefetch``: the ``--word=value`` spelling the download beside the mesh reads."""
    words: list[tuple[str, str]] = []
    if int(value["lead_hours"]):
        words.append(("--lead-hours", str(int(value["lead_hours"]))))
    if value["source"]["id"] in (value.get("member_rows") or ()) and value.get("member") is not None:
        words.append(("--member", str(int(value["member"]))))
    if value.get("boundary_series"):
        # Boundary hours of their own stay as published: the companion is lent to the state a run starts from.
        from .packaged_intermediate import lending_rows
        if value["source"]["id"] in lending_rows():
            words.append(("--start-condensate", "source"))
    elif value.get("start_condensate"):
        words.append(("--start-condensate", str(value["start_condensate"])))
    if value.get("source_cache"):
        words.append(("--source-cache", str(value["source_cache"])))
    if prefetch:
        return [f"{name}={text}" for name, text in words]
    return [item for pair in words for item in pair]


# STREAMED BOUNDARY TIMES (table road). THE BREAKAGE THIS PREVENTS (hex regions from ICON-EU and ICON-D2 on woof hex
# 0.7.6, measured on a home node 12 Dec 2026 beside the country door's own fix for a recorded run): the regional
# door's intermediate stage waited for every boundary time's download and decode, and its lbc stage for every
# boundary file, before the forecast could start. A table-road region on a suite with no producer of its own now
# starts its forecast once its first two boundary TIMES are written (the start and the next one: f000 and f001 for an
# hourly row, f000 and f003 for a 3-hourly one); the later times are fetched in order (two at a time for a DWD row, all the
# decode workers for a byte-range row) and written by
# `lbc --stream` while the forecast reads each by its ready marker. A failed time refuses the forecast by name.
#: Boundary times fetched at once on a streamed table road, in time order.
_STREAM_TIMES_AT_ONCE = 2
#: The files a streamed run's met folder carries: the first two times' level counts (the init and the boundaries
#: read them before the last time exists), and a failed time's words (lbc_producer.ENDPOINTS_FAILED).
_FIRST_TIMES = "intermediate-first.json"
#: How long the intermediate stage waits for the first two boundary times of a streamed run.
STREAM_FIRST_TIMES_SECONDS = 1800.0
#: The `lbc --stream` writers of this process, by boundary folder (joined after the forecast).
_STREAMS: dict[str, Any] = {}


def _stream_objects(value) -> int:
    """Objects each streamed boundary time fetches at once: the eight 8-object leads' streams, shared by two."""
    from .lbc_producer import stream_objects_per_hour
    return stream_objects_per_hour(int(value.get("boundary_stream_workers") or 8))


def _reset_stream_state(met: Path) -> None:
    """A streamed attempt's start: the files an earlier attempt in the same work dir left for its readers (a failed
    time's marker, the first two times' file, every time's ready marker) are removed in the door's own process, before
    the decode beside the mesh starts, so nothing this attempt runs reads them.

    THE BREAKAGE THIS PREVENTS (fold check of hex-region-stream-0706's regional rows, 12 Dec 2026): an ICON-EU region
    whose lead 0 or 1 failed (a DWD 503 after init-source's own retries) left met/source-endpoints-failed.json; the
    worker ran the door again in the same work dir, its mesh stage was reused at once, and the intermediate stage read
    the first attempt's marker and refused before the new decode (which removed it only once its own process had
    started) fetched anything: the retry failed with no fetch, where the old order recovered. After a later time
    failed, the first attempt's intermediate-first.json let the init read met/MET:<start> while the new decode
    re-published that same file."""
    from .lbc_producer import ENDPOINTS_FAILED
    for name in (ENDPOINTS_FAILED, _FIRST_TIMES):
        (met / name).unlink(missing_ok=True)
    for marker in met.glob(met_glob("MET", "*.ready.json")):
        marker.unlink(missing_ok=True)


def _lead_words(out: Path, lead: int, code: int, count: int) -> str:
    """A lead's failure in its own words: init-source's exit and its last `woof hex:` line (the provider's sentence,
    "... could not be read after 40 attempts (HTTP Error 503: Service Unavailable) ..."), and its log.

    THE BREAKAGE THIS PREVENTS (fold check, 12 Dec 2026): a streamed regional run whose lead 9 got a DWD 503 refused
    with "init-source for lead 9 h exited 2 with 0 intermediates; see .../init-source.log"; the worker never reads that
    log, so it classed the failure a defect (one retry) where the country door's same fault is transient (three)."""
    said = ""
    try:
        lines = (out / "init-source.log").read_text(encoding="utf-8", errors="replace").splitlines()
        said = next((line.removeprefix("woof hex:").strip() for line in reversed(lines)
                     if line.startswith("woof hex:")), "")
    except OSError:
        pass
    return (f"init-source for lead {lead} h exited {code} with {count} intermediates"
            + (f": {said}" if said else "") + f"; see {out / 'init-source.log'}")


def _stream_table_leads(value, met: Path, leads, one, workers) -> list[dict[str, Any]]:
    """``one`` over ``leads`` in time order, boundary_stream_times at once; once the first two times are published their level counts
    go to _FIRST_TIMES, and a failed time writes lbc_producer.ENDPOINTS_FAILED at once."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from .lbc_producer import ENDPOINTS_FAILED, atomic_json_replace

    (met / ENDPOINTS_FAILED).unlink(missing_ok=True)
    done: dict[int, dict[str, Any]] = {}
    lock = threading.Lock()

    def guarded(lead):
        try:
            item = one(lead)
        except BaseException as error:
            with lock:      # the first failed time's own words stay
                if not (met / ENDPOINTS_FAILED).exists():
                    atomic_json_replace(met / ENDPOINTS_FAILED, {"valid_time": f"lead {lead} h",
                                                                 "error": f"{type(error).__name__}: {error}",
                                                                 "message": str(error)})
            raise
        with lock:
            done[lead] = item
            if all(lead in done for lead in leads[:2]) and not (met / _FIRST_TIMES).is_file():
                first = [done[lead] for lead in leads[:2]]
                counts = []
                for entry in first:
                    receipt = Path(entry["source_dir"]) / "init-source-receipt.json"
                    guess = json.loads(receipt.read_text(encoding="utf-8")).get("effective_first_guess") or {}
                    counts.append(int(guess.get("nfglevels") or 0))
                atomic_json_replace(met / _FIRST_TIMES, {
                    "schema": "gpuwm-hex.table-intermediates-first/v1", "source": value["source"]["id"],
                    "cycle": value["cycle"], "files": first,
                    **({"levels": {"count": max(counts)}} if all(counts) else {})})
        return item

    with ThreadPoolExecutor(max_workers=int(value.get("boundary_stream_times") or _STREAM_TIMES_AT_ONCE)) as pool:
        return list(pool.map(guarded, leads))


def _regional_stream_plan(args, value) -> dict[str, Any]:
    """{"boundary_stream", "boundary_window", "boundary_stream_workers"} for the plan: a table-road region (a source
    with no intermediate row of its own), not a split start, not a parent's region, on a suite with no producer of its
    own, run whole in this process (stage all, forecast kept); `--boundary-stream off` keeps the old order. The window
    cuts a remapped row's (ICON's) boundary times to the region (country_door.boundary_window's reach)."""
    from .country_door import boundary_stream_on
    source = value.get("source") or {}
    table = source.get("intermediate_row") is None and not value.get("parent")
    row = resolve_regional_source(source["id"])[1] if table and source.get("id") else {}
    streamed = bool(table and not value.get("split_boundary") and _producer_suite(value) is None
                    and float(value.get("hours") or 0) > 0
                    and getattr(args, "stage", "all") == "all"
                    and not {"intermediate", "lbc", "forecast"} & set(getattr(args, "skip", None) or ())
                    and boundary_stream_on(getattr(args, "boundary_stream", None)))
    # The country door's rule (lbc_producer.stream_hours_at_once): a row served one object per stream (DWD) takes two
    # times at once with the objects the decode workers shared; a byte-range row keeps all its decode workers, and
    # streams only when its boundary times outnumber them (the old order fetches a shorter series in one go).
    products = row.get("products") or []
    single = bool(products) and all(product.get("streams") == 1 for product in products)
    if streamed and not single:
        step = max(1, int(value.get("boundary_interval_hours") or 1))
        times = 1 + boundary_span(float(value["hours"]), step) // step
        streamed = times > _table_decode_workers(args, value)
    workers = _table_decode_workers(args, value) if streamed else None
    if _packaged_lead_stream(args, value):
        return {"boundary_stream": True, "lead_stream": True, "boundary_window": None,
                "boundary_stream_workers": None, "boundary_stream_times": None, "boundary_stream_single": None}
    return {"boundary_stream": streamed,
            "boundary_window": _regional_boundary_window(value, row) if table and windows(row) else None,
            "boundary_stream_workers": workers,
            "boundary_stream_times": (_STREAM_TIMES_AT_ONCE if single else workers) if streamed else None,
            "boundary_stream_single": single if streamed else None}


def _packaged_lead_stream(args, value) -> bool:
    """Whether a packaged source's leads stream (woof.hex.lead_stream): a packaged row (RRFS, a REFS member) on an
    hourly series of three times or more, not a split start, not a parent's region, run whole in this process (stage
    all, forecast kept), on any suite (a producer suite's boundaries take ``lbc --stream`` through its own case 9);
    ``--boundary-stream off`` keeps the old order."""
    from .country_door import boundary_stream_on
    from .packaged_intermediate import handles
    row = (value.get("source") or {}).get("intermediate_row")
    if row is None or value.get("parent") or value.get("split_boundary") or not value.get("cycle"):
        return False
    if int(value.get("boundary_interval_hours") or 1) != 1 or float(value.get("hours") or 0) < 2:
        return False
    return bool(getattr(args, "stage", "all") == "all"
                and not {"intermediate", "lbc", "forecast"} & set(getattr(args, "skip", None) or ())
                and boundary_stream_on(getattr(args, "boundary_stream", None)) and handles(row))


def _regional_boundary_window(value, row):
    """country_door.boundary_window around the region, in the longitudes of the row's own target grid (a limited-area
    row west of Greenwich, ICON-EU from -24.69 E, counts them from -180) or of its fetch area (ERA5 from 0 E); None
    when it would cross that grid's seam or near a pole (those times are decoded whole)."""
    import math
    from .country_door import BOUNDARY_WINDOW_PAD_KM, BOUNDARY_WINDOW_POLE_DEG, _KM_PER_DEG
    lat, lon = (float(x) for x in value["point_deg"])
    west0 = _grid_west(row)
    low = -180.0 if west0 < 0 else 0.0
    lon = (lon - low) % 360.0 + low
    background = float(value.get("background_km") or 120.0)
    # The plan's own coverage reach (the farthest drawn vertex or the cap with the cull's 1.35 pad, plus the rings),
    # with the coverage check's 30 km and the pad. THE BREAKAGE THIS PREVENTS (fold check, 12 Dec 2026): the window was
    # sized from the equal-area radius, so a drawn 2000 x 600 km north-south ellipse from ICON got a window of about
    # 1,918 km against a cull reaching about 2,190 km, and its run refused after its mesh.
    reach = (float(value["coverage_reach_km"]) + 30.0 + BOUNDARY_WINDOW_PAD_KM if value.get("coverage_reach_km")
             else float(value.get("radius_km") or 0.0) + 7.0 * background + 30.0 + BOUNDARY_WINDOW_PAD_KM)
    half_lat = reach / _KM_PER_DEG
    south, north = lat - half_lat, lat + half_lat
    if south <= -BOUNDARY_WINDOW_POLE_DEG or north >= BOUNDARY_WINDOW_POLE_DEG:
        return None
    half_lon = reach / (_KM_PER_DEG * math.cos(math.radians(max(abs(south), abs(north)))))
    west, east = lon - half_lon, lon + half_lon
    # A whole-sphere row's seam is a real edge of its grid; a limited-area row (ICON-EU, ICON-D2) clamps the window
    # to its own domain (init_sources.windowed_target), which is the whole decode's edge too.
    if row.get("coverage", "global") == "global" and (west < low or east >= low + 360.0):
        return None
    return [round(south, 4), round(west, 4), round(north, 4), round(east, 4)]


def windows(row) -> bool:
    """init_sources.windows: whether the row's boundary times can be read around the region only."""
    from .init_sources import windows as row_windows
    return row_windows(row)


def _grid_west(row) -> float:
    """The first longitude of the grid a row's window is cut from: its remap target's, else its fetch area's."""
    if row.get("remap"):
        return float(str(row["remap"]["target"]).split()[0])
    return float(next(product["area"][1] for product in row["products"] if "area" in product))


def _check_regional_window(value) -> dict[str, Any] | None:
    """Whether the cull's cells all lie one degree inside the boundary window (country_door._check_boundary_window),
    the window taken as the decode cuts it: clamped to a limited-area row's own domain (init_sources.windowed_target),
    where a side at the domain's edge is the whole decode's edge too and needs no degree inside it. {"window", "cells",
    "inside"}; None for a run with no window."""
    if not value.get("boundary_window"):
        return None
    import numpy as np
    from netCDF4 import Dataset
    grid = _generated(value)["cull"]["grid"]
    south, west, north, east = (float(x) for x in value["boundary_window"])
    low = -180.0 if west < 0 else 0.0
    with NETCDF, Dataset(str(grid)) as data:
        lat = np.degrees(np.asarray(data.variables["latCell"][:], dtype=float))
        lon = (np.degrees(np.asarray(data.variables["lonCell"][:], dtype=float)) - low) % 360.0 + low
    room = {"south": 1.0, "west": 1.0, "north": 1.0, "east": 1.0}
    _, row = resolve_regional_source(value["source"]["id"])
    if row.get("coverage", "global") != "global" and (row.get("remap") or {}).get("target"):
        lon0, lat0, dlon, dlat = (float(x) for x in str(row["remap"]["target"]).split()[:4])
        nx, ny = (int(x) for x in str(row["remap"]["target"]).split()[4:6])
        edges = {"south": lat0, "west": lon0, "north": lat0 + (ny - 1) * dlat, "east": lon0 + (nx - 1) * dlon}
        if south <= edges["south"]:
            south, room["south"] = edges["south"], 0.0
        if north >= edges["north"]:
            north, room["north"] = edges["north"], 0.0
        if west <= edges["west"]:
            west, room["west"] = edges["west"], 0.0
        if east >= edges["east"]:
            east, room["east"] = edges["east"], 0.0
    inside = ((lat >= south + room["south"]) & (lat <= north - room["north"])
              & (lon >= west + room["west"]) & (lon <= east - room["east"]))
    return {"window": value["boundary_window"], "cells": int(lat.size), "inside": bool(inside.all()),
            "cull_lat": [round(float(lat.min()), 3), round(float(lat.max()), 3)],
            "cull_lon": [round(float(lon.min()), 3), round(float(lon.max()), 3)]}


def _hold_boundary_window(args, value, status) -> dict[str, Any] | None:
    """The intermediate stage's first step on every path with a boundary window (streamed or not): the built cull is
    checked against the window (_check_regional_window). A cull the window cannot serve drops the window: the decode
    beside the mesh is stopped, its windowed files are not used, and the boundary times are decoded over the row's
    whole domain, as before windows, with the reason in the receipt.

    THE BREAKAGE THIS PREVENTS (fold check, 12 Dec 2026): the check ran only on the streamed path, so a run with
    `--boundary-stream off`, a producer suite or a staged run read windowed boundary times unchecked; and on the
    streamed path a cull outside the window refused a region the old order ran."""
    checked = _check_regional_window(value)
    if checked is None or checked["inside"]:
        return checked
    met = Path(value["paths"]["met"])
    status.note(f"the region's cull reaches {checked['cull_lat']} N, {checked['cull_lon']} E, outside its boundary "
                f"window {value['boundary_window']}; its boundary times are decoded over the source's whole domain")
    stage = _PREFETCHES.pop(str(met), None)
    if stage is not None:
        stage.cancel()
        stage.finish()
    value["boundary_window"] = None
    (met / "intermediate-receipt.json").unlink(missing_ok=True)
    _reset_stream_state(met)
    if not value.get("split_boundary"):
        plan = Path(value["paths"]["work"]) / "regional-plan.json"
        document = json.loads(plan.read_text(encoding="utf-8"))
        document["boundary_window"] = None
        plan.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    if value.get("boundary_stream") and stage is not None:
        _start_table_decode(args, value, status)
    return {**checked, "window": None, "dropped": checked["window"]}


def _join_first_boundary_times(met: Path, value, status) -> dict[str, Any]:
    """The intermediate stage of a streamed run: wait for the first two boundary times (_FIRST_TIMES) while the
    decode beside the mesh goes on with the rest. A failed time, a decode that ended without them, or the wait running
    out refuses by name."""
    from .lbc_producer import ENDPOINTS_FAILED
    stage = _PREFETCHES.get(str(met))
    started = time.monotonic()
    while not (met / _FIRST_TIMES).is_file():
        failed = met / ENDPOINTS_FAILED
        if failed.is_file():
            try:
                said = json.loads(failed.read_text(encoding="utf-8")).get("message")
            except (OSError, ValueError):
                said = None
            raise RegionalRefusal(f"a boundary time could not be fetched or decoded: "
                                  f"{said or failed.read_text(encoding='utf-8', errors='replace').strip()}")
        if stage is not None and getattr(stage, "_ended", None) is not None and not (met / _FIRST_TIMES).is_file():
            row = stage.finish()
            raise RegionalRefusal(f"the source decode beside the mesh ended (exit {row['returncode']}) before the "
                                  f"first two boundary times were written; log {row['log']}")
        if time.monotonic() - started > STREAM_FIRST_TIMES_SECONDS:
            raise RegionalRefusal(f"the first two boundary times were not written in {STREAM_FIRST_TIMES_SECONDS:.0f} s")
        time.sleep(0.2)
    waited = round(time.monotonic() - started, 3)
    status.note(f"first two boundary times written (waited {waited:.1f} s); the rest stream while the forecast runs")
    return {"returncode": 0, "streamed": True, "waited_seconds": waited}


def _end_regional_stream(value, forecast_ok: bool) -> dict[str, Any] | None:
    """After a streamed run's forecast: the boundary writer and the decode beside it joined (they are done when the
    forecast read every time) or stopped (a forecast that failed leaves no download running)."""
    generated = _generated(value)
    writer = _STREAMS.pop(str(generated["cull"]["lbc_dir"]), None)
    stage = _PREFETCHES.pop(str(value["paths"]["met"]), None)
    leads = _LEADS.pop(str(value["paths"]["met"]), None)
    ended: dict[str, Any] = {"forecast_ok": bool(forecast_ok)}
    if writer is not None:
        thread, outcome = writer
        if forecast_ok:
            thread.join(timeout=60)
        ended["lbc"] = dict(outcome) or {"running": thread.is_alive()}
    if stage is not None:
        if forecast_ok:
            row = stage.finish()
        else:
            stage.cancel()
            row = stage.finish()
        ended["decode"] = {key: row.get(key) for key in ("returncode", "wall_seconds", "log")}
    if leads is not None:
        if not forecast_ok:
            leads.stop()
        leads.join(timeout=60)
        ended["leads"] = leads.record()
    if not forecast_ok:
        from .lbc_producer import ENDPOINTS_FAILED
        failed = Path(value["paths"]["met"]) / ENDPOINTS_FAILED
        try:
            words = json.loads(failed.read_text(encoding="utf-8")) if failed.is_file() else {}
        except (OSError, ValueError):
            words = {}
        if words.get("message"):
            ended["endpoint_failed"] = words["message"]
    return ended


def _stream_stopped_forecast(value, ended) -> str | None:
    """A streamed run whose forecast its boundary series stopped: the failed time's own sentence (the intermediate
    stage's words before streaming, "init-source for lead 9 h exited 2 ...") or the writer's error
    (country_door.stream_refusal). The hours it made stay: the run again goes on from its newest checkpoint
    (woof.hex.forecast_resume). None for any other forecast failure."""
    from .country_door import stream_refusal
    return stream_refusal(ended)


def _generated_forecast(value, row, cycle, leads, met, status) -> Path | None:
    """For a generated row (earth2-*): the ONE forecast every boundary hour of the region reads, else None.

    The plan's ``earth2_input`` (``--earth2-input``, a sealed forecast made before) when given; otherwise one
    inference through the last boundary hour into ``met/forecast`` (``init-source --stop-after acquire``), which every
    hour's decode then reads in place (``init-source --earth2-input``). THE BREAKAGE THIS PREVENTS: each boundary hour
    ran an inference of its own (``hours = spin-up + lead``), several at once on one card, so a 24 h WN2 region made
    five forecasts of 6 to 30 h where one 30 h forecast holds them all, and the hours could crowd each other off the
    card."""
    if not row.get("generation"):
        return None
    if value.get("earth2_input"):
        return Path(value["earth2_input"])
    from .lbc_producer import endpoint_clock

    when, read = endpoint_clock(row, cycle, leads[-1])
    out = met / "forecast"
    out.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", "woof.hex.cli", "init-source", "--source", value["source"]["id"],
            "--cycle", when.strftime("%Y-%m-%dT%H"), "--lead-hours", str(read), "--out-dir", str(out),
            "--stop-after", "acquire"]
    if value["source"]["id"] in (value.get("member_rows") or ()) and value.get("member") is not None:
        argv += ["--member", str(value["member"])]
    status.note(f"{value['source']['id']}: one forecast through lead {read} h for every boundary hour")
    with (out / "init-source.log").open("w", encoding="utf-8") as handle:
        code = subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT).returncode
    if code != 0:
        raise RegionalRefusal(f"{value['source']['id']}: the forecast the boundary hours read exited {code}; see "
                              f"{out / 'init-source.log'}")
    return out / "generation"


def _stage_intermediate_from_table(args, value, status) -> dict[str, Any]:
    """A table source's WPS intermediates, one per boundary time, from ``init-source --stop-after decode``.

    Every lead from the start lead to the end goes through the same acquire and Vtable decode a global init uses
    (the source row decides products, records and Vtable), several at once, and lands in the met directory under
    its valid time, where the init and boundary engines read it.
    """
    from concurrent.futures import ThreadPoolExecutor

    met = Path(value["paths"]["met"])
    met.mkdir(parents=True, exist_ok=True)
    first = int(value["lead_hours"])
    step = int(value["boundary_interval_hours"])
    # Through the first boundary time at or past the run's end (boundary_span): a run ending between two posted hours
    # reads the next one, and the forecast interpolates to its end.
    leads = list(range(first, first + boundary_span(float(value["hours"]), step) + 1, step))
    # Each boundary time's (cycle, lead), as lbc_producer.endpoint_clock gives the country door's endpoints: a lead of
    # the one cycle for a forecast row, the analysis at that valid time (lead 0) for an analysis series (ERA5).
    from .lbc_producer import endpoint_clock
    _, row = resolve_regional_source(value["source"]["id"])
    cycle = datetime.strptime(value["cycle"], "%Y-%m-%dT%H")
    from .init_sources import met_pmin_for_vertical_spec
    high_lid = _producer_suite(value) is None and met_pmin_for_vertical_spec(
        value["paths"].get("vertical_spec")) is not None

    def one(lead: int) -> dict[str, Any]:
        out = met / "leads" / f"f{lead:03d}"
        out.mkdir(parents=True, exist_ok=True)
        when, read = endpoint_clock(row, cycle, lead)
        argv = [sys.executable, "-m", "woof.hex.cli", "init-source", "--source", value["source"]["id"],
                "--cycle", when.strftime("%Y-%m-%dT%H"), "--lead-hours", str(read), "--out-dir", str(out),
                "--stop-after", "decode"]
        if row.get("coverage", "global") != "global":
            # A limited-area row on the table road (ICON-EU, ICON-D2): init-source resolves it for a regional cut.
            argv += ["--coverage", row["coverage"]]
        if value["source"]["id"] in (value.get("member_rows") or ()) and value.get("member") is not None:
            # A generated row's member defaults to its control (init_sources.template_context): no word when none
            # was named. THE BREAKAGE THIS PREVENTS: `--member None` stopped every boundary hour of a generated row.
            argv += ["--member", str(value["member"])]
        if shared is not None:
            argv += ["--earth2-input", str(shared)]
        if high_lid:
            # A lid above 50 km needs the source's levels above 1 hPa too (init_sources.met_pmin_for_vertical_spec).
            argv += ["--vertical-spec", value["paths"]["vertical_spec"]]
        # Only the initial hour needs a cold land donor. Boundary hours are meteorology,
        # not new cold starts; the analysis-only donor cannot be attached to those leads. A split boundary series
        # (its own met directory) holds no start at all, so none of its hours takes the donor.
        if lead != first or value.get("boundary_series"):
            argv += ["--soil-remap", "off"]
        if lead != first and value.get("boundary_window") and windows(row):
            # A boundary time is read only around the region (init_sources.windowed_target, or the fetch area of a row
            # such as ERA5); the start keeps the row's whole grid. One word with "=": a southern window starts with "-".
            argv += ["--remap-window=" + ",".join(f"{float(x):.4f}" for x in value["boundary_window"])]
        if value.get("boundary_stream") and value.get("boundary_stream_single"):
            argv += ["--objects-at-once", str(_stream_objects(value))]
        from .lbc_producer import reusable_decode
        kept = reusable_decode(argv)
        if kept is not None:
            # An earlier attempt in this work dir decoded this time with the same words and its file is unchanged
            # (sha256): a retried run fetches only the times that attempt did not finish, as the country door does.
            made = [Path(kept["decode"]["met"])]
            status_line = f"lead {lead} h: reused the earlier attempt's decode ({made[0].name})"
            print(status_line, flush=True)
        else:
            with (out / "init-source.log").open("w", encoding="utf-8") as handle:
                code = subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT).returncode
            # A generated row's export writes its receipt beside the file (MET:<time>.receipt.json).
            # THE BREAKAGE THIS PREVENTS (a 3 km region from a generated forecast, 19 Dec 2026): the receipt was counted
            # as a second intermediate, and every region started from an earth2 source stopped at its first hour.
            made = [p for p in sorted(out.glob(met_glob("MET"))) if p.suffix != ".json"]
            if code != 0 or len(made) != 1:
                raise RegionalRefusal(_lead_words(out, lead, code, len(made)))
        target = met / made[0].name
        if target.exists() or target.is_symlink():
            target.unlink()
        if value.get("boundary_stream"):
            # The file and its ready marker, which `lbc --stream` waits for (lbc_producer.publish_ready_intermediate).
            from .lbc_producer import publish_ready_intermediate
            decoded = json.loads((out / "init-source-receipt.json").read_text(encoding="utf-8"))["decode"]
            publish_ready_intermediate(made[0], target, made[0].name[4:] + ":00:00", decoded["met_sha256"])
        else:
            target.symlink_to(made[0])
        if lead != first:
            # A boundary hour is read only through its intermediate and receipt; its download and composed frames go
            # (lbc_producer.produce_source_endpoints does the same): ERA5 kept 4 GB of them an hour beside a 1 GB file.
            import shutil
            for spent in ("products", "mapped"):
                if (out / spent).is_dir() and not (out / spent).is_symlink():
                    shutil.rmtree(out / spent)
        return {"lead_hours": lead, "path": str(target), "source_dir": str(out)}

    status.note(f"{value['source']['id']} {value['cycle']} leads {leads[0]}-{leads[-1]} h every {step} h")
    started = time.monotonic()
    shared = _generated_forecast(value, row, cycle, leads, met, status)
    workers = max(1, min(len(leads), int(getattr(args, "workers", 4) or 4)))
    if value.get("boundary_stream") and len(leads) >= 2:
        files = _stream_table_leads(value, met, leads, one, workers)
        workers = int(value.get("boundary_stream_times") or _STREAM_TIMES_AT_ONCE)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            files = list(pool.map(one, leads))
    # The level counts each decode actually wrote (a row's declared upper-air donor adds levels above its top);
    # the init and boundaries read the largest, which every file fits under.
    receipts = [Path(item["source_dir"]) / "init-source-receipt.json" for item in files]
    guesses = [json.loads(path.read_text(encoding="utf-8")).get("effective_first_guess") or {}
               if path.is_file() else {} for path in receipts]
    levels = {}
    if guesses and all(guess.get("nfglevels") for guess in guesses):
        levels = {"levels": {"count": max(int(guess["nfglevels"]) for guess in guesses)}}
    (met / "intermediate-receipt.json").write_text(json.dumps(
        {"schema": "gpuwm-hex.table-intermediates/v1", "source": value["source"]["id"], "cycle": value["cycle"],
         "files": files, **levels, **({"earth2_input": str(shared)} if shared is not None else {})},
        indent=2) + "\n", encoding="utf-8")
    return {"returncode": 0, "files": len(files), "workers": workers,
            "seconds": round(time.monotonic() - started, 3)}


def _first_guess(value: Mapping[str, Any], *, boundary: bool = False) -> dict[str, Any]:
    """The first-guess switches the init and boundaries read: the source row's, with the level counts the
    intermediate door measured on the files it wrote when its receipt carries them.

    THE BREAKAGE IT PREVENTS: a composition's declared donor adds levels to every file, and an init told the
    row's count would read fewer levels than the file holds."""

    source = value.get("boundary_source", value["source"]) if boundary else value["source"]
    met = value["paths"].get("lbc_met", value["paths"]["met"]) if boundary else value["paths"]["met"]
    guess = dict(source["first_guess"])
    receipt = Path(met) / "intermediate-receipt.json"
    if not receipt.is_file() and (Path(met) / _FIRST_TIMES).is_file():
        # A streamed run's first two times, read before the last one exists (every time of one row and cycle decodes
        # the same levels; rw_mpas_lbc refuses a later file with more by name).
        receipt = Path(met) / _FIRST_TIMES
    if receipt.is_file():
        levels = (json.loads(receipt.read_text(encoding="utf-8")).get("levels") or {})
        if levels.get("count"):
            guess["nfglevels"] = int(levels["count"])
        soil = (levels.get("init_switches") or {}).get("--nfgsoillevels")
        if soil:
            guess["nfgsoillevels"] = int(soil)
    return guess


def table_row_of(source: str) -> Mapping[str, Any]:
    """The init-source row of a region's source, or an empty one for a source outside that table."""
    from .init_sources import load_table
    return next((row for row in load_table()["sources"] if row["id"] == source), {})


def _refuse_a_lid_above_the_source(vertical: Path, *, row: Mapping[str, Any], source: str) -> None:
    """Refuse a grid that ends above 50 km when the start's source has no air there.

    THE BREAKAGE THIS PREVENTS (0.7.0 candidate, 28 Nov 2026): the start filled the levels above the source's top by
    extension, 27 to 32 K too warm against the GFS analysis at 0.12 to 0.15 hPa. GFS's top is 0.01 hPa; a regional
    model's own levels and a mapped decode end at or below 1 hPa, and the decode said so after the mesh was built."""
    from .init_sources import met_pmin_for_vertical_spec

    decode = row.get("decode") or {}
    if met_pmin_for_vertical_spec(vertical) is not None and ("mapping" in decode or "vtable" not in decode):
        raise RegionalRefusal(
            f"--vertical-spec {vertical.stem} ends above 50 km, and {source} has no air above 1 hPa to start it from. "
            f"Use --source gfs with this grid, or a grid that ends lower (tc55-v1, l127-v2). Nothing was built or "
            "downloaded.")


def vertical_forecast_argv(value: Mapping[str, Any]) -> list[str]:
    """The upper damping the region's vertical grid declares, as forecast flags (none for the row's own grid).

    THE BREAKAGE THIS PREVENTS (0.7.13): the packaged 127-level grids carry a sponge, the regional forecast did not
    pass it, and so ``--vertical-spec l127-v3`` was refused on a region while it ran on a globe. The damping that relaxes
    toward the zonal mean is left out: a region holds none."""
    from .vertical_spec import VerticalSpec, VerticalSpecError

    try:
        argv = VerticalSpec.from_file(Path(value["paths"]["vertical_spec"])).forecast_arguments()
    except (OSError, ValueError, VerticalSpecError):
        return []        # a producer suite's start is on its own grid and never read this file
    out: list[str] = []
    words = iter(argv)
    for word in words:
        pair = [word] if word == "--rayleigh-u" else [word, next(words)]
        if not any("rayleigh_damp_eddy" in item for item in pair):
            out += pair
    return out


def _parent_vertical_spec(parent_init: Any) -> Path | None:
    """The packaged vertical declaration that is the parent start's own grid (levels and model top), if any.

    A nest is remapped from its parent at absolute heights, which needs the same model top; a producer suite's parent
    (hrrrv5: L59 to 25,878.7 m) is not on the row's capsule, so the child takes the declaration the parent was built
    on.  None when the parent init is unreadable or matches no packaged declaration (the row's own capsule stays)."""

    if not parent_init:
        return None
    try:
        import numpy as np
        from netCDF4 import Dataset
        with NETCDF, Dataset(str(parent_init), "r") as dataset:
            levels = len(dataset.dimensions["nVertLevels"])
            zgrid = dataset.variables["zgrid"]
            ztop = float(np.asarray(zgrid[0, -1])) if zgrid.ndim == 2 else None
    except Exception:
        return None
    if ztop is None:
        return None
    # THE BREAKAGE THIS PREVENTS (0.7.13): only data/profiles was searched, so a region cut from a 127-level globe
    # (l127-v2, l127-v3, gfs-v17-l127: data/countries) took the row's 55 levels to 30 km.
    data = Path(__file__).resolve().parent / "data"
    for candidate in [*sorted((data / "profiles").glob("*.json")), *sorted((data / "countries").glob("*.json"))]:
        try:
            spec = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (isinstance(spec, dict) and str(spec.get("schema", "")).startswith("gpuwm-hex.vertical-spec/")
                and int(spec.get("n_vert_levels", -1)) == levels
                and abs(float(spec.get("ztop_m", -1.0)) - ztop) < 0.01):
            return candidate
    return None


def _producer_suite(value: Mapping[str, Any]) -> str | None:
    """The run's suite when its model initializes through its own producer row (hrrrv5, the rrfs_* suites)."""

    from .physics_default import init_flags, init_producer

    flags = init_flags(value.get("forecast_args") or [])
    if "--physics-suite" in flags:
        suite = flags[flags.index("--physics-suite") + 1]
        if init_producer(suite):
            return suite
    return None


def _init_levels(init: Path) -> int | None:
    """``nVertLevels`` of an init file (the producer's own grid: L60 for hrrrv5), ``None`` when unreadable."""

    try:
        from netCDF4 import Dataset

        with NETCDF, Dataset(init) as dataset:
            return len(dataset.dimensions["nVertLevels"]) if "nVertLevels" in dataset.dimensions else None
    except OSError:
        return None


def _met_file(value: Mapping[str, Any]) -> Path:
    path = Path(value["paths"]["met"]) / "intermediate-receipt.json"
    if not path.is_file() and (path.parent / _FIRST_TIMES).is_file():
        # A streamed run's init starts before the last boundary time exists: its start is one of the first two times.
        path = path.parent / _FIRST_TIMES
    receipt = json.loads(path.read_text(encoding="utf-8"))
    files = [Path(item["path"]) for item in receipt["files"]]
    stamp = value["start_time"][:13]
    found = [path for path in files if path.name.endswith(met_name("", stamp))]
    if len(found) != 1:
        raise RegionalRefusal(
            f"the intermediates {[p.name for p in files]} hold no single file valid at "
            f"{stamp}; the init would start from another hour than the run's start time")
    return found[0]


def _stage_analysis(args, value, status) -> dict[str, Any]:
    """The kept parent's state at the region's start, as an analysis file (woof.hex.parent_state)."""
    from .parent_state import analysis_at

    out = Path(value["paths"]["analysis"])
    if out.is_file():
        status.note(f"parent analysis already present: {out}")
        return {"returncode": 0, "reused": True}
    parent = value["parent"]
    status.note(f"the parent's state at {parent['start']} from {Path(parent['frame']).name}")
    numbers, scheme = _region_numbers(value)
    receipt = analysis_at(Path(parent["grid"]), Path(parent["static"]), Path(parent["init"]), Path(parent["frame"]), out,
                          numbers=numbers, scheme=scheme)
    return {"returncode": 0, "valid_time": receipt["valid_time"], "carried": len(receipt["carried"]),
            "numbers": receipt.get("numbers")}


def _region_numbers(value: Mapping[str, Any]) -> tuple[tuple[str, ...], int | None]:
    """The number species a region cut from a kept parent carries, and the scheme that diagnoses missing ones.

    THE BREAKAGE THIS PREVENTS (init-from-any-run proof, 2026-10-24): the region's start and boundaries carried the
    six water masses only, so a number-carrying row got mass with no number (woof.hex.handover_numbers)."""
    from .handover_numbers import diagnose_scheme, region_number_species

    parent = value["parent"]
    extra = value.get("forecast_args") or []
    dx = float(value["fine_dx_m"]) if value.get("fine_dx_m") is not None else None
    return (region_number_species(extra, Path(parent["frame"]), nominal_dx_m=dx),
            diagnose_scheme(extra, nominal_dx_m=dx))


def _stage_init_from_parent(args, value, status) -> dict[str, Any]:
    """The region's start: the parent's analysis remapped onto the cull (vertical template: the cull's own vertical,
    the land and surface state carried from the parent), the parent cut to a cap around the region first."""
    from types import SimpleNamespace

    from .analysis_remap import SPECIES, transfer
    from .nest_boundary import SUBSET_MARGIN_KM

    generated = _generated(value)
    vertical = (generated.get("vertical") or {}).get("cull_artifact")
    if not vertical:
        raise RegionalRefusal(
            f"{generated['_path']} carries no culled vertical artifact; the region's start takes its vertical grid "
            "from it and its state from the parent")
    init = Path(value["paths"]["init"])
    work = init.parent
    work.mkdir(parents=True, exist_ok=True)
    parent = value["parent"]
    template = _template_with_parent_soil(Path(vertical), Path(value["paths"]["analysis"]), work, status)
    receipt = transfer(SimpleNamespace(
        source_grid=Path(parent["grid"]), source_static=Path(parent["static"]), analysis=Path(value["paths"]["analysis"]),
        target_grid=Path(generated["cull"]["grid"]), target_static=Path(generated["cull"]["static"]),
        template=template, template_kind="vertical", operator=work / "remap-operator.npz", output=init,
        receipt=work / "remap-receipt.json", species=",".join(_analysis_species(Path(value["paths"]["analysis"]))),
        parent_subset="auto",
        parent_subset_margin_km=SUBSET_MARGIN_KM))
    outcome = {"returncode": 0, "valid_time": receipt.get("valid_time"), "receipt": str(work / "remap-receipt.json")}
    from .init_physics import complete_profile_start
    species = complete_profile_start(init, value.get("forecast_args"),
                                     str(receipt.get("valid_time") or value.get("start_time") or ""))
    if species:
        status.note(f"the parent carries no {', '.join(species['added'])}: added to the start from the aerosol climatology")
        outcome["species"] = species
    suite = _producer_suite(value)
    if suite:
        # The parent's state carries no fork static (landusef, soilf, lai12m) for the nest's own cells; a hrrrv5
        # nest refused to start without them (woof.hex.nest_producer_static).
        from .nest_producer_static import complete_nest_init

        added = complete_nest_init(init, Path(generated["cull"]["grid"]), suite,
                                   str(receipt.get("valid_time") or value.get("start_time") or ""),
                                   getattr(args, "geog", None))
        if added.get("added"):
            status.note(f"fork static for {suite} added to the start: {', '.join(added['added'])}")
        outcome["fork_static"] = added
    return outcome


def _template_with_parent_soil(vertical: Path, analysis: Path, work: Path, status=None) -> Path:
    """The cull's vertical artifact, with the parent's soil-layer count when the two differ.

    THE BREAKAGE THIS PREVENTS (3 Dec 2026, 2 March 2012 Kentucky 3 km -> 1 km chain): the culled vertical artifact
    carries four soil layers (Noah) while a hrrrv5 parent carries nine (RUC); the surface transfer copies the parent's
    soil columns and stopped with "surface shape differs for dzs".  The land state comes from the parent, so the
    region's start takes the parent's soil layers: every other variable of the artifact is copied unchanged."""

    from netCDF4 import Dataset

    with NETCDF, Dataset(str(analysis), "r") as source:
        want = len(source.dimensions["nSoilLevels"]) if "nSoilLevels" in source.dimensions else None
    with NETCDF, Dataset(str(vertical), "r") as template:
        have = len(template.dimensions["nSoilLevels"]) if "nSoilLevels" in template.dimensions else None
        if want is None or have is None or want == have:
            return vertical
        out = work / f"{vertical.stem}.soil{want}.nc"
        if status is not None:
            status.note(f"vertical artifact carries {have} soil layers, the parent {want}: the start takes the parent's")
        with NETCDF, Dataset(str(out), "w", format=template.data_model) as copy:
            copy.setncatts({name: template.getncattr(name) for name in template.ncattrs()})
            for name, dimension in template.dimensions.items():
                size = want if name == "nSoilLevels" else (None if dimension.isunlimited() else len(dimension))
                copy.createDimension(name, size)
            for name, variable in template.variables.items():
                fill = getattr(variable, "_FillValue", None)
                target = copy.createVariable(name, variable.datatype, variable.dimensions, fill_value=fill)
                target.setncatts({key: variable.getncattr(key) for key in variable.ncattrs() if key != "_FillValue"})
                if "nSoilLevels" in variable.dimensions:
                    continue  # written from the parent by the surface transfer
                target[...] = variable[...]
    return out


def _analysis_species(analysis: Path) -> tuple[str, ...]:
    """The six water masses plus the number species the parent analysis carries (written by _stage_analysis)."""
    from .analysis_remap import SPECIES
    from .handover_numbers import frame_number_species

    return SPECIES + frame_number_species(analysis)


def _stage_lbc_from_parent(args, value, status) -> dict[str, Any]:
    """The boundaries from every parent frame through the window (woof.hex.nest_boundary: the parent cut to a cap
    around the region, the frames remapped at once), at the parent's history interval."""
    from types import SimpleNamespace

    from .nest_boundary import SUBSET_MARGIN_KM, produce

    generated = _generated(value)
    lbc_dir = Path(generated["cull"]["lbc_dir"])
    parent = value["parent"]
    records = produce(SimpleNamespace(
        output=lbc_dir, analysis=Path(value["paths"]["analysis"]), history=[Path(p) for p in parent["history"]],
        parent_manifest=None, wait_parent_seconds=3600.0, parent_subset="auto", parent_subset_margin_km=SUBSET_MARGIN_KM,
        source_grid=Path(parent["grid"]), source_static=Path(parent["static"]),
        target_grid=Path(generated["cull"]["grid"]), target_static=Path(generated["cull"]["static"]),
        target_init=Path(value["paths"]["init"]), operator=lbc_dir.with_name(lbc_dir.name + ".operator.npz"),
        numbers=_region_numbers(value)[0], number_scheme=_region_numbers(value)[1],
        jobs=int(getattr(args, "lbc_jobs", None) or max(1, min(8, (os.cpu_count() or 2) // 2)))))
    return {"returncode": 0, "frames": len(records),
            "boundary_recipe": {"name": getattr(args, "boundary_recipe", None) or "default",
                                "applied": False, "reason": "kept parent frames transfer existing species; "
                                "no first-guess boundary recipe is run"}}


def _stage_init(args, value, status) -> dict[str, Any]:
    outcome = _stage_init_state(args, value, status)
    if outcome.get("returncode") == 0:
        outcome["mesh_dimensions"] = _sync_mesh_rows_to_init(
            Path(value["paths"]["mesh"]) / "mesh-rows.json",
            Path(value["paths"]["init"]),
            log=getattr(status, "note", None),
        )
        oro = _orographic_statistics(args, value, status)
        if oro is not None:
            outcome["orographic_statistics"] = str(oro)
    return outcome


def _sync_mesh_rows_to_init(rows_path: Path, init: Path, *, log=None) -> dict[str, int]:
    """Stamp generated mesh rows with the dimensions in the start file they will bind."""
    from netCDF4 import Dataset
    from . import mesh_rows

    if not Path(rows_path).is_file():
        # A deck without generated rows (a table row, or the parent run's own deck) has nothing to stamp.
        return {"skipped": f"no {Path(rows_path).name}"}
    try:
        with NETCDF, Dataset(str(init), "r") as dataset:
            levels = dataset.dimensions.get("nVertLevels")
            soil = dataset.dimensions.get("nSoilLevels")
            n_levels = None if levels is None else len(levels)
            n_soil_levels = None if soil is None else len(soil)
    except Exception as error:
        raise RegionalRefusal(
            f"the completed init {init} could not provide nVertLevels and nSoilLevels for mesh-rows.json: {error}") from error
    if n_levels is None or n_soil_levels is None:
        raise RegionalRefusal(
            f"the completed init {init} has no nVertLevels and nSoilLevels dimensions; "
            "the regional row cannot be bound without its own vertical and soil counts")
    rows = mesh_rows.read_rows(rows_path)
    updated = [replace(row, n_levels=int(n_levels), n_interfaces=int(n_levels) + 1,
                       n_soil_levels=int(n_soil_levels)) for row in rows]
    mesh_rows.write_rows(rows_path, updated)
    result = {"n_levels": int(n_levels), "n_soil_levels": int(n_soil_levels), "rows": len(updated)}
    if log is not None:
        log(f"mesh rows stamped from {init}: n_levels={n_levels}, n_soil_levels={n_soil_levels}")
    return result


def _orographic_statistics(args, value, status) -> Path | None:
    """The GSL drag statistics the region's forecast reads, made at a host stage so no card waits on them.

    THE BREAKAGE IT PREVENTS (hrrrv5 from HRDPS, Ottawa 2026-10-07 18Z, 2026-10-29): the RRFS producer makes
    ugwp_oro_data.nc with GSL's generator only when the geography holds topo_ugwp_30s/2.5m.  Without them its
    receipt said the forecast door makes the file, the door passed nothing, and the forecast died after the contract
    ("bl_ugwp_gwdo needs the orographic statistics of the ugwp_oro_data_in stream").  The producer's file wins (the
    RRFS default); otherwise hex's own method builds ``<row>.ugwp_oro_data.nc`` beside the cull's grid
    (woof.hex.ugwp_oro), as the global and country doors do at their prepare stage.  None when the run's physics
    reads no GSL drag statistics, or when its own --forecast-arg names the file.
    """
    from .ugwp_oro import UgwpOroError, forecast_args_read_ugwp, prepare_for_forecast

    forecast_args = [str(item) for item in (value.get("forecast_args") or [])]
    if not forecast_args_read_ugwp(forecast_args) or any(
            item.split("=", 1)[0] == "--orographic-statistics" for item in forecast_args):
        return None
    made = Path(value["paths"]["init"]).with_name("ugwp_oro_data.nc")
    if made.is_file():
        return made
    cull = _generated(value)["cull"]
    try:
        record = prepare_for_forecast(["--mesh", cull["row"], *forecast_args], cull["grid"],
                                      getattr(args, "geog", None), log=status.note)
    except UgwpOroError as error:
        raise RegionalRefusal(
            f"the GSL drag's orographic statistics for {cull['row']} could not be built: {error}") from None
    return None if record is None else Path(record["out"])


def _stage_init_state(args, value, status) -> dict[str, Any]:
    init = Path(value["paths"]["init"])
    from .init_physics import profile_init_matches
    blended = not value.get("blend_source") or init.with_name("init.outside.nc").is_file()
    if init.is_file() and blended and (value.get("parent") or profile_init_matches(init, value.get("forecast_args"))):
        # A blend row's start is present only once the blend wrote it (init.outside.nc beside it). THE BREAKAGE THIS
        # PREVENTS: a rerun after a failed blend took the outside row's start for the blended one (18 Nov 2026).
        status.note(f"init already present: {init}")
        return {"returncode": 0, "reused": True}
    if value.get("parent"):
        return _stage_init_from_parent(args, value, status)
    generated = _generated(value)
    vertical = (generated.get("vertical") or {}).get("cull_artifact")
    if not vertical:
        raise RegionalRefusal(
            f"{generated['_path']} carries no culled vertical artifact; a limited-area init "
            "takes its vertical from the parent's culled artifact, never from exterior state")
    init.parent.mkdir(parents=True, exist_ok=True)
    guess = _first_guess(value)
    switches = value["run_switches"]
    argv = ["init", "--met", str(_met_file(value)), "--static", generated["cull"]["static"],
            "--capsule", vertical, "--reference", vertical, "--out", str(init),
            "--start-time", value["start_time"],
            "--nfglevels", str(guess["nfglevels"]), "--nfgsoillevels", str(guess["nfgsoillevels"]),
            "--use-spechumd", guess["use_spechumd"],
            "--extrap-airtemp", switches["extrap_airtemp"],
            "--theta-adv-order", str(switches["theta_adv_order"]),
            "--coef-3rd-order", repr(float(switches["coef_3rd_order"])),
            "--virtual-factor", switches["virtual_factor"],
            "--deep-soil-moisture", switches["deep_soil_moisture"],
            "--landuse-table", switches["landuse_table"],
            "--frac-seaice", switches["frac_seaice"],
            "--tsk-seaice-threshold", repr(float(switches["tsk_seaice_threshold"])),
            "--oned-underflow", switches["oned_underflow"]]
    suite_argv = _init_suite_argv(value)
    argv += suite_argv
    if "--physics-suite" in suite_argv:
        from .physics_default import init_producer
        if init_producer(suite_argv[suite_argv.index("--physics-suite") + 1]):
            # The producer runs its row's recipe: hand it none of the v8.4.2 switches (render-anywhere item 42).
            from .mpasphys.rrfs.cold_start_rrfs import without_recipe_switches
            argv = without_recipe_switches(argv)
            # The producer builds its own static on the cull (RUC's BNU soils and fractional land use, MODIS LAI)
            # when the region's v8.4.2 static lacks those fields: it needs the cull's grid and the geography.
            argv += ["--grid", generated["cull"]["grid"]]
            if args.geog is not None:
                argv += ["--geog", str(Path(args.geog).expanduser().absolute())]
            if getattr(args, "deep_soil_temperature", None):
                argv += ["--deep-soil-temperature", args.deep_soil_temperature]
    from .init_sources import cold_soil_init_flags, surface_input_init_flags
    _, source = resolve_regional_source(value["source"]["id"])
    if source.get("cold_soil") or source.get("surface_input"):
        # THE BREAKAGE THIS PREVENTS (woof hex 0.7.0 candidate, 29 Nov 2026, `regional --source gfs --storm-merge
        # gfs-pressure ...`): a start on the row's composition road decodes no table products and writes no
        # init-source receipt, so the init stage stopped on the missing file. It has no staged donor: the source's own
        # soil, as cold_soil_init_flags says for a start without one (--soil-remap off, the reason on stderr).
        decoded = (json.loads((Path(value["paths"]["met"]) / "leads" / f"f{int(value['lead_hours']):03d}"
                               / "init-source-receipt.json").read_text())
                   if value["source"].get("intermediate_row") is None else {"products": []})
        if source.get("cold_soil"):
            argv += cold_soil_init_flags(decoded["products"], source["cold_soil"])
        argv += surface_input_init_flags(decoded.get("surface_input"))
    deep = source.get("deep_soil")
    if deep:
        # The row's soil below its published layer comes from a declared donor (woof deep_soil_donor, written into
        # the WPS box); the init moves that donor's moisture onto the suite's own land model.
        argv += ["--deep-soil-keep-above-m", repr(float(deep["keep_above_m"])),
                 "--deep-soil-model", str(deep["soil_model"]), "--deep-soil-donor", str(deep["source_id"])]
    code = _cli(argv, status)
    if code == 0:
        start_receipt = write_start_source_receipt(value, init)
        if start_receipt is not None:
            status.note(f"the gfs_v17 start's sources: {start_receipt}")
    if code == 0 and value.get("blend_source"):
        return _blend_over_init(args, value, status, init, suite_argv)
    outcome = {"returncode": code}
    if code == 0 and value.get("cycle"):
        from .hrrr_surface_carry import CarryRefusal, start_carry
        try:
            carried = start_carry(init, row_id=value["source"]["id"], suite=_producer_suite(value),
                                  cycle=value["cycle"], lead=int(value["lead_hours"]))
        except CarryRefusal as error:
            init.unlink(missing_ok=True)
            raise RegionalRefusal(str(error)) from error
        if carried is not None:
            outcome["hrrr_surface"] = carried
    return outcome


def _forecast_flag(value: Mapping[str, Any], flag: str) -> str | None:
    """The value the region's --forecast-arg gives ``flag``, or None."""
    from .global_door import _last_flag
    from .physics_default import _unwrap
    return _last_flag([str(item) for item in _unwrap(value.get("forecast_args") or ())], flag)


def _forecast_suite(value: Mapping[str, Any]) -> str | None:
    """The suite the region's --forecast-arg names (``--physics-suite``), or None."""
    from .global_door import forecast_arg_physics
    from .physics_default import _unwrap
    return forecast_arg_physics(_unwrap(value.get("forecast_args") or ())).get("suite")


def write_start_source_receipt(value: Mapping[str, Any], init: Path) -> Path | None:
    """``init-source-receipt.json`` beside the region's init when its forecast is gfs_v17, made from the receipt of
    the decoded lead the init was made from, plus the cull's grid; the path, or None when nothing is written.

    The gfs_v17 start (:func:`woof.hex.gfs_v17_start.prepare_gfs_v17_init`) reads, from the receipt beside the init,
    the GFS pgrb2 and sfcanl the start was made from (the gfs and gfs-rrfs rows), or the source's own products (every
    other row, through woof.hex.gfs_v17_builder), and the mesh's grid for the drag's orographic statistics. The
    global and country doors make their init with ``init-source``, which writes that receipt; the regional door
    makes its init with ``woof hex init`` from the lead's decoded intermediate, and the lead's receipt, which names
    both files, stayed in the lead's own folder.

    THE BREAKAGE THIS PREVENTS (reproduced on a rented card on 3 Dec 2026 and still so in 0.7.11):
    ``woof hex regional --point 40.6,-91.3 --fine-dx-m 3000 --source gfs --forecast-arg=--physics-suite=gfs_v17``
    built its mesh, decoded its leads and wrote its init, then stopped at the forecast's start on "the gfs_v17 start
    needs the GFS analysis this init was made from; <work>/init/init-source-receipt.json is absent", so no regional
    gfs_v17 forecast could run (docs/gfs-v17.md says the regional door runs gfs_v17 when it is named).

    Nothing is written for any other suite, so every other region's start, products and brand are as before. A start
    on the composition road (a storm merge) decodes no lead receipt; nothing is written and the start names the
    missing file as before."""
    if _forecast_suite(value) != "gfs_v17":
        return None
    met = Path(value["paths"]["met"])
    listing = met / "intermediate-receipt.json"
    if not listing.is_file() and (met / _FIRST_TIMES).is_file():
        listing = met / _FIRST_TIMES
    if not listing.is_file():
        return None
    started = _met_file(value)
    files = json.loads(listing.read_text(encoding="utf-8")).get("files") or []
    lead = next((item for item in files if Path(item["path"]) == started and item.get("source_dir")), None)
    if lead is None:
        return None
    lead_receipt = Path(lead["source_dir"]) / "init-source-receipt.json"
    if not lead_receipt.is_file():
        return None
    receipt = json.loads(lead_receipt.read_text(encoding="utf-8"))
    receipt["grid"] = str(_generated(value)["cull"]["grid"])
    receipt["regional_init"] = {"init": str(init), "lead_receipt": str(lead_receipt),
                                "intermediate": str(started)}
    out = Path(init).with_name("init-source-receipt.json")
    temporary = out.with_name(out.name + ".part")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    temporary.replace(out)
    return out


def _blend_over_init(args, value, status, init: Path, suite_argv: list[str]) -> dict[str, Any]:
    """The blend row's inside source over the region's start (:func:`blend_over_start`)."""
    cull = _generated(value)["cull"]
    own = value.get("member") if value["source"]["id"] in (value.get("member_rows") or ()) else None
    return blend_over_start(
        value["blend_source"], value["source"]["id"], cycle=value.get("blend_cycle") or value["cycle"],
        lead=int(value.get("blend_lead_hours", value.get("lead_hours")) or 0),
        grid=cull["grid"], static=cull["static"], init=init, out_dir=init.parent / "blend", member=value.get("blend_member"),
        outside_member=own, workers=getattr(args, "workers", None), geog=args.geog,
        suite=suite_argv[suite_argv.index("--physics-suite") + 1] if "--physics-suite" in suite_argv else None,
        run=lambda argv: _cli(argv, status), note=status.note)


def blend_over_start(blend, outside_id, *, cycle, lead, grid, static, init: Path, out_dir: Path, run, note, member=None,
                     outside_member=None, workers=None, geog=None, suite=None) -> dict[str, Any]:
    """A blend row's inside source over a region's finished start (init-source --outside-init), for both region doors:
    the outside row's init is kept beside it as ``<init>.outside.nc`` and the blended init takes its place, on the same
    grid and vertical grid."""
    from .start_two_metre import move    # each start's 2 m record goes where the start goes

    outside = init.with_name(init.stem + ".outside.nc")
    init.replace(outside)
    move(init, outside)
    argv = ["init-source", "--source", blend, "--cycle", cycle, "--out-dir", str(out_dir), "--grid", str(grid),
            "--static", str(static), "--outside-init", str(outside), "--jobs", str(int(workers or 8))]
    if lead:
        argv += ["--lead-hours", str(int(lead))]
    if member is not None:
        argv += ["--member", str(int(member))]
    if outside_member is not None:
        # The region's own member is the blend's outside half (hrrr-gefs --member 5: GEFS gep05 outside); the
        # blend's receipt names it.
        argv += ["--outside-member", str(int(outside_member))]
    if suite:
        argv += ["--physics-suite", suite]
    from .physics_default import init_producer
    if geog is not None and suite and init_producer(suite):
        # init-source refuses a geography its init would not read (init_sources.producer_geog_flags), so a region of
        # another suite started with --geog stopped here.
        argv += ["--geog", str(Path(geog).expanduser().absolute())]
    code = run(argv)
    made = out_dir / "init.nc"
    if code != 0 or not made.is_file():
        failed = init.with_name(init.stem + ".outside-unblended.nc")
        move(outside, failed)
        outside.replace(failed)   # not init.nc: a rerun of the stage must blend again, not reuse the outside start
        raise RegionalRefusal(f"the {blend} blend over the region's {outside_id} start exited {code}; see init-source in "
                              f"{out_dir} (the unblended start is at {failed}; rerun the stage that builds the start)")
    made.replace(init)
    move(made, init)
    # The inside source's download and decoded hours are spent once the blend is written (about 28 GB at 30 km: two
    # HRRR hours of MET at 6.8 GB each and their GRIB); the receipt names how to make them again.
    import shutil
    for spent in ("met", "grib"):
        shutil.rmtree(out_dir / "inside" / spent, ignore_errors=True)
    note(f"{blend}: blended over the {outside_id} start ({init}; the outside start kept at {outside})")
    return {"returncode": 0, "blend": {"source": blend, "outside_init": str(outside),
                                       "receipt": str(out_dir / "init-source-receipt.json")}}


def _region_dx_m(args) -> float | None:
    """The finest spacing the region is ordered at: --fine-dx-m, else its table row's."""
    if getattr(args, "fine_dx_m", None) is not None:
        return float(args.fine_dx_m)
    try:
        return float(load_row(args.row, args.table)[0]["fine_dx_m"])
    except (AttributeError, KeyError, RegionalRefusal):
        return None  # no such row: the plan refuses it by name


_SAID: set[str] = set()


def _say_once(text: str) -> None:
    """A line on standard error, once a process: the plan is resolved more than once in a run."""
    if text not in _SAID:
        _SAID.add(text)
        print(text, file=sys.stderr, flush=True)




def _physics_default_flags(args, fine_dx_m: float | None = None) -> list[str]:
    """The caller's --forecast-arg flags with the default set for the region's spacing added (physics_default.ensure).

    One option keeps the rest of the set, on every source and on a region cut from a kept parent.  THE BREAKAGES THIS
    PREVENTS: a --forecast-arg that set MPAS namelist options and no suite dropped the region's own suite, so the
    large-eddy closure given that way stopped at startup (woof hex 0.7.1 seal, 3 Dec 2026); and, until 0.7.15, dropped
    its aerosol microphysics."""
    from .global_door import forecast_arg_physics
    from .physics_default import arwen_suite, default_suite, ensure, names_suite, physics_overrides
    spacing = fine_dx_m if fine_dx_m is not None else _region_dx_m(args)
    given = [str(item) for item in (getattr(args, "forecast_arg", None) or ())]
    flags = ensure(given, spacing)
    named = forecast_arg_physics(flags)
    picks = [item.partition("=")[0].strip().casefold() for item in physics_overrides(flags)]
    if named.get("suite") == arwen_suite() and not names_suite(given):
        _say_once(f"woof hex regional: {', '.join(physics_overrides(given))} runs on hex's ArWen physics with the same "
                  f"boundary layer and land (--physics-suite {named['suite']}); MPAS-A's {default_suite(spacing)} has no "
                  "such scheme.")
    if picks and all(key.startswith("config_") for key in picks) \
            and not any(named.get(key) for key in ("suite", "backend", "namelist", "profile")):
        # An MPAS option naming a scheme no suite runs beside the default set's: the region's suite is named beside it, so
        # scheme_routes refuses the pair in one sentence, before any download (tests/test_scheme_routes.py).
        flags = [*flags, f"--physics-suite={default_suite(spacing)}"]
    return flags


def _init_suite_argv(value: Mapping[str, Any]) -> list[str]:
    """A hex suite chosen through --forecast-arg also shapes the init: its soil levels (RUC's nine) and species
    row (aerosol-aware Thompson's number concentrations).  THE BREAKAGE IT PREVENTS: a region run on rrfs_v2_dev
    from a Noah four-level init.  MPAS-A's own suites start from the init with no suite flag (case 7, Noah), which
    the init door requires, so they add nothing here."""
    from .physics_default import init_flags
    flags = value.get("forecast_args") or []
    selected = init_flags(flags)
    if _producer_suite(value):
        from .mpasphys.rrfs.cold_start_rrfs import producer_pin_arguments
        selected += producer_pin_arguments(flags)
    return selected


def finish_boundary_series(lbc_dir: Path, status=None, *, timeout: float = 3600.0) -> dict[str, Any] | None:
    """Wait until every hour of a streamed boundary series in ``lbc_dir`` is complete, then make the door receipt
    list the whole series. ``None`` for a folder with no schedule (``lbc-series.json``): a foreground series is
    finished when its stage returns.

    THE BREAKAGE THIS PREVENTS (WOOF 1.2.3 b1 on hex 0.7.6 code, 9 Dec 2026, [woof-123]): for a producer suite
    (hrrrv5) the boundary stage returns after the first two hours (rrfs ``run_boundary_jobs``) and a background
    producer writes the rest; ``regional --stage lbc`` returned at 13:17:16Z while hours 19-21 were still being
    written (ready markers 13:17:27-13:17:50Z), and its ``lbc-door-receipt.json`` listed 2 of the 5 files its own
    ``lbc-series.json`` names, so a caller that took the stage's return or its receipt as the series read an
    incomplete one, and a later ``--stage lbc`` reused the folder as "already written". Every hour is admitted only
    by its checked ready receipt (``lbc_stream.wait_series``); a producer failure or the timeout refuses by name."""

    from .lbc_stream import series_document, wait_series
    lbc_dir = Path(lbc_dir)
    if series_document(lbc_dir) is None:
        return None
    started = time.monotonic()
    paths = wait_series(lbc_dir, timeout=timeout)
    waited = round(time.monotonic() - started, 3)
    receipt = lbc_dir / "lbc-door-receipt.json"
    document = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else {}
    document["files"] = [str(path) for path in paths]
    document["series"] = {**(document.get("series") or {}), "path": str(lbc_dir / "lbc-series.json"),
                          "scheduled": [str(path) for path in paths], "complete": True,
                          "waited_seconds": waited}
    temporary = receipt.with_name(receipt.name + ".partial")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    temporary.replace(receipt)
    if status is not None and waited > 0.5:
        status.note(f"boundary series complete in {lbc_dir}: {len(paths)} files, waited {waited:.1f} s for the "
                    f"background producer")
    return {"files": len(paths), "waited_seconds": waited}


def _intermediate_reaches(met: Path, value) -> bool:
    """Whether the intermediates in ``met`` reach the series' last source hour (its receipt's ``hours``, or the lead of
    each of its ``files``); True when the receipt names none.

    THE BREAKAGE THE SECOND FORM PREVENTS (0.7.15, 23 Dec 2026): the receipt of a source of the table (GEFS, GFS, IFS,
    AIFS) lists files and no hours, so a 3 h region of GEFS ordered again for 6 h kept its 3 h of files and stopped at the
    edges: "the intermediates do not cover"."""
    try:
        receipt = json.loads((met / "intermediate-receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    hours = receipt.get("hours") or [item["lead_hours"] for item in receipt.get("files") or ()
                                     if isinstance(item, Mapping) and item.get("lead_hours") is not None]
    if not isinstance(hours, list) or not hours:
        return True
    return max(int(hour) for hour in hours) >= _series_hours(value)[1]


def _boundaries_reach(lbc_dir: Path, value) -> bool:
    """Whether the boundary files of ``lbc_dir``'s receipt reach the series' last boundary time; True when the receipt
    names no file with a time."""
    try:
        files = json.loads((lbc_dir / "lbc-door-receipt.json").read_text(encoding="utf-8")).get("files") or []
    except (OSError, ValueError):
        return True
    times = []
    for item in files:
        found = _FILE_TIME.search(Path(str(item.get("path") if isinstance(item, Mapping) else item)).name)
        if found:
            times.append(f"{found.group(1)}_{found.group(2)}:{found.group(3)}:{found.group(4)}")
    end = value.get("boundary_stop_time") or value.get("stop_time")
    return not times or end is None or max(times) >= str(end)


_FILE_TIME = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})\.(\d{2})\.(\d{2})")


def _set_aside_if_short(receipt: Path, reaches: bool, status) -> None:
    """A stage folder whose receipt ends before this run's end is set aside whole, beside it, so the stage writes its
    series again through the new end into a fresh folder (the intermediate door refuses a folder that holds hours).
    Downloads are kept: they live in their own folder.

    THE BREAKAGE THIS PREVENTS (card, 21 Dec 2026): `woof hex resume RUN --hours 7` on a finished 6 h region reused
    the 6 h intermediates and boundaries, ran hours 3 to 6 again and stopped at 6 h: "no lbc file is valid strictly
    after 2025-05-17_00:00:00"."""
    if reaches or not receipt.is_file():
        return
    folder = receipt.parent
    aside = folder.with_name(f"{folder.name}.shorter-{time.strftime('%Y%m%dT%H%M%S')}")
    os.replace(folder, aside)
    folder.mkdir()
    if status is not None:
        status.note(f"{folder} ends before this run's end: written again through it (the earlier one is {aside.name})")


def _stage_lbc(args, value, status) -> dict[str, Any]:
    generated = _generated(value)
    lbc_dir = Path(generated["cull"]["lbc_dir"])
    receipt = lbc_dir / "lbc-door-receipt.json"
    reaches = _boundaries_reach(lbc_dir, value)
    if receipt.is_file() and not reaches:
        _own_edge_folder(generated, value)
    _set_aside_if_short(receipt, reaches, status)
    if receipt.is_file() and json.loads(receipt.read_text()).get("boundary_recipe", {}).get("name", "default") \
            == (getattr(args, "boundary_recipe", None) or "default"):
        # A receipt is not a finished series by itself: a streamed producer's receipt is written after its first
        # two hours. Reused only once every scheduled hour is complete (finish_boundary_series).
        series = finish_boundary_series(lbc_dir, status)
        status.note(f"boundary files already written in {lbc_dir}")
        return {"returncode": 0, "reused": True, **({"series": series} if series else {})}
    _own_edge_folder(generated, value)
    if value.get("parent"):
        return _stage_lbc_from_parent(args, value, status)
    guess = _first_guess(value, boundary=True)
    switches = value["run_switches"]
    argv = ["lbc", "--grid", value["paths"]["init"], "--met-dir", value["paths"].get("lbc_met", value["paths"]["met"]),
            "--out-dir", str(lbc_dir), "--start-time", value["start_time"],
            # The series' last boundary time, at or past the run's end (plan boundary_stop_time).
            "--stop-time", value.get("boundary_stop_time", value["stop_time"]), "--nfglevels", str(guess["nfglevels"]),
            "--extrap-airtemp", switches["extrap_airtemp"], "--use-spechumd", guess["use_spechumd"],
            "--theta-adv-order", str(switches["theta_adv_order"]),
            "--coef-3rd-order", repr(float(switches["coef_3rd_order"])),
            "--oned-underflow", switches["oned_underflow"]]
    suite = _producer_suite(value)
    from .mpasphys.rrfs.cold_start_rrfs import require_boundary_producer
    require_boundary_producer(getattr(args, "boundary_recipe", None), suite)
    if getattr(args, "boundary_recipe", None):
        argv += ["--boundary-recipe", args.boundary_recipe]
    if suite:
        # A producer suite's boundaries are its producer's case 9 on the init's own grid and fields (hrrrv5:
        # the fork's L60, hydrometeors and aerosols), not rw_mpas_lbc's v8.4.2 series.  They carry no soil, so the
        # start's own land surface (physics_default.producer_land) is not theirs.
        from .mpasphys.rrfs.cold_start_rrfs import producer_pin_arguments
        argv += ["--physics-suite", suite, *producer_pin_arguments(value.get("forecast_args") or [])]
    met = Path(value["paths"].get("lbc_met", value["paths"]["met"]))
    # A table road streams on a suite with no producer of its own; a packaged road's leads (woof.hex.lead_stream) stream
    # on any suite, a producer suite through its own case 9 (lbc_producer.run_producer_stream).
    streamed = (str(met) in _LEADS if value.get("lead_stream")
                else value.get("boundary_stream") and not suite)
    if streamed and (met / _FIRST_TIMES).is_file():
        return _start_regional_lbc_stream(argv, value, lbc_dir, status)
    code = _cli(argv, status)
    result = {"returncode": code}
    # The stage that ends the run (--stage lbc, or a run that skips the forecast) returns a complete series; when the
    # forecast follows in the same run it admits each boundary hour by its ready receipt itself (lbc_stream.wait_file),
    # so the background producer keeps overlapping it.
    ends_here = getattr(args, "stage", None) == "lbc" or "forecast" in (getattr(args, "skip", None) or ())
    if code == 0 and ends_here:
        series = finish_boundary_series(lbc_dir, status)
        if series:
            result["series"] = series
    return result


def _start_regional_lbc_stream(argv, value, lbc_dir: Path, status) -> dict[str, Any]:
    """STREAMED BOUNDARY TIMES, boundary half: `lbc --stream` (at the series' own step) writes each boundary file as
    its intermediate's ready marker lands, beside the forecast; this stage returns once the first two files are
    written. A writer that fails leaves lbc-failed.json, which the forecast reads and refuses on by name."""
    import shutil
    import threading
    from .lbc_stream import wait_file
    from .lbc_producer import atomic_json_replace

    step = max(1, int(value.get("boundary_interval_hours") or 1))
    argv = [*argv, "--stream", *(["--stream-interval-hours", str(step)] if step != 1 else [])]
    if lbc_dir.exists():
        shutil.rmtree(lbc_dir)      # an earlier attempt's files and failure marker are not this series'
    lbc_dir.mkdir(parents=True)
    outcome: dict[str, Any] = {}

    def produce():
        try:
            outcome["returncode"] = _cli(argv, status)
        except BaseException as error:  # noqa: BLE001 - said in lbc-failed.json, which the forecast reads
            outcome["error"] = str(error) or type(error).__name__
        if outcome.get("returncode") or outcome.get("error"):
            failed = lbc_dir / "lbc-failed.json"
            if not failed.exists():
                try:     # a temporary name of its own: the writer's own attempt may have left a .partial behind
                    atomic_json_replace(failed, {"error": outcome.get("error")
                                                 or f"lbc --stream exited {outcome['returncode']}"})
                except OSError as error:
                    outcome["marker_error"] = str(error)
    thread = threading.Thread(target=produce, name="boundary-stream", daemon=True)
    thread.start()
    _STREAMS[str(lbc_dir)] = (thread, outcome)
    start = datetime.strptime(value["start_time"], "%Y-%m-%d_%H:%M:%S")
    started = time.monotonic()
    for moment in (start, start + timedelta(hours=step)):
        wait_file(lbc_dir, moment.strftime("%Y-%m-%d_%H:%M:%S"), timeout=STREAM_FIRST_TIMES_SECONDS,
                  stage="prep.lbc.wait")
    return {"returncode": 0, "streamed": True, "interval_hours": step,
            "first_two_seconds": round(time.monotonic() - started, 3)}


def regional_class_key(grid: Path, static: Path, *, n_vert_levels: int, dt_seconds: float):
    """The configuration key measured from this cull, before mint or admission.

    The same key the forecast opener measures (zone width, column count,
    finest edge, timestep, kernel set), so the deck is run under the class
    the forecast will be admitted against.  The mesh is the grid AND static
    pair the forecast binds: a generated grid is written on the unit sphere,
    and its lengths in metres are the static's.
    """

    import numpy as np

    from .cuda_backend.regional_admission import (
        RegionalClassKey,
        kernel_set_sha256,
    )
    from .mesh import Mesh

    mesh = Mesh.from_netcdf(grid, static)
    zone = int(np.max(np.asarray(mesh.arrays["bdyMaskCell"])))
    finest = float(np.min(np.asarray(mesh.dcEdge)))
    key = RegionalClassKey.build(boundary_zone_width=zone, n_vert_levels=int(n_vert_levels),
                                 finest_edge_m=finest, dt_seconds=float(dt_seconds),
                                 kernel_set=kernel_set_sha256())
    return key


def _stage_contract(args, value, status) -> dict[str, Any]:
    out = Path(value["paths"]["contract"]) / "contract.json"
    from .cuda_backend.regional_admission import admitted_class_for_key, contract_receipt_defects
    from .mesh import Mesh, regional_boundary_mask_digest
    from .regional_mint import mint

    generated = _generated(value)
    grid = Path(generated["cull"]["grid"])
    static = Path(generated["cull"]["static"])
    # The class is keyed on the level count the forecast runs: the init's own (a producer suite builds its
    # fork's grid, L60 for hrrrv5, not the cull's vertical), the cull's when no init is readable.
    levels = _init_levels(Path(value["paths"]["init"])) or int(generated["vertical"]["n_vert_levels"])
    key = regional_class_key(grid, static, n_vert_levels=int(levels),
                             dt_seconds=float(generated["parent"]["dt_seconds"]))
    klass = admitted_class_for_key(key)
    if klass is None:
        try:
            klass = mint(key, generated, value, status)
        except Exception as error:  # the check's own failure is its verdict; the forecast never waits on it
            status.note(f"contract: the class mint did not finish ({error}); no deck was run")
            return {"returncode": 1, "verdict": "mint did not finish", "reason": str(error)}
    class_id = klass.class_id
    if out.is_file():
        held = json.loads(out.read_text(encoding="utf-8"))
        mesh = Mesh.from_netcdf(grid, static)
        defects = contract_receipt_defects(
            held, bdy_mask_sha256=regional_boundary_mask_digest(mesh.arrays),
            n_cells=mesh.nCells, kernel_set=key.kernel_set_sha256)
        if not defects and held.get("class_id") == class_id:
            status.note(f"contract deck receipt already present: {out}")
            return {"returncode": 0, "reused": True, "class_id": class_id,
                    "mint_receipts": list(klass.mint_receipts), "receipt": str(out)}
        status.note(f"{out} does not match this class and geometry; running the deck again")
    out.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", "woof.hex.drivers.run_cuda_regional_contract",
            "--grid", str(grid), "--init", value["paths"]["init"],
            "--lbc-dir", generated["cull"]["lbc_dir"], "--class-id", class_id,
            "--mesh-row", generated["cull"]["row"], "--start-time", value["start_time"],
            "--out", str(out)]
    status.note(" ".join(argv))
    log = out.parent / "contract.log"
    from .turbo_controls import strict_proof_environment

    # The deck runs in strict numerics, which fast mode refuses: it starts without the user's fast-path switches.
    with log.open("w", encoding="utf-8") as handle:
        code = subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT,
                              env=strict_proof_environment()).returncode
    if code != 0 or not out.is_file():
        status.note(f"contract: the deck on this cull's rings did not pass (exit {code}; log {log}); "
                    "the forecast does not depend on it")
        return {"returncode": code or 1, "verdict": "deck did not pass", "class_id": class_id,
                "mint_receipts": list(klass.mint_receipts), "log": str(log)}
    return {"returncode": 0, "class_id": class_id, "mint_receipts": list(klass.mint_receipts),
            "receipt": str(out), "log": str(log)}


def _stage_forecast(args, value, status) -> dict[str, Any]:
    generated = _generated(value)
    cull = generated["cull"]
    argv = ["forecast", "--mesh", cull["row"], "--grid", cull["grid"], "--static", cull["static"],
            "--init", value["paths"]["init"], "--lbc-dir", cull["lbc_dir"],
            "--init-source", f"{value['source']['display_name']} {value['cycle']}"
                             + (f" at lead {value['lead_hours']} h (valid {value['start_time']})"
                                if value.get("lead_hours") else "") + "; "
                             f"regional row {run_row_label(value)} at {value['point_deg']}",
            "--start-time", value["start_time"], "--hours", str(value["hours"]),
            "--history-every-minutes", str(value["history_every_minutes"]),
            "--dt", regional_step(value, generated)["dt_arg"], "--out", value["paths"]["forecast"],
            "--scratch", value["paths"]["scratch"], "--no-products"]
    if args.gpuwm_checkout is not None:
        argv += ["--gpuwm-checkout", str(args.gpuwm_checkout)]
    # The GSL drag statistics (the producer's, else hex's own beside the cull's grid; built at the init stage).
    oro = _orographic_statistics(args, value, status)
    if oro is not None:
        argv += ["--orographic-statistics", str(oro)]
    if _producer_suite(value) is None:
        argv += vertical_forecast_argv(value)
    from .mesh_rows import _dimensions
    choice = region_cards(args, value, int(_dimensions(Path(cull["grid"]))["nCells"]))
    if choice is not None:
        if choice["cards_here"] > 1:
            from . import card_choice
            status.note(card_choice.words(choice, cells=choice["cells"]))
            card_choice.say(card_choice.words(choice, cells=choice["cells"]))
        if choice["devices"]:
            argv += ["--samehost-devices", choice["devices"]]
    argv += samehost_argv(args)
    from woof.output_formats import argument_values
    argv += argument_values(args)
    from .wave_options import argument_values as wave_arguments
    argv += wave_arguments(args)
    # The caller's forecast flags (--forecast-arg) come last, so a --physics-suite given here wins.  The step stays
    # the one regional_step chose from the region's own suite, under the cut's measured limit.  A physics namelist whose config_dt names
    # another step runs at that step (the forecast door lets it win; bind measures it), with one line saying so.
    extra = value.get("forecast_args") or []
    if extra:
        from .global_door import forecast_arg_physics

        named = forecast_arg_physics(extra)
        if named.get("namelist"):
            line = namelist_step_note(named["namelist"], float(generated["parent"]["dt_seconds"]))
            if line:
                status.note(line)
        argv += extra
    # A rerun goes on from the forecast's newest checkpoint, keeps a finished one, and never removes an hour.
    from .forecast_resume import settle
    if not settle(argv, status.note):
        return {"returncode": 0, "forecast": "finished before; kept"}
    return {"returncode": _cli(argv, status)}


#: The forecast door's same-host flags a region door forwards as given (woof.hex.forecast_door: one rank per card,
#: METIS layouts built from the cull's grid when neither --samehost-layouts nor --samehost-part is given).
SAMEHOST_FLAGS = ("samehost_devices", "samehost_layouts", "samehost_part", "samehost_ranks",
                  "samehost_partition", "samehost_column_costs", "samehost_column_cost_model")


def samehost_argv(args: argparse.Namespace) -> list[str]:
    """The forecast door's multi-card flags from a region door's own arguments.

    THE BREAKAGE THIS PREVENTS (hrrrv5 anywhere, 2026-10-31): ``regional`` had no card flags, so a region over
    one card's memory (about 450,000 hrrrv5 cells on a 96 GB card, a square about 1,800 km on a side) could not
    run at all; the forecast door's same-host ranks were reachable only by chaining its stages by hand.
    """

    argv: list[str] = []
    for key in SAMEHOST_FLAGS:
        value = getattr(args, key, None)
        if value is not None:
            argv += ["--" + key.replace("_", "-"), str(value)]
    return argv


def add_samehost_arguments(parser: argparse.ArgumentParser) -> None:
    """The multi-card flags both region doors take and pass to the forecast door."""

    cards = parser.add_argument_group(
        "more than one card", "one rank per card on this host; the region's METIS layouts are built from its own "
        "grid when neither --samehost-layouts nor --samehost-part is given")
    cards.add_argument("--devices", "--samehost-devices", dest="samehost_devices", metavar="D0,D1,...",
                       help="CUDA-visible card ordinals, one rank each (e.g. 0,1); default: the free cards that pay "
                            "for themselves, about 65,000 columns each, more where only that holds the region")
    cards.add_argument("--samehost-layouts", type=Path, default=None, help="prebuilt N-rank K=3 layouts")
    cards.add_argument("--samehost-part", type=Path, default=None, help="the partition file those layouts carry")
    cards.add_argument("--samehost-ranks", choices=("auto", "processes", "threads"), default=None,
                       help="each card's rank as its own process (auto: the default on Linux) or as threads of one "
                            "process, which is slower than one card")
    from .drivers.samehost_forecast_v841 import add_partition_arguments
    add_partition_arguments(cards)


def regional_step(value: Mapping[str, Any], generated: Mapping[str, Any]) -> dict[str, Any]:
    """The step this region's forecast runs (physics_default.region_step): the global door's step for its suite
    where the cut's own measured limit holds it, else the row's."""
    from .global_door import forecast_arg_physics
    from .physics_default import region_step

    named = forecast_arg_physics(value.get("forecast_args") or [])
    choice = {}
    for key in ("cull", "parent"):
        choice = ((generated.get(key) or {}).get("admission") or {}).get("timestep_choice") or {}
        if choice.get("courant_limit_seconds") is not None:
            break
    return region_step(named, float(generated["parent"]["dt_seconds"]), value.get("fine_dx_m"),
                       choice.get("courant_limit_seconds"))


def namelist_step_note(namelist: str, row_dt_seconds: float) -> str | None:
    """One line when a --physics-namelist sets a config_dt other than the row step; the run goes ahead at its step.

    Until 0.7.3 this refused, because "the forecast would measure an unminted class and refuse".  The forecast stopped
    refusing an unminted class on 2026-10-10, and the step's stability is measured at bind from the mesh's own dcEdge
    (timestep_admission.admit_timestep), so the namelist's step is a valid choice."""
    from .mpasphys.forecast_v842 import namelist_option

    try:
        text = Path(namelist).expanduser().read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None  # the forecast door refuses an unreadable namelist by name
    named = namelist_option(text, "nhyd_model", "config_dt")
    if named is None:
        return None
    try:
        step = float(str(named).strip().replace("d", "e").replace("D", "e"))
    except ValueError:
        return None
    if step != float(row_dt_seconds):
        return (f"--physics-namelist {namelist} sets config_dt = {step:g} s, not the row step "
                f"{float(row_dt_seconds):g} s; the forecast runs at {step:g} s (bind checks it against this mesh)")
    return None


def _products_case(value) -> str:
    """The products case both the live first look and the full pass draw into: the cull's row and the start."""
    from .products_door import case_token

    cull = _generated(value)["cull"]
    return case_token(None, Path(cull["grid"]), value["start_time"], mesh_name=cull["row"])


def _first_look(args, value):
    """Every frame drawn the moment the forecast closes it, beside the forecast (first_look.py).

    THE BREAKAGE THIS PREVENTS (the WOOF hex region door, 2026-10-30): ``woof hex regional`` (a region from a kept
    hex run or a limited-area source) rendered its maps only in the products stage after the forecast, so a region run
    showed no map until its whole forecast had run, while the zoom globe and the country door rendered every hour as it
    closed. The live draws take the full pass's tree, case and labels, without point soundings (the full pass draws
    those and the whole-run maps), and the full pass then draws only what no live draw took."""
    from .first_look import FirstLook
    from .point_products import requested_argv
    from .products_door import label_argv

    forecast = Path(value["paths"]["forecast"])
    return FirstLook(forecast, grid=_generated(value)["cull"]["grid"], init=value["paths"]["init"],
                     start_time=value["start_time"], out=forecast / "products", case=_products_case(value),
                     extra=label_argv(args) + member_brand_argv(args, value) + requested_argv(args.point),
                     log=Path(value["paths"]["work"]) / "first-look.log")


def member_brand_argv(args, value) -> list[str]:
    """``--brand`` naming a labelled row's start (``... · Init REFS m003 6 Dec 2026 18Z +6h``) when the caller gave none.

    THE BREAKAGE THIS PREVENTS: a REFS member's soundings and meteograms named no source (or the deterministic RRFS's
    words), so five members' pictures could not be told apart. Only a row that declares a ``label`` gets one, so every
    other start keeps the brand its records give."""
    if getattr(args, "brand", None) or value.get("parent"):
        return []
    from .init_sources import load_table, resolve_source
    try:
        row = resolve_source(load_table(), value["source"]["id"], coverage="limited_area")
    except Exception:  # noqa: BLE001 - no row, no label
        return []
    if not row.get("label"):
        return []
    from .member_spec import member_tag
    from .products_door import default_brand

    source = str(row["label"])
    if value.get("member") is not None and row.get("members") is not None:
        source += f" {member_tag(row, int(value['member']))}"
    cycle = datetime.strptime(value["cycle"], "%Y-%m-%dT%H").strftime("%Y-%m-%d_%H:%M:%S")
    text = default_brand(shape="region", spacing_km=float(value["fine_dx_m"]) / 1000.0, source=source, start=cycle)
    lead = int(value.get("lead_hours") or 0)
    text += f" +{lead}h" if lead else ""
    if value.get("boundary_member") is not None:
        # --boundary-member: the edges are another member's, named so members with other edges can be told apart
        # (``... · Edges GEFS gep03``).
        try:
            _, edges = resolve_regional_source(value["boundary_source"]["id"])
            number = int(value["boundary_member"])
            tag = member_tag(edges, number)
            control = ((edges.get("members") or {}).get("control") or {}).get("number")
            if not any(ch.isdigit() for ch in tag) and number != control:
                # A row whose perturbed tag carries no number (aifs-ens: "pf") would name every member alike.
                tag = f"{tag}{number:02d}"
            text += f" · Edges {edges.get('label') or edges['id'].upper()} {tag}"
        except Exception:  # noqa: BLE001 - the words are a label; the receipt holds the record
            pass
    return ["--brand", text]


def _stage_products(args, value, status) -> dict[str, Any]:
    from .forecast_door import (history_files, products_command_for_this_install,
                                release_device_memory)

    generated = _generated(value)
    forecast = Path(value["paths"]["forecast"])
    request = argparse.Namespace(out=forecast, grid=Path(generated["cull"]["grid"]),
                                 init=Path(value["paths"]["init"]), start_time=value["start_time"])
    from .point_products import requested_argv
    from .products_door import label_argv

    command = products_command_for_this_install(
        request, history_files(forecast),
        label_argv(args) + member_brand_argv(args, value) + requested_argv(args.point))
    command += ["--case", _products_case(value)]
    if value.get("_live_receipt"):  # the hours drawn while the forecast ran keep their maps
        command += ["--live-frames", str(value["_live_receipt"])]
    released = release_device_memory()
    if released is not None:
        status.note(f"device memory before products: {released}")
    code = _cli(command[1:], status)
    manifests = sorted((forecast / "products").glob("*/products-manifest.json"))
    if len(manifests) != 1:
        raise RegionalRefusal(f"products exited {code} but wrote {len(manifests)} manifests in "
                              f"{forecast / 'products'}; expected exactly one")
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    counts = {key: sum((view.get("counts") or {}).get(key, 0) for view in manifest["views"])
              for key in ("rendered", "skipped", "failed")}
    return {"returncode": code, "manifest": str(manifests[0]), "counts": counts,
            "views": [view["view"] for view in manifest["views"]]}


_RUNNERS = {
    "mesh": _stage_mesh,
    "analysis": _stage_analysis,
    "intermediate": _stage_intermediate,
    "init": _stage_init,
    "lbc": _stage_lbc,
    "contract": _stage_contract,
    "forecast": _stage_forecast,
    "products": _stage_products,
}


def _start_receipt(value) -> dict[str, Any]:
    """What the start was: the member (number and published tag), the start lead, the condensate and the engine."""
    member, tag = value.get("member"), None
    if member is not None:
        try:
            from .member_spec import member_tag
            _, row = resolve_regional_source(value["source"]["id"])
            tag = member_tag(row, int(member))
        except Exception:  # noqa: BLE001 - the tag is a label; the number is the record
            tag = None
    try:
        import woof
        engine = str(getattr(woof, "__version__", None))
    except ImportError:
        engine = None
    return {"member": member, "member_tag": tag, "lead_hours": int(value.get("lead_hours") or 0),
            "condensate": value.get("start_condensate", "source"), "engine_version": engine}


def run_regional(args: argparse.Namespace) -> int:
    from .run_status import StatusWriter, utc_now

    from .regional_ensemble import ensemble_requested, run_regional_ensemble
    # P3 or ISHMAEL with convection on a woof that cannot number convective ice, for the region, its parent
    # route and its ensembles alike: refused before any download (woof.hex.convective_ice).
    from .convective_ice import require_forecast_args
    # With the suite the region takes (_physics_default_flags): a scheme that suite cannot run is refused here too.
    require_forecast_args(_physics_default_flags(args),
                          nominal_dx_m=getattr(args, "fine_dx_m", None), limited_area=True)
    if ensemble_requested(args):  # --members SPEC [--lagged ...]: the regional ensemble (woof.hex.regional_ensemble)
        if str(getattr(args, "cycle", "") or "").lower() == "latest":
            # One cycle for every member, found before the first is planned.
            row, _ = load_row(args.row, args.table)
            name = args.source or row["init_source"]
            _, source = resolve_regional_source(name)
            if (not args.source and args.point is not None and row.get("init_source_elsewhere")
                    and source_reach_refusal(source, parse_point(args.point), float(args.radius_km or 0.0) + 100.0)):
                _, source = resolve_regional_source(row["init_source_elsewhere"])
            source = _ruc_soil_row(args, resolve_regional_source(name)[0], source)
            newest_cycle(args, source, args.hours if args.hours is not None else row["hours"])
        return run_regional_ensemble(args)
    if args.stage in ENSEMBLE_STAGES:
        raise RegionalRefusal(f"--stage {args.stage} is a stage of a regional ensemble; it runs only with --members")
    given = [flag for flag, dest in (("--cards", "cards"), ("--lattice", "lattice"))
             if getattr(args, dest, None) is not None]
    if given:
        raise RegionalRefusal(f"{', '.join(given)} belongs to a member roster (--roster ROSTER.json); one region's cards "
                              "are named with --samehost-devices")
    value = plan(args)
    from .global_door import named_forecast_suite
    from .init_sources import require_icon_ruc_engine
    require_icon_ruc_engine(value["source"]["id"], named_forecast_suite(value.get("forecast_args") or ()))
    value.update(_regional_stream_plan(args, value))      # STREAMED BOUNDARY TIMES
    from .recentre import check_arguments as check_recentre
    check_recentre(args, start_time=value["start_time"])
    from .physics_default import say
    say("regional", getattr(args, "forecast_arg", None), value["fine_dx_m"])
    if args.stage == "plan":
        print(plan_line(value), file=sys.stderr, flush=True)
        print(json.dumps(as_it_runs(value), indent=2))
        return 0
    order = PARENT_STAGES if value.get("parent") else STAGES
    if args.stage in ON_REQUEST_STAGES:
        stages = [args.stage]
    else:
        stages = [name for name in order if args.stage in ("all", name) and name not in args.skip
                  and not (name == "products" and args.no_products)]
    root = Path(value["paths"]["work"])
    root.mkdir(parents=True, exist_ok=True)
    refuse_another_run(root, value, edge_cycle_named=bool(getattr(args, "boundary_cycle", None)))
    (root / "regional-plan.json").write_text(json.dumps(as_it_runs(value), indent=2) + "\n", encoding="utf-8")
    status = StatusWriter(root, "regional", stages=tuple(stages), row=run_row_label(value))
    if status.log_path is not None:
        print(f"log: {status.log_path}", flush=True)
    started = time.monotonic()
    receipt: dict[str, Any] = {"schema": RECEIPT_SCHEMA, "plan": str(root / "regional-plan.json"),
                               "row": value["row"]["id"], "source": value["source"]["id"],
                               "point_deg": value["point_deg"], "cycle": value["cycle"],
                               "boundary_source": value["boundary_source"]["id"],
                               "boundary_cycle": value["boundary_cycle"],
                               "boundary_lead_hours": value["boundary_lead_hours"],
                               **({"boundary_member": value["boundary_member"]}
                                  if "boundary_member" in value else {}),
                               **_start_receipt(value),
                               "parallelism": {"workers": args.workers,
                                               "met_series": len(_met_series(value)),
                                               "rayon_threads": os.environ.get("RAYON_NUM_THREADS", "engine default")},
                               "started_utc": utc_now(), "outcome": "running", "mesh": None,
                               "products": None, "stages": {}}

    def write_receipt():
        temporary = root / "regional-receipt.json.tmp"
        temporary.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        temporary.replace(root / "regional-receipt.json")

    # A staged run (one stage per invocation, e.g. --stage mesh ... then --stage forecast, then --stage products)
    # keeps every stage's record: the earlier receipt of the same plan (row, source, cycle, point) is carried, and
    # each invocation is listed.  Before 0.7.6 every invocation replaced the file, so a staged run's receipt held its
    # last stage only, with mesh null.
    carried = _same_plan_receipt(root / "regional-receipt.json", receipt)
    invocations = []
    if carried is not None:
        receipt["stages"] = dict(carried.get("stages") or {})
        for key in ("mesh", "first_guess", "boundary_first_guess", "products"):
            if carried.get(key) is not None:
                receipt[key] = carried[key]
        invocations = list(carried.get("invocations") or [
            {key: carried.get(key) for key in ("started_utc", "finished_utc", "seconds", "outcome")}
            | {"stages": list(carried.get("stages") or {})}])
    invocation = {"started_utc": receipt["started_utc"], "stages": list(stages), "outcome": "running"}
    receipt["invocations"] = [*invocations, invocation]
    write_receipt()
    # The forecast door finds the cull's registered row through
    # $WOOF_HEX_MESH_ROWS and a fresh cull's contract deck through
    # $WOOF_HEX_REGIONAL_CONTRACT_DIR; both are this run's own files.
    rows_file = Path(value["paths"]["mesh"]) / "mesh-rows.json"
    from . import start_corrections
    from .global_door import forecast_arg_physics
    env = {
        "WOOF_HEX_MESH_ROWS": os.pathsep.join(filter(None, [str(rows_file),
                                                             os.environ.get("WOOF_HEX_MESH_ROWS")])),
        "WOOF_HEX_REGIONAL_CONTRACT_DIR": os.pathsep.join(filter(None, [
            value["paths"]["contract"], os.environ.get("WOOF_HEX_REGIONAL_CONTRACT_DIR")])),
        **start_corrections.environment(forecast_arg_physics(value.get("forecast_args")).get("mode")),
    }
    saved = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    # A stop (Ctrl-C, or SIGTERM from the host) unwinds through the finally below, so the streamed times' decode beside
    # the forecast, which runs in its own session, ends with the door instead of outliving it.
    from . import run_screen, run_stop
    stops = run_stop.take(status, command="regional", work=root)
    screen = run_screen.show(status, command="regional", work=root, hours=value.get("hours"),
                             forecast=Path(value["paths"]["forecast"]), maps=Path(value["paths"]["forecast"]) / "products")
    try:
        if "forecast" in stages and "products" in stages:
            from .drawing_programs import launch_check
            receipt["drawing_programs"] = launch_check()
        if "forecast" in stages and value.get("predicted_cells"):
            early = region_cards(args, value, value["predicted_cells"])
            refusal = None if early is None else early_card_refusal(early, lambda: region_that_fits(value, early),
                                                                    switch=_forecast_flag(value, "--host-memory"))
            if refusal is not None:
                raise RegionalRefusal(refusal)
            # This computer's own memory (woof.hex.host_need), before the mesh and any download too.
            from . import host_need
            named = getattr(args, "samehost_devices", None) or (early or {}).get("devices") or "0"
            host = host_need.check(value["predicted_cells"], route=_physics_route(value),
                                   ranks=len(str(named).split(",")), levels=_forecast_levels(value))
            receipt["host_memory"] = {key: host[key] for key in ("need_mib", "available_mib")}
            if host.get("refusal"):
                raise RegionalRefusal(host["refusal"] + " Nothing was built or downloaded.")
            if host.get("note"):
                host_need.say(host["note"])
        if "mesh" in stages and not list(Path(value["paths"]["mesh"]).glob("*.point-generate.json")):
            # A machine with no geography fetches it here, before the mesh and the source's first file.
            from .door_geography import stage_door_geography
            fetched = stage_door_geography(getattr(args, "geog", None), say=status.note)
            if fetched:
                receipt["geography_fetched"] = fetched
        for name in stages:
            stage_started = time.monotonic()
            status.stage(name)
            timing = receipt["stages"][name] = {"started_utc": utc_now(), "outcome": "running"}
            write_receipt()
            look = _first_look(args, value) if name == "forecast" and "products" in stages else None
            if look is not None:
                look.start()
            try:
                try:
                    result = _RUNNERS[name](args, value, status)
                except MpasPortError as error:
                    if name != "products" or "forecast" not in stages:
                        raise
                    result = {"returncode": 2, "refused": str(error)}
                if name == "products" and result["returncode"] != 0 and "forecast" in stages:
                    # The forecast is whole on disk: the run is a success that names what was not drawn.
                    from .drawing_programs import finished_without
                    undrawn = finished_without(value["paths"]["forecast"], result["returncode"],
                                               why=result.get("refused"))
                    result = {**result, "returncode": 0, "products_returncode": result["returncode"],
                              "products_missing": undrawn["products_missing"]}
                    receipt["products_missing"] = undrawn["products_missing"]
                timing.update(result)
                if name == "intermediate" and not value.get("parent") and result["returncode"] == 0:
                    receipt["first_guess"] = _first_guess(value)
                    receipt["boundary_first_guess"] = _first_guess(value, boundary=True)
                timing["outcome"] = "done" if result["returncode"] == 0 and "products_missing" not in result else "failed"
            except BaseException as error:
                timing.update(outcome="failed", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                if look is not None:
                    timing["first_look"] = look.finish()
                    value["_live_receipt"] = str(look.receipt()) if look.receipt() is not None else None
                if name == "forecast" and value.get("boundary_stream"):
                    timing["boundary_stream"] = _end_regional_stream(
                        value, timing.get("outcome") == "done")
                timing.update(seconds=round(time.monotonic() - stage_started, 2), finished_utc=utc_now())
                write_receipt()
            if name == "mesh" and result["returncode"] == 0:
                receipt["mesh"] = _generated(value)["cull"]
            if name == "products":
                receipt["products"] = result
            if result["returncode"] != 0:
                why = (_stream_stopped_forecast(value, timing.get("boundary_stream"))
                       if name == "forecast" and value.get("boundary_stream") else None)
                if why:
                    raise RegionalRefusal(why)     # refused as the stage that fetched the times refused before
                receipt.update(outcome="failed", returncode=int(result["returncode"]))
                from .forecast_stop import words as stopped_words
                unstable = stopped_words(value["paths"]["forecast"]) if name == "forecast" else None
                if unstable:
                    receipt["failed"] = unstable
                status.failed(unstable or f"the {name} stage exited {result['returncode']}")
                return int(result["returncode"])
            if name == "forecast":
                # The forecast is the last GPU stage (the products are CPU work in Rust binaries): a card queue
                # gets its card back now instead of after them (woof.hex.card_lease).
                from .card_lease import gpu_work_done
                timing["card_given_back"] = gpu_work_done()
        receipt.update(outcome="done", returncode=0)
        from .drawing_programs import sentence
        status.done(f"{run_row_label(value)} {value['cycle']} at {value['point_deg']}: {', '.join(stages)}"
                    + (f"; {sentence(receipt['products_missing'])}" if receipt.get("products_missing") else ""))
        return 0
    except MpasPortError as error:
        status.refused(str(error))
        receipt.update(outcome="refused", returncode=2)
        receipt["refused"] = str(error)
        raise
    except Exception as error:
        status.failed(f"{type(error).__name__}: {error}")
        receipt.update(outcome="failed", returncode=1)
        receipt["failed"] = f"{type(error).__name__}: {error}"
        raise
    except BaseException as error:
        receipt.update(outcome="interrupted", error=f"{type(error).__name__}: {error}")
        if stops.record(error):
            receipt.update(outcome="stopped", stopped=status.reason)
            receipt.pop("error", None)
        raise
    finally:
        # A door that stopped before its intermediate stage stops the download it started beside the mesh.
        for met in {value["paths"].get("met"), value["paths"].get("lbc_met")}:
            leftover = _PREFETCHES.pop(str(met), None)
            if leftover is not None:
                leftover.cancel()
            publisher = _LEADS.pop(str(met), None)
            if publisher is not None:
                publisher.stop()
        screen.close()
        stops.release()
        for key, previous in saved.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        receipt.update(seconds=round(time.monotonic() - started, 2), finished_utc=utc_now())
        invocation.update(outcome=receipt["outcome"], seconds=receipt["seconds"], finished_utc=receipt["finished_utc"])
        write_receipt()


def _same_plan_receipt(path: Path, receipt: dict[str, Any]) -> dict[str, Any] | None:
    """The receipt an earlier invocation of the same plan left in this work folder, or None."""
    try:
        earlier = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(earlier, dict) or not isinstance(earlier.get("stages"), dict):
        return None
    keys = ("schema", "row", "source", "cycle", "point_deg", "boundary_source", "boundary_cycle")
    return earlier if all(earlier.get(key) == receipt.get(key) for key in keys) else None


def add_regional_parser(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "regional",
        help="one command: limited-area hex at a point from a regional source "
             "(mesh, intermediate, init, boundaries, forecast, products; the contract deck runs only with --stage contract)",
        description=__doc__.split("\n\n")[0],
    )
    from woof.output_formats import add_arguments
    add_arguments(parser)
    from .wave_options import add_arguments as add_wave_arguments
    add_wave_arguments(parser)
    parser.add_argument("--point", default=None, metavar="LAT,LON",
                        help="centre of a circular fine core (or draw one: --shape, --ellipse)")
    parser.add_argument("--shape", type=Path, default=None, metavar="FILE",
                        help="a drawn fine core: a Shape row JSON (polygon with [lat, lon] "
                             "vertices, lat_lon_box or cap) or GeoJSON; the outline is grown by "
                             "one ramp so the whole drawn area gets the fine spacing")
    parser.add_argument("--ellipse", default=None,
                        metavar="LAT,LON,SEMI_MAJOR_KM,SEMI_MINOR_KM[,AZIMUTH_DEG]",
                        help="a drawn elliptical fine core (azimuth of the major axis from north)")
    parser.add_argument("--cycle", default=None, metavar="YYYY-MM-DDTHH",
                        help="the source cycle (UTC), or latest: the newest one the source has posted for a run of this "
                             "length; not given when the region is cut from a kept hex run (--parent-*)")
    from .global_cycle import add_cycle_arguments
    add_cycle_arguments(parser)
    parser.add_argument("--work-dir", type=Path, required=True, metavar="DIR")
    parser.add_argument("--row", default=None,
                        help="limited-area row of data/countries.v1.json (default: the table's own default)")
    parser.add_argument("--table", type=Path, default=TABLE, help="alternative row table (tests)")
    parser.add_argument("--source", default=None,
                        help="init-source row: a limited-area row, or a global row such as gfs, which drives the "
                             "region from its own later leads (default: hrrr where its grid holds the whole region, "
                             "gfs elsewhere); "
                             "`woof hex sources` lists them")
    parser.add_argument("--source-parameters", help="table-declared KEY=VALUE selectors")
    from woof.storm_merge import add_arguments
    add_arguments(parser)
    parser.add_argument("--lead-hours", type=int, default=0, metavar="L",
                        help="start from the source cycle's forecast at lead L: its fields at cycle + L are the "
                             "start state, valid at cycle + L, and its later leads drive the boundary (table "
                             "sources, and rrfs-ens, rrfs and hrrr through their own doors: a time-lagged start; "
                             "default 0, the analysis)")
    parser.add_argument("--member", default=None, metavar="TOKEN",
                        help="the member of an ensemble source: rrfs-ens m001..m005 (m003, 3 and 003 are the same "
                             "member; NOAA publishes no control), gefs 0 (the control) to 30; the start and every "
                             "boundary hour read it. Required for an ensemble row")
    parser.add_argument("--outside-member", default=None, metavar="TOKEN",
                        help="with a blended --source whose two halves are both ensembles (refs-gefs): the outside row's "
                             "member; --member names the inside row's")
    from .packaged_intermediate import CONDENSATE_CHOICES
    parser.add_argument("--start-condensate", choices=CONDENSATE_CHOICES, default="auto",
                        help="auto (default): a REFS member, which publishes no cloud and no precipitation, takes them "
                             "from the deterministic RRFS of the same cycle and lead (its clouds, on the member's "
                             "winds), and is built as published, with one line saying so, when they cannot be used; "
                             "every other source keeps its own. source: as published (a REFS member starts dry). "
                             "companion: as auto, and refused when the companion's cannot be used")
    parser.add_argument("--source-cache", type=Path, default=None, metavar="DIR",
                        help="a fetch cache shared between runs of one cycle: a REFS member's deterministic companion "
                             "objects are fetched once per cycle and lead and linked into each member's grib folder")
    parser.add_argument("--earth2-input", type=Path, default=None, metavar="DIR",
                        help="for a generated --source (earth2-*, e.g. earth2-weathernext2): a sealed forecast folder "
                             "(`woof fetch --source earth2-<model>`, holding the member and the run's hours) the start "
                             "and every boundary hour read, with no inference. Without it the region makes one forecast "
                             "through its last boundary hour and every hour reads that one")
    parser.add_argument("--boundary-source", help="source for lateral boundaries (the start row's default)")
    parser.add_argument("--boundary-member", default=None, metavar="TOKEN",
                        help="experimental: the boundary source's member when it differs from the start's (a REFS "
                             "start with GEFS, IFS ENS or AIFS ENS edges: --boundary-source gefs --boundary-member 3; "
                             "or another REFS member: --boundary-member m001). Default: the start's member")
    parser.add_argument("--boundary-cycle", metavar="YYYY-MM-DDTHH",
                        help="boundary source cycle, possibly earlier than the start cycle; for a named blend (hrrr-gfs) "
                             "also the run its outside half starts from")
    parser.add_argument("--boundary-interval-hours", type=int, default=None, metavar="H",
                        help="boundary step of a table source (gfs, ifs, gefs ...). Default: the finest step the "
                             "source posts over the run (GFS 1 h to 120 h, IFS and GEFS 3 h); a coarser H reads "
                             "fewer leads")
    parser.add_argument("--hours", type=float, default=None, help="forecast length (default: the row's)")
    parser.add_argument("--history-every-minutes", type=int, default=None)
    parser.add_argument("--mesh-spec", type=Path, default=None, metavar="ROW.json",
                        help="a mesh row (gpuwm-hex.mesh-ask/v1) with a region domain: zones of any shape and "
                             "spacing, nesting, grading, background, rim distance and rim spacing; instead of "
                             "--point/--shape/--ellipse, --fine-dx-m, --radius-km and --background-km. "
                             "`woof hex mesh-plan --spec ROW.json --plan-only` prices it first")
    from . import mesh_ask as _mesh_ask

    _mesh_ask.add_generator_arguments(parser)
    parser.add_argument("--mesh-exe", type=Path, default=None, metavar="FILE",
                        help="another build of rw_mpas_mesh for the mesh stage (default: the one this install "
                             "resolves, WOOF_HEX_RW_MPAS_MESH first); passed to mesh-plan as given")
    parser.add_argument("--fine-dx-m", type=float, default=None, help="fine spacing (default: the row's)")
    parser.add_argument("--radius-km", type=float, default=None, help="fine core radius (default: the row's)")
    parser.add_argument("--background-km", type=float, default=None,
                        help="the halving ladder's coarsest spacing; --fine-dx-m must be a rung of it "
                             "(background / 2^k). Default: the row's, else the mesh door's 120 km")
    parser.add_argument("--card", default=None,
                        help="a measured card key, so the mesh plan prices the cull on it")
    parser.add_argument("--vertical-spec", type=Path, default=None,
                        help="the vertical grid: a file, or a packaged grid's name (l127-v3: 127 levels to 66.3 km with "
                             "its upper damping, from gfs; l127-v2: 127 levels to 45 km; l59-v1, experimental: 59 levels to "
                             "30 km with HRRRv5's 18 m lowest layer; default: the row's 55 levels to 30 km (tc55-v1), "
                             "or a parent run's own grid)")
    parser.add_argument("--grib-dir", type=Path, default=None,
                        help="already-fetched source files (default: <work-dir>/grib; missing hours are fetched)")
    parser.add_argument("--geog", type=Path, default=None, help="WPS_GEOG root for the static")
    parser.add_argument("--deep-soil-temperature", choices=("era5", "islscp-i"), default=None,
                        help="a producer suite (hrrrv5): the deep-soil temperature its static is built with "
                             "(default era5; islscp-i is NOAA's soiltemp_1deg, licence unclear)")
    from .mpasphys.rrfs.cold_start_rrfs import add_boundary_recipe_argument
    add_boundary_recipe_argument(parser)
    add_samehost_arguments(parser)
    parser.add_argument("--workers", type=int, default=4, help="intermediate decoder workers")
    parser.add_argument("--boundary-stream", choices=("on", "off"), default=None,
                        help="on (default; $WOOF_HEX_BOUNDARY_STREAM): a table-road region on a suite with no producer "
                             "of its own, and a packaged source (RRFS, a REFS member) on any suite, starts its forecast "
                             "once its first two boundary times are written and writes the rest while it runs; off "
                             "waits for every boundary time, as before")
    parser.add_argument("--gpuwm-checkout", type=Path, default=None,
                        help="woof tree whose seam files the forecast runs (default: the installed engine)")
    parser.add_argument("--no-products", action="store_true", help="end at the history frames")
    from .products_door import add_label_arguments

    add_label_arguments(parser)
    parser.add_argument("--stage", choices=("plan", "all", *dict.fromkeys((*STAGES, *PARENT_STAGES, *ON_REQUEST_STAGES, *ENSEMBLE_STAGES))), default="all",
                        help="run all stages (default), one named stage, or print the plan")
    parent = parser.add_argument_group(
        "from a kept hex run", "cut the region from a hex forecast kept as a start, instead of a limited-area source")
    parent.add_argument("--parent-grid", type=Path, default=None, metavar="FILE", help="the parent's grid")
    parent.add_argument("--parent-static", type=Path, default=None, metavar="FILE", help="the parent's static")
    parent.add_argument("--parent-init", type=Path, default=None, metavar="FILE",
                        help="the parent's init (its geometry, vertical grid and reference state)")
    parent.add_argument("--parent-history-dir", type=Path, default=None, metavar="DIR",
                        help="the parent's native history frames (*history.YYYY-MM-DD_HH.MM.SS.nc)")
    parent.add_argument("--parent-start", default=None, metavar="YYYY-MM-DDTHH[:MM]",
                        help="the parent frame the region starts from")
    parent.add_argument("--lbc-jobs", type=int, default=None, metavar="N", help="boundary frames remapped at once")
    from .forecast_flags import add_forecast_arg
    add_forecast_arg(parser)
    parser.add_argument("--skip", action="append", default=[], choices=tuple(dict.fromkeys((*STAGES, *PARENT_STAGES, *ON_REQUEST_STAGES, *ENSEMBLE_STAGES))), metavar="STAGE",
                        help="leave a stage out; repeat to leave out several")
    from .global_ensemble import add_ensemble_arguments
    add_ensemble_arguments(parser)  # --members SPEC, --lagged, ...: the global door's words, a regional ensemble here
    parser.add_argument("--member-physics", default=None, metavar="SUITE[,SUITE...]",
                        help="with --members: the members' physics suites, dealt in turn (hrrrv5,convection_permitting: "
                             "every other member); MEMBER=SUITE gives one member its own. Members of one suite share a "
                             "card; the mesh is shared by all")
    roster = parser.add_argument_group("member roster (experimental, opt-in)")
    roster.add_argument("--roster", type=Path, default=None, metavar="ROSTER.json",
                        help="EXPERIMENTAL, off by default: a gpuwm.roster.v1 member roster whose hex.mesh is \"region\"; "
                             "its rows whose engine is hex run as the members of one region (each row's start, boundary "
                             "run and stochastic physics; the roster names the place, radius, suite, cycle and length). "
                             "Each member's hours go to RUN/members/<id>/pool (gpuwm.member-pool.v1) and "
                             "RUN/members/<id>/columns while it runs; --no-products draws no map of its own. "
                             "docs/regional-roster.md")
    roster.add_argument("--cards", type=int, default=None, metavar="N",
                        help="with --roster: the cards the members run on, 0 to N-1, one member a card while there are "
                             "cards enough")
    roster.add_argument("--lattice", type=Path, default=None, metavar="EXPERIMENT.toml",
                        help="with --roster: the experiment `woof domain` wrote for the roster's regional members, whose "
                             "grid every pooled hour is put on (default: the roster's own regional.domain)")
    roster.add_argument("--shared-edges", action="store_true", default=False, help=argparse.SUPPRESS)
    from .recentre import add_recentre_arguments
    add_recentre_arguments(parser)  # --recenter-on A: an ensemble recentred on a supplied analysis (woof.hex.recentre)
    parser.set_defaults(handler=run_regional)


__all__ = ["ON_REQUEST_STAGES", "PARENT_STAGES", "STAGES", "RegionalRefusal", "add_regional_parser", "load_row", "parent_frames", "plan",
           "regional_class_key", "run_regional"]


if __name__ == "__main__" and sys.argv[1:2] == ["--prefetch-source"]:
    raise SystemExit(_prefetch_source(sys.argv[2:]))
if __name__ == "__main__" and sys.argv[1:2] == ["--decode-table-source"]:
    raise SystemExit(_decode_table_source(sys.argv[2:]))

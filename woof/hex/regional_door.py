"""``woof hex regional`` -- a limited-area hex forecast at a point, in one command.

WHY THIS DOOR EXISTS.  A fine hex core at an arbitrary point, initialised and
driven at its boundary by a limited-area source, was five commands a user had
to chain by hand (``mesh-plan --point --generate``, ``intermediate``,
``init``, ``lbc``, then ``forecast --lbc-dir`` with ``$WOOF_HEX_MESH_ROWS``
set by hand), plus the contract deck on the cull's own rings that the regional
opener requires.  Every one of those steps existed; nothing joined them, so a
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
5. ``contract``     -- the regional contract deck on THIS cull's rings, the
                       per-geometry admission the forecast opener requires;
6. ``forecast``     -- the forecast door with ``--lbc-dir``, its runtime rows
                       and contract ledger set here;
7. ``products``     -- the products door, completed before this command exits.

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
5. ``contract``, ``forecast``, ``products`` -- as above.

The boundary interval is the parent's history interval.  Nothing here names a
case: the parent is whatever hex run wrote those files.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import MpasPortError

DATA = Path(__file__).with_name("data")
TABLE = DATA / "countries.v1.json"
ROWS_KEY = "limited_area"
DEFAULT_KEY = "limited_area_default"
STAGES = ("mesh", "intermediate", "init", "lbc", "contract", "forecast", "products")
#: The stages of a region cut from a kept hex run (``--parent-*``): the parent's state replaces the source's files.
PARENT_STAGES = ("mesh", "analysis", "init", "lbc", "contract", "forecast", "products")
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


def boundary_span(hours: int, step: "int | None") -> int:
    """Hours from the start to a region's last boundary time: the run's length rounded up to its boundary step (the
    first boundary time at or past the end); the length itself when there is no step (an intermediate door's hourly
    series, or a region cut from a kept run)."""
    import math

    return int(math.ceil(int(hours) / int(step)) * int(step)) if step else int(hours)


def _stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d_%H:%M:%S")


def boundary_plan(source, cycle, lead, hours, *, name=None, boundary_cycle=None, requested=None, source_table=None):
    """Resolve boundary clocks before work starts. An older cycle must reach every endpoint."""
    from .init_sources import admit_cycle

    allowed = source.get("boundaries") or {}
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
                + "; choose a newer boundary cycle, a shorter run or a boundary source that reaches it")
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


def member_rows(source, cycle, boundary, issued, member):
    """The rows of a region's series that read ``--member`` (the start row and the boundary row, when they declare
    members), checked before the mesh: a missing member, one outside the row's members, or a member given to rows
    that declare none, is refused in the init door's own words.

    THE BREAKAGE THIS PREVENTS (2026-11-13, every GEFS region on the regional door): the door took no --member, so
    after the mesh was built each table hour's init-source refused "source 'gefs' is an ensemble; pass --member".
    """
    from .init_sources import Cycle, InitSourceRefusal, template_context

    rows = []
    for row, when in ((source, cycle), (boundary, issued)):
        if row.get("members") is None or row["id"] in rows:
            continue
        try:
            template_context(Cycle.parse(when.strftime("%Y-%m-%dT%H")), row, member)
        except InitSourceRefusal as error:
            raise RegionalRefusal(str(error)) from None
        rows.append(row["id"])
    if member is not None and not rows:
        raise RegionalRefusal(f"--member {member}: {source['id']}"
                              + (f" and {boundary['id']}" if boundary["id"] != source["id"] else "")
                              + " declare no members, so the member would be ignored")
    return rows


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


def _parent(args: argparse.Namespace, hours: int) -> dict[str, Any] | None:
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
    window = [path for moment, path in frames if start < moment <= stop]
    if not at:
        raise RegionalRefusal(
            f"the parent has no history frame at {start:%Y-%m-%d %H:%M}; the region starts from the parent's state "
            f"at one of its frames ({', '.join(f'{m:%Y-%m-%d %H:%M}' for m, _ in frames[:6]) or 'none found'})")
    if not window or max(m for m, _ in frames) < stop:
        last = max((m for m, _ in frames), default=start)
        raise RegionalRefusal(
            f"the parent's frames end at {last:%Y-%m-%d %H:%M}, before this {hours} h region would "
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


def plan(args: argparse.Namespace) -> dict[str, Any]:
    from . import mesh_shape
    from .mesh_point import drawn_shape, parse_point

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
    parent = _parent(args, int(probe_hours)) if float(probe_hours) == int(probe_hours) else None
    if parent is not None:
        # A region cut from a kept hex run: no limited-area source; its start is the parent's frame.
        table = {"run_switches": {}}
        source = {"id": "hex-parent", "display_name": "kept hex run",
                  "intermediate": {"row": None}, "first_guess": None}
        cycle = datetime.strptime(parent["start"], "%Y-%m-%dT%H:%M")
        blend = None
    else:
        blend = None
        if not getattr(args, "cycle", None):
            raise RegionalRefusal(
                "--cycle was not given: the source cycle is what the init's valid time and every boundary time "
                "are counted from (or cut the region from a kept hex run with --parent-*)")
        source_name = args.source or row["init_source"]
        table, source = resolve_regional_source(source_name)
        if source.get("blend"):
            # A blend row (HRRR inside its grid over GFS) has no first guess or boundary cadence of its own: the region
            # runs its outside row for the start, the met and the boundaries, then blends the inside source over that
            # start at the init stage (blend_start, the global door's route). THE BREAKAGE THIS PREVENTS: --source
            # hrrr-gfs stopped the plan with KeyError 'first_guess' (18 Nov 2026), so no region could start from
            # the analysis the forecast work starts from.
            blend = source["id"]
            table, source = resolve_regional_source(source["blend"]["outside"])
        cycle = _cycle(args.cycle)
        from .init_sources import admit_cycle

        # Refused before the mesh and any download: a cycle the source never posted or posted without what
        # the init needs (the row's cycles block).
        admit_cycle(source, cycle)
    lead = int(getattr(args, "lead_hours", None) or 0)
    if lead and parent is not None:
        raise RegionalRefusal("--lead-hours applies to a source cycle; a region cut from a kept hex run starts at "
                              "--parent-start")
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
    if float(hours) != int(hours) or int(hours) < 1:
        raise RegionalRefusal(
            f"--hours {hours} is not a whole number of hours of at least 1; the boundary "
            "series is one file per source hour, and a run ending between two of them "
            "would have no boundary file for its last stretch")
    hours = int(hours)
    requested = getattr(args, "boundary_interval_hours", None)
    member = getattr(args, "member", None)
    if parent is None:
        if lead < 0:
            raise RegionalRefusal(f"--lead-hours {lead} is negative; choose a posted start lead")
        boundary, issued, boundary_lead, interval = boundary_plan(
            source, cycle, lead, hours, name=getattr(args, "boundary_source", None),
            boundary_cycle=getattr(args, "boundary_cycle", None), requested=requested)
        split = source["id"] != boundary["id"] or cycle != issued
        members = member_rows(source, cycle, boundary, issued, member)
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
            raise RegionalRefusal(f"--lead-hours needs a source that writes forecast leads through its table row; "
                                  f"{source['id']!r} reaches the region through its own intermediate door")
    else:
        if getattr(args, "boundary_source", None) or getattr(args, "boundary_cycle", None) or requested is not None:
            raise RegionalRefusal("a region cut from a kept hex run takes its boundaries from every parent frame")
        if member is not None:
            raise RegionalRefusal(f"--member {member} names a member of an ensemble source; a region cut from a "
                                  "kept hex run starts from that run")
        members = []
        boundary, issued, boundary_lead, interval, split = source, cycle, lead, None, False
    # Before mesh generation or prefetch: case 7 cannot extrapolate beyond a finite source map.
    if parent is None:
        from .packaged_intermediate import coverage_refusal
        from .mesh_point import (DEFAULT_BACKGROUND_KM, DEFAULT_CULL_PAD_SCALE, ladder_spec,
                                 predicted_cull_cells)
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
        from .hrrr_intermediate import SOURCE_ROWS as _PROJECTED, cap_coverage_refusal
        for candidate in (source, boundary):
            refusal = coverage_refusal(candidate, point, reach, margin_km=30)
            projected = (candidate.get("intermediate") or {}).get("row")
            if not refusal and candidate.get("coverage_window") is None and projected in _PROJECTED:
                # A projected source (HRRR) declares no coverage window; its native grid is the window.
                refusal = cap_coverage_refusal(_PROJECTED[projected], point, reach)
            if refusal:
                raise RegionalRefusal(refusal)
    start = cycle + timedelta(hours=lead)
    stop = start + timedelta(hours=hours)
    vertical = Path(args.vertical_spec) if args.vertical_spec else (data_dir / row["vertical_spec"])
    root = Path(args.work_dir).expanduser().absolute()
    first_guess = source["first_guess"]
    switches = table["run_switches"]
    from .global_door import forecast_arg_physics
    physics_flags = _physics_default_flags(args, source=source["id"], cold=parent is None)
    from .mpasphys.forecast_v842 import forecast_args_slot_refusal
    slot_refusal = forecast_args_slot_refusal(physics_flags)
    if slot_refusal is not None:
        # The forecast door's own refusal, read before the mesh and any download (forecast_args_slot_refusal).
        raise RegionalRefusal(slot_refusal + " Nothing was built or downloaded.")
    if parent is None and getattr(args, "storm_merge", None):
        from .mapped_intermediate import storm_merge_tool_refusal
        tool_refusal = storm_merge_tool_refusal()
        if tool_refusal is not None:
            raise RegionalRefusal(tool_refusal)
    producer = _producer_suite({"forecast_args": physics_flags})
    if args.vertical_spec and producer:
        # THE BREAKAGE THIS PREVENTS (13 Nov 2026): a producer suite builds its start with
        # its producer's own vertical grid (L60 for hrrrv5) and never reads the file, so a region asked for other
        # levels ran on L60 and said nothing.
        raise RegionalRefusal(
            f"--vertical-spec {args.vertical_spec} cannot apply to the {producer} suite: its start is built by "
            f"{producer}'s own producer on that producer's vertical grid (L60 for hrrrv5), which would ignore the "
            "file. Leave --vertical-spec out to run on that grid, or choose a suite that builds its start from the "
            "row's vertical grid.")
    if args.vertical_spec:
        from .vertical_spec import VerticalSpec
        # THE BREAKAGE THIS PREVENTS (hex 0.7.0, 28 Nov 2026): the regional forecast never adds a declaration's
        # forecast controls (a v3 sponge, a v2 runtime block), so a region given one ran without its upper damping
        # (and the v2 radiation) and said nothing.  The global and s2s doors carry them.
        carried = VerticalSpec.from_file(vertical).forecast_arguments()
        if carried:
            raise RegionalRefusal(
                f"--vertical-spec {args.vertical_spec} declares forecast controls ({' '.join(carried)}) that the "
                "regional forecast does not carry; give a declaration without a sponge or runtime block (vertical-spec"
                "/v1), or run it through `woof hex global`.")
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
        "lead_hours": lead,
        # The ensemble member every series of a row in member_rows reads (init-source --member), else None.
        "member": member if members else None,
        "member_rows": members,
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
        # The halving ladder the region's mesh is built on: given, the row's, or the generator's default (120 km).
        # Any spacing is a rung of some ladder, so the caller (WOOF) names the one that holds its spacing instead of
        # being limited to the 120 km ladder's 937.5 m / 1.875 km / 3.75 km.
        "background_km": (float(args.background_km) if getattr(args, "background_km", None) is not None
                          else (float(row["background_km"]) if row.get("background_km") is not None else None)),
        "card": args.card,
        "cycle": args.cycle if parent is None else parent["start"],
        "parent": parent,
        # The hex default physics (MPAS suite by mesh, woof.hex.physics_default) is written into the region's
        # forecast flags here, so the init, step and species rules below see the suite the forecast runs.
        "forecast_args": physics_flags,
        "boundary_recipe": getattr(args, "boundary_recipe", None) or "default",
        "physics": forecast_arg_physics(physics_flags),
        "hours": hours,
        "history_every_minutes": int(args.history_every_minutes
                                     if args.history_every_minutes is not None
                                     else row["history_every_minutes"]),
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


# ---------------------------------------------------------------------------
# the stages
# ---------------------------------------------------------------------------
def _generated(value: Mapping[str, Any]) -> dict[str, Any]:
    receipts = sorted(Path(value["paths"]["mesh"]).glob("*.point-generate.json"))
    if len(receipts) != 1:
        raise RegionalRefusal(
            f"{value['paths']['mesh']} holds {len(receipts)} point-generate receipts; the "
            "later stages read the cull, its rows file and its vertical from exactly one")
    return json.loads(receipts[0].read_text(encoding="utf-8")) | {"_path": str(receipts[0])}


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
    start = dict(value, hours=0, boundary_interval_hours=1)
    boundary = dict(value, source=value["boundary_source"], cycle=value["boundary_cycle"],
                    lead_hours=value["boundary_lead_hours"], boundary_series=True)
    boundary["paths"] = dict(value["paths"], met=value["paths"]["lbc_met"],
                              grib=str(Path(value["paths"]["grib"]) / "boundaries"))
    return [start, boundary]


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
    """
    row = (value.get("source") or {}).get("intermediate_row")
    met = Path(value["paths"]["met"])
    if (value.get("parent") or getattr(args, "stage", "all") != "all"
            or "intermediate" in (getattr(args, "skip", None) or [])
            or (met / "intermediate-receipt.json").is_file() or str(met) in _PREFETCHES):
        return
    from . import card_fit

    from .hrrr_intermediate import SOURCE_ROWS
    if row not in SOURCE_ROWS:
        # Packaged mapped sources need the generated mesh for interpolation support.
        # Only a source without an intermediate row can decode beside mesh creation.
        if row is None:
            _start_table_decode(args, value, status)
        return
    span = boundary_span(int(value["hours"]), value.get("boundary_interval_hours"))
    hours = [str(hour) for hour in range(0, int(value["lead_hours"]) + span + 1)]
    argv = [sys.executable, "-m", "woof.hex.regional_door", "--prefetch-source", row, value["paths"]["grib"],
            value["cycle"], str(met), str(max(PREFETCH_STREAMS, int(getattr(args, "workers", 4) or 4))), *hours]
    _PREFETCHES[str(met)] = card_fit.start_stage(argv, name="source-prefetch",
                                                 directory=Path(value["paths"]["work"]) / "logs")
    status.note(f"{row} {value['cycle']} hours 0-{hours[-1]}: download started beside the mesh stage")


def _start_table_decode(args, value, status) -> None:
    """Start a table source's whole intermediates stage (GFS, IFS, ...) beside the mesh stage.

    THE BREAKAGE THIS PREVENTS (hrrrv5 regional region from GFS, build host, 2026-10-31): the stage table ran mesh 84 s,
    then intermediates 82 s, then init 81 s, then boundaries 40 s, although a table source's fetch and Vtable decode
    read no mesh at all (``init-source --stop-after decode`` is given the source, the cycle and the lead). The
    first map waited for the sum. The background stage writes the same files and the same receipt, so the stage only
    joins it; one that fails leaves no receipt and the stage runs as before, so its refusal is the one a user sees.
    """
    from . import card_fit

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
    leads = 1 + boundary_span(int(value["hours"]), step) // step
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

    row, grib, cycle, met, workers, *hours = argv
    from .packaged_intermediate import handles as has_packaged_intermediate, source_table_row
    if has_packaged_intermediate(row):
        declaration = source_table_row(row)
        command = [sys.executable, "-m", "woof.cli", "fetch", "--source", declaration["engine_source_id"],
                   "--cycle", cycle, "--hours", str(max(map(int, hours))), "--out", grib]
        profile = (declaration.get("intermediate") or {}).get("profile")
        if profile:
            command += ["--record-profile", profile]
        return subprocess.run(command).returncode
    request = SimpleNamespace(source=source_row(row), grib_dir=Path(grib), cycle=parse_cycle(cycle),
                              out_dir=Path(met), workers=int(workers))
    from concurrent.futures import ThreadPoolExecutor

    # Each hour has its own fetch root (<met>/fetch/fNN) and its own output lock, so the hours download at once.
    with ThreadPoolExecutor(max_workers=max(1, len(hours)), thread_name_prefix="source-hour") as pool:
        list(pool.map(lambda hour: _ensure_hour(request, int(hour), lambda text: print(text, flush=True)), hours))
    return 0


def _stage_mesh(args, value, status) -> dict[str, Any]:
    _start_source_prefetch(args, value, status)
    mesh_dir = Path(value["paths"]["mesh"])
    if list(mesh_dir.glob("*.point-generate.json")):
        status.note(f"mesh already generated in {mesh_dir}")
        return {"returncode": 0, "reused": True}
    lat, lon = value["point_deg"]
    if value.get("mesh_row"):
        # The row names its zones, spacing, grading, background and rim; nothing here restates them.
        argv = ["mesh-plan", "--spec", value["mesh_row"], "--generate", "--out-dir", str(mesh_dir),
                "--vertical-spec", value["paths"]["vertical_spec"], *value.get("mesh_generator_argv", ())]
        if value.get("mesh_exe"):
            argv += ["--mesh-exe", value["mesh_exe"]]
        if value["card"]:
            argv += ["--card", value["card"]]
        if args.geog is not None:
            argv += ["--geog", str(Path(args.geog).expanduser().absolute())]
        return {"returncode": _cli(argv, status)}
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
            "--vertical-spec", value["paths"]["vertical_spec"], *value.get("mesh_generator_argv", ())]
    if value.get("mesh_exe"):
        argv += ["--mesh-exe", value["mesh_exe"]]
    if value.get("background_km") is not None:
        argv += ["--background-km", repr(value["background_km"])]
    if value["card"]:
        argv += ["--card", value["card"]]
    if args.geog is not None:
        argv += ["--geog", str(Path(args.geog).expanduser().absolute())]
    return {"returncode": _cli(argv, status)}


def _stage_intermediate(args, value, status) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    series = _met_series(value)
    if len(series) == 1:
        return _stage_one_intermediate(args, value, status)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda item: _stage_one_intermediate(args, item, status), series))
    return {"returncode": next((r["returncode"] for r in results if r["returncode"]), 0),
            "start": results[0], "boundaries": results[1]}


def _stage_one_intermediate(args, value, status) -> dict[str, Any]:
    met = Path(value["paths"]["met"])
    prefetch = _join_source_prefetch(met, status)
    if (met / "intermediate-receipt.json").is_file():
        if prefetch is not None:
            return {"returncode": 0, "source_prefetch": prefetch}
        status.note(f"intermediates already written in {met}")
        return {"returncode": 0, "reused": True}
    if value["source"]["intermediate_row"] is None:
        return _stage_intermediate_from_table(args, value, status)
    generated = _generated(value)
    Path(value["paths"]["grib"]).mkdir(parents=True, exist_ok=True)
    # THE BREAKAGE THIS PREVENTS (0.6.2, 20 Nov 2026): a mesh row's region (3 km to 120 km, rim 300 km at
    # 12 km) cuts at 420 km and lays its seven boundary rings of 12 km cells outside that, to 505 km; the box
    # --from-plan draws is the cut radius plus a 30 km margin, so 553 of the cull's 18,320 cells lay outside the
    # HRRR intermediate and the init stage refused ("lie outside the first guess"). The box is drawn over every
    # cell of the cull itself (intermediate --grid), the remedy that refusal names; a plan with no cull grid
    # keeps --from-plan.
    cull_grid = (generated.get("cull") or {}).get("grid")
    box = ["--grid", str(cull_grid)] if cull_grid else ["--from-plan", generated["_path"]]
    argv = ["intermediate", "--source", value["source"]["intermediate_row"],
            *box, "--grib-dir", value["paths"]["grib"],
            "--cycle", value["cycle"], "--hours",
            f"0-{int(value['lead_hours']) + boundary_span(int(value['hours']), value.get('boundary_interval_hours'))}",
            "--out-dir", str(met),
            "--workers", str(args.workers)]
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
    # its receipt's --nfgsoillevels is what _first_guess hands the init.
    suite_argv = _init_suite_argv(value)
    if "--physics-suite" in suite_argv:
        argv += ["--physics-suite", suite_argv[suite_argv.index("--physics-suite") + 1]]
    started = time.monotonic()
    result = {"returncode": _cli(argv, status), "seconds": round(time.monotonic() - started, 3)}
    if prefetch is not None:
        result["source_prefetch"] = prefetch
    return result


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
    leads = list(range(first, first + boundary_span(int(value["hours"]), step) + 1, step))
    # Each boundary time's (cycle, lead), as lbc_producer.endpoint_clock gives the country door's endpoints: a lead of
    # the one cycle for a forecast row, the analysis at that valid time (lead 0) for an analysis series (ERA5).
    from .lbc_producer import endpoint_clock
    _, row = resolve_regional_source(value["source"]["id"])
    cycle = datetime.strptime(value["cycle"], "%Y-%m-%dT%H")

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
        if value["source"]["id"] in (value.get("member_rows") or ()):
            argv += ["--member", str(value["member"])]
        # Only the initial hour needs a cold land donor. Boundary hours are meteorology,
        # not new cold starts; the analysis-only donor cannot be attached to those leads. A split boundary series
        # (its own met directory) holds no start at all, so none of its hours takes the donor.
        if lead != first or value.get("boundary_series"):
            argv += ["--soil-remap", "off"]
        with (out / "init-source.log").open("w", encoding="utf-8") as handle:
            code = subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT).returncode
        made = sorted(out.glob("MET:*"))
        if code != 0 or len(made) != 1:
            raise RegionalRefusal(f"init-source for lead {lead} h exited {code} with {len(made)} intermediates; "
                                  f"see {out / 'init-source.log'}")
        target = met / made[0].name
        if target.exists() or target.is_symlink():
            target.unlink()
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
    workers = max(1, min(len(leads), int(getattr(args, "workers", 4) or 4)))
    started = time.monotonic()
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
         "files": files, **levels}, indent=2) + "\n", encoding="utf-8")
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
    if receipt.is_file():
        levels = (json.loads(receipt.read_text(encoding="utf-8")).get("levels") or {})
        if levels.get("count"):
            guess["nfglevels"] = int(levels["count"])
        soil = (levels.get("init_switches") or {}).get("--nfgsoillevels")
        if soil:
            guess["nfgsoillevels"] = int(soil)
    return guess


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

        with Dataset(init) as dataset:
            return len(dataset.dimensions["nVertLevels"]) if "nVertLevels" in dataset.dimensions else None
    except OSError:
        return None


def _met_file(value: Mapping[str, Any]) -> Path:
    receipt = json.loads((Path(value["paths"]["met"]) / "intermediate-receipt.json").read_text(encoding="utf-8"))
    files = [Path(item["path"]) for item in receipt["files"]]
    stamp = value["start_time"][:13]
    found = [path for path in files if path.name.endswith(":" + stamp)]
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
    receipt = transfer(SimpleNamespace(
        source_grid=Path(parent["grid"]), source_static=Path(parent["static"]), analysis=Path(value["paths"]["analysis"]),
        target_grid=Path(generated["cull"]["grid"]), target_static=Path(generated["cull"]["static"]),
        template=Path(vertical), template_kind="vertical", operator=work / "remap-operator.npz", output=init,
        receipt=work / "remap-receipt.json", species=",".join(_analysis_species(Path(value["paths"]["analysis"]))),
        parent_subset="auto",
        parent_subset_margin_km=SUBSET_MARGIN_KM))
    return {"returncode": 0, "valid_time": receipt.get("valid_time"), "receipt": str(work / "remap-receipt.json")}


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
        oro = _orographic_statistics(args, value, status)
        if oro is not None:
            outcome["orographic_statistics"] = str(oro)
    return outcome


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
    if code == 0 and value.get("blend_source"):
        return _blend_over_init(args, value, status, init, suite_argv)
    return {"returncode": code}


def _blend_over_init(args, value, status, init: Path, suite_argv: list[str]) -> dict[str, Any]:
    """The blend row's inside source over the region's start (init-source --outside-init): the outside row's init is
    kept beside it as ``init.outside.nc`` and the blended init takes its place, on the same grid and vertical grid."""
    generated = _generated(value)
    outside = init.with_name("init.outside.nc")
    init.replace(outside)
    out_dir = init.parent / "blend"
    argv = ["init-source", "--source", value["blend_source"], "--cycle", value["cycle"],
            "--out-dir", str(out_dir), "--grid", generated["cull"]["grid"], "--static", generated["cull"]["static"],
            "--outside-init", str(outside), "--jobs", str(int(getattr(args, "workers", None) or 8))]
    if int(value.get("lead_hours") or 0):
        argv += ["--lead-hours", str(int(value["lead_hours"]))]
    if "--physics-suite" in suite_argv:
        argv += ["--physics-suite", suite_argv[suite_argv.index("--physics-suite") + 1]]
    if args.geog is not None:
        argv += ["--geog", str(Path(args.geog).expanduser().absolute())]
    code = _cli(argv, status)
    made = out_dir / "init.nc"
    if code != 0 or not made.is_file():
        failed = init.with_name("init.outside-unblended.nc")
        outside.replace(failed)   # not init.nc: a rerun of the stage must blend again, not reuse the outside start
        raise RegionalRefusal(f"the {value['blend_source']} blend over the region's {value['source']['id']} start "
                              f"exited {code}; see init-source in {out_dir} (the unblended start is at {failed}; "
                              "rerun --stage init)")
    made.replace(init)
    # The inside source's download and decoded hours are spent once the blend is written (about 28 GB at 30 km: two
    # HRRR hours of MET at 6.8 GB each and their GRIB); the receipt names how to make them again.
    import shutil
    for spent in ("met", "grib"):
        shutil.rmtree(out_dir / "inside" / spent, ignore_errors=True)
    status.note(f"{value['blend_source']}: blended over the {value['source']['id']} start ({init}; the outside "
                f"start kept at {outside})")
    return {"returncode": 0, "blend": {"source": value["blend_source"], "outside_init": str(outside),
                                       "receipt": str(out_dir / "init-source-receipt.json")}}


def _physics_default_flags(args, *, source=None, cold=True) -> list[str]:
    """The caller's --forecast-arg flags, plus the hex default MPAS suite when they name no physics."""
    from .physics_default import ensure

    return ensure([str(item) for item in (getattr(args, "forecast_arg", None) or ())],
                  context={"geometry": "limited-area", "source": source,
                           "start": "cold" if cold else "warm"})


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


def _stage_lbc(args, value, status) -> dict[str, Any]:
    generated = _generated(value)
    lbc_dir = Path(generated["cull"]["lbc_dir"])
    receipt = lbc_dir / "lbc-door-receipt.json"
    if receipt.is_file() and json.loads(receipt.read_text()).get("boundary_recipe", {}).get("name", "default") \
            == (getattr(args, "boundary_recipe", None) or "default"):
        status.note(f"boundary files already written in {lbc_dir}")
        return {"returncode": 0, "reused": True}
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
        # the fork's L60, hydrometeors and aerosols), not rw_mpas_lbc's v8.4.2 series.
        argv += _init_suite_argv(value)
    return {"returncode": _cli(argv, status)}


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
        klass = mint(key, generated, value, status)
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
        raise RegionalRefusal(
            f"the contract deck refused this cull (exit {code}; log {log}).  The regional "
            "kernels are indexed by ring, so without a deck on THESE rings nothing has "
            "checked this cull's specified and relaxation zones, and the forecast opener "
            "refuses it")
    return {"returncode": 0, "class_id": class_id, "mint_receipts": list(klass.mint_receipts),
            "receipt": str(out), "log": str(log)}


def refuse_forecast_folder_in_use(folder: str | Path) -> None:
    """Refuse, in words, a forecast folder that already holds output files from an earlier run.

    THE BREAKAGE THIS PREVENTS (gpuwm 3.0.7 user confirmation, 26 Nov 2026): rerunning ``woof hex regional`` in the
    folder of a killed run reran the forecast stage over its partial history; the forecast refuses to overwrite a
    history file, and the door said only "the forecast stage exited 2" (the FileExistsError was in
    forecast/native-runtime-timings.json)."""

    folder = Path(folder)
    if not folder.is_dir():
        return
    left = sorted(p.name for p in folder.iterdir() if p.is_file() and p.suffix == ".nc")
    if left:
        shown = ", ".join(left[:3]) + (f" and {len(left) - 3} more" if len(left) > 3 else "")
        raise RegionalRefusal(
            f"the forecast folder {folder} already holds {len(left)} output file(s) from an earlier run ({shown}); "
            "a forecast writes fresh files and never overwrites them, so this stage would stop. Remove that folder to "
            "run the forecast again (the mesh, intermediate, init and boundary stages are kept), or give a new "
            "--work-dir")


def _stage_forecast(args, value, status) -> dict[str, Any]:
    refuse_forecast_folder_in_use(value["paths"]["forecast"])
    generated = _generated(value)
    cull = generated["cull"]
    argv = ["forecast", "--mesh", cull["row"], "--grid", cull["grid"], "--static", cull["static"],
            "--init", value["paths"]["init"], "--lbc-dir", cull["lbc_dir"],
            "--init-source", f"{value['source']['display_name']} {value['cycle']}"
                             + (f" at lead {value['lead_hours']} h (valid {value['start_time']})"
                                if value.get("lead_hours") else "") + "; "
                             f"regional row {value['row']['id']} at {value['point_deg']}",
            "--start-time", value["start_time"], "--hours", str(value["hours"]),
            "--history-every-minutes", str(value["history_every_minutes"]),
            "--dt", "row", "--out", value["paths"]["forecast"],
            "--scratch", value["paths"]["scratch"], "--no-products"]
    if args.gpuwm_checkout is not None:
        argv += ["--gpuwm-checkout", str(args.gpuwm_checkout)]
    # The GSL drag statistics (the producer's, else hex's own beside the cull's grid; built at the init stage).
    oro = _orographic_statistics(args, value, status)
    if oro is not None:
        argv += ["--orographic-statistics", str(oro)]
    argv += samehost_argv(args)
    from woof.output_formats import argument_values
    argv += argument_values(args)
    from .wave_options import argument_values as wave_arguments
    argv += wave_arguments(args)
    # The caller's forecast flags (--forecast-arg) come last, so a --physics-suite given here wins.  `--dt row` stays
    # even then: the contract stage minted and admitted the class at the row step (Courant-stepped on the real min
    # dcEdge), and without it the suite route took the bare 6 s/km rule, so the forecast measured an unminted class and
    # refused after the whole preparation (release review 20, 2.9.7).  The suite route takes `--dt row`.  A physics
    # namelist whose config_dt names another step is refused here by name, since the forecast door would let it win.
    extra = value.get("forecast_args") or []
    if extra:
        from .global_door import forecast_arg_physics

        named = forecast_arg_physics(extra)
        if named.get("namelist"):
            _refuse_namelist_step(named["namelist"], float(generated["parent"]["dt_seconds"]))
        argv += extra
    return {"returncode": _cli(argv, status)}


#: The forecast door's same-host flags a region door forwards as given (woof.hex.forecast_door: one rank per card,
#: METIS layouts built from the cull's grid when neither --samehost-layouts nor --samehost-part is given).
SAMEHOST_FLAGS = ("samehost_devices", "samehost_layouts", "samehost_part", "samehost_ranks")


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
    cards.add_argument("--samehost-devices", default=None, metavar="D0,D1,...",
                       help="cards the forecast runs on, one rank each (e.g. 0,1,2,3)")
    cards.add_argument("--samehost-layouts", type=Path, default=None, help="prebuilt N-rank K=3 layouts")
    cards.add_argument("--samehost-part", type=Path, default=None, help="the partition file those layouts carry")
    cards.add_argument("--samehost-ranks", choices=("auto", "processes", "threads"), default=None,
                       help="each card's rank as its own process (auto: the default on Linux) or as threads")


def _refuse_namelist_step(namelist: str, row_dt_seconds: float) -> None:
    """Refuse a --physics-namelist whose config_dt is not the step the region's contract was minted for."""
    from .mpasphys.forecast_v842 import namelist_option

    try:
        text = Path(namelist).expanduser().read_text(encoding="utf-8", errors="replace")
    except OSError:
        return  # the forecast door refuses an unreadable namelist by name
    named = namelist_option(text, "nhyd_model", "config_dt")
    if named is None:
        return
    try:
        step = float(str(named).strip().replace("d", "e").replace("D", "e"))
    except ValueError:
        return
    if step != float(row_dt_seconds):
        raise RegionalRefusal(
            f"--physics-namelist {namelist} sets config_dt = {step:g} s, but this region's contract was minted and "
            f"admitted at the row step {float(row_dt_seconds):g} s (the Courant-checked step for its mesh); the forecast "
            "would measure an unminted class and refuse. Drop config_dt from the namelist, or set it to the row step.")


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
    from .products_door import label_argv

    forecast = Path(value["paths"]["forecast"])
    return FirstLook(forecast, grid=_generated(value)["cull"]["grid"], init=value["paths"]["init"],
                     start_time=value["start_time"], out=forecast / "products", case=_products_case(value),
                     extra=label_argv(args), log=Path(value["paths"]["work"]) / "first-look.log")


def _stage_products(args, value, status) -> dict[str, Any]:
    from .forecast_door import (history_files, products_command_for_this_install,
                                release_device_memory)

    generated = _generated(value)
    forecast = Path(value["paths"]["forecast"])
    request = argparse.Namespace(out=forecast, grid=Path(generated["cull"]["grid"]),
                                 init=Path(value["paths"]["init"]), start_time=value["start_time"])
    from .products_door import label_argv

    command = products_command_for_this_install(request, history_files(forecast), label_argv(args))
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


def run_regional(args: argparse.Namespace) -> int:
    from .run_status import StatusWriter, utc_now

    value = plan(args)
    if args.stage == "plan":
        print(json.dumps(value, indent=2))
        return 0
    order = PARENT_STAGES if value.get("parent") else STAGES
    stages = [name for name in order if args.stage in ("all", name) and name not in args.skip
              and not (name == "products" and args.no_products)]
    root = Path(value["paths"]["work"])
    root.mkdir(parents=True, exist_ok=True)
    (root / "regional-plan.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    status = StatusWriter(root, "regional", stages=tuple(stages), row=value["row"]["id"])
    if status.log_path is not None:
        print(f"log: {status.log_path}", flush=True)
    started = time.monotonic()
    receipt: dict[str, Any] = {"schema": RECEIPT_SCHEMA, "plan": str(root / "regional-plan.json"),
                               "row": value["row"]["id"], "source": value["source"]["id"],
                               "point_deg": value["point_deg"], "cycle": value["cycle"],
                               "boundary_source": value["boundary_source"]["id"],
                               "boundary_cycle": value["boundary_cycle"],
                               "boundary_lead_hours": value["boundary_lead_hours"],
                               "parallelism": {"workers": args.workers,
                                               "met_series": len(_met_series(value)),
                                               "rayon_threads": os.environ.get("RAYON_NUM_THREADS", "engine default")},
                               "started_utc": utc_now(), "outcome": "running", "mesh": None,
                               "products": None, "stages": {}}

    def write_receipt():
        temporary = root / "regional-receipt.json.tmp"
        temporary.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        temporary.replace(root / "regional-receipt.json")

    write_receipt()
    # The forecast door finds the cull's registered row through
    # $WOOF_HEX_MESH_ROWS and a fresh cull's contract deck through
    # $WOOF_HEX_REGIONAL_CONTRACT_DIR; both are this run's own files.
    rows_file = Path(value["paths"]["mesh"]) / "mesh-rows.json"
    env = {
        "WOOF_HEX_MESH_ROWS": os.pathsep.join(filter(None, [str(rows_file),
                                                             os.environ.get("WOOF_HEX_MESH_ROWS")])),
        "WOOF_HEX_REGIONAL_CONTRACT_DIR": os.pathsep.join(filter(None, [
            value["paths"]["contract"], os.environ.get("WOOF_HEX_REGIONAL_CONTRACT_DIR")])),
    }
    saved = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        for name in stages:
            stage_started = time.monotonic()
            status.stage(name)
            timing = receipt["stages"][name] = {"started_utc": utc_now(), "outcome": "running"}
            write_receipt()
            look = _first_look(args, value) if name == "forecast" and "products" in stages else None
            if look is not None:
                look.start()
            try:
                result = _RUNNERS[name](args, value, status)
                timing.update(result)
                if name == "intermediate" and not value.get("parent") and result["returncode"] == 0:
                    receipt["first_guess"] = _first_guess(value)
                    receipt["boundary_first_guess"] = _first_guess(value, boundary=True)
                timing["outcome"] = "done" if result["returncode"] == 0 else "failed"
            except BaseException as error:
                timing.update(outcome="failed", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                if look is not None:
                    timing["first_look"] = look.finish()
                    value["_live_receipt"] = str(look.receipt()) if look.receipt() is not None else None
                timing.update(seconds=round(time.monotonic() - stage_started, 2), finished_utc=utc_now())
                write_receipt()
            if name == "mesh" and result["returncode"] == 0:
                receipt["mesh"] = _generated(value)["cull"]
            if name == "products":
                receipt["products"] = result
            if result["returncode"] != 0:
                receipt.update(outcome="failed", returncode=int(result["returncode"]))
                status.failed(f"the {name} stage exited {result['returncode']}")
                return int(result["returncode"])
            if name == "forecast":
                # The forecast is the last GPU stage (the products are CPU work in Rust binaries): a card queue
                # gets its card back now instead of after them (woof.hex.card_lease).
                from .card_lease import gpu_work_done
                timing["card_given_back"] = gpu_work_done()
        receipt.update(outcome="done", returncode=0)
        status.done(f"{value['row']['id']} {value['cycle']} at {value['point_deg']}: {', '.join(stages)}")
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
        raise
    finally:
        # A door that stopped before its intermediate stage stops the download it started beside the mesh.
        for met in {value["paths"].get("met"), value["paths"].get("lbc_met")}:
            leftover = _PREFETCHES.pop(str(met), None)
            if leftover is not None:
                leftover.cancel()
        for key, previous in saved.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        receipt.update(seconds=round(time.monotonic() - started, 2), finished_utc=utc_now())
        write_receipt()


def add_regional_parser(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "regional",
        help="one command: limited-area hex at a point from a regional source "
             "(mesh, intermediate, init, boundaries, contract deck, forecast, products)",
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
                        help="the source cycle (UTC); not given when the region is cut from a kept hex run (--parent-*)")
    parser.add_argument("--work-dir", type=Path, required=True, metavar="DIR")
    parser.add_argument("--row", default=None,
                        help="limited-area row of data/countries.v1.json (default: the table's own default)")
    parser.add_argument("--table", type=Path, default=TABLE, help="alternative row table (tests)")
    parser.add_argument("--source", default=None,
                        help="init-source row (default: the row's init_source): a limited-area row, or a global "
                             "row such as gfs, which drives the region from its own later leads; "
                             "`woof hex sources` lists them")
    parser.add_argument("--source-parameters", help="table-declared KEY=VALUE selectors")
    from woof.storm_merge import add_arguments
    add_arguments(parser)
    parser.add_argument("--lead-hours", type=int, default=0, metavar="L",
                        help="start from the source cycle's forecast at lead L: its fields at cycle + L are the "
                             "start state, valid at cycle + L, and its later leads drive the boundary (table "
                             "sources; default 0, the analysis)")
    parser.add_argument("--member", type=int, default=None, metavar="N",
                        help="the member of an ensemble source (gefs: 0 is the control, 1-30 perturbed); the "
                             "start and every boundary hour read it. Required for an ensemble row")
    parser.add_argument("--boundary-source", help="source for lateral boundaries (the start row's default)")
    parser.add_argument("--boundary-cycle", metavar="YYYY-MM-DDTHH",
                        help="boundary source cycle, possibly earlier than the start cycle")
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
    parser.add_argument("--vertical-spec", type=Path, default=None, help="default: the row's")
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
    parser.add_argument("--gpuwm-checkout", type=Path, default=None,
                        help="woof tree whose seam files the forecast runs (default: the installed engine)")
    parser.add_argument("--no-products", action="store_true", help="end at the history frames")
    from .products_door import add_label_arguments

    add_label_arguments(parser)
    parser.add_argument("--stage", choices=("plan", "all", *dict.fromkeys((*STAGES, *PARENT_STAGES))), default="all",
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
    parser.add_argument("--forecast-arg", action="append", default=[], metavar="ARG",
                        help="a forecast-door flag passed through as written (e.g. --forecast-arg=--physics-suite=NAME)")
    parser.add_argument("--skip", action="append", default=[], choices=tuple(dict.fromkeys((*STAGES, *PARENT_STAGES))), metavar="STAGE",
                        help="leave a stage out; repeat to leave out several")
    parser.set_defaults(handler=run_regional)


__all__ = ["PARENT_STAGES", "STAGES", "RegionalRefusal", "add_regional_parser", "load_row", "parent_frames", "plan",
           "regional_class_key", "run_regional"]


if __name__ == "__main__" and sys.argv[1:2] == ["--prefetch-source"]:
    raise SystemExit(_prefetch_source(sys.argv[2:]))
if __name__ == "__main__" and sys.argv[1:2] == ["--decode-table-source"]:
    raise SystemExit(_decode_table_source(sys.argv[2:]))

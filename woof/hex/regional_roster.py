"""A member roster on a hex region (experimental, opt-in): ``woof hex regional --roster ROSTER.json``.

    woof hex regional --roster ROSTER.json --cards N --geog WPS_GEOG [--lattice EXPERIMENT.toml] --work-dir RUN

WHAT WAS MISSING: a ``gpuwm.roster.v1`` roster names every member of an ensemble on its own row, and its hex rows ran on a
zoom globe only (``mesh-plan --global-mesh --roster``, :mod:`woof.hex.zoom_roster`).  ``regional --members`` runs a
region's ensemble, of one source row's members.

This module is the two put together, with no path of its own: the rows are read by :mod:`woof.hex.zoom_roster` (the same
row grammar, the same refusals), each row becomes the regional-door words of one member, and
:mod:`woof.hex.regional_ensemble` runs them (one mesh, every start beside the others, one card queue that takes a member
the moment its start is ready).  :mod:`woof.hex.member_pool` writes each member's hours while it steps.

A ROW ON A REGION.  ``hex.mesh: "region"`` says the roster's hex rows run on a limited area whose radius is
``hex.coreRadiusKm``; without it they run on a zoom globe.  A start that names a blend on a zoom globe (``hrrr-gfs``: HRRR
inside the core, GFS outside) names the same two sources here: the inside source is the region's start and the outside
source its lateral boundaries, each from the run the row names.  So one table serves both meshes:

  hrrr-gfs    HRRR start, GFS boundaries            rrfs-gfs   RRFS start, GFS boundaries
  hrrr-ifs    HRRR start, IFS boundaries            refs-gfs   one REFS member's start, GFS boundaries
  hrrr-gefs   HRRR start, one GEFS member's boundaries (``member``: the large-scale state differs, member by member)

``start.leadHours`` starts from an earlier run's forecast valid at the roster's cycle; ``cycleLagHours`` (or an earlier
``cycle`` with no lead) starts at the earlier run's own analysis and keeps history from the roster's cycle.

A REGION AT THE EDGE OF THE INSIDE SOURCE'S MAP.  HRRR, RRFS and REFS end a little outside the contiguous US, and a
region's graded rim and boundary rings reach about 200 km past its radius, so a 400 km region over Houston, New Orleans,
Orlando, Seattle or Boston asks for ground those maps do not hold.  There a blend row does here what it does on a zoom globe
(:func:`inside_covers`): the region starts from the outside source and the inside source is blended over it where its map
reaches (``init-source --outside-init``).  The outside start and its boundaries are made once per outside run, in
``RUN/outsides/``.  THE BREAKAGE THIS PREVENTS: those members were refused, at the plan or, close to the edge, only after
the mesh and the download ("the box ... leaves hrrr's native grid on its south side"), so no hex region could be run there.

BOUNDARIES ARE MADE ONCE.  Boundary files depend on the boundary run, the mesh and the suite, not on the member's start,
so the members whose rows name the same boundary run read one series, made in the first such member's folder
(:func:`edge_groups`).  Eight quick members name two runs (GFS and IFS): two downloads and decodes, not eight.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import MpasPortError
from .zoom_roster import RosterRefusal, hex_rows, load, mesh_kind, plan_rows, row_source

#: The feature a worker announces for this door (it reads ``regional --help`` for ``--roster``).
FEATURE = "hex-roster-region-v1"
#: An outside row of the zoom globe's blends -> the row a region reads its boundaries from, where they differ:
#: ``gfs-rrfs`` is the same GFS run with the levels RRFS's own global cold start adds, and a region's boundaries are read
#: from ``gfs``, the row the region door has always driven them with.
EDGE_ROWS = {"gfs-rrfs": "gfs"}
#: Added to the region's predicted reach when it is asked whether a map covers it (km): the box a projected source is
#: drawn on takes the built cells' own extent and its interpolation stencil.  A 400 km region predicted at 615 km took a
#: box 653 km out (its cells are built after this question is asked).
COVER_MARGIN_KM = 60.0
#: The door words the roster names: given beside --roster, each is refused (the roster is the one place they live).
OWNS = (("--point", "point", None), ("--shape", "shape", None), ("--ellipse", "ellipse", None),
        ("--mesh-spec", "mesh_spec", None), ("--source", "source", None), ("--cycle", "cycle", None),
        ("--member", "member", None), ("--members", "members", None), ("--lagged", "lagged", None),
        ("--lead-hours", "lead_hours", 0), ("--boundary-source", "boundary_source", None),
        ("--boundary-cycle", "boundary_cycle", None), ("--boundary-member", "boundary_member", None),
        ("--hours", "hours", None), ("--radius-km", "radius_km", None), ("--fine-dx-m", "fine_dx_m", None),
        ("--background-km", "background_km", None), ("--stochastic", "stochastic", None), ("--sppt", "sppt", None),
        ("--skeb", "skeb", None), ("--recenter-on", "recenter_on", None), ("--parent-grid", "parent_grid", None))


def read(args: argparse.Namespace) -> dict[str, Any]:
    """The roster ``--roster`` names, once; refused by name when its hex rows are a zoom globe's."""
    doc = getattr(args, "_roster_doc", None) or load(args.roster)
    if mesh_kind(doc) != "region":
        raise RosterRefusal(f"--roster {args.roster}: its hex.mesh is a zoom globe; run it with `woof hex mesh-plan "
                            "--global-mesh --generate --run --roster ROSTER.json`, or write hex.mesh \"region\"")
    if not hex_rows(doc):
        raise RosterRefusal(f"--roster {args.roster}: no row of it runs on this engine (engine \"hex\")")
    args._roster_doc = doc
    return doc


def apply_to_arguments(doc: Mapping[str, Any], args: argparse.Namespace) -> None:
    """Fill the region door's words from the roster's header (once), and the way a roster's members are run."""
    if getattr(args, "_roster_applied", False):
        return
    given = [flag for flag, dest, default in OWNS if getattr(args, dest, default) not in (default, None)]
    if given:
        raise RosterRefusal(f"{', '.join(given)} with --roster: the roster names the place, the region, the starts, the "
                            "boundaries, the members and their length; drop the words or edit the roster")
    block = doc["hex"]
    suite = str(block["physics"])
    named = [str(item) for item in getattr(args, "forecast_arg", None) or ()]
    asked = [item for item in named if item.split("=", 1)[0] == "--physics-suite"]
    if any(item != f"--physics-suite={suite}" for item in asked):
        raise RosterRefusal(f"the roster's hex.physics is {suite}; a different --physics-suite was given")
    args.point = f"{float(doc['place']['lat'])},{float(doc['place']['lon'])}"
    args.radius_km = float(block["coreRadiusKm"])
    args.fine_dx_m = float(block["fineDxM"])
    args.background_km = float(block["backgroundKm"])
    args.forecast_arg = named if asked else [*named, f"--physics-suite={suite}"]
    args.hours = float(doc["hours"])
    if args.history_every_minutes is None:
        args.history_every_minutes = 60
    args.cycle = str(doc["cycle"])
    args.members = f"roster {doc.get('roster')}"
    # Every member's forecast starts the moment its own start is ready; the cards take one member each while there are
    # cards enough (two members on a card gain nothing: 107.5 s a forecast hour each against 52.0 s alone, a 3 km
    # region of 480 km radius).
    args.prepare_ahead = True
    cards = getattr(args, "cards", None)
    if cards is not None:
        if int(cards) < 1:
            raise RosterRefusal(f"--cards is one or more cards, got {cards}")
        if getattr(args, "samehost_devices", None):
            raise RosterRefusal("--cards N and --samehost-devices both name the cards; give one")
        args.samehost_devices = ",".join(str(index) for index in range(int(cards)))
        if args.members_per_card in (None, "auto") and int(cards) >= len(hex_rows(doc)):
            args.members_per_card = "1"
    args._roster_applied = True


def region_reach_km(args: argparse.Namespace) -> float:
    """How far from its point the region's cut and boundary rings are predicted to reach (the region door's plan)."""
    from .mesh_point import DEFAULT_CULL_PAD_SCALE, ladder_spec, parse_point, predicted_cull_cells

    spec = ladder_spec(parse_point(args.point), fine_dx_m=float(args.fine_dx_m), radius_km=float(args.radius_km),
                       background_km=float(args.background_km))
    cut = predicted_cull_cells(spec=spec, radius_km=float(args.radius_km), pad_scale=DEFAULT_CULL_PAD_SCALE)
    return float(cut["cut_radius_km"]) + float(cut["halo_km"])


def inside_covers(row: Mapping[str, Any], point, reach_km: float, margin_km: float = COVER_MARGIN_KM) -> bool:
    """Whether a source's map holds the whole latitude-longitude box round the region, which is what its
    intermediates are drawn on (a circle that fits is not enough: the box's corners leave a Lambert map first)."""
    import math

    import numpy as np

    from .hrrr_intermediate import SOURCE_ROWS, _native_positions, _source_window_limits
    from .packaged_intermediate import coverage_window

    reach = float(reach_km) + float(margin_km)
    lat0, lon0 = float(point[0]), float(point[1])
    half_lat = math.degrees(reach / 6371.229)
    sine = math.sin(reach / 6371.229) / math.cos(math.radians(lat0))
    if sine >= 1.0 or abs(lat0) + half_lat >= 89.0:
        return False
    half_lon = math.degrees(math.asin(sine))
    side = np.linspace(-1.0, 1.0, 181)
    lat = lat0 + half_lat * np.concatenate([np.full(181, -1.0), np.ones(181), side, side])
    lon = lon0 + half_lon * np.concatenate([side, side, np.full(181, -1.0), np.ones(181)])
    projected = (row.get("intermediate") or {}).get("row")
    if projected in SOURCE_ROWS:
        grid, x0, x1, y0, y1 = _source_window_limits(SOURCE_ROWS[projected])
        x, y = _native_positions(grid, lat, (lon + 540.0) % 360.0 - 180.0)
        return bool(((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)).all())
    window = coverage_window(row)
    return window is None or not bool(window.outside(lat, (lon + 540.0) % 360.0 - 180.0).any())


def edges(words: Mapping[str, Any], member: Mapping[str, Any], table: Mapping[str, Any],
          source: Mapping[str, Any]) -> dict[str, Any]:
    """``{row, member, boundary_source, boundary_member}`` of a planned row on a region: the inside source's start
    and the outside source's boundaries of a blend; the row itself, with its own later leads, of any other."""
    if not source.get("blend"):
        return {"row": source["id"], "member": member.get("member"), "boundary_source": None, "boundary_member": None}
    from .blend_start import blend_rows

    outside, inside = blend_rows(table, source)
    takes = EDGE_ROWS.get(outside["id"], outside["id"])
    return {"row": inside["id"], "member": member["member"] if member.get("word") == "--member" else None,
            "boundary_source": takes,
            "boundary_member": member["member"] if member.get("word") == "--outside-member" else None}


def member_requests(args: argparse.Namespace, run: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """``(the start row the record names, [member request])``: every hex row as the regional ensemble's request
    (:func:`woof.hex.regional_ensemble.member_requests` gives the same form for ``--members``)."""
    from .init_sources import load_table
    from .regional_door import resolve_regional_source

    doc = read(args)
    table = load_table()
    condensate = getattr(args, "start_condensate", None) or "source"
    point = (float(doc["place"]["lat"]), float(doc["place"]["lon"]))
    reach = None
    requests = []
    for member in plan_rows(doc, table):
        request = {**member, "work_dir": str(run / "members" / member["key"]), "boundary_source": None}
        if request.get("refused"):
            request.setdefault("member", None)
            requests.append(request)
            continue
        words = member["start_words"]
        try:
            if member.get("perturbation") is not None:
                raise RosterRefusal(
                    f"row {member['key']}: a perturbation is added to a zoom globe's start; on a region name the large "
                    "scale in the start instead (source hrrr-gefs with member N: that GEFS member's boundaries)")
            source = row_source(doc, table, str(words["source"]))
            request.update(edges(words, member, table, source))
            request.update(boundary_cycle=member.get("boundary_cycle"),
                           hours=int(round(float(member["hours"]))), blend=source["id"] if source.get("blend") else None)
            if float(member["hours"]) != request["hours"]:
                raise RosterRefusal(f"row {member['key']}: {member['hours']:g} h; a region runs whole hours")
            if condensate != "source":
                _, start = resolve_regional_source(request["row"], dict(table))
                if ((start.get("intermediate") or {}).get("condensate") or {}).get(condensate):
                    request["start_condensate"] = condensate
            if request["blend"]:
                reach = region_reach_km(args) if reach is None else reach
                _, start = resolve_regional_source(request["row"], dict(table))
                if not inside_covers(start, point, reach):
                    over_outside(request, member, start)
        except MpasPortError as error:
            request["refused"] = str(error)
        requests.append(request)
    centre = (doc.get("centre") or {}).get("hex") or {}
    return {"id": f"roster:{doc.get('roster')}", "label": doc.get("label") or centre.get("source")}, requests


def over_outside(request: dict[str, Any], member: Mapping[str, Any], start: Mapping[str, Any]) -> None:
    """Turn a request into one whose region starts from the blend's outside run, with the inside source blended over it:
    ``door`` is what the region door is given (the outside row, its run, its lead at the start), ``blended`` the start
    that goes over it."""
    inside = member["member"] if member.get("word") == "--member" else None
    outside = member["member"] if member.get("word") == "--outside-member" else None
    row = EDGE_ROWS.get(member["outside"]["row"], member["outside"]["row"])     # one GFS row for HRRR's and RRFS's members
    request["door"] = {"row": row, "source_cycle": member["outside"]["cycle"],
                       "lead_hours": int(member["outside"]["lead_hours"]), "member": outside}
    request["blended"] = {"source": request["blend"], "cycle": member["source_cycle"],
                          "lead_hours": int(member["lead_hours"]), "member": inside, "outside_member": outside,
                          "inside": start["id"], "intermediate_row": (start.get("intermediate") or {}).get("row"),
                          "start_condensate": request.pop("start_condensate", None)}
    request.update(boundary_source=None, boundary_cycle=None, boundary_member=None)


# ---------------------------------------------------------------------------------------------------------------------
# boundaries made once
# ---------------------------------------------------------------------------------------------------------------------
def edge_key(plan: Mapping[str, Any]) -> str | None:
    """What a member's boundary files depend on, as one string: the boundary run and member, the times, the recipe and
    the suite's forecast words (the mesh is the run's own).  None when the boundaries are the start's own series."""
    if not plan.get("split_boundary"):
        return None
    return json.dumps([(plan.get("boundary_source") or {}).get("id"), plan.get("boundary_cycle"),
                       plan.get("boundary_lead_hours"), plan.get("boundary_member"), plan.get("start_time"),
                       plan.get("boundary_stop_time"), plan.get("boundary_interval_hours"), plan.get("boundary_recipe"),
                       list(plan.get("forecast_args") or ()), (plan.get("paths") or {}).get("vertical_spec")])


def edge_groups(requests: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """``{member key: the member whose folder its boundaries are made in}`` for every member that does not make its
    own: the first planned member of each boundary run makes them."""
    maker: dict[str, str] = {}
    shared: dict[str, str] = {}
    for request in requests:
        if not request.get("plan"):
            continue
        key = edge_key(request["plan"])
        if key is None:
            continue
        if key in maker:
            shared[request["key"]] = maker[key]
        else:
            maker[key] = request["key"]
    return shared


__all__ = ["EDGE_ROWS", "FEATURE", "apply_to_arguments", "edge_groups", "edge_key", "edges", "member_requests", "read"]

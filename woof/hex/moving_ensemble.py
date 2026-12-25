"""A storm-following ensemble's chance maps, and its starts from an ensemble source's members.

The members of ``woof hex moving-ensemble`` run on their own moving meshes, so no two of them share a cell. Their maps
are drawn on one window that stands still: every member's refined area over the whole run lies inside it, each frame is
interpolated from the mesh it was written on, and the ensemble products (:mod:`woof.hex.ensemble_products`) reduce the
members there. A member's rain total is carried from mesh to mesh by the move itself, so its totals run from the start.

``--members`` (:func:`starts`) stages and prepares one folder a source member and writes the roster that names them.

THE BREAKAGE THIS PREVENTS (20 Dec 2026): a storm-following ensemble ended with a track plume, an intensity chart and
tables: no chance of rain, wind or reflectivity, and no way to name the source's own members."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

SCHEMA = "gpuwm-hex.moving-ensemble/v1"
RECEIPT = "ensemble-receipt.json"
#: The stage word that leaves the maps out: ``moving-ensemble ... --skip ensemble-products``.
MAPS_STAGE = "ensemble-products"
#: Points a side the converter takes in one explicit window (rw_mpas ``MESH_FOCUS_MAX_POINTS_PER_SIDE``).
MAX_POINTS = 2000
#: Kilometres kept around the refined areas, so a storm at an area's edge is not at the picture's.
MARGIN_KM = 50.0
KM_PER_DEGREE = 111.195


def _refusal(text: str):
    from .ensemble_products import EnsembleProductsError
    return EnsembleProductsError(text)


# ------------------------------------------------------------------------------------------ the members' own frames


def record(receipt: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """The run's ``ensemble-receipt.json`` as the ensemble record the products stage reads."""
    from .init_sources import Cycle
    from .moving_case import cycle_of

    members, source, start, mesh = [], None, None, None
    for row in receipt.get("members") or ():
        key = str(row.get("id"))
        out = Path(row.get("out") or Path(root) / key / "run")
        if not out.is_dir() and (Path(root) / key / "run").is_dir():
            out = Path(root) / key / "run"
        provenance = row.get("provenance") or {}
        source = source or provenance.get("source")
        case_file = out.parent / "case.json"
        if case_file.is_file():
            case = json.loads(case_file.read_text(encoding="utf-8"))
            start = start or Cycle.parse(cycle_of(case)).when.strftime("%Y-%m-%d_%H:%M:%S")
            mesh = mesh or case["mesh"]
        entry = {"key": key, "controller": str(out), "forecast": str(out), "row": provenance.get("source"),
                 "member": provenance.get("source_member"), "source_cycle": provenance.get("source_cycle"),
                 "lead_hours": provenance.get("lead_hours") or None,
                 "provenance": {k: provenance[k] for k in ("source", "cycle", "source_member", "perturbation", "physics")
                                if k in provenance}}
        if row.get("status") not in (None, "passed", "running"):
            entry["missing"] = {"stage": "forecast", "reason": row.get("reason") or f"its forecast {row['status']}"}
        members.append(entry)
    if start is None or mesh is None:
        raise _refusal(f"{Path(root) / RECEIPT} names no member whose case.json is there; give the --out folder of "
                       "woof hex moving-ensemble")
    return {"schema": SCHEMA, "source": source, "start_time": start, "mesh": mesh, "members": members}


def member_inputs(row: Mapping[str, Any], moving: Mapping[str, Any]) -> dict[str, Any]:
    """One member's frames over all its meshes: ``frames`` by valid time, and ``sources``, each frame's own grid and
    init. A frame a later mesh wrote again at the time of a move is that mesh's."""
    from . import products_door as door

    key, controller = str(row["key"]), Path(row["controller"])
    try:
        state = json.loads((controller / "controller.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise _refusal(f"member {key}: {controller / 'controller.json'} is unreadable ({error})") from None
    last = None
    for segment in reversed([s for s in state.get("segments") or () if not s.get("superseded")]):
        folder = Path(segment["path"])
        folder = (folder if folder.is_dir() else controller / folder.name) / "fc"
        try:
            last = (segment, folder, door.discover_histories(folder))
            break
        except (door.ProductDoorError, OSError):
            continue
    if last is None:
        raise _refusal(f"member {key}: no history frame is left under {controller} (--retire-member-raw deletes them "
                       "once the ensemble's maps are drawn); rerun the member")
    segment, folder, histories = last
    member = state["members"][segment["member"]]
    paths, sources, joins = door.moving_window(folder, histories, Path(member["grid"]), Path(member["init"]))
    frames, own, used = {}, {}, set()
    for path in paths:
        stamp = door.frame_stamp(path)
        if stamp is None:
            continue
        grid, init = sources[str(path)]
        if not Path(grid).is_file():
            raise _refusal(f"member {key}: the grid of its {stamp} frame ({grid}) is not there; the converter places "
                           "cells from it")
        frames[stamp] = Path(path)
        own[stamp] = (Path(grid), Path(init) if init is not None and Path(init).is_file() else None)
        used.add(Path(grid).resolve())
    centres = [tuple(float(v) for v in m["center_deg"]) for m in state["members"].values()
               if Path(m["grid"]).resolve() in used]
    return {"key": key, "forecast": controller, "mesh": Path(member["grid"]), "init": None,
            "start": str(moving["start_time"]), "frames": frames, "sources": own, "centres": centres,
            "joins": {stamp: (Path(path), Path(grid), Path(init) if init is not None and Path(init).is_file() else None)
                      for stamp, (path, grid, init) in joins.items() if Path(path).is_file() and Path(grid).is_file()}}


def groups(item: Mapping[str, Any], stamps: Sequence[str]) -> list[tuple[Path, Path | None, list[Path]]]:
    """``(mesh, init, frames)`` of the frames at ``stamps``, one entry a mesh, in time order."""
    sources = item.get("sources")
    if sources is None:
        wanted = [item["frames"][t] for t in stamps if t in item["frames"]]
        return [(item["mesh"], item["init"], wanted)] if wanted else []
    by_mesh: dict[tuple, list[Path]] = {}
    for stamp in stamps:
        if stamp in item["frames"]:
            by_mesh.setdefault(sources[stamp], []).append(item["frames"][stamp])
    return [(mesh, init, wanted) for (mesh, init), wanted in by_mesh.items()]


from .moving_totals import RUN_TOTALS, StillTotals  # noqa: E402,F401 - the maps' totals over moves


# ------------------------------------------------------------------------------------------------- the still window


def fixed_window(asked: str, inputs: Sequence[Mapping[str, Any]], mesh: Mapping[str, Any]) -> str:
    """The converter window every frame of every member is drawn on: ``asked`` when it is an explicit grid, else the
    box around every refined area the members had, at the refined spacing (coarser when the box would pass the
    converter's points a side). Lambert away from the equator, lat-lon within 10 degrees of it."""
    from .products_door import REGION_MIN_LAMBERT_LATITUDE

    asked = str(asked or "mesh")
    if asked.startswith(("lambert:", "latlon:")):
        return asked
    if asked != "mesh":
        raise _refusal(f"--ensemble-window {asked}: its grid follows the mesh, and these members' meshes move; leave it "
                       "out for the box around every member's refined area, or give a grid that stands still "
                       "(lambert:CLAT,CLON,DX_M,NX,NY,TRUELAT1,TRUELAT2,STAND_LON or latlon:SOUTH,NORTH,WEST,EAST,DEG)")
    centres = [c for item in inputs for c in item["centres"]]
    vectors = [(math.cos(math.radians(a)) * math.cos(math.radians(o)), math.cos(math.radians(a)) * math.sin(math.radians(o)),
                math.sin(math.radians(a))) for a, o in centres]
    x, y, z = (sum(v[i] for v in vectors) for i in range(3))
    lat, lon = math.degrees(math.atan2(z, math.hypot(x, y))), math.degrees(math.atan2(y, x))
    # the box is centred on the middle of its own edges, not on where the storm spent its time
    south, north = min(a for a, _ in centres), max(a for a, _ in centres)
    offsets = [(o - lon + 180.0) % 360.0 - 180.0 for _, o in centres]
    lat, lon = 0.5 * (south + north), lon + 0.5 * (min(offsets) + max(offsets))
    lon = (lon + 180.0) % 360.0 - 180.0
    reach = float(mesh["fine_radius_km"]) + MARGIN_KM
    height = (north - south) * KM_PER_DEGREE + 2 * reach
    width = (max(offsets) - min(offsets)) * KM_PER_DEGREE * math.cos(math.radians(lat)) + 2 * reach
    dx = max(float(mesh["fine_km"]), width / (MAX_POINTS - 1), height / (MAX_POINTS - 1))
    nx, ny = int(math.ceil(width / dx)) + 1, int(math.ceil(height / dx)) + 1
    lat, lon = round(lat, 3), round(lon, 3)
    if abs(lat) < REGION_MIN_LAMBERT_LATITUDE:
        step = math.ceil(dx / KM_PER_DEGREE * 1e4) / 1e4
        rows, columns = (min(MAX_POINTS - 1, int(math.ceil(span / KM_PER_DEGREE / step))) for span in (
            height, width / math.cos(math.radians(lat))))
        south, west = round(lat - 0.5 * rows * step, 4), round(lon - 0.5 * columns * step, 4)
        return f"latlon:{south},{round(south + rows * step, 4)},{west},{round(west + columns * step, 4)},{step}"
    sign, half = (1.0 if lat >= 0.0 else -1.0), min(5.0, 0.5 * abs(lat))
    return (f"lambert:{lat!r},{lon!r},{1000.0 * dx!r},{min(nx, MAX_POINTS)},{min(ny, MAX_POINTS)},"
            f"{sign * (abs(lat) - half)!r},{sign * min(abs(lat) + half, 89.0)!r},{lon!r}")


# ------------------------------------------------------------------------------------------------ the maps' own stage


def draws_maps(args, rows: Sequence[Mapping[str, Any]]) -> bool:
    return len(rows) > 1 and MAPS_STAGE not in set(getattr(args, "skip", None) or ())


def draw_maps(args, output: Path, rows: Sequence[Mapping[str, Any]], card: str) -> dict[str, Any]:
    """``products --ensemble OUT`` once the members are done, into ``OUT/ensemble-products``. It raises nothing: a
    failure is in the returned row, with the command that draws the maps again, and the members stay as they are."""
    import sys
    import time

    from .global_ensemble import _cli, _log_reason

    began = time.monotonic()
    ran = [row for row in rows if row.get("status") == "passed"]
    if len(ran) < 2:
        return dict(status="skipped", reason=f"{len(ran)} of {len(rows)} members finished, and ensemble maps compare "
                                             "members")
    argv = ["products", "--ensemble", str(output)]
    if getattr(args, "retire_member_raw", False):
        argv.append("--no-member-frames")
    log = Path(output) / "logs" / "ensemble-products.log"
    print(f"woof hex: moving-ensemble: ensemble maps of {len(ran)} members (log {log})", flush=True)
    code = _cli(argv, log, {"CUDA_VISIBLE_DEVICES": card})
    folder = Path(output) / "ensemble-products"
    row = dict(status="failed" if code else "passed", returncode=code, log=str(log),
               command=["woof hex", *argv], wall_seconds=round(time.monotonic() - began, 1))
    if code:
        row["reason"] = _log_reason(log) or f"exit {code}"
        print(f"woof hex: moving-ensemble: the ensemble maps were not drawn: {row['reason']}; the members' forecasts "
              f"are kept, and woof hex products --ensemble {output} draws them", file=sys.stderr, flush=True)
    else:
        row["manifest"] = str(folder / "d01" / "ensemble-manifest.json")
        print(f"woof hex: moving-ensemble: ensemble maps in {folder}", flush=True)
    return row


# ------------------------------------------------------------------------------------------- starts from the source


#: What the first member's folder holds that another member of the same case and place can use as it is: the meshes,
#: their static fields and their receipts. The staged analysis and the init are each member's own.
SHARED_SUFFIXES = (".spec.json", ".grid.nc", "-mesh.json", ".static.nc", "-static.json")


def _share_mesh(first: Path, folder: Path) -> list[str]:
    """Give ``folder`` the first member's prepared meshes (hard links, or copies on another disk)."""
    import os
    import shutil

    taken = []
    for path in sorted(first.iterdir()):
        if not path.is_file() or not path.name.endswith(SHARED_SUFFIXES) or (folder / path.name).exists():
            continue
        try:
            os.link(path, folder / path.name)
        except OSError:
            shutil.copy2(path, folder / path.name)
        taken.append(path.name)
    return taken


def starts(args, log: Callable[[str], None] = print) -> tuple[Path, int]:
    """``--members SPEC``: each named member of the source staged and prepared in ``CASEDIR/members/<member>``, and
    the roster that runs them; returns ``(roster file, members)``.

    The words are the other ensemble doors' (:func:`woof.hex.member_spec.parse_member_spec`): ``1-8``, ``all``, ``m003``,
    a deterministic source's name. On a source with one forecast ``1-8`` is eight members from it. The physics rows of
    the packaged roster are dealt to the members in turn, and each member has its own SPPT and SKEB stream. The mesh is
    built once and shared; a folder already prepared is used as it is."""
    from concurrent.futures import ThreadPoolExecutor

    from . import init_sources
    from .member_spec import parse_member_spec
    from .moving_case import MovingCaseError, load_case, resolve_vertical_spec
    from .moving_members import ROSTER_SCHEMA, _case_path, packaged_physics_rows, prepare_case, stage_case

    if args.manifest:
        raise MovingCaseError("--members names the starts and writes the roster; a --manifest is a roster already: "
                              "give one of them")
    case = load_case(args.case)
    table = init_sources.load_table()
    source = init_sources.resolve_source(table, args.source or case.get("init_source") or "gfs")
    refs = parse_member_spec(args.members, source, table, generated=True)
    if len(refs) < 2:
        raise MovingCaseError(f"--members {args.members!r} is one member; an ensemble needs at least two "
                              "(woof hex moving run is the single forecast)")
    root = Path(args.casedir).expanduser().absolute()
    folders: dict[str, Path] = {}
    files: dict[Path, Path] = {}
    for ref in refs:
        # members generated from one start share its folder
        name = ref.row if ref.number is None else ref.key
        folder = root / "members" / name
        folders[ref.key] = folder
        if folder in files:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        own = {k: v for k, v in case.items() if k not in ("_path", "_requested_physics_args", "init_member")}
        own.update(init_source=ref.row, vertical_spec=str(resolve_vertical_spec(case)),
                   physics_args=list(case.get("_requested_physics_args") or []))
        if ref.number is not None:
            own["init_member"] = int(ref.number)
        tc = (own.get("storm") or {}).get("tc_initialization")
        if tc and tc.get("vitals"):
            own["storm"] = dict(own["storm"], tc_initialization=dict(tc, vitals=str(_case_path(case, tc["vitals"]))))
        path = folder / "case.json"
        text = json.dumps(own, indent=2, sort_keys=True) + "\n"
        if path.is_file() and path.read_text(encoding="utf-8") != text:
            raise MovingCaseError(f"{folder} is prepared for another case or source member; give another --casedir")
        path.write_text(text, encoding="utf-8")
        files[folder] = path

    def stage(folder: Path) -> None:
        stage_case(files[folder], folder, log=lambda text: log(f"{folder.name}: {text}"))

    with ThreadPoolExecutor(max_workers=min(4, len(files))) as pool:
        list(pool.map(stage, files))
    first = None
    for folder, path in files.items():
        if first is not None:
            _share_mesh(first, folder)
        prepare_case(path, folder, geog=args.geog, threads=args.prep_threads, tile_workers=args.prep_threads,
                     log=lambda text, name=folder.name: log(f"{name}: {text}"))
        first = first or folder
    default = json.loads((Path(__file__).with_name("data") / "moving-ensemble.v1.json").read_text(encoding="utf-8"))
    physics = packaged_physics_rows(default, case)
    body = dict(schema=ROSTER_SCHEMA, source_members=len(files), members=[
        dict(id=ref.key, weight=1.0, casedir=str(folders[ref.key]), physics=physics[i % len(physics)]["id"],
             forecast_flags=physics[i % len(physics)]["forecast_flags"]) for i, ref in enumerate(refs)])
    roster = root / "members" / "roster.json"
    roster.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    log(f"moving-ensemble: {len(refs)} members from {len(files)} starts of {source['id']}; roster {roster}")
    return roster, len(refs)


__all__ = ["MAPS_STAGE", "RECEIPT", "SCHEMA", "draw_maps", "draws_maps", "fixed_window", "groups", "member_inputs",
           "record", "starts"]

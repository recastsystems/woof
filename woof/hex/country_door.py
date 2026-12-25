"""Compose existing mesh, init, forecast, products and score doors from data."""
from __future__ import annotations

from .met_names import met_name
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
import time
from datetime import datetime, timedelta
import copy
import math

from .engines import static_geog_argv
from .errors import MpasPortError
from .netcdf_lock import NETCDF

DATA = Path(__file__).with_name("data")
TABLE = DATA / "countries.v1.json"
SCHEMA = "gpuwm-hex.countries/v1"
STAGES = ("prepare", "forecast", "products", "score")
REGIONS = DATA / "regions.v1.json"


def load_row(name, table=TABLE):
    table = Path(table)
    data = json.loads(table.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise MpasPortError("country table schema differs; the row's stage bindings cannot be interpreted")
    rows = [r for r in data["countries"] if r["id"] == name]
    if len(rows) != 1:
        raise MpasPortError(f"country row {name!r} must occur exactly once")
    row = rows[0]
    for key in ("mesh", "init_source", "vertical_spec", "scorecard", "product_set"):
        if key not in row:
            raise MpasPortError(f"country row lacks {key}; its operational stages would be disconnected")
    from .init_sources import load_table, resolve_source
    resolve_source(load_table(), row["init_source"])
    if row["product_set"] not in data["product_sets"]:
        raise MpasPortError("country row names an absent product set")
    return row, data["product_sets"][row["product_set"]], table.parent



def region_request(args):
    """Geometry, views and resolution are table data; no event branching."""
    region = getattr(args, "region", None)
    point = getattr(args, "point", None)
    polygon = getattr(args, "polygon", None)
    drawn = _drawn_region(args)
    if drawn is not None and drawn["kind"] == "cap":
        # A drawn circle is the --point cap: the same geometry, the same identity and prepared mesh.
        point = f"{drawn['center_deg'][0]},{drawn['center_deg'][1]}"
        args.radius_km = float(drawn["radius_km"])
        drawn = None
    from . import mesh_ask
    try:
        generator = mesh_ask.door_generator(args)
    except mesh_ask.MeshAskRefusal as error:
        raise MpasPortError(str(error)) from error
    if not (point or polygon or drawn):
        # A registered row or region names a mesh that is already made: it keeps the generator it was
        # made with.  Geometry 2, the default since 0.6.2, applies to a region drawn at run time.
        generator = mesh_ask.generator_request({}, 1)
    if getattr(args, "geometry", None) == 2 and not (point or polygon or drawn):
        raise MpasPortError(
            "--geometry 2 builds a region drawn at run time (--point, --polygon, --ellipse or --shape); a "
            "registered row or region names a mesh that is already made, and its generator is not this door's "
            "to change")
    if not (region or point or polygon or drawn):
        return load_row(args.row, args.table)
    table = REGIONS if args.table == TABLE else args.table
    if region:
        args.row = region
        return load_row(region, table)
    data = json.loads(Path(table).read_text())
    if data.get("schema") != SCHEMA:
        raise MpasPortError("region table schema differs; geometry defaults cannot be interpreted")
    row = copy.deepcopy(data["defaults"])
    if point:
        try:
            lat, lon = [float(v) for v in point.split(",")]
        except (ValueError, TypeError) as error:
            raise MpasPortError("point must be LAT,LON") from error
        radius = getattr(args, "radius_km", None)
        if not (-90 <= lat <= 90 and -180 <= lon <= 180 and radius and math.isfinite(radius) and 0 < radius < 10000):
            raise MpasPortError("point latitude/longitude or radius is outside the finite geographic range" + (
                f"; --point takes LAT,LON, and read the other way round {lon:g},{lat:g} is a valid point"
                if not -90 <= lat <= 90 and -90 <= lon <= 90 and -180 <= lat <= 180 else ""))
        from .mesh_point import swapped_point_refusal
        swapped = swapped_point_refusal(lat, lon)
        if swapped is not None:
            raise MpasPortError(swapped)
        geometry = {"kind": "cap", "center_deg": [lat, lon], "radius_km": radius}
        half = math.degrees(radius / 6371.229)
        south, north = max(-90, lat-half), min(90, lat+half)
        longitude_half = (180.0 if south == -90 or north == 90 else
                          math.degrees(math.asin(min(1.0, math.sin(math.radians(half)) / math.cos(math.radians(lat))))))
        bounds = {"west": lon-longitude_half, "east": lon+longitude_half,
                  "south": south, "north": north}
        view = [lat, lon, radius*2, radius*2]
    else:
        geometry = drawn if drawn is not None else json.loads(polygon.read_text())
        points = geometry.get("vertices_deg", [])
        if geometry.get("kind") != "polygon" or len(points) < 3 or any(len(p) != 2 or not (-90 <= p[0] <= 90 and -180 <= p[1] <= 180) for p in points):
            raise MpasPortError("polygon needs at least three finite LAT,LON vertices")
        lats, lons = zip(*points)
        # Remove the largest empty longitude arc. A polygon around the date
        # line must not select a view centred on the opposite hemisphere.
        circular = sorted(set(value % 360 for value in lons))
        gaps = [(circular[(i+1) % len(circular)] + (360 if i == len(circular)-1 else 0) - value, i)
                for i, value in enumerate(circular)]
        gap, index = max(gaps)
        west = circular[(index+1) % len(circular)]
        east = west + 360-gap
        lat, lon = (min(lats)+max(lats))/2, ((west+east)/2+180) % 360-180
        west += lon-(west+east)/2
        east = west+360-gap
        bounds = dict(west=west, east=east, south=min(lats), north=max(lats))
        view = [lat, lon, max(100, (east-west)*111*math.cos(math.radians(lat))), max(100, (max(lats)-min(lats))*111)]
    import hashlib
    # A finer region (--fine-dx-m, with --background-km): the generator's
    # halving ladder from that background down to the asked spacing, and a
    # step of 6 s per km of it (the zoom globes' MPAS rule) where that is
    # shorter than the table's.  Part of the region's identity, so a finer
    # region never reuses a coarser one's prepared mesh.
    resolution = {}
    fine = getattr(args, "fine_dx_m", None)
    background = getattr(args, "background_km", None)
    if generator["geometry"] == 2:
        # Geometry 2 has no halving ladder: the region is built at the spacing asked on the background asked,
        # whatever their ratio (--background-fit has nothing to move).  The geometry is part of the region's
        # identity, so a geometry 2 region never reuses a geometry 1 region's prepared mesh, or the reverse.
        fine = float(fine if fine is not None else row["mesh"]["fine_dx_m"])
        background = float(background if background is not None else row["mesh"]["background_km"])
        if not 0.0 < fine / 1000.0 < background:
            raise MpasPortError(f"--fine-dx-m {fine:g} m is not finer than the {background:g} km background, so "
                                "there is nothing to refine")
        step = min(float(row["mesh"]["dt_seconds"]), 6.0 * fine / 1000.0)
        resolution = {"fine_dx_m": fine, "background_km": background, "dt_seconds": step,
                      "generator": {"geometry": 2, **({"ramp_onset": generator["ramp_onset"]}
                                                      if generator["ramp_onset"] else {})}}
    elif fine is not None or background is not None:
        from .mesh_point import ladder_rungs
        fine = float(fine if fine is not None else row["mesh"]["fine_dx_m"])
        background = float(background if background is not None else row["mesh"]["background_km"])
        fit = getattr(args, "background_fit", None)
        if fit not in (None, "exact"):
            # Any fine spacing: the fine spacing is kept and the background moves onto its halving ladder
            # (woof.hex.mesh_ask.fit_to_ladder); the move is printed, and is part of the region's identity.
            from . import mesh_ask
            try:
                moved = mesh_ask.fit_to_ladder(background, fine / 1000.0, fit)
            except mesh_ask.MeshAskRefusal as error:
                raise MpasPortError(str(error)) from error
            if moved["moved"]:
                print(f"mesh: background asked {background:g} km, built {moved['built_km']:g} km, the "
                      f"{fit} spacing the {fine:g} m region halves up to", flush=True)
            background = float(moved["built_km"])
        ladder_rungs(background, fine)
        step = min(float(row["mesh"]["dt_seconds"]), 6.0 * fine / 1000.0)
        resolution = {"fine_dx_m": fine, "background_km": background, "dt_seconds": step}
    keyed = {**geometry, **({"resolution": resolution} if resolution else {})}
    identity = "region-" + hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()[:12]
    row.update(id=identity, geometry=geometry)
    row["mesh"].update(id=identity, point_deg=[lat, lon], **resolution)
    row["scorecard"]["region"] = {**bounds, "step_degrees": 0.25}
    args.row = identity
    products = ["--no-global", "--no-mesh-view", "--region", "region=region:" + ",".join(map(str, view)), "--jobs", "2", "--frame-jobs", "1"]
    return row, products, Path(table).parent


def _drawn_region(args):
    """The region ``--ellipse`` or ``--shape`` draws (a polygon row; a drawn circle stays a cap), or None.

    THE BREAKAGE THIS PREVENTS (hrrrv5 everywhere, 2026-10-31): the site offers circle, ellipse and drawn-polygon
    regions, and the country door took only a cap (--point) or a polygon file, while ``regional`` took --ellipse and
    --shape (GeoJSON, lat_lon_box). Both doors now read the same shapes through woof.hex.mesh_shape, so an ellipse or a
    GeoJSON outline is a region on either door, on every physics suite."""
    ellipse, shape = getattr(args, "ellipse", None), getattr(args, "shape", None)
    if ellipse is None and shape is None:
        return None
    from . import mesh_shape
    try:
        return mesh_shape.parse_ellipse(ellipse) if ellipse is not None else mesh_shape.load_shape(Path(shape))
    except mesh_shape.ShapeRefusal as error:
        raise MpasPortError(str(error)) from error


def _projected_row(source):
    """The intermediate row a country region reads ``source`` through, or None for its table leads.

    A global row's mapped composition (gfs, added for TC composition and the storm merge) is not
    its boundary path: the country door requests neither, so the row keeps its posted leads and
    --boundary-interval-hours, as the regional door does (regional_door.plan, 8ceff87f). THE
    BREAKAGE THIS PREVENTS: once the TC fold gave gfs an intermediate row, every GFS country region
    dropped its hourly source endpoints for the 3-hourly composition door.
    """
    spec = source.get("intermediate") or {}
    if spec.get("backend") == "mapped-composition" and source.get("coverage", "global") == "global":
        return None
    return spec.get("row")


def producer_suite(named):
    """The forecast's suite when it initializes through its own producer row (hrrrv5, the rrfs_* suites), else None."""
    suite = named.get("suite")
    if not suite:
        return None
    from .physics_default import init_producer
    return suite if init_producer(suite) else None


def _producer_init_argv(args, value):
    """The producer's case-7 init on the cut, with the geography and the first guess's soil and surface inputs.

    The start state is the producer's own (its L60 vertical grid, RUC's nine soil levels, its static built from the
    geography with the fields the suite reads), from the start time's decoded intermediate (boundary endpoint 0), as
    ``regional`` does (regional_door._stage_init_state)."""
    argv = list(value["commands"]["producer_init"])
    from .mesh_point import resolve_geog
    argv += ["--geog", str(resolve_geog(args.geog).expanduser().absolute())]
    from .init_sources import cold_soil_init_flags, load_table, resolve_source, surface_input_init_flags
    from .regional_door import resolve_regional_source
    _, source = resolve_regional_source(value["row"]["init_source"], load_table(getattr(args, "source_table", None)))
    if source.get("cold_soil") or source.get("surface_input"):
        first = (value.get("start_endpoints") or value["boundary_endpoints"])[0]["argv"]
        decoded = json.loads((Path(first[first.index("--out-dir") + 1]) / "init-source-receipt.json").read_text())
        if source.get("cold_soil"):
            argv += cold_soil_init_flags(decoded["products"], source["cold_soil"])
        argv += surface_input_init_flags(decoded.get("surface_input"))
    met = Path(argv[argv.index("--met") + 1]).parent
    guess = _measured_first_guess(met, value["start_first_guess"])
    for key in ("nfglevels", "nfgsoillevels"):
        argv[argv.index("--" + key) + 1] = str(guess[key])
    return argv


#: The region's boundary hours, read and decoded around the region only (init_sources --remap-window): its cap, the
#: cut's reach past it (7 background cells and 30 km, coverage_refusal's margin) and BOUNDARY_WINDOW_PAD_KM more, so
#: every point the boundary interpolation reads lies inside with room. _check_boundary_window holds the cut to it.
BOUNDARY_WINDOW_PAD_KM = 500.0
#: A window whose edge would come nearer a pole than this, or would cross longitude 0 or 360 of the row's whole-
#: sphere grid, is not cut: that hour is decoded whole, as before.
BOUNDARY_WINDOW_POLE_DEG = 80.0
_KM_PER_DEG = 111.195


def boundary_window(center, radius_km, background_km):
    """(S, W, N, E) degrees around a region for its boundary hours (BOUNDARY_WINDOW_PAD_KM), or None when the window
    reaches a pole or crosses the grid's longitude seam (that hour is decoded whole)."""
    import math
    lat, lon = float(center[0]), float(center[1]) % 360.0
    reach = float(radius_km) + 7.0 * float(background_km) + 30.0 + BOUNDARY_WINDOW_PAD_KM
    half_lat = reach / _KM_PER_DEG
    south, north = lat - half_lat, lat + half_lat
    if south <= -BOUNDARY_WINDOW_POLE_DEG or north >= BOUNDARY_WINDOW_POLE_DEG:
        return None
    half_lon = reach / (_KM_PER_DEG * math.cos(math.radians(max(abs(south), abs(north)))))
    west, east = lon - half_lon, lon + half_lon
    if west < 0.0 or east >= 360.0:
        return None
    return (round(south, 4), round(west, 4), round(north, 4), round(east, 4))


def _check_boundary_window(value, cut_grid):
    """The cut's cells all lie at least one degree inside the boundary hours' window: else the region's boundaries
    would be read from fill outside it. Refuses by name (the window is the plan's own rule, so this never trips for a
    plan it made)."""
    window = value.get("boundary_window")
    if not window:
        return None
    import numpy as np
    from netCDF4 import Dataset
    with NETCDF, Dataset(str(cut_grid)) as data:
        lat = np.degrees(np.asarray(data.variables["latCell"][:], dtype=float))
        lon = np.degrees(np.asarray(data.variables["lonCell"][:], dtype=float)) % 360.0
    south, west, north, east = window
    inside = (lat > south + 1) & (lat < north - 1) & (lon > west + 1) & (lon < east - 1)
    if not bool(inside.all()):
        raise MpasPortError(f"the region's cut reaches {lat.min():.2f}..{lat.max():.2f} N, {lon.min():.2f}.."
                            f"{lon.max():.2f} E, outside its boundary window {window} less one degree; its boundary "
                            "hours would read no meteorology there")
    return {"window": window, "cells": int(lat.size), "lat": [float(lat.min()), float(lat.max())],
            "lon": [float(lon.min()), float(lon.max())]}


def boundary_stream_on(asked=None) -> bool:
    """Whether the region's boundaries stream (--boundary-stream, else $WOOF_HEX_BOUNDARY_STREAM; on by default)."""
    text = str(asked if asked is not None else os.environ.get("WOOF_HEX_BOUNDARY_STREAM", "on")).strip().lower()
    return text not in ("off", "0", "no", "false")


def _measured_first_guess(met, declared):
    """The first guess the init or the boundaries read: the row's, with the level counts measured on the files.

    A boundary met directory's endpoints (lbc_producer's source-endpoints.json) each name their decode receipt, whose
    effective_first_guess counts the levels the decode actually wrote; the boundaries read the largest, which every
    file fits under (the regional door's table stage does the same). THE BREAKAGE THIS PREVENTS (2026-11-13, the
    first hex region from ICON): ICON's 19 pressure levels plus the 8 its GFS upper-air donor adds above 30 hPa made
    27-level boundary files, and rw_mpas_lbc, told the row's 19, refused them ("raise --nfglevels to at least 27").
    """
    from .regional_door import _first_guess
    guess = _first_guess({"source": {"first_guess": declared}, "paths": {"met": str(met)}})
    endpoints = Path(met) / "source-endpoints.json"
    if endpoints.is_file():
        counts = []
        for item in json.loads(endpoints.read_text(encoding="utf-8")).get("endpoints", []):
            receipt = Path(item.get("receipt", ""))
            effective = (json.loads(receipt.read_text(encoding="utf-8")).get("effective_first_guess") or {}
                         if receipt.is_file() else {})
            if effective.get("nfglevels"):
                counts.append(int(effective["nfglevels"]))
        if counts:
            guess["nfglevels"] = max(int(guess["nfglevels"]), max(counts))
    return guess


def region_generator_words(row):
    """The generator's words for a region row's mesh: nothing for geometry 1, the row's own under geometry 2."""
    asked = _region_ask(row)
    return [] if asked is None else list(asked["generator"]["words"])


def _region_ask(row):
    """A geometry 2 region as the mesh row it is (woof.hex.mesh_ask): one zone, the region's own outline, at the
    spacing asked on the background asked.  None for geometry 1."""
    generator = row["mesh"].get("generator")
    if not generator or int(generator.get("geometry", 1)) != 2:
        return None
    from . import mesh_ask
    mesh = row["mesh"]
    try:
        return mesh_ask.expand({"kind": mesh_ask.ROW_KIND, "name": row["id"], "background_km": mesh["background_km"],
                                "zones": [{"name": "region", "shape": row["geometry"], "fine_dx_m": mesh["fine_dx_m"]}],
                                "generator": dict(generator)})
    except mesh_ask.MeshAskRefusal as error:
        raise MpasPortError(str(error)) from error


def region_specification(row):
    """Use the generator's admitted halving ladder for table resolution."""
    from .mesh_point import ladder_spec, ladder_rungs
    mesh = row["mesh"]
    asked = _region_ask(row)
    if asked is not None:
        return asked["spec"]
    if row["geometry"]["kind"] == "cap":
        return ladder_spec(tuple(row["geometry"]["center_deg"]), fine_dx_m=mesh["fine_dx_m"],
            radius_km=row["geometry"]["radius_km"], background_km=mesh["background_km"], name=row["id"])
    # A drawn region (--polygon) takes the regional door's grown halving ladder, rung for rung as a cap does.
    # THE BREAKAGE THIS PREVENTS (one-card shape check, eight-card system 2026-10-29 06:05-06:16Z, re-run on an RTX 4090 host 07:09Z with
    # the hex 0.4.10 generator): `country --polygon CONUS --fine-dx-m 3000 --background-km 96` (and 120 -> 3.75 km)
    # wrote ONE region with the table default's 540 km ramp (18 x its 30 km), whatever --fine-dx-m asked. The ramp is
    # a tanh centred on the outline, so a polygon a couple of ramps deep never reads its spacing to 0.1 % anywhere:
    # rw_mpas_mesh found no level-5 plateau (PLATEAU 5 0 0) and refused ("level 5 (h_l = 3.0 km) missed its
    # delivery contract: ... median = 0.9589"), and a polygon small enough to pass got cells well above the asked
    # spacing near its edge. shape_ladder_spec grows the outline by one fine ramp (18 x fine) and nests each
    # coarser rung outside it, so the whole drawn area is at the asked spacing.
    from .mesh_point import DEFAULT_RING_FACTOR, DEFAULT_TRANSITION_FACTOR
    from .mesh_shape import shape_ladder_spec
    return shape_ladder_spec(row["geometry"], rungs_km=ladder_rungs(mesh["background_km"], mesh["fine_dx_m"]),
        background_km=mesh["background_km"], transition_factor=DEFAULT_TRANSITION_FACTOR,
        ring_factor=DEFAULT_RING_FACTOR, name=row["id"])


def _suite_parent_init(value, parent_init, mesh):
    """The parent init completed for the planned forecast's physics suite, or None when it needs nothing.

    THE BREAKAGE THIS PREVENTS (3 km region from GFS 2026-10-23 18Z f348 with
    rrfs_v2_dev, 2026-10-24): RUC integrates 9 soil levels, the init
    writes Noah's 4, and the forecast door replays the soil from the init's
    recorded source analysis -- which a CUT init does not carry, so every
    RRFS-shape region refused ("ruc needs 9 soil levels; mesh.init.nc has 4 and
    no source-analysis provenance").  The parent init still has its provenance:
    complete it for the suite here (soil replayed from the source analysis,
    the suite's species initialized) and cut that, so the region's init is the
    suite's from the start.
    """
    from .global_door import forecast_arg_physics
    forecast = [str(a) for a in value["commands"]["forecast"]]
    named = forecast_arg_physics([a.split("=", 1)[1] if a.startswith("--forecast-arg=") else a for a in forecast])
    if "suite" not in named:
        return None
    from .physics_suites import load_table
    if named["suite"] in set(load_table().get("mpasphys_v842", {}).get("suite_routes", {})):
        # An MPAS-A v8.4.2 suite runs from the plain init (case-7 fields, Noah's four soil levels; the forecast
        # allocates the suite's species), so there is nothing to complete. THE BREAKAGE THIS PREVENTS: the ArWen
        # column seam below refused convection_permitting ("config_radt_cld_scheme='cld_fraction' is refused"),
        # so every `country --forecast-arg=--physics-suite=convection_permitting` region stopped after its init.
        return None
    overrides = []
    for i, item in enumerate(forecast):
        text = item.split("=", 1)[1] if item.startswith("--forecast-arg=") else item
        if text == "--physics" and i + 1 < len(forecast):
            overrides.append(tuple(forecast[i + 1].split("=", 1)))
        elif text.startswith("--physics="):
            overrides.append(tuple(text.split("=", 1)[1].split("=", 1)))
    from .physics_suites import resolve_physics
    from .init_physics import prepare_forecast_init
    physics = resolve_physics(named["suite"], overrides or None, mesh=mesh["id"],
                              nominal_dx_m=mesh.get("fine_dx_m")).receipt()
    out = Path(parent_init).with_name("init.suite.nc")
    for stale in (out, out.with_name(out.name + ".provenance.json")):
        stale.unlink(missing_ok=True)
    prepared, receipt = prepare_forecast_init(Path(parent_init), out, physics, None)
    return Path(prepared) if receipt is not None else None


class _SourceBesideMesh:
    """The source's fetch and decode, running from the start of the preparation until its own stage joins them.

    THE BREAKAGE THIS PREVENTS (hrrrv5 regional region from IFS, build host, 2026-10-31): 13 s of decode (25 s and 186 s on
    a loaded build host) after the mesh, static and cut had finished, while the card waited; they read no mesh. Each lead
    is its own process, so a door that stops early stops them, and a failure reads as before at the stage that joins.
    """

    def __init__(self, commands, met_dir, workers, produce, stream=False):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        self.stopped = threading.Event()
        self.running = []
        # One lock for starting and stopping: an endpoint started as stop() runs is either never started or signalled.
        # THE BREAKAGE THIS PREVENTS (fold check of hex-region-stream-0706, 12 Dec 2026): a download that passed the
        # stopped check but was not yet listed outlived stop(), in its own session, and held the door's exit.
        self.lock = threading.Lock()
        self.ready = {item["valid_time"]: threading.Event() for item in commands if isinstance(item, dict)}
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="boundary-endpoints")
        self.future = pool.submit(produce, commands, met_dir, workers=workers, runner=self.run,
                                  on_ready=lambda item, record: self.ready[item["valid_time"]].set(),
                                  **({"stream": True} if stream else {}))
        pool.shutdown(wait=False)

    def wait(self, valid_time):
        """Block until the endpoint at ``valid_time`` is decoded and verified (or the source stage has ended).

        THE BREAKAGE THIS PREVENTS (hex 0.4.14 both-routes matrix, RED 3, 2026-11-06): endpoint 0 decodes into
        parent/init, and the init stage ran its own full init-source into the same directory beside it, so two
        processes wrote parent/init/MET:<start> and the endpoint's digest check read the other writer's file
        ("boundary intermediate digest differs"). The init now waits here and builds with --from-decoded."""
        event = self.ready[valid_time]
        while not event.wait(0.05):
            if self.future.done():
                self.future.result()  # the endpoint's own failure, named where it happened
                return

    def run(self, argv):
        with self.lock:
            if self.stopped.is_set():
                return 1
            process = subprocess.Popen([sys.executable, "-m", "woof.hex.cli", *argv], start_new_session=True)
            self.running.append(process)
        return process.wait()

    def stop(self):
        with self.lock:
            self.stopped.set()
            running = list(self.running)
        for process in running:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass


def refuse_producer_geog_missing(args, value):
    """A producer suite's start (hrrrv5, the rrfs_* suites) builds its own static from the geography: read that the
    geography holds its datasets before any source hour is fetched.

    THE BREAKAGE THIS PREVENTS (a front-door run of the sealed 0.6.0 candidate, 2026-11-15): on a machine whose
    geography held the door's own datasets but not the fork static's (MODIS 15 s land use among them), ``country
    --source icon --forecast-arg=--physics-suite=hrrrv5`` built the mesh and fetched and decoded seven ICON hours
    (186 s, 5.1 GB) before the init, the last stage of the preparation, named the missing datasets. A region with
    its own ``--static`` is left to the init, which reads whether that file already carries the fork's fields."""
    command = value["commands"].get("producer_init")
    if not command or getattr(args, "static", None):
        return
    from .mesh_point import resolve_geog
    from .mpasphys.rrfs.cold_start_rrfs import (producer_for_suite, refuse_missing_static_geog,
                                                stage_missing_static_geog)

    def word(flag):
        return command[command.index(flag) + 1] if flag in command else None
    found = producer_for_suite(word("--physics-suite"), pin_set=word("--physics-pin-set"))
    if found is None:
        return
    root = resolve_geog(args.geog).expanduser().absolute()
    # The datasets the fork static adds (MODIS 15 s land use) are fetched from their pinned public source first
    # (render-anywhere item 2); only what cannot be fetched is refused.
    stage_missing_static_geog(found[1], root, word("--deep-soil-temperature"))
    refuse_missing_static_geog(found[1], root, word("--deep-soil-temperature"))


def _blend_start(args, value, status):
    """The blend row's inside source over the region's start, in place (regional_door.blend_over_start)."""
    from .cli import main
    from .regional_door import RegionalRefusal, blend_over_start

    root, blend = args.work_dir.resolve(), value["blend"]
    # The suite the outside start was made for: RUC's start has nine soil levels, and an inside half made without the
    # suite has Noah's four, so a blend on rrfs_v2_dev stopped at their soil.
    start = value["commands"].get("producer_init") or value["commands"]["init"]
    try:
        return blend_over_start(
            blend["source"], value["row"]["init_source"], cycle=args.cycle, lead=int(getattr(args, "lead_hours", 0) or 0),
            grid=root / "mesh.grid.nc", static=root / "mesh.static.nc", init=Path(value["paths"]["init"]),
            out_dir=root / "blend", member=blend["member"], outside_member=blend["outside_member"],
            workers=args.endpoint_workers, geog=args.geog, run=main, note=status.note,
            suite=start[start.index("--physics-suite") + 1] if "--physics-suite" in start else None)
    except RegionalRefusal as error:
        raise MpasPortError(str(error)) from None


def _prepare_region(args, value, status, state=None):
    from .lbc_producer import produce_source_endpoints
    refuse_producer_geog_missing(args, value)   # before the first source hour is fetched
    args.endpoint_workers = country_endpoint_workers(getattr(args, "endpoint_workers", None))
    streamed = bool(value.get("boundary_stream")) and state is not None
    source = _SourceBesideMesh(value["boundary_endpoints"], args.work_dir.resolve() / "boundary-met",
                               args.endpoint_workers, produce_source_endpoints, stream=streamed)
    kept = False
    try:
        result = _prepare_region_stages(args, value, status, source, state if streamed else None)
        # A streamed region's later hours keep coming while its forecast runs (_end_boundary_stream stops them).
        kept = streamed and result == 0 and "boundary_stream" in state
        return result
    finally:
        if not kept:
            source.stop()


def _prepare_region_stages(args, value, status, source, state=None):
    from .lbc_producer import produce_source_endpoints
    from .cli import main
    from . import mesh_rows
    from .mesh_point import admit_pair
    from .engines import resolve, ENGINES
    from .prep_store import run_or_fetch
    root = args.work_dir.resolve()
    parent = root / "parent"
    parent.mkdir(exist_ok=True)
    from .lbc_producer import atomic_json
    timings = {"schema": "gpuwm-hex.region-preparation/v1", "stages": {},
        "parallelism": {"endpoint_workers": args.endpoint_workers,
                        "rayon_threads": os.environ.get("RAYON_NUM_THREADS", "engine default")}}
    def measured(name, action):
        started = time.monotonic()
        status.note(name)
        stage = timings["stages"][name] = {}
        try:
            result = action()
            if isinstance(result, int):
                stage["returncode"] = result
            return result
        except Exception as error:
            stage["error"] = str(error)
            raise
        finally:
            stage["seconds"] = time.monotonic() - started
            atomic_json(root / "region-preparation-receipt.json", timings)
    row, mesh = value["row"], value["row"]["mesh"]
    spec = Path(value["paths"]["spec"])
    specification = region_specification(row)
    spec.write_text(json.dumps(specification))
    (root / "region.json").write_text(json.dumps(row["geometry"]))
    def engine(name):
        return str(resolve(next(e for e in ENGINES if e.name == name)))
    grid, static = parent / "mesh.grid.nc", parent / "mesh.static.nc"
    # A file at the destination is not evidence for this request. The store
    # keys the current geometry/engine and grid/geography before reusing bytes.
    measured("mesh", lambda: run_or_fetch([engine("rw_mpas_mesh"), "--spec", str(spec), "--out", str(grid),
                      "--receipt", str(parent / "mesh-receipt.json"), "--clobber", *region_generator_words(row)]))
    # The parent's static from the cut's halo and the parent's terrain (woof.hex.region_static: a new box spent
    # 15.5 min here building the whole parent globe's static for a 600 km region); the whole parent's static
    # only when the halo does not hold.
    from .region_static import build_parent_static
    from .albedo_place import builder_words
    center = mesh.get("point_deg") or row["geometry"].get("center_deg")
    form = builder_words(getattr(args, "forecast_arg", None))

    def halo_static():
        if not center:
            return {"built": False, "why": "the region row names no centre to build a halo around"}
        try:
            return build_parent_static(
                parent_grid=grid, region=root / "region.json", center_deg=tuple(center), geog=args.geog,
                mesh_exe=Path(engine("rw_mpas_mesh")), static_exe=Path(engine("rw_mpas_static")), out=static,
                receipt=parent / "static-receipt.json", work=parent, run=lambda argv: run_or_fetch([*argv, *form]))
        except Exception as error:  # the whole parent's static below still builds the region, as before
            return {"built": False, "why": f"{type(error).__name__}: {error}"}
    halo = measured("halo-static", halo_static)
    timings["halo_static"] = {k: v for k, v in halo.items() if k not in ("halo_checks", "assembly")}
    if not halo["built"]:
        print(f"woof hex country: the region's halo static was not used ({halo.get('why')}); building the "
              f"whole parent's static", file=sys.stderr)
        measured("static", lambda: run_or_fetch([engine("rw_mpas_static"), "--grid", str(grid), *form,
                          *static_geog_argv(args.geog), "--out", str(static),
                          "--receipt", str(parent / "static-receipt.json"), "--clobber"]))
    producer = "producer_init" in value["commands"]
    if not producer:
        # A producer suite (hrrrv5) starts from its own case 7 on the cut below, so the parent's v8.4.2 init is
        # neither built nor cut: the start time's intermediate comes from boundary endpoint 0's decode.
        status.note("initializing the global parent from the selected source")
        if "--from-decoded" in value["commands"]["init"]:
            # One writer of parent/init: boundary endpoint 0 decodes the start time there beside the mesh, and the
            # init builds from that decode once it is verified (_SourceBesideMesh.wait).
            measured("start-decode", lambda: source.wait(value["boundary_endpoints"][0]["valid_time"]))
        rc = measured("init", lambda: main(value["commands"]["init"]))
        if rc:
            return rc
        suite_init = measured("suite-init", lambda: _suite_parent_init(value, parent / "init" / "init.nc", mesh))
        if suite_init is not None:
            cull = list(value["commands"]["cull"])
            cull[cull.index("--parent-init") + 1] = str(suite_init)
            value["commands"]["cull"] = cull
    rc = measured("cull", lambda: main(value["commands"]["cull"]))
    if rc:
        return rc
    admission = measured("parent-admission", lambda: admit_pair(grid, static, fine_dx_m=mesh["fine_dx_m"]))
    registered = mesh_rows.describe_generated(name=mesh["id"] + "-parent", grid=grid, static=static,
        spec_path=spec, generator_receipt=parent / "mesh-receipt.json", static_receipt=parent / "static-receipt.json",
        point_deg=tuple(mesh["point_deg"]), fine_dx_m=mesh["fine_dx_m"], core_radius_km=mesh["core_radius_km"],
        background_km=mesh["background_km"], dt_seconds=mesh["dt_seconds"], n_levels=mesh["n_levels"], admission=admission)
    cut_admission = measured("regional-admission", lambda: admit_pair(root / "mesh.grid.nc", root / "mesh.static.nc", fine_dx_m=mesh["fine_dx_m"]))
    # The RRFS-shape suite's GSL drag reads the cut mesh's own orographic statistics (woof.hex.ugwp_oro).
    from .ugwp_oro import prepare_for_forecast
    measured("ugwp-oro-data", lambda: prepare_for_forecast(value["commands"]["forecast"], root / "mesh.grid.nc", args.geog))
    cut = mesh_rows.describe_cull(name=mesh["id"], parent=registered, grid=root / "mesh.grid.nc", static=root / "mesh.static.nc",
        cull_receipt=root / "mesh.cull.json", cull_region=row["geometry"], cull_pad_scale=1.0,
        lbc_source=f"{row['init_source']} source table endpoints in {root / 'lbc'}", admission=cut_admission,
        dt_seconds=mesh["dt_seconds"])
    mesh_rows.write_rows(root / "mesh-rows.json", [registered, cut])
    if not producer:
        # THE BREAKAGE THIS PREVENTS (a 12 km region from GFS on rrfs_v2_dev, 22 Dec 2026): the rows were written with
        # Noah's four soil levels whatever the start held, and the forecast door refuses a RUC region whose row says
        # four, so every such region stopped after its preparation. The start's own counts, as `regional` stamps them.
        from .regional_door import _sync_mesh_rows_to_init
        _sync_mesh_rows_to_init(root / "mesh-rows.json", root / "mesh.init.nc", log=status.note)
    if value.get("boundary_window"):
        timings["boundary_window"] = measured("boundary-window",
                                              lambda: _check_boundary_window(value, root / "mesh.grid.nc"))
    if value.get("blend") and not producer:
        measured("blend", lambda: _blend_start(args, value, status))
    if state is not None:
        return _start_boundary_stream(args, value, source, state, timings, measured)
    measured("boundary-endpoints", source.future.result)
    if value.get("start_endpoints"):
        measured("start-endpoint", lambda: produce_source_endpoints(
            value["start_endpoints"], root / "start-met", workers=args.endpoint_workers))
    for name in ("start_intermediate", "boundary_intermediate"):
        if name in value["commands"]:
            rc = measured(name, lambda: main(value["commands"][name]))
            if rc:
                return rc

    if producer:
        # THE BREAKAGE THIS PREVENTS (hrrrv5 physics on regular regions, 2026-10-31): the door built hex's own
        # 55-level v8.4.2 start state, completed RUC's nine soil levels with the ArWen seam, and wrote v8.4.2
        # boundaries, so the RRFS route found none of the fields NOAA's registry declares and every
        # `country --forecast-arg=--physics-suite=hrrrv5` region died as its forecast started (KeyError 'nscat' in
        # pool_v842, from GFS and from IFS). The producer's case 7 on the cut and its case 9 boundaries, as
        # `regional` does, are the state the suite's route reads.
        Path(value["paths"]["init"]).parent.mkdir(parents=True, exist_ok=True)
        rc = measured("producer-init", lambda: main(_producer_init_argv(args, value)))
        if rc:
            return rc
        if value.get("blend"):
            measured("blend", lambda: _blend_start(args, value, status))
        command = value["commands"]["producer_init"]
        _carry_surface(Path(value["paths"]["init"]), row_id=row["init_source"],
                       suite=command[command.index("--physics-suite") + 1], cycle=args.cycle,
                       lead=int(getattr(args, "lead_hours", 0) or 0))
    boundary = list(value["commands"]["lbc"])
    guess = _measured_first_guess(root / "boundary-met", value["boundary_first_guess"])
    boundary[boundary.index("--nfglevels") + 1] = str(guess["nfglevels"])
    timings.update(source=row["init_source"], cycle=args.cycle,
                   boundary_source=value["boundary_source"], boundary_cycle=value["boundary_cycle"],
                   start_first_guess=_measured_first_guess(root / ("start-met" if value.get("split_boundary") else "boundary-met"),
                                                         value["start_first_guess"]),
                   boundary_first_guess=guess)
    return measured("lbc", lambda: main(boundary))


def _carry_surface(init: Path, **start) -> dict | None:
    """HRRR's surface on the finished start. A refusal removes the start, as in ``regional``: the carry may have written a part
    of it, and a start left there would look whole."""
    from .hrrr_surface_carry import CarryRefusal, start_carry
    try:
        return start_carry(init, **start)
    except CarryRefusal:
        init.unlink(missing_ok=True)
        raise


#: Boundary hours a streamed region has ready before its forecast starts: the start and the next hour, the two files
#: the forecast's first step interpolates between (lbc_stream.initial_paths waits for the same two).
STREAM_FIRST_HOURS = 2
#: How long the preparation waits for those two boundary files once their intermediates are in (rw_mpas_lbc on the
#: cut, seconds a file); a producer that writes neither in this time is refused by name.
STREAM_FIRST_LBC_SECONDS = 900.0


def _streamed_first_guess(value, items):
    """_measured_first_guess for a streamed series, from the hours already decoded (``items``): every hour of one
    row and cycle decodes the same levels, and a later hour with more is refused by rw_mpas_lbc by name."""
    from .regional_door import _first_guess
    root = Path(value["paths"]["spec"]).parent
    guess = _first_guess({"source": {"first_guess": value["boundary_first_guess"]},
                          "paths": {"met": str(root / "boundary-met")}})
    for item in items:
        argv = item["argv"]
        receipt = Path(argv[argv.index("--out-dir") + 1]) / "init-source-receipt.json"
        effective = (json.loads(receipt.read_text(encoding="utf-8")).get("effective_first_guess") or {}
                     if receipt.is_file() else {})
        if effective.get("nfglevels"):
            guess["nfglevels"] = max(int(guess["nfglevels"]), int(effective["nfglevels"]))
    return guess


def _start_boundary_stream(args, value, source, state, timings, measured):
    """The end of a streamed region's preparation: its first STREAM_FIRST_HOURS boundary files are written and the
    rest follow while the forecast runs (`lbc --stream` over the hours the endpoints publish one by one; the forecast
    reads each file as its clock reaches it, lbc_stream.wait_file).

    THE BREAKAGE THIS PREVENTS (hex region from ICON, 100 km at 3 km, 24 h; a recorded gate run on a
    cold box, 12 Dec 2026): the preparation waited for all 25 hourly boundary hours, 121 whole-globe DWD objects
    each, before the first boundary file was written, so "Preparing the region" took 439 s and the first map 622 s
    against the site's 300 s. A failed hour, or one later than the waits allow, refuses the forecast by name
    (lbc-failed.json); it never runs on a frozen boundary."""
    import shutil
    import threading
    from .cli import main
    from .lbc_stream import atomic_json as ready_json, wait_file
    root = args.work_dir.resolve()
    first = value["boundary_endpoints"][:STREAM_FIRST_HOURS]
    measured("first-boundary-hours", lambda: [source.wait(item["valid_time"]) for item in first])
    for item in first:
        if not source.ready[item["valid_time"]].is_set():
            source.future.result()      # the endpoint's own failure, named where it happened
            raise MpasPortError(f"boundary hour {item['valid_time']} was not published")
    guess = _streamed_first_guess(value, first)
    boundary = list(value["commands"]["lbc"])
    boundary[boundary.index("--nfglevels") + 1] = str(guess["nfglevels"])
    boundary.append("--stream")
    every = int(value.get("boundary_stream_interval_hours") or 1)
    if every != 1:
        boundary += ["--stream-interval-hours", str(every)]
    lbc_dir = Path(boundary[boundary.index("--out-dir") + 1])
    if lbc_dir.exists():
        shutil.rmtree(lbc_dir)          # an earlier attempt's files and failure marker are not this series'
    lbc_dir.mkdir(parents=True)
    outcome: dict = {}

    def produce():
        try:
            outcome["returncode"] = main(boundary)
        except BaseException as error:  # noqa: BLE001 - said in lbc-failed.json, which the forecast reads
            outcome["error"] = str(error) or type(error).__name__
        if outcome.get("returncode") or outcome.get("error"):
            failed = lbc_dir / "lbc-failed.json"
            if not failed.exists():
                # A file of its own temporary name: the writer's own attempt may have left lbc-failed.json.partial
                # behind (a full disk), and a second open of that name refused, so the forecast waited 1800 s
                # (fold check of hex-region-stream-0706, 12 Dec 2026).
                try:
                    from .lbc_producer import atomic_json_replace
                    atomic_json_replace(failed, {"error": outcome.get("error")
                                                 or f"lbc --stream exited {outcome['returncode']}"})
                except OSError as error:
                    outcome["marker_error"] = str(error)
    thread = threading.Thread(target=produce, name="boundary-stream", daemon=True)
    thread.start()
    measured("lbc-first-hours", lambda: [wait_file(lbc_dir, item["valid_time"], timeout=STREAM_FIRST_LBC_SECONDS,
                                                   stage="prep.lbc.wait") for item in first])
    timings.update(source=value["row"]["init_source"], cycle=args.cycle,
                   boundary_source=value["boundary_source"], boundary_cycle=value["boundary_cycle"],
                   start_first_guess=guess, boundary_first_guess=guess,
                   boundary_stream={"hours": len(value["boundary_endpoints"]), "ready_before_forecast": len(first)})
    atomic_json_receipt(root / "region-preparation-receipt.json", timings)
    state["boundary_stream"] = {"source": source, "thread": thread, "outcome": outcome, "lbc_dir": lbc_dir,
                                "met_dir": root / "boundary-met", "timings": timings,
                                "receipt": root / "region-preparation-receipt.json"}
    return 0


def atomic_json_receipt(path, document):
    """The preparation receipt, replaced whole (it is rewritten as the streamed hours finish)."""
    path = Path(path)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(partial, path)


def _end_boundary_stream(state, forecast_ok):
    """After a streamed region's forecast: its producers are stopped (they are done when the forecast read every
    hour) and the preparation receipt names how the stream ended. A forecast that failed or stopped leaves no
    download or boundary writer running behind it."""
    stream = state.pop("boundary_stream", None)
    if stream is None:
        return None
    source, thread = stream["source"], stream["thread"]
    if forecast_ok:
        thread.join(timeout=60)
        try:
            source.future.result(timeout=60)
        except Exception:  # noqa: BLE001 - the forecast already read every hour it needed; said below
            pass
    source.stop()
    ended = {"forecast_ok": bool(forecast_ok), "lbc": dict(stream["outcome"]) or {"running": thread.is_alive()},
             "endpoints": ("done" if source.future.done() and source.future.exception() is None
                           else f"{type(source.future.exception()).__name__}: {source.future.exception()}"
                           if source.future.done() else "stopped")}
    if not forecast_ok:
        # Why the boundary series stopped, in the words the preparation used to stop with (stream_refusal).
        from .lbc_producer import ENDPOINTS_FAILED
        failed = Path(stream.get("met_dir") or "") / ENDPOINTS_FAILED
        try:
            words = json.loads(failed.read_text(encoding="utf-8")) if failed.is_file() else {}
        except (OSError, ValueError):
            words = {}
        if words.get("message"):
            ended["endpoint_failed"] = words["message"]
    stream["timings"]["boundary_stream"] = {**stream["timings"].get("boundary_stream", {}), "ended": ended}
    atomic_json_receipt(stream["receipt"], stream["timings"])
    return ended


def stream_refusal(ended) -> str | None:
    """The sentence a streamed region stops with when its boundary series did: the failed endpoint's own exit
    ("boundary source endpoint 2026-12-12_09:00:00 exited 2", exactly as the preparation refused before streaming), else
    the boundary writer's own error. None when the forecast failed for another reason.

    THE BREAKAGE THIS PREVENTS (fold check of hex-region-stream-0706, 12 Dec 2026): a boundary hour that failed mid-forecast
    reached the run as the forecast's nested JSON ("boundary producer failed: {\\"error\\": ...}"), which the worker
    neither read back to the endpoint's own sentence nor classed as transient, so a DWD 503 that the old order retried
    (and recovered from) failed the run for good."""
    if not ended or ended.get("forecast_ok"):
        return None
    if ended.get("endpoint_failed"):
        return str(ended["endpoint_failed"])
    lbc = ended.get("lbc") or {}
    if lbc.get("error"):
        return f"the boundary writer stopped: {lbc['error']}"
    if lbc.get("returncode"):
        return f"the boundary writer exited {lbc['returncode']}"
    return None

def country_endpoint_workers(requested=None, cpus=None) -> int:
    """Source hours a region downloads and decodes at once: ``--endpoint-workers`` when given, else half the CPUs this
    process may use (affinity and cgroup quota), at least 2 and at most 8: the regional door's rule for its leads
    (regional_door._table_decode_workers), so both region doors read their source alike.

    THE BREAKAGE THIS PREVENTS (WOOF hex regions, 2026-11-13): the country door read two source hours at a time on
    every host, so an ICON region on a 16-vCPU box waited on two DWD downloads at a time (DWD serves each download
    slowly) and an ERA5 region on two whole-globe downloads at a time, while the CPUs had room for more. Measured on
    a test host held to 16 cores, 6 h regions, seconds from the start until the six boundary hours were ready: ICON
    (2026-11-13 12Z, r 1200 km) 426 and 482 at 2 at once, 323 at 4, 233 at 8; ERA5 (2011-04-26 06Z, r 2650 km, on a
    home line that tops out near 90 MB/s) 399 to 534 at 2, 444 at 4, 380 to 475 at 8, no clear gain on that line.
    Peak anonymous memory at 8: 12.2 GiB (ICON), 17.2 GiB (ERA5). The boundary files are byte-identical at 2, 4 and 8."""
    if requested is not None:
        if requested < 1:
            raise MpasPortError("endpoint workers must be positive")
        return int(requested)
    if cpus is None:
        from .cpu_budget import available_cpus
        cpus = available_cpus()
    return max(2, min(8, int(cpus) // 2))


def plan(args):
    args.endpoint_workers = country_endpoint_workers(getattr(args, "endpoint_workers", None))
    from .mesh_point import no_effect_lines
    for line in no_effect_lines(args):
        print(f"country: {line}", file=sys.stderr, flush=True)
    if str(args.cycle).lower() == "latest":
        # The newest cycle of the row's own source that holds the run and, where they are its own, its edges.
        from .init_sources import load_table as _sources
        from .regional_door import RegionalRefusal, _ruc_soil_row, newest_cycle, resolve_regional_source as _resolve
        row, _products, _data = region_request(args)
        _, source = _resolve(getattr(args, "source", None) or row["init_source"],
                             _sources(getattr(args, "source_table", None)))
        source = _ruc_soil_row(args, _sources(getattr(args, "source_table", None)), source)
        try:
            newest_cycle(args, source, args.hours if "geometry" in row else 0)
        except RegionalRefusal as error:
            raise MpasPortError(str(error)) from error
    try:
        issued = datetime.strptime(args.cycle, "%Y-%m-%dT%H")
    except ValueError as error:
        raise MpasPortError("country cycle must be YYYY-MM-DDTHH; it determines the init's valid time") from error
    lead = int(getattr(args, "lead_hours", 0) or 0)
    if lead < 0:
        raise MpasPortError(f"--lead-hours {lead} is negative; it is the forecast hour of --cycle the run starts from")
    if not 0.0 < float(args.hours) < float("inf"):
        raise MpasPortError(f"--hours {args.hours:g} is not a forecast length: pass a number of hours above 0. Nothing was "
                            "built or downloaded.")
    row, products, data_dir = region_request(args)
    from .init_sources import load_table, resolve_source
    if "geometry" in row:
        region_specification(row)  # Reject invalid table resolution before acquisition.
        if args.grid or args.static or args.init:
            raise MpasPortError("region geometry prepares its own parent and cull; grid/static/init overrides cannot identify that chain")
    source_table = load_table(getattr(args, "source_table", None))
    from .regional_door import resolve_regional_source
    _, source = resolve_regional_source(getattr(args, "source", None) or row["init_source"], source_table)
    from .regional_door import _ruc_soil_row
    source = _ruc_soil_row(args, source_table, source)
    from .init_sources import require_engine_for
    require_engine_for(source)
    row = copy.deepcopy(row)
    blend = blend_member = None
    member = getattr(args, "member", None)
    if "geometry" in row and source.get("blend"):
        # A blend row has no first guess and no boundary cadence of its own: the region runs its outside row for the
        # start and the edges, and its inside source is laid over that start before the boundaries (_blend_start),
        # as `regional` does.
        from .regional_door import RegionalRefusal, blend_halves
        blend = source["id"]
        try:
            source, blend_member, member = blend_halves(source, member, getattr(args, "outside_member", None), source_table)
        except RegionalRefusal as error:
            raise MpasPortError(str(error)) from None
        require_engine_for(source)
    row["init_source"] = source["id"]
    # The run and lead of the region's own start: a blend's outside half may come from an earlier run than its inside half,
    # which keeps --cycle and --lead-hours (_blend_start).
    run_cycle = args.cycle
    if blend is not None:
        from .regional_door import outside_run
        ordered = issued, lead
        try:
            issued, lead = outside_run(blend, source, issued, lead, boundary_source=getattr(args, "boundary_source", None),
                                       boundary_cycle=getattr(args, "boundary_cycle", None), source_table=source_table)
        except RegionalRefusal as error:
            raise MpasPortError(str(error)) from None
        run_cycle = args.cycle if ordered == (issued, lead) else f"{issued:%Y-%m-%dT%H}"
    if "geometry" not in row and source.get("coverage") == "limited_area":
        raise MpasPortError(f"{source['id']} covers a limited area; choose a country with regional geometry")
    if "geometry" not in row and (getattr(args, "boundary_source", None) or getattr(args, "boundary_cycle", None)):
        raise MpasPortError("boundary source and cycle apply to a country with regional geometry")
    from .global_door import forecast_arg_physics
    from .init_sources import admit_column_top, admit_cycle
    admit_cycle(source, issued)
    admit_column_top(source, issued, forecast_arg_physics(getattr(args, "forecast_arg", None)).get("suite"))
    root = args.work_dir.resolve()
    mesh = row["mesh"]
    grid = args.grid or root / "mesh.grid.nc"
    static = args.static or root / "mesh.static.nc"
    init = args.init or root / "init" / "init.nc"
    spec = (root / "region-mesh.spec.json" if "geometry" in row else (data_dir / mesh["spec"]).resolve())
    vertical = (data_dir / row["vertical_spec"]).resolve()
    # The run starts at the cycle's forecast hour --lead-hours (0: the cycle itself): the init is that hour's
    # forecast and every boundary endpoint reads the same cycle further on (lbc_producer.source_endpoint_commands).
    start = (issued + timedelta(hours=lead)).strftime("%Y-%m-%d_%H:00:00")
    issued_label = f"{run_cycle} f{lead:03d}" if lead else run_cycle
    common = ["--grid", str(grid), "--static", str(static)]
    initialization = ["init-source", "--source", row["init_source"], "--cycle", run_cycle,
                      "--out-dir", str(root / "init"), *common, "--vertical-spec", str(vertical)]
    if lead:
        initialization += ["--lead-hours", str(lead)]
    for staged in args.staged:
        initialization += ["--staged", str(staged)]
    if getattr(args, "source_table", None):
        initialization += ["--table", str(args.source_table)]
    if member is not None:
        initialization += ["--member", str(member)]
    if getattr(args, "earth2_input", None) is not None:
        initialization += ["--earth2-input", str(Path(args.earth2_input).expanduser().absolute())]
    # A named suite (--forecast-arg=--physics-suite=NAME) takes the step the forecast door gives that
    # suite, as the global door does (global_door.forecast_physics_arm): the mesh's own --dt is the
    # ArWen column's and is not passed beside it.
    from .global_door import forecast_arg_physics
    from .physics_default import ensure
    # No physics named: the hex default MPAS suite by mesh (woof.hex.physics_default), written here so the
    # step rule below and the region's init completion see the suite the forecast runs.
    extra = ensure([str(item) for item in getattr(args, "forecast_arg", None) or ()], mesh.get("fine_dx_m"))
    from .mpasphys.forecast_v842 import forecast_args_slot_refusal
    refusal = forecast_args_slot_refusal(extra, limited_area=True, nominal_dx_m=mesh.get("fine_dx_m"))
    if refusal is not None:
        # The forecast door's own refusal, read before the mesh and any download, as `regional` and `global` read it.
        raise MpasPortError(refusal + " Nothing was built or downloaded.")
    named = forecast_arg_physics(extra)
    from .physics_default import say
    say("country", getattr(args, "forecast_arg", None), mesh.get("fine_dx_m"))
    # The cold init is built for the profile the forecast runs: a named profile's init row (hrrr-like and
    # hrrr-like-aerosol take nc, nifa and nwfa from the monthly aerosol climatology) is forwarded to init-source, as
    # the point and zoom-globe doors forward it (mesh_plan_door, physics_default.init_flags). THE BREAKAGE THIS
    # PREVENTS (2026-11-15, a 12 km region from GFS with --forecast-arg=--physics-profile=hrrr-like): the region
    # prepared for 84 s, its init had no aerosol fields, and the forecast refused at its start ("physics profile
    # 'hrrr-like' needs prepared init fields ['nifa', 'nwfa']"), so no region could run either profile.
    from .physics_default import init_flags
    profile_flags = init_flags(extra)
    if "--physics-profile" in profile_flags:
        initialization += profile_flags
    else:
        # A suite with other soil layers than the plain start (RUC: nine): the start is made for it at once.
        from .global_door import start_suite_flags
        initialization += start_suite_flags(extra)
    from .physics_default import door_step
    step = door_step(named, mesh["dt_seconds"], mesh.get("fine_dx_m"))
    forecast = ["forecast", "--mesh", mesh["id"], *common, "--init", str(init),
                "--start-time", start, "--init-source", f"{row['init_source']} {issued_label}; country row {args.row}",
                "--hours", str(args.hours), *step,
                "--history-every-minutes", str(args.history_every_minutes), "--out", str(root / "forecast"),
                "--scratch", str(root / "scratch"), "--no-products"]
    if args.gpuwm_checkout is not None:
        # Without a checkout the forecast door runs the installed engine and
        # records it by version and RECORD digest, so a pip install reaches
        # this door too.
        forecast += ["--gpuwm-checkout", str(args.gpuwm_checkout)]
    from .regional_door import samehost_argv
    forecast += samehost_argv(args)
    # The caller's forecast flags come last, so a --physics-suite (or a --dt) given here wins.
    from woof.output_formats import argument_values
    forecast += [*extra, *argument_values(args)]
    from .products_door import label_argv

    product_argv = ["products", str(root / "forecast"), "--out", str(root / "products"), *products,
                    *label_argv(args)]
    # Explicit regional views do not discover a refined-core centre in the
    # products door. Bind point products to this row instead of global cities.
    if "geometry" in row and row["geometry"]["kind"] == "cap" and "product_points" not in row:
        # A region about a point: that point first, then the listed cities on its mesh (products_door).
        from .point_products import requested_argv
        product_argv += requested_argv(mesh["point_deg"])
    elif "--points" not in product_argv and "--no-points" not in products:
        points = row.get("product_points", [{"name": row["id"], "point_deg": mesh["point_deg"]}])
        product_argv += ["--points", ";".join(
            f"{point['name']}@{point['point_deg'][0]},{point['point_deg'][1]}" for point in points)]
    config = dict(row["scorecard"])
    if args.observation_config:
        config.update(json.loads(args.observation_config.read_text(encoding="utf-8")))
    # Region belongs to the country row; observation file metadata does not move it.
    config["region"] = row["scorecard"]["region"]
    score = ["score", str(root / "forecast"), "--config", str(root / "observation-scorecard.config.json")]
    extra = {}
    stream_plan = {}
    if "geometry" in row:
        from .lbc_producer import source_endpoint_commands
        from .regional_door import boundary_plan
        from .hrrr_intermediate import SOURCE_ROWS as _OWN_DECODER_ROWS
        if lead and source["id"] in _OWN_DECODER_ROWS:
            # The hrrr row gained a forecast block for the regional door's time-lagged starts (REFS member starts);
            # the country door's own-door road (hrrr) still reads one cycle from f000, so it keeps the refusal it
            # always gave.  THE BREAKAGE THIS PREVENTS (2026-12-07): the country door
            # planned --source hrrr --lead-hours 6, a road no country run had been checked on.
            raise MpasPortError(f"{source['id']} reaches the region through its own intermediate door, which reads "
                                "one cycle's lead hours from 0; its boundary cycle must match the start")
        boundary_source, boundary_issued, boundary_lead, boundary_step = boundary_plan(
            source, issued, lead, args.hours, name=getattr(args, "boundary_source", None),
            boundary_cycle=getattr(args, "boundary_cycle", None),
            requested=getattr(args, "boundary_interval_hours", None), source_table=source_table)
        split = source["id"] != boundary_source["id"] or issued != boundary_issued
        from .packaged_intermediate import coverage_refusal
        from .mesh_shape import centroid, _ring
        import numpy as np
        geometry = row["geometry"]
        center = tuple(geometry["center_deg"]) if geometry["kind"] == "cap" else centroid(geometry)
        if geometry["kind"] == "cap":
            radius = float(geometry["radius_km"])
        else:
            vertices = _ring(geometry)
            a, b = np.radians(vertices[:, 0]), np.radians(vertices[:, 1])
            c, d = np.radians(center)
            radius = float(6371.229 * np.arccos(np.clip(np.sin(a)*np.sin(c)+np.cos(a)*np.cos(c)*np.cos(b-d), -1, 1)).max())
        for candidate in (source, boundary_source):
            refusal = coverage_refusal(candidate, center, radius, margin_km=7 * mesh["background_km"] + 30)
            if refusal:
                raise MpasPortError(refusal)
        projected_boundary = _projected_row(boundary_source)
        from .init_sources import windows
        window = (boundary_window(center, radius, mesh["background_km"])
                  if windows(boundary_source) and boundary_source.get("coverage") != "limited_area" else None)
        endpoints = [] if projected_boundary else source_endpoint_commands(
            source=boundary_source["id"], cycle=boundary_issued.strftime("%Y-%m-%dT%H"), hours=args.hours,
            out_dir=root / "boundary-source", staged=args.staged, member=member,
            table=getattr(args, "source_table", None), lead_hours=boundary_lead,
            boundary_interval_hours=getattr(args, "boundary_interval_hours", None), remap_window=window,
            earth2_input=getattr(args, "earth2_input", None))
        parent = root / "parent"
        if endpoints and not split:
            # Endpoint 0 is the start time's decode, made beside the mesh into the init's own directory; the init
            # builds from it (--from-decoded) and never decodes there itself (RED 3, _SourceBesideMesh.wait).
            endpoints[0]["argv"][endpoints[0]["argv"].index("--out-dir") + 1] = str(parent / "init")
            initialization += ["--from-decoded"]
        initialization[initialization.index("--grid") + 1] = str(parent / "mesh.grid.nc")
        initialization[initialization.index("--static") + 1] = str(parent / "mesh.static.nc")
        initialization[initialization.index("--out-dir") + 1] = str(parent / "init")
        forecast += ["--lbc-dir", str(root / "lbc")]
        cut = ["cull", "--parent-grid", str(parent / "mesh.grid.nc"), "--parent-static", str(parent / "mesh.static.nc"),
               "--parent-init", str(parent / "init/init.nc"), "--region", str(root / "region.json"),
               "--out-dir", str(root), "--name", "mesh", "--clobber"]
        fg, switches = source["first_guess"], source_table["run_switches"]
        bfg = boundary_source["first_guess"]
        boundary = ["lbc", "--grid", str(root / "mesh.init.nc"), "--met-dir", str(root / "boundary-met"),
                    "--out-dir", str(root / "lbc"), "--start-time", start, "--stop-time",
                    endpoints[-1]["valid_time"] if endpoints else (issued + timedelta(hours=lead + args.hours)).strftime("%Y-%m-%d_%H:%M:%S"),
                    "--nfglevels", str(bfg["nfglevels"]), "--use-spechumd", bfg["use_spechumd"],
                    "--extrap-airtemp", switches["extrap_airtemp"], "--theta-adv-order", str(switches["theta_adv_order"]),
                    "--coef-3rd-order", str(switches["coef_3rd_order"]), "--oned-underflow", switches["oned_underflow"]]
        forecast[forecast.index("--init") + 1] = str(root / "mesh.init.nc")
        init = root / "mesh.init.nc"
        extra = {"cull": cut, "lbc": boundary}
        if projected_boundary:
            extra["boundary_intermediate"] = [
                "intermediate", "--source", projected_boundary, "--grid", str(root / "mesh.grid.nc"),
                "--cycle", boundary_issued.strftime("%Y-%m-%dT%H"),
                "--hours", f"0-{boundary_lead + int(args.hours)}",
                "--grib-dir", str(root / "boundary-grib"), "--out-dir", str(root / "boundary-met"),
                "--workers", str(args.endpoint_workers)]
        producer = producer_suite(named)
        from .mpasphys.rrfs.cold_start_rrfs import require_boundary_producer
        require_boundary_producer(getattr(args, "boundary_recipe", None), producer)
        if getattr(args, "boundary_recipe", None):
            boundary += ["--boundary-recipe", args.boundary_recipe]
        if producer:
            # A producer suite (hrrrv5): the cut carries grid and static only, the start state is the producer's
            # case 7 on it (its own static from the geography, the decoded start intermediate) and the boundaries
            # are its case 9 on that init (_prepare_region).
            init = root / "rrfs-init" / "init.nc"
            cut[cut.index("--parent-init"):cut.index("--parent-init") + 2] = []
            boundary[boundary.index("--grid") + 1] = str(init)
            from .mpasphys.rrfs.cold_start_rrfs import producer_pin_arguments
            from .physics_default import producer_land
            pin = producer_pin_arguments(forecast)
            land = producer_land(forecast, producer)
            # Noah's start reads the source's four soil layers, which is what an intermediate told no suite writes.
            told = [] if land else ["--physics-suite", producer]
            boundary += ["--physics-suite", producer, *pin]
            forecast[forecast.index("--init") + 1] = str(init)
            start_met = root / ("start-met" if split else "boundary-met")
            projected_start = _projected_row(source)
            if split:
                if projected_start:
                    extra["start_intermediate"] = [
                        "intermediate", "--source", projected_start, "--grid", str(root / "mesh.grid.nc"),
                        "--cycle", run_cycle, "--hours", str(lead), "--grib-dir", str(root / "start-grib"),
                        "--out-dir", str(start_met), "--workers", str(args.endpoint_workers), *told]
                else:
                    extra["start_endpoints"] = source_endpoint_commands(
                        source=source["id"], cycle=run_cycle, hours=1, out_dir=root / "start-source",
                        staged=args.staged, member=member,
                        table=getattr(args, "source_table", None), lead_hours=lead,
                        earth2_input=getattr(args, "earth2_input", None))[:1]
            if projected_boundary:
                extra["boundary_intermediate"] += told
            producer_init = ["init", "--met", str(start_met / met_name("MET", start[:13])),
                             "--static", str(root / "mesh.static.nc"), "--grid", str(root / "mesh.grid.nc"),
                             "--out", str(init), "--start-time", start,
                             "--nfglevels", str(fg["nfglevels"]), "--nfgsoillevels", str(fg["nfgsoillevels"]),
                             "--physics-suite", producer, *pin, *land]
            if getattr(args, "deep_soil_temperature", None):
                producer_init += ["--deep-soil-temperature", args.deep_soil_temperature]
            extra["producer_init"] = producer_init
        times = [datetime.strptime(item["valid_time"], "%Y-%m-%d_%H:%M:%S") for item in endpoints]
        # The boundary times' one step (1 h for ICON and GFS, 3 h for IFS or a 3-hourly ICON lead): a series of
        # uneven steps keeps the old order.
        steps = {int((b - a).total_seconds()) for a, b in zip(times, times[1:])}
        step = steps.pop() if len(steps) == 1 else None
        uniform = len(times) >= 2 and step is not None and step % 3600 == 0
        # A series the old order fetches in one go (a byte-range row with no more boundary times than the endpoint
        # workers) gains nothing from streaming: kept in the old order. THE BREAKAGE THIS PREVENTS (IFS 12 h, four
        # boundary times 3 h apart, a home node, 12 Dec 2026): the streamed run's forecast took 124 s against 110 s and the
        # whole run 155 s against 138 s, with every boundary file ready a second into the forecast. A DWD row (one
        # object per stream) always streams: its start hour comes first.
        from .lbc_producer import single_stream_row
        worth = single_stream_row(endpoints) or len(endpoints) > int(args.endpoint_workers)
        streamed = (uniform and worth and not split and not producer and not projected_boundary
                    and boundary_stream_on(getattr(args, "boundary_stream", None)))
        stream_plan = {"boundary_stream": streamed, "boundary_window": list(window) if window else None,
                       **({"boundary_stream_interval_hours": step // 3600} if streamed else {})}
    # The case named, not read from the forecast's receipt afterwards: the first look draws into it while the
    # forecast runs, before that receipt exists (the same name the receipt gives, the mesh row and the cycle).
    from .products_door import case_token
    product_argv += ["--case", case_token(None, Path(forecast[forecast.index("--grid") + 1]), start, mesh["id"])]
    return {"schema": "gpuwm-hex.country-plan/v1", "row": row, "cycle": run_cycle, "lead_hours": lead,
            "start_time": start,
            **({"boundary_recipe": {"name": args.boundary_recipe,
                 **({"applied": False, "reason": "this country row has no lateral boundaries"}
                    if "geometry" not in row else {})}}
               if getattr(args, "boundary_recipe", None) else {}),
            "paths": {"grid": str(grid), "static": str(static), "init": str(init), "spec": str(spec)},
            **({"blend": {"source": blend, "member": blend_member, "outside_member": member}} if blend else {}),
            "commands": {"init": initialization, "forecast": forecast, "products": product_argv, "score": score, **{k: v for k, v in extra.items() if k != "start_endpoints"}},
            **({"boundary_endpoints": endpoints,
                "boundary_source": boundary_source["id"],
                "boundary_cycle": boundary_issued.strftime("%Y-%m-%dT%H"),
                "boundary_lead_hours": boundary_lead,
                "split_boundary": split,
                "start_endpoints": extra.pop("start_endpoints", []),
                "start_first_guess": dict(source["first_guess"]),
                "boundary_first_guess": dict(boundary_source["first_guess"]), **stream_plan} if "geometry" in row else {}),
            "scorecard": config}


def refuse_another_order(root: Path, value) -> None:
    """Refuse an order of another row, cycle, lead, source or member in a folder whose start was made for the first.

    THE BREAKAGE THIS PREVENTS (as in ``regional_door.refuse_another_run``): a row on its own whole mesh kept grid, static
    file and start wherever they were there, so a second cycle ordered into the folder forecast the first one's start and
    country-plan.json named the second. A cut region is prepared anew each time and does not come here."""
    if "geometry" in value["row"]:
        return
    try:
        held = json.loads((root / "country-plan.json").read_text(encoding="utf-8"))
        before = _start_words(held)
    except (OSError, ValueError, KeyError, TypeError):
        return
    now = _start_words(value)
    kept = {"mesh": Path(value["paths"]["grid"]).is_file()}
    differ = [f"{name} {before.get(name)!r}, asked for {now.get(name)!r}" for name in {**before, **now}
              if before.get(name) != now.get(name) and kept.get(name, Path(value["paths"]["init"]).is_file())]
    if differ:
        raise MpasPortError(f"{root} holds a start made for something else: {'; '.join(differ[:4])}. Give this order a "
                            "--work-dir of its own, or delete that folder")


def _start_words(plan) -> dict[str, str]:
    """What a country folder's mesh and start are made from, in the words of its country-plan.json."""
    argv = [str(word) for word in plan["commands"]["init"]]
    return {"mesh": plan["row"]["mesh"]["id"],
            **{flag[2:]: argv[argv.index(flag) + 1] for flag in ("--source", "--cycle", "--lead-hours", "--member",
                                                                 "--earth2-input", "--physics-suite") if flag in argv}}


def _prepare(args, value, status, state=None):
    from .cli import main
    from .prep_store import ENV_STORE
    if not os.environ.get(ENV_STORE) and not Path(value["paths"]["static"]).is_file():
        # A machine with no geography fetches it here, before the mesh and the source's first file.
        from .door_geography import stage_door_geography
        stage_door_geography(args.geog, say=status.note)
    if "geometry" in value["row"]:
        return _prepare_region(args, value, status, state)
    root = args.work_dir.resolve()
    rows = root / "mesh-rows.json"
    from . import mesh_rows
    from .engines import resolve, ENGINES
    def resolve_engine(name):
        return resolve(next(spec for spec in ENGINES if spec.name == name))
    from .prep_store import run_or_fetch
    paths = {k: Path(v) for k, v in value["paths"].items()}
    # Mesh and static depend on the mesh request alone, never the cycle:
    # fetched from the per-mesh store when it holds them (woof.hex.prep_store).
    if not paths["grid"].exists():
        run_or_fetch([str(resolve_engine("rw_mpas_mesh")), "--spec", str(paths["spec"]),
                      "--out", str(paths["grid"]), "--receipt", str(root / "mesh-receipt.json")])
    if not paths["static"].exists():
        def build_static(argv):
            from .engines import refusal_text
            log = root / "static.log"
            result = subprocess.run(argv, capture_output=True, text=True)
            log.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
            if result.returncode != 0:
                raise MpasPortError(f"rw_mpas_static exited {result.returncode} (log {log}):\n"
                                    f"{refusal_text(result.stderr)}")
            return result
        # The root woof fetch-geog stages (static_geog_argv), as the global door
        # does; with none found the static helper owns missing-archive diagnostics.
        from .albedo_place import builder_words
        run_or_fetch([str(resolve_engine("rw_mpas_static")), "--grid", str(paths["grid"]),
                      *builder_words(getattr(args, "forecast_arg", None)),
                      *static_geog_argv(args.geog),
                      "--out", str(paths["static"]),
                      "--receipt", str(root / "static-receipt.json")], runner=build_static)
    mesh = value["row"]["mesh"]
    # The RRFS-shape suite's GSL drag reads the mesh's orographic statistics (woof.hex.ugwp_oro).
    from .ugwp_oro import prepare_for_forecast
    prepare_for_forecast(value["commands"]["forecast"], paths["grid"], args.geog)
    registered = mesh_rows.describe_generated(name=mesh["id"], grid=paths["grid"], static=paths["static"],
        spec_path=paths["spec"], generator_receipt=root / "mesh-receipt.json", static_receipt=root / "static-receipt.json",
        point_deg=tuple(mesh["point_deg"]), fine_dx_m=mesh["fine_dx_m"], core_radius_km=mesh["core_radius_km"],
        background_km=mesh["background_km"], dt_seconds=mesh["dt_seconds"], n_levels=mesh["n_levels"],
        admission={"scope": "country row; geometry admissions remain at forecast binding"})
    mesh_rows.write_rows(rows, [registered])
    if paths["init"].is_file():
        status.note(f"init already present: {paths['init']}")
        return 0
    status.note("woof hex " + " ".join(value["commands"]["init"]))
    return main(value["commands"]["init"])


def first_look(value, root):
    """The region's maps hour by hour while its forecast runs (first_look.py), into the full pass's tree and case.

    THE BREAKAGE THIS PREVENTS (WOOF hex region runs on woof hex 0.4.4, 2026-10-24): the country door had no first
    look, so a region run showed no map until its forecast and its full products pass had both ended, while global
    runs streamed every hour. The draws take the products pass's own view, label and point flags."""
    from .first_look import FirstLook
    forecast, products = value["commands"]["forecast"], value["commands"]["products"]
    flags, skip = [], {"--out", "--case"}
    rest = products[2:]
    i = 0
    while i < len(rest):
        if rest[i] in skip:
            i += 2
            continue
        flags.append(str(rest[i]))
        i += 1
    return FirstLook(root / "forecast", grid=forecast[forecast.index("--grid") + 1],
                     init=forecast[forecast.index("--init") + 1], start_time=forecast[forecast.index("--start-time") + 1],
                     out=products[products.index("--out") + 1], case=products[products.index("--case") + 1],
                     extra=flags)


def _run_stage(name, args, value, status, stages=(), state=None):
    state = {} if state is None else state
    if name == "prepare":
        # A streamed region (plan boundary_stream) hands its boundary producers to the forecast run in this process.
        return {"returncode": _prepare(args, value, status, state if "forecast" in stages else None)}
    root = args.work_dir.resolve()
    if not (root / "mesh-rows.json").is_file():
        raise MpasPortError("country stages need 'country --stage prepare' first; the mesh has no registered byte identity")
    config = root / "observation-scorecard.config.json"
    if name == "score":
        from .global_door import _say_score
        from .observation_scorecard import door_scorecard
        scoring = state["scoring"] = door_scorecard(root / "forecast", config, say=_say_score("country", status))
        status.note(scoring["note"])
        return {**scoring, "returncode": 0}
    command = list(value["commands"][name])
    if name == "forecast" and "producer_init" in value["commands"] and "--orographic-statistics" not in command:
        # The producer's GSL drag statistics win when it made them (the RRFS default, geography with topo_ugwp);
        # otherwise the forecast reads hex's own beside the cut's grid, built at the prepare stage.
        made = Path(value["paths"]["init"]).with_name("ugwp_oro_data.nc")
        if made.is_file():
            command += ["--orographic-statistics", str(made)]
    if name == "products" and state.get("live_receipt") is not None:
        command += ["--live-frames", str(state["live_receipt"])]  # the hours drawn live keep their maps
    if name == "forecast" and "--out" in command:
        # The step run again (a boundary hour that failed mid-forecast, a lost card, a longer --hours) goes on from the
        # forecast's newest checkpoint. THE BREAKAGE THIS PREVENTS: the rerun of a region removed its whole forecast
        # folder, every finished hour and the checkpoint included, and began again at hour 0.
        from .forecast_resume import settle
        if not settle(command, status.note):
            return {"returncode": 0, "forecast": "finished before; kept"}
    status.note("woof hex " + " ".join(command))
    look = first_look(value, root) if name == "forecast" and "products" in stages else None
    if look is not None:
        look.start()
    # The forecast runs in its own process, so its device memory ends with it (cli.DEVICE_COMMANDS).
    from . import cli
    try:
        rc = cli.run_stage(command)
    finally:
        if look is not None:
            state["first_look"] = look.finish()
            state["live_receipt"] = look.receipt()
            status.note(f"first look: {state['first_look'].get('status')}, "
                        f"{state['first_look']['live']['drawn']} frames drawn while the forecast ran")
    return {"returncode": rc, **({"first_look": state["first_look"]} if look is not None else {})}


def run_country(args):
    from .run_status import StatusWriter, utc_now
    value = plan(args)
    from .global_door import named_forecast_suite
    from .init_sources import require_icon_ruc_engine
    require_icon_ruc_engine(getattr(args, "source", None) or value["row"]["init_source"],
                            named_forecast_suite(value.get("forecast_args") or getattr(args, "forecast_arg", None) or ()))
    from .convective_ice import require_forecast_args
    require_forecast_args(value.get("forecast_args") or getattr(args, "forecast_arg", None) or (),
                          nominal_dx_m=((value.get("row") or {}).get("mesh") or {}).get("fine_dx_m"), limited_area=True)
    if args.stage == "plan":
        print(json.dumps(value, indent=2))
        return 0
    # The scorecard fetches gigabytes of observations and other forecasts, so a run is scored only with --score.
    stages = [name for name in STAGES if (args.stage == name or args.stage == "all"
                                          and (name != "score" or getattr(args, "score", False)))
              and name not in args.skip]
    root = args.work_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    refuse_another_order(root, value)
    (root / "country-plan.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    config = root / "observation-scorecard.config.json"
    config.write_text(json.dumps(value["scorecard"], indent=2) + "\n", encoding="utf-8")
    status = StatusWriter(root, "country", stages=tuple(stages), row=args.row)
    if status.log_path is not None:
        print(f"log: {status.log_path}", flush=True)
    receipt = {"schema": "gpuwm-hex.country-run/v1", "plan": str(root / "country-plan.json"),
               "row": args.row, "cycle": args.cycle, "source": value["row"]["init_source"],
               "boundary_source": value.get("boundary_source"), "boundary_cycle": value.get("boundary_cycle"),
               "parallelism": {"endpoint_workers": args.endpoint_workers, "rayon_threads": os.environ.get("RAYON_NUM_THREADS")},
               "stages": {}}
    rows_env = os.pathsep.join(filter(None, [str(root / "mesh-rows.json"), os.environ.get("WOOF_HEX_MESH_ROWS")]))
    from . import start_corrections
    from .global_door import forecast_arg_physics
    env = {"WOOF_HEX_MESH_ROWS": rows_env, "WOOF_HEX_OBSERVATION_CONFIG": str(config),
           **start_corrections.environment(forecast_arg_physics(getattr(args, "forecast_arg", None)).get("mode"))}
    if "score" in set(args.skip or []):
        # --skip score: no background scorer either, should the environment ask for one (observation_scorecard.SCORING_ENV).
        env["WOOF_HEX_OBSERVATION_SCORING"] = "off"
    saved = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    state: dict = {}
    # A stop (Ctrl-C, or SIGTERM from the host) unwinds through the finally below, so the streamed boundary hours'
    # downloads, which run in their own sessions, end with the door instead of outliving it.
    from . import run_screen, run_stop
    stops = run_stop.take(status, command="country", work=root,
                          receipt=lambda reason: receipt.__setitem__("stopped", reason))
    screen = run_screen.show(status, command="country", work=root, hours=getattr(args, "hours", None), forecast=root / "forecast",
                             maps=root / "products")
    try:
        if "forecast" in stages and "products" in stages:
            from .drawing_programs import launch_check
            receipt["drawing_programs"] = launch_check()
        for name in stages:
            started = time.monotonic()
            status.stage(name)
            timing = receipt["stages"][name] = {"started_utc": utc_now()}
            result = None
            try:
                result = _run_stage(name, args, value, status, stages, state)
            finally:
                timing.update(seconds=time.monotonic() - started, finished_utc=utc_now())
                if name == "forecast" and "boundary_stream" in state:
                    timing["boundary_stream"] = _end_boundary_stream(
                        state, forecast_ok=result is not None and result["returncode"] == 0)
            timing.update(result)
            if name == "products" and result["returncode"] != 0 and "forecast" in stages:
                # The forecast is whole on disk: the run is a success that names what was not drawn.
                from .drawing_programs import finished_without
                undrawn = finished_without(root / "forecast", result["returncode"], out=root / "products")
                timing["products_missing"] = receipt["products_missing"] = undrawn["products_missing"]
                state["undrawn"] = undrawn["words"]
                continue
            if result["returncode"] != 0:
                why = stream_refusal(timing.get("boundary_stream")) if name == "forecast" else None
                if why:
                    # Refused as the preparation refused before streaming: the run reads the endpoint's own sentence
                    # (and its class: a provider's 503 or reset stays transient and is run again).
                    raise MpasPortError(why)
                from .forecast_stop import words as stopped_words
                unstable = stopped_words(value["commands"]["forecast"]) if name == "forecast" else None
                if unstable:
                    receipt["failed"] = unstable
                status.failed(unstable or f"the {name} stage exited {result['returncode']}")
                return result["returncode"]
            if name == "forecast":
                # The forecast is the last GPU stage (products and score are CPU work): a card queue gets its
                # card back now instead of after them (woof.hex.card_lease).
                from .card_lease import gpu_work_done
                timing["card_given_back"] = gpu_work_done()
        from .observation_scorecard import say_scoring, say_unscored, stages_done_text
        status.done(f"{args.row} {args.cycle}: {stages_done_text(stages, state.get('scoring'))}"
                    + (f"; {state['undrawn']}" if state.get("undrawn") else ""))
        say_scoring("country", stages, state.get("scoring"))   # the terminal's last line
        if "forecast" in stages and "score" not in stages and "score" not in set(args.skip or []):
            say_unscored("country", root / "forecast", config)
        return 0
    except MpasPortError as error:
        status.refused(str(error))
        receipt["refused"] = str(error)
        raise
    except Exception as error:
        status.failed(f"{type(error).__name__}: {error}")
        receipt["failed"] = f"{type(error).__name__}: {error}"
        raise
    except BaseException as error:
        stops.record(error)
        raise
    finally:
        if "boundary_stream" in state:
            # A preparation or forecast that stopped early: the streamed hours' downloads and writer end with it.
            receipt["boundary_stream"] = _end_boundary_stream(state, forecast_ok=False)
        screen.close()
        stops.release()
        for key, previous in saved.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        (root / "country-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def add_country_parser(commands):
    parser = commands.add_parser("country", help="compose operational doors from a country row")
    from woof.output_formats import add_arguments
    add_arguments(parser)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--row")
    selection.add_argument("--region", help="registered limited-area row")
    selection.add_argument("--point", help="LAT,LON for an arbitrary limited-area cap")
    selection.add_argument("--polygon", type=Path, help="Shape polygon JSON, vertices in latitude,longitude order")
    selection.add_argument("--ellipse", metavar="LAT,LON,SEMI_MAJOR_KM,SEMI_MINOR_KM[,AZIMUTH_DEG]",
                           help="an elliptical region (azimuth of the major axis from north)")
    selection.add_argument("--shape", type=Path, metavar="FILE",
                           help="a drawn region: a Shape row (polygon with [lat, lon] vertices, lat_lon_box or cap) "
                                "or GeoJSON, read as `regional --shape` reads it")
    parser.add_argument("--radius-km", type=float)
    parser.add_argument("--fine-dx-m", type=float, default=None,
                        help="with --point or --polygon: the region's cell size, in metres (default the table's 30 km)")
    parser.add_argument("--background-km", type=float, default=None,
                        help="with --fine-dx-m: the cell size far from the region (default the table's 120 km)")
    parser.add_argument("--background-fit", choices=("exact", "nearest", "finer", "coarser"), default=None,
                        help="with --geometry 1 only: when --fine-dx-m does not halve into --background-km, move the "
                             "background to a spacing that does (default exact: refuse, naming both). No effect under the "
                             "default geometry, which builds every spacing as asked")
    from . import mesh_ask as _mesh_ask
    _mesh_ask.add_generator_arguments(parser)
    parser.add_argument("--source", help="init-source row override, used for init and every boundary endpoint")
    parser.add_argument("--source-table", type=Path)
    parser.add_argument("--member", type=int)
    parser.add_argument("--outside-member", type=int, default=None, metavar="N",
                        help="with a blended --source whose two halves are both ensembles (refs-gefs): the outside row's "
                             "member; --member names the inside row's")
    parser.add_argument("--earth2-input", type=Path, default=None, metavar="DIR",
                        help="a generated source (earth2-*): the sealed forecast folder (woof fetch --source "
                             "earth2-<model>) the start and every boundary endpoint read, with no inference of their "
                             "own. Without it a region makes one forecast through its last endpoint")
    parser.add_argument("--endpoint-workers", type=int, default=None,
                        help="source hours (the start and each boundary time) downloaded and decoded at once. "
                             "Default: half the CPUs this process may use, at least 2 and at most 8 "
                             "(country_endpoint_workers)")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--cycle", required=True,
                        help="YYYY-MM-DDTHH, the init cycle, or latest: the newest one the source has posted")
    from .global_cycle import add_cycle_arguments
    add_cycle_arguments(parser)
    parser.add_argument("--lead-hours", type=int, default=0, metavar="H",
                        help="start from this forecast hour of --cycle (a forecast source's own cadence, e.g. GFS "
                             "2026-10-23T18 --lead-hours 348): the init is that hour and the boundaries follow it")
    parser.add_argument("--boundary-source", help="source for regional lateral boundaries")
    parser.add_argument("--boundary-cycle", metavar="YYYY-MM-DDTHH", help="cycle for regional lateral boundaries; for a named blend (hrrr-gfs) also the run its "
                             "outside half starts from")
    parser.add_argument("--boundary-interval-hours", type=int, default=None, metavar="H",
                        help="boundary step of a table source on a geometry row. Default: the finest step the "
                             "source posts over the run (GFS 1 h to 120 h, IFS and GEFS 3 h)")
    parser.add_argument("--boundary-stream", choices=("on", "off"), default=None,
                        help="on (default; $WOOF_HEX_BOUNDARY_STREAM): a region from hourly table endpoints starts "
                             "its forecast once its first two boundary hours are written and writes the rest while "
                             "it runs; off waits for every hour before the forecast, as before")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("plan", "all", *STAGES), default="all",
                        help="run all stages (default; score only with --score), one named stage, or print the plan")
    parser.add_argument("--score", action="store_true",
                        help="after the other stages, compare the run with radiosondes, stations, radar rain and the GFS "
                             "and IFS forecasts, inside this command. It says first what it downloads and stops when the "
                             "disk is short. --stage score does it for a finished run")
    parser.add_argument("--skip", action="append", default=[], choices=STAGES, metavar="STAGE",
                        help="leave a stage out; repeat to leave out several")
    parser.add_argument("--grid", type=Path)
    parser.add_argument("--static", type=Path)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--geog", type=Path, default=None,
                        help="WPS_GEOG root; defaults to rw_mpas_static's lookup "
                             "(the root `woof fetch-geog` stages)")
    parser.add_argument("--staged", type=Path, action="append", default=[])
    parser.add_argument("--gpuwm-checkout", type=Path,
                        help="woof tree whose seam files the forecast runs (default: the installed engine)")
    parser.add_argument("--observation-config", type=Path)
    parser.add_argument("--hours", type=float, default=6.0)
    parser.add_argument("--history-every-minutes", type=int, default=60)
    from .products_door import add_label_arguments

    add_label_arguments(parser)
    from .regional_door import add_samehost_arguments
    add_samehost_arguments(parser)
    parser.add_argument("--deep-soil-temperature", choices=("era5", "islscp-i"), default=None,
                        help="a producer suite (hrrrv5): the deep-soil temperature its static is built with "
                             "(default era5; islscp-i is NOAA's soiltemp_1deg, licence unclear)")
    from .mpasphys.rrfs.cold_start_rrfs import add_boundary_recipe_argument
    add_boundary_recipe_argument(parser)
    from .forecast_flags import add_forecast_arg
    add_forecast_arg(parser)
    parser.set_defaults(handler=run_country)

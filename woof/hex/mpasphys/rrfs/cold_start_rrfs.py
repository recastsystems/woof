"""RRFS-MPAS cold start: initial conditions (and lateral boundaries) through the init door.

RRFS itself starts from GFS with NOAA GSL's init_atmosphere fork (RRFSx/MPAS-Model-rrfs
@1d6e370e): case 7 for the initial state, case 9 hourly for the boundaries, from a static
made with the fork's land-use, soil and LAI sources and the GSL drag statistics file
ugwp_oro_data.nc. This module turns a producer row of ``data/profiles/init-producers.v1.json``
plus the door's paths into the job sequence of the Rust producer ``rw_mpas_init_v831``
(hex-init-job/v1) and runs it. No weather array is read or written here: the producer
decodes, interpolates and writes; this module only resolves the recipe from the table.

What runs (all Rust, all cores):

* ``static`` (only when the given static lacks the fields the suite reads, and a WPS
  geography root is given): the fork static (mpas_init_atm_static.F:110-1424,1957-2120);
* ``prepare``: horizontal fields, vertical grid (v8.3.1 L60, cases.F:4448-4905) and the
  init carrier;
* ``case7``: the initial state (cases.F:4043-7742) with the selected land scheme's soil layers
  (the producer's soil recipe), TEMPO aerosols source-first and first-guess hydrometeors;
* ``case9`` per boundary time (cases.F:7541-8986) on a carrier made from the case-7 init;
* the GSL orographic statistics (rw_mpas_gsl_oro) when the geography holds topo_ugwp.

The producer's numbers were proven against the fork's own strict native init_atmosphere,
every stored value, on the module replay recorded in docs/rrfs-init.md.

One weather array is touched here, before the producer runs: a first guess whose soil column
the fork cannot read (ICON's eight TERRA levels) is moved onto Noah's four layers in a copy of
the intermediate (``fork_soil_first_guess``); a first guess the fork reads is passed untouched.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from importlib import resources
from pathlib import Path
from typing import Any, Mapping, Sequence
from ... import start_corrections
from ...netcdf_lock import NETCDF

PRODUCERS_PATH = "data/profiles/init-producers.v1.json"
SCHEMA = "gpuwm-hex.init-producers/v1"


class RrfsInitError(ValueError):
    """The RRFS producer could not run: what breaks, and what fixes it."""


def _profile(name: str) -> Any:
    return json.loads(resources.files("woof.hex").joinpath("data/profiles/" + name).read_text(encoding="utf-8"))


def load_producers() -> Mapping[str, Any]:
    table = json.loads(resources.files("woof.hex").joinpath(PRODUCERS_PATH).read_text(encoding="utf-8"))
    if table.get("schema") != SCHEMA:
        raise RrfsInitError(f"{PRODUCERS_PATH} schema {table.get('schema')!r} is not {SCHEMA!r}")
    return table


def producer_for_suite(suite: str | None, *, pin_set: str | None = None,
                       land_scheme: str | None = None) -> tuple[str, Mapping[str, Any]] | None:
    """The producer row that initializes ``suite``, or None when the door's own init serves it.

    ``land_scheme``: the run's own ``config_lsm_scheme``; the row then carries that scheme's soil column (Noah's four
    layers in place of RUC's nine levels) where the producer has one."""

    if not suite:
        return None
    from ...physics_suites import load_table, route_default_for
    producers = load_producers()["producers"]
    routes = [row for row in load_table().values() if isinstance(row, dict)
              and suite in row.get("suite_routes", {})
              and (route_default_for(row, suite) if pin_set is None else row.get("pin_set") == pin_set)]
    # An explicit pin selects its route before default filtering.
    for route in routes[:1]:
        if "init_producer" in route:
            key = route["init_producer"]
            if key not in producers:
                raise RrfsInitError(f"route names missing init producer {key!r}")
            return key, _land_recipe(producers[key], route, suite, land_scheme)
    for key, row in producers.items():
        route = load_table().get(row["physics_table_key"], {})
        if pin_set is not None and route.get("pin_set") != pin_set:
            continue
        if pin_set is None and not route_default_for(route, suite):
            continue
        if suite in row["suite_routes"]:
            return key, _land_recipe(row, route, suite, land_scheme)
    if pin_set is not None:
        raise RrfsInitError(f"no init producer for suite {suite!r} and pin set {pin_set!r}")
    return None


def _land_recipe(producer, route, suite, land_scheme=None):
    recipes = producer.get('soil_by_scheme', {})
    selected = route['suites'][route['suite_routes'][suite]]['config_lsm_scheme']
    soil = recipes.get(land_scheme if land_scheme in recipes else selected)
    return producer if soil is None else {**producer, 'soil': soil}


def producer_of_start(producer: tuple[str, Mapping[str, Any]], init: Path) -> tuple[str, Mapping[str, Any]]:
    """The producer row with the soil column ``init`` was written with (RUC's nine levels or Noah's four layers).

    The boundaries are made on the start's own file, and the producer refused a file whose soil is not its row's
    ("template dimension nSoilLevels does not match the constructed contract")."""
    from netCDF4 import Dataset
    from ...netcdf_lock import NETCDF
    key, row = producer
    try:
        with NETCDF, Dataset(str(init)) as data:
            levels = len(data.dimensions["nSoilLevels"]) if "nSoilLevels" in data.dimensions else None
    except OSError:
        return producer  # the producer's own reader says what is wrong with the file
    soil = next((soil for soil in (row["soil"], *row.get("soil_by_scheme", {}).values())
                 if soil["n_soil_layers"] == levels), row["soil"])
    return producer if soil is row["soil"] else (key, {**row, "soil": soil})


def producer_suites() -> set[str]:
    return {suite for row in load_producers()["producers"].values() for suite in row["suite_routes"]}


def producer_pin_arguments(forecast_args: Sequence[str]) -> list[str]:
    """Keep a composed init and boundary job on the forecast's explicit producer pin."""
    selected = None
    items = iter(forecast_args)
    for item in items:
        flag, equals, value = item.partition("=")
        if flag == "--physics-pin-set":
            selected = value if equals else next(items, None)
    return [] if selected is None else ["--physics-pin-set", selected]


START_NUMBERS_ENV = "WOOF_HEX_START_NUMBERS"
START_NUMBERS = {"mass": "from-mass", "zero": "zero"}


def add_boundary_recipe_argument(parser: Any) -> None:
    parser.add_argument("--boundary-recipe", choices=("default", *load_producers()["boundary_recipes"]),
                        default=None, help="boundary hydrometeors by parent model (default: the producer's "
                        "existing recipe); noaa follows exrrfs_lbc.sh and can produce edge echoes with GFS")


def require_boundary_producer(choice: str | None, producer: Any) -> None:
    if choice not in (None, "default") and producer is None:
        raise RrfsInitError(f"--boundary-recipe {choice} needs an init producer: this route's rw_mpas_lbc "
                            "does not write the condensate and number fields the recipe selects, so accepting "
                            "it would silently drop those parent fields. Select a suite with an init producer")


def boundary_recipe(row: Mapping[str, Any], choice: str | None,
                    intervals: Sequence[tuple[str, Path]]) -> tuple[Mapping[str, Any], dict[str, Any]]:
    """Resolve one table recipe from the atmospheric parent's WPS metadata, never its filename.

    Surface and upper-air donors may carry other map_source strings. TT identifies the
    atmospheric parent. A single case-9 job has one set of switches, so mixed recipes
    must not silently give an endpoint another parent's fields.
    """
    if choice in (None, "default"):
        return row, {"name": "default", "config": dict(row["lbc"])}
    import re
    from ...wps_intermediate import WpsIntermediateReader

    recipes = load_producers()["boundary_recipes"]
    if choice not in recipes:
        raise RrfsInitError(f"unknown boundary recipe {choice!r}; choose {', '.join(recipes)}")
    recipe = recipes[choice]
    parents = []
    configs = []
    for when, met in intervals:
        with WpsIntermediateReader(met) as reader:
            source = next((field.map_source for field in reader.iter_fields(load_values=False)
                           if field.field == "TT"), None)
        if source is None:
            raise RrfsInitError(f"{met} has no TT field naming the atmospheric parent; selecting boundary "
                                "hydrometeors from a surface donor could discard the parent's condensate")
        parent, match = next(((name, value) for name, value in recipe["parents"].items()
                              if any(re.fullmatch(pattern, source, re.IGNORECASE)
                                     for pattern in value.get("map_sources", []))),
                             ("other", recipe["otherwise"]))
        parents.append({"valid_time": when, "map_source": source, "parent": parent})
        configs.append(match["config"])
    if not configs:
        return row, {"name": choice, "applied": False, "reason": "no boundary times requested"}
    if any(config != configs[0] for config in configs[1:]):
        raise RrfsInitError("boundary parents select different hydrometeor settings within one series; "
                            "case 9 uses one setting for all times and would discard fields at some endpoints")
    lbc = dict(row["lbc"], **configs[0], source=recipe["source"])
    return dict(row, lbc=lbc), {"name": choice, "parents": parents, "config": lbc}


# ---------------------------------------------------------------------------
# engines
# ---------------------------------------------------------------------------
def resolve_worker(row: Mapping[str, Any], explicit: str | Path | None = None) -> Path:
    """The producer's Rust worker through the shared engine ladder, ABI-checked.

    A worker whose ``--abi`` answer is not the row's would read the jobs under a
    different contract and write an init the forecast cannot trust, so it is refused.
    """

    from ...engines import INIT_RRFS, EngineRefusal, resolve

    try:
        worker = resolve(INIT_RRFS, explicit)
    except EngineRefusal as error:
        raise RrfsInitError(str(error)) from None
    probe = subprocess.run([str(worker), "--abi"], capture_output=True, text=True)
    if probe.returncode or probe.stdout.strip() != row["worker"]["abi"]:
        raise RrfsInitError(
            f"{worker} answers --abi with {probe.stdout.strip()!r}, not this producer's "
            f"{row['worker']['abi']!r}; its jobs would be read under another contract. "
            "Stage the rw_mpas_init_v831 of this release (woof fetch-bridges)")
    return worker


def resolve_gsl_oro(explicit: str | Path | None = None) -> Path:
    from ...engines import GSL_ORO, EngineRefusal, resolve

    try:
        return resolve(GSL_ORO, explicit)
    except EngineRefusal as error:
        raise RrfsInitError(str(error)) from None


# ---------------------------------------------------------------------------
# recipe -> jobs
# ---------------------------------------------------------------------------
def declarations(row: Mapping[str, Any], start_time: str, part: str) -> dict[str, Any]:
    document = _profile(row["declarations"])
    if document.get("source_pin") != row["source_pin"]:
        raise RrfsInitError(f"{row['declarations']} is for {document.get('source_pin')}, not {row['source_pin']}")
    section = document[part]
    variables = json.loads(json.dumps(section["variables"]).replace("@START_TIME@", start_time))
    result = dict(section, variables=variables)
    if 'nSoilLevels' in section.get('dimensions', {}):
        result['dimensions'] = {**section['dimensions'], 'nSoilLevels': row['soil']['n_soil_layers']}
    return result


def specified_levels_text(row: Mapping[str, Any]) -> str:
    """The specified zeta levels as the fork's formatted reader takes them (one per line)."""

    spec = _profile(row["vertical"]["specified_levels"])
    levels = spec["specified_interfaces_m"]
    if len(levels) != row["vertical"]["levels"] + 1 or float(levels[-1]) != float(row["vertical"]["top"]):
        raise RrfsInitError(f"{row['vertical']['specified_levels']} does not hold {row['vertical']['levels']} "
                            f"layers up to {row['vertical']['top']} m")
    return "".join(f"{value!r}\n" if value else "0\n" for value in levels)


def static_missing_fields(static: Path, row: Mapping[str, Any]) -> list[str]:
    from netCDF4 import Dataset

    with NETCDF, Dataset(static) as dataset:
        present = set(dataset.variables)
        soil_cats = len(dataset.dimensions["nSoilCat"]) if "nSoilCat" in dataset.dimensions else None
    missing = [name for name in row["static"]["fields_read_by_the_suite"] if name not in present]
    if soil_cats not in (None, 16) and "soilf" in present:
        missing.append(f"soilf over BNU's 16 categories (this static has {soil_cats})")
    return missing


def mesh_is_regional(path: Path) -> bool:
    """A limited-area mesh marks its boundary cells (bdyMaskCell > 0); a global one marks none."""

    from netCDF4 import Dataset

    with NETCDF, Dataset(path) as dataset:
        if "bdyMaskCell" not in dataset.variables:
            return False
        return bool(dataset.variables["bdyMaskCell"][:].max() > 0)


#: The init door's flag that picks the deep-soil temperature the fork static is built with.
DEEP_SOIL_FLAG = "--deep-soil-temperature"


def deep_soil_choice(row: Mapping[str, Any], choice: str | None = None) -> tuple[str | None, dict[str, Any]]:
    """The deep-soil temperature dataset a fork static built here reads: the row's default (ERA5), or ``choice``.

    THE DECISION THIS CARRIES (the project owner, 2026-10-31): NOAA's recipe reads ISLSCP-I's soiltemp_1deg, whose licence is
    unclear and which woof holds out of the default geography; a static built here from world-wide geography takes
    the permissive ERA5 field instead, and the receipt says so.  NOAA's own static (the conus3km preset) is not
    rebuilt, so that preset keeps NOAA's field exactly.  ISLSCP-I stays selectable by name, with its licence note.
    """

    recipe = row["static"]
    choices = recipe.get("soil_temperature_choices") or {}
    if not choices:
        if choice is not None:
            raise RrfsInitError(f"{DEEP_SOIL_FLAG} {choice}: this producer row names no deep-soil choices")
        return None, {"dataset": recipe["geog"]["soil_temperature"]}
    name = choice or recipe.get("soil_temperature_default")
    if name not in choices:
        raise RrfsInitError(f"{DEEP_SOIL_FLAG} {name!r} is not one of {', '.join(sorted(choices))}")
    return name, dict(choices[name])


def static_geog_datasets(row: Mapping[str, Any], deep_soil: str | None = None) -> dict[str, str]:
    """The geography datasets the fork static of a producer row reads, by role (the deep-soil temperature as chosen)."""
    _, chosen = deep_soil_choice(row, deep_soil)
    return dict(row["static"]["geog"], soil_temperature=chosen["dataset"])


def refuse_missing_static_geog(row: Mapping[str, Any], geog: Path, deep_soil: str | None = None) -> None:
    """One sentence naming the datasets the fork static reads and ``geog`` lacks. The init says it when it builds the
    static; a door that fetches before it inits says it first (country_door.refuse_producer_geog_missing)."""
    geog = Path(geog)
    missing = [name for name in static_geog_datasets(row, deep_soil).values() if not (geog / name).is_dir()]
    if missing:
        raise RrfsInitError(
            f"the WPS geography at {geog} lacks {', '.join(missing)}, which the fork static reads "
            "(MODIS 15 s land use, BNU soils, MODIS LAI, the deep-soil temperature); stage them with "
            f"woof fetch-geog --root {geog} --datasets {','.join(missing)} (soiltemp_era5_1deg comes with "
            "fetch-geog's default set, which builds it from ERA5) or point --geog at a root that has them")


def default_static_geog() -> Path | None:
    """The WPS geography root a stock install reads (woof's fetch-geog ladder), or None when there is none."""
    from ...mesh_point import PointPlanRefusal, resolve_geog

    try:
        return resolve_geog(None).expanduser().absolute()
    except PointPlanRefusal:
        return None


def stage_missing_static_geog(row: Mapping[str, Any], geog: Path, deep_soil: str | None = None, *,
                              progress=None, fetch=None) -> list[str]:
    """Fetch the fork-static datasets ``geog`` lacks from their pinned public sources, into ``geog``.

    Returns the datasets staged (empty when the root already holds them all). Each comes from the source woof's
    geography table declares for it (woof.geog_assets: the project mirror where it carries the dataset, the
    original NCAR WPS server where it does not, as for the MODIS 15 s land use), is checked against its pinned size
    and sha256, and is recorded in the root's geog-fetch-manifest.json. Nothing is uploaded anywhere. A dataset the
    table has no pin for is left for ``refuse_missing_static_geog`` to name.

    THE BREAKAGE THIS PREVENTS (render-anywhere item 2, hex 0.6.2, all five places, 22 Nov 2026): every hrrrv5 start
    on a stock install stopped at its init with "the WPS geography ... lacks modis_landuse_20class_15s, which the
    fork static reads". fetch-geog's default set leaves the 15 s land use out and the mirror does not carry it, so
    every case agent fetched it from NCAR by hand. The init now fetches it itself, once per root.
    """
    geog = Path(geog)
    missing = [name for name in static_geog_datasets(row, deep_soil).values() if not (geog / name).is_dir()]
    if not missing:
        return []
    try:
        from woof import geog_assets
    except ImportError:
        return []   # no woof here: the refusal names what to stage
    wanted: list[str] = []
    for name in missing:
        dataset = name.split("/")[0]   # soilgrids/soilcomp is staged as the soilgrids archive
        try:
            geog_assets.archive_for(dataset)
        except ValueError:
            continue
        if dataset not in wanted:
            wanted.append(dataset)
    if not wanted:
        return []
    import sys

    def say(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    say = progress or say
    size = sum(geog_assets.archive_for(name).archive_bytes for name in wanted)
    say(f"init: the WPS geography at {geog} lacks {', '.join(wanted)}, which the fork static reads; fetching "
        f"{size / 1e6:,.0f} MB from the pinned public source (size and sha256 checked) into that root")
    try:
        (fetch or geog_assets.fetch_geog)(root=geog, datasets=tuple(wanted), source="hf", progress=say)
    except (geog_assets.GeogFetchError, OSError, ValueError) as error:
        raise RrfsInitError(
            f"fetching {', '.join(wanted)} into {geog} failed ({error}); the fork static reads it. Rerun (a partial "
            f"download resumes), stage it with `woof fetch-geog --root {geog} --datasets {','.join(wanted)}`, or "
            "point --geog at a root that has it") from error
    return wanted


def static_job(row: Mapping[str, Any], *, grid: Path, geog: Path, out: Path, valid_time: str,
               tile_workers: int | None = None, deep_soil: str | None = None,
               supersample_30s: int = 1) -> dict[str, Any]:
    recipe = row["static"]
    datasets = static_geog_datasets(row, deep_soil)
    stage_missing_static_geog(row, geog, deep_soil)
    refuse_missing_static_geog(row, geog, deep_soil)
    # MODIS land-use pixels are half the width of the 30-second terrain pixels.
    # The 250 m regional mesh needs four samples per side to give every cell a
    # land-use fraction. Keep the producer's factor on meshes that need no more.
    supersample_landuse = max(int(recipe["supersample_landuse"]), (supersample_30s + 1) // 2)
    # A start in the fork's own text (exact mode, strict numerics) reads the fork's own static too: its pixels where MPAS-A
    # lays them, and the satellite's blank pixels counted as bare ground.
    form = {} if start_corrections.wanted(producer=True) else {"native_subpixels": True}
    return {"stage": "static", "config": {
        **form,
        "nvegopt": recipe["nvegopt"], "gwd_topo_shift": recipe["gwd_topo_shift"],
        "gwd_cell_scaling": recipe["gwd_cell_scaling"], "grid_path": str(grid), "out_path": str(out),
        "geog": {key: str(geog / name) for key, name in datasets.items()},
        "stages": {"vegetation_ncep": False, "albedo_ncep": False, "snow_ncep": False,
                   "noahmp": recipe["noahmp"], "gwd": recipe["gwd"],
                   "landuse_label": recipe["landuse_label"], "native_init": True},
        "supersample": recipe["supersample"], "supersample_landuse": supersample_landuse,
        "supersample_30s": max(int(recipe["supersample_30s"]), supersample_30s), "host_memory_limit_bytes": None,
        "tile_workers": tile_workers, "receipt_path": str(out.with_name(out.name + ".build.json")),
        "provenance": f"woof hex init, RRFS producer {row['source_pin'][:8]} static",
        "valid_time": valid_time, "nominal_dx_m": None, "clobber": True,
        "coordinates": recipe["coordinates"]}}


# ---------------------------------------------------------------------------
# The fork static in the preparation store (woof.hex.prep_store, kind "fork_static")
# ---------------------------------------------------------------------------
#: THE BREAKAGE THIS PREVENTS (site release, 10 Dec 2026, R4 a trial run, hex-zoom-default with hrrrv5
#: on 16 vCPU): click to first map 305.0 s against 300. Every hrrrv5 init built the fork static from the geography
#: (13 datasets, 48.7 s and 670 CPU s on 16 cores) although it depends on the grid, the geography and the recipe alone
#: (and on the valid time only through ``xtime`` and the Time units). A store that holds it (the image's hex library, staged by the bake
#: with ``stage-fork-static``) serves it instead, byte for byte the file the worker would write.
FORK_STATIC_KIND = "fork_static"
#: Job values that name where this run's files are, or its time, and never change the other bytes.
_FORK_STATIC_UNKEYED = ("grid_path", "out_path", "receipt_path", "valid_time")


def _dataset_fingerprint(where: Path) -> dict[str, Any]:
    """Every file's name and size under one geography dataset, and its ``index`` digest (prep_store's form)."""
    import hashlib
    import os

    where = Path(where)
    listing = []
    for dirpath, dirnames, filenames in os.walk(where):
        dirnames.sort()
        for name in sorted(filenames):
            path = Path(dirpath) / name
            listing.append([str(path.relative_to(where)).replace(os.sep, "/"), path.stat().st_size])
    index = where / "index"
    return {"files": hashlib.sha256(json.dumps(listing, separators=(",", ":")).encode()).hexdigest(),
            "n_files": len(listing),
            "index_sha256": _sha256(index) if index.is_file() else None}


def fork_static_request(job: Mapping[str, Any], worker: Path, producer_key: str, row: Mapping[str, Any],
                        registry: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """The store key of a fork static job: the worker, the producer and its pin, the job's recipe values, the grid's
    SHA-256 and each geography dataset's listing and index (never the paths, never the valid time)."""
    from ...prep_store import KEY_SCHEMA, engine_identity, key_of

    config = {k: v for k, v in job["config"].items() if k not in _FORK_STATIC_UNKEYED and k != "geog"}
    material = {"schema": KEY_SCHEMA, "kind": FORK_STATIC_KIND,
                "worker": engine_identity(worker, registry)["class"], "abi": row["worker"]["abi"],
                "producer": producer_key, "source_pin": row["source_pin"], "stage": job["stage"],
                # A static stored before the blank satellite pixels were left out has bare towns; the fork's own keeps its key.
                **({} if config.get("native_subpixels") else {"blank_plants": "left out"}),
                "config": config, "grid_sha256": _sha256(Path(job["config"]["grid_path"])),
                "geog": {name: _dataset_fingerprint(Path(path)) for name, path in sorted(job["config"]["geog"].items())}}
    return key_of(material), material


def _classic_layout(path: Path) -> tuple[dict[str, tuple[int, int]], list[tuple[int, bytes]]]:
    """A classic NetCDF file's variables (name -> (offset of the first record's bytes, bytes per record)) and its
    text attributes ((offset of the value, value)), global and per variable, read from the header by hand."""
    with open(path, "rb") as stream:
        head = stream.read(1 << 20)
    if head[:3] != b"CDF" or head[3] not in (1, 2, 5):
        raise RrfsInitError(f"{path} is not a classic NetCDF file")
    version = head[3]
    wide = 8 if version == 5 else 4
    at = 4 + wide  # magic, numrecs
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 4, 6: 8, 7: 1, 8: 2, 9: 4, 10: 8, 11: 8}
    texts: list[tuple[int, bytes]] = []

    def number(size: int) -> int:
        nonlocal at
        value = int.from_bytes(head[at:at + size], "big")
        at += size
        return value

    def name() -> str:
        nonlocal at
        n = number(wide)
        value = head[at:at + n].decode()
        at += (n + 3) // 4 * 4
        return value

    def attributes() -> None:
        nonlocal at
        number(4)
        for _ in range(number(wide)):
            name()
            kind = number(4)
            n = number(wide)
            if kind == 2:
                texts.append((at, bytes(head[at:at + n])))
            at += (n * sizes[kind] + 3) // 4 * 4

    number(4)
    dims = []
    for _ in range(number(wide)):
        dims.append((name(), number(wide)))
    attributes()
    number(4)
    variables: dict[str, tuple[int, int]] = {}
    for _ in range(number(wide)):
        var = name()
        dimids = [number(wide) for _ in range(number(wide))]
        attributes()
        kind = number(4)
        number(wide)  # vsize
        begin = number(8 if version in (2, 5) else 4)
        size = sizes[kind]
        for d in dimids:
            size *= dims[d][1] or 1  # the record dimension counts one record
        variables[var] = (begin, size)
    return variables, texts


def restamp_xtime(path: Path, stamped: str, valid_time: str) -> None:
    """Write ``valid_time`` over the time the store's file was built with, in place, at its own bytes.

    The fork static depends on the valid time through ``xtime`` and the Time coordinate's units ("seconds since
    YYYY-MM-DD hh:mm:ss") alone: a build at 2000-01-01_00:00:00 and one at 2026-12-08_00:00:00 differ there and
    nowhere else. So the result is the file a build at ``valid_time`` writes. Refused, never guessed, when the bytes
    there are not ``stamped``."""
    old, new = stamped.encode(), valid_time.encode()
    if len(old) != len(new) or len(new) != 19:
        raise RrfsInitError(f"valid time {valid_time!r} is not the stored form of {stamped!r}")
    variables, texts = _classic_layout(Path(path))
    if "xtime" not in variables:
        raise RrfsInitError(f"{path} has no xtime")
    begin, size = variables["xtime"]
    spaced_old, spaced_new = old.replace(b"_", b" "), new.replace(b"_", b" ")
    with open(path, "r+b") as stream:
        stream.seek(begin)
        if size < len(old) or stream.read(len(old)) != old:
            raise RrfsInitError(f"{path}: xtime at byte {begin} is not the stored {stamped!r}")
        stream.seek(begin)
        stream.write(new)
        for offset, value in texts:
            if spaced_old in value or old in value:
                stream.seek(offset)
                stream.write(value.replace(spaced_old, spaced_new).replace(old, new))


def fetch_fork_static(job: Mapping[str, Any], worker: Path, producer_key: str,
                      row: Mapping[str, Any]) -> dict[str, Any] | None:
    """The fork static from a configured store, restamped to the job's valid time, as a producer receipt; else None."""
    from ...prep_store import configured_stores, engine_registry, fetch_entry

    stores = configured_stores()
    if not stores:
        return None
    started = time.monotonic()
    key, _ = fork_static_request(job, worker, producer_key, row, engine_registry(stores))
    out = Path(job["config"]["out_path"])
    hit = fetch_entry(FORK_STATIC_KIND, key, {"static.nc": out}, stores)
    if hit is None:
        return None
    built = hit["entry"].get("built", {})
    try:
        restamp_xtime(out, built["valid_time"], job["config"]["valid_time"])
    except (KeyError, RrfsInitError) as error:
        out.unlink(missing_ok=True)
        print(f"init: the stored fork static {key[:12]} was not used ({error}); building it", flush=True)
        return None
    return {"stage": "static", "seconds": round(time.monotonic() - started, 3), "log": None,
            "result": built.get("result"),
            "store": {"kind": FORK_STATIC_KIND, "key": key, "from": hit["store"], "bytes": hit["bytes"],
                      "restamped_from": built["valid_time"]}}


def stage_fork_static(job: Mapping[str, Any], worker: Path, producer_key: str, row: Mapping[str, Any],
                      receipt: Mapping[str, Any]) -> Path | None:
    """Place a fork static the worker just built into the outbox (WOOF_HEX_PREP_STORE_OUTBOX), when one is set."""
    from ...prep_store import engine_identity, engine_registry, outbox, stage_entry

    if outbox() is None:
        return None
    registry = engine_registry()
    key, material = fork_static_request(job, worker, producer_key, row, registry)
    return stage_entry(FORK_STATIC_KIND, key, material, {"static.nc": Path(job["config"]["out_path"])},
                       built={"seconds": receipt.get("seconds"), "valid_time": job["config"]["valid_time"],
                              "result": receipt.get("result"), "engine": engine_identity(worker, registry)})


def _vertical(row: Mapping[str, Any], *, regional: bool, boundary_met: Path) -> dict[str, Any]:
    # A global mesh hands the fork its levels file (config_specified_zeta_levels); a limited
    # area hands the same interfaces inline with the regional halo on. Both forms are the
    # ones the module replay proved (canonical global rows and the CONUS cut rows).
    v = row["vertical"]
    specified = None
    scheme = v["scheme"]
    if regional:
        scheme = "specified"
        specified = [float(x) for x in _profile(v["specified_levels"])["specified_interfaces_m"]]
    result = {"levels": v["levels"], "top": v["top"], "scheme": scheme, "specified": specified,
            "projection": v["projection"], "terrain_passes": v["terrain_passes"], "smooth": v["smooth"],
            "surface_passes": v["surface_passes"], "minimum_fraction": v["minimum_fraction"],
            "hybrid": v["hybrid"], "transition": v["transition"], "damping": v["damping"],
            "damping_start": v["damping_start"], "regional_halo": bool(regional), "order": v["order"],
            "boundary": {"met_path": str(boundary_met), "lat": [], "lon": [], "mask": []}}
    if "coordinate_recipe" in v:
        result["coordinate_recipe"] = v["coordinate_recipe"]
    return result


def case7_jobs(row: Mapping[str, Any], *, static: Path, met: Path, start_time: str, nfglevels: int,
               nfgsoillevels: int, artifact: Path, out: Path, levels_file: Path, aerosols: Path,
               regional: bool = False, sfc_met: Path | None = None, seaice_met: Path | None = None,
               version: str = "") -> list[dict[str, Any]]:
    """``prepare`` then ``case7``, exactly as the fork's hrrrv5 init_atmosphere namelist sets them."""

    decl = declarations(row, start_time, "prepare")
    prepare = {"stage": "prepare", "config": {
        "static_path": str(static), "output_path": str(artifact),
        "soil_levels": row["soil"]["n_soil_layers"], "met_interp": True,
        "vertical": _vertical(row, regional=regional, boundary_met=met),
        "variables": decl["variables"], "attributes": decl["attributes"]}}
    if "omit_fields" in decl:
        prepare["config"]["omit_fields"] = decl["omit_fields"]
    if not regional:
        prepare["config"]["specified_levels_path"] = str(levels_file)
    c = row["case7"]
    case7 = {"stage": "case7", "config": {
        "tempo_rap": c["tempo_rap"], "smoke": c["smoke"], "dust": c["dust"],
        "n_soil_layers": row["soil"]["n_soil_layers"], "nvegopt": c["nvegopt"],
        "met_path": str(met), "seaice_met_path": str(seaice_met) if seaice_met else None,
        "omld_met_path": None, "sfc_met_path": str(sfc_met) if sfc_met else None,
        "gocart_path": str(aerosols), "gocart_levels": c["gocart_levels"],
        "static_path": str(static), "capsule_path": str(artifact), "reference_path": str(artifact),
        "out_path": str(out), "start_time": start_time, "n_fg_levels": int(nfglevels),
        "n_fg_soil_levels": int(nfgsoillevels), "extrap_airtemp": c["extrap_airtemp"],
        "use_spechumd": c["use_spechumd"], "theta_adv_order": c["theta_adv_order"],
        "coef_3rd_order": c["coef_3rd_order"], "virtual_factor": c["virtual_factor"],
        "deep_moisture": c["deep_moisture"], "landuse_table": c["landuse_table"],
        "frac_seaice": c["frac_seaice"], "tsk_seaice_threshold": c["tsk_seaice_threshold"],
        "oned_underflow": c["oned_underflow"],
        "provenance": f"woof hex init, RRFS producer {row['source_pin'][:8]}",
        "lineage": {**row["lineage"], "version": version or "unknown",
                    "git_version": f"gpuwm-hex-{version}" if version else "woof hex"}}}
    if "seaice_cleanup" in c:
        case7["config"]["seaice_cleanup"] = c["seaice_cleanup"]
    if "absent_numbers" in c:
        case7["config"]["absent_numbers"] = start_numbers(c["absent_numbers"])
    if repairs := start_corrections.wanted(producer=True):
        case7["config"]["corrections"] = dict.fromkeys(repairs, True)
    return [prepare, case7]


def start_numbers(rule: str) -> str:
    """What a start does with a species whose first guess has mass and no number: the row's rule, or the environment's
    (``mass`` makes the number from the mass, ``zero`` is NOAA's start program's)."""
    import os

    word = os.environ.get(START_NUMBERS_ENV, "").strip()
    if not word:
        return rule
    if word not in START_NUMBERS:
        raise RrfsInitError(f"{START_NUMBERS_ENV}={word!r} is not one of {', '.join(START_NUMBERS)}")
    return START_NUMBERS[word]


def case9_jobs(row: Mapping[str, Any], *, init: Path, start_time: str, intervals: Sequence[tuple[str, Path]],
               nfglevels: int, out_dir: Path, carrier: Path, aerosols: Path,
               hydrometeors: str | None = None, condensate_load: bool | None = None,
               start_repairs: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """The grid carrier (from the case-7 init) and one ``case9`` job over every boundary time.

    A first guess with cloud for the whole column only (ECMWF's open data) has it put on the layers at every boundary
    time, as ``_column_cloud`` does in the start; ``hydrometeors`` is the start's ``--first-guess-hydrometeors``.
    ``condensate_load``: the columns carry the weight of their cloud and rain, as the start does after its condensate
    balance (None: what the receipt beside ``init`` says). Graupel that arrives without a number gets TEMPO's own and
    its volume. ``start_repairs``: the repairs of the air column the start took (``start_corrections``; None: what the
    receipt beside ``init`` says). NOAA's own recipe and strict numerics take none of these: they are the fork's case 9."""

    decl = declarations(row, start_time, "artifact")
    artifact = {"stage": "artifact", "config": {
        "template": str(init), "output": str(carrier), "dimensions": decl["dimensions"],
        "variables": decl["variables"], "attributes": decl["attributes"]}}
    c, lbc = row["case7"], row["lbc"]
    times = [t for t, _ in intervals]
    case9 = {"stage": "case9", "config": {
        "hydrometeors_rrfs": lbc["hydrometeors_rrfs"], "hydrometeors_gfs": lbc["hydrometeors_gfs"],
        "absent_numbers": lbc["absent_numbers"], "tempo_rap": c["tempo_rap"], "aerosolaware": lbc["aerosolaware"], "smoke": c["smoke"],
        "dust": c["dust"], "gocart_path": str(aerosols), "gocart_levels": c["gocart_levels"],
        "grid_path": str(carrier), "out_dir": str(out_dir), "start_time": times[0], "stop_time": times[-1],
        "intervals": [{"valid_time": t, "met_path": str(p)} for t, p in intervals],
        "n_fg_levels": int(nfglevels), "extrap_airtemp": c["extrap_airtemp"],
        "use_spechumd": c["use_spechumd"], "theta_adv_order": c["theta_adv_order"],
        "coef_3rd_order": c["coef_3rd_order"], "fg_interval_seconds": lbc["fg_interval_seconds"],
        "oned_underflow": c["oned_underflow"], "attr_overrides": {},
        "provenance": f"woof hex init, RRFS producer {row['source_pin'][:8]} boundaries"}}
    # Omission is the worker's established true default; only an explicit recipe overrides it.
    if "aerosol_climatology" in lbc:
        case9["config"]["aerosol_climatology"] = lbc["aerosol_climatology"]
    from ... import numerics
    from ...column_cloud import column_only, switched_off
    # Named only where it does something: a worker from before the switch refuses a key it does not know.
    if hydrometeors != "no" and not numerics.is_strict() and not switched_off() and column_only(intervals[0][1]):
        case9["config"]["column_cloud"] = True
    if lbc["absent_numbers"] == "from-mass" and lbc["hydrometeors_rrfs"] and not numerics.is_strict():
        from ...init_balance import start_was_balanced
        case9["config"]["tempo_graupel"] = True
        if start_was_balanced(init) if condensate_load is None else condensate_load:
            case9["config"]["condensate_load"] = True
        repairs = (start_corrections.wanted_at_the_edges(init) if start_repairs is None else
                   [name for name in start_repairs if start_corrections.CORRECTIONS[name].edges])
        if repairs:
            case9["config"]["corrections"] = dict.fromkeys(repairs, True)
    return [artifact, case9]


#: Case-9 switches a worker from before them refuses, and what its ``--capabilities`` calls each.
BOUNDARY_SWITCHES = {"condensate_load": ("lbc_condensate_load", "the pressure above a storm on the edge is too high by "
                                         "the weight of its cloud and rain"),
                     "tempo_graupel": ("lbc_tempo_graupel", "graupel coming over the edge has no volume and TEMPO reads "
                                       "it as its densest class")}


def _capabilities(worker: Path) -> dict[str, Any]:
    """What ``worker`` says of itself; nothing for one from before the question."""
    probe = subprocess.run([str(worker), "--capabilities"], capture_output=True, text=True)
    try:
        known = json.loads(probe.stdout) if probe.returncode == 0 else {}
    except ValueError:
        known = {}
    return known if isinstance(known, dict) else {}


def switches_worker_takes(worker: Path, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``jobs`` without the switches and the start's repairs (``start_corrections``) that ``worker`` does not know, each
    named on stderr with what it leaves."""
    import sys

    asked = [name for name in BOUNDARY_SWITCHES if any(name in job["config"] for job in jobs)]
    repairs = [name for name in start_corrections.CORRECTIONS
               if any(name in job["config"].get("corrections", ()) for job in jobs)]
    if not asked and not repairs:
        return jobs
    known = _capabilities(worker)
    missing = [name for name in asked if known.get(BOUNDARY_SWITCHES[name][0]) is not True]
    for name in missing:
        print(f"WARNING {worker} does not take {name}: {BOUNDARY_SWITCHES[name][1]}. Stage the rw_mpas_init_v831 of "
              "this release (woof fetch-bridges)", file=sys.stderr, flush=True)
    listed = known.get("corrections")
    held = start_corrections.taken(worker, repairs, listed if isinstance(listed, list) else ())
    kept = []
    for job in jobs:
        config = {k: v for k, v in job["config"].items() if k not in missing and k != "corrections"}
        if names := [name for name in job["config"].get("corrections", ()) if name in held]:
            config["corrections"] = dict.fromkeys(names, True)
        kept.append({**job, "config": config})
    return kept


def _start_repairs(asked: Sequence[Mapping[str, Any]], run: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The start receipt's line on the repairs ``asked`` for and those the worker took."""
    names = lambda jobs: [name for job in jobs for name in job["config"].get("corrections", ())]  # noqa: E731
    return start_corrections.record(names(asked), names(run))


def _four_layer_soil(row: Mapping[str, Any], met: Path, case7_met: Path, levels: int, work: Path, *,
                     named: str | None = None, remap: str = "auto"):
    """(the MET case 7 reads, its soil level count, what to do to the init after case 7) for RUC's nine levels.

    Four layers take the step in ``ruc_soil`` unless the start program's own arithmetic is named; nine levels and
    every other land model's layers pass as they are. The last item returns the receipt of what ran."""
    from ...cycle.soil_wetness import source_soil_model, warn_of_unknown_soil
    from ...frozen_soil import soil_label
    from ...init_door import first_guess_soil
    from ...ruc_soil import build_levels, carry_layers, step_choice

    if row["soil"].get("recipe") != "fork-ruc9":
        return case7_met, levels, None
    record = {"schema": "hex.source-soil/v1", "source_soil_model": "ruc", "target_soil_model": "ruc", "land_surface": "ruc"}
    if levels != 4:
        return case7_met, levels, lambda init: {**record, "moisture": "as published: the source's nine levels are RUC's"}
    fields, spacing = first_guess_soil(met)
    label = soil_label(met)
    model, published = source_soil_model(fields)
    warn_of_unknown_soil(model, published)
    record.update(source_soil_model=model, source_layers_cm=[list(v) for v in published])
    try:
        step, chosen_by = step_choice(row, named)
        if step == "1d6e370e":
            return case7_met, levels, lambda init: {**record, "ruc_soil_step": step, "chosen_by": chosen_by,
                                                    "moisture": "as published, then the start program's own step"}
        layers = carry_layers(case7_met, work / "ruc-layers.met")
    except ValueError as error:
        raise RrfsInitError(f"RUC's soil levels: {error}") from error

    def build(init: Path) -> dict[str, Any]:
        (work / "ruc-layers.met").unlink()
        return {**record, "ruc_soil_step": step, "chosen_by": chosen_by,
                **build_levels(init, layers, source_model=model, spacing_deg=spacing, convert=remap != "off", step=step,
                               soil_source=label)}

    return work / "ruc-layers.met", 9, build


def _snow_by_height(out: Path, met: Path, ruc_step: str | None, density: dict[str, Any]) -> dict[str, Any]:
    """The source's snow kept to the heights its own points have it at (``snow_placement``); its receipt."""
    from ...cycle.soil_wetness import source_soil_model
    from ...init_door import first_guess_soil
    from ...snow_placement import place_snow
    try:
        return place_snow(out, met, source_model=source_soil_model(first_guess_soil(Path(met))[0])[0],
                          ruc_step=ruc_step, density=density)
    except Exception as error:
        out.unlink(missing_ok=True)
        raise RrfsInitError(f"the source's snow could not be placed by height and the init was removed: {error}") from error


def _ice_thickness(out: Path, met: Path, surface_met=None) -> dict[str, Any]:
    """The source's own sea-ice thickness in the init (ice_thickness), with its receipt."""
    from ...ice_thickness import place_thickness
    try:
        return place_thickness(out, met, surface_met)
    except Exception as error:
        out.unlink(missing_ok=True)
        raise RrfsInitError(f"the source's sea-ice thickness could not be given to the init, which was removed: {error}") from error


def _ice_column(out: Path, met: Path) -> dict[str, Any]:
    """The source's own temperatures down its ice (``ice_column``); its receipt."""
    from ...ice_column import place_column
    try:
        return place_column(out, met)
    except Exception as error:
        out.unlink(missing_ok=True)
        raise RrfsInitError(f"the source's ice temperatures could not be given to the init, which was removed: {error}") from error


def _snow_depth(out: Path, met: Path, placed: dict[str, Any]) -> dict[str, Any]:
    """The source's own snow depth in place of a fixed density (``snow_depth``); its receipt."""
    from ...snow_depth import place_depth
    try:
        return place_depth(out, met, placed)
    except Exception as error:
        out.unlink(missing_ok=True)
        raise RrfsInitError(f"the source's snow depth could not be given to the init, which was removed: {error}") from error


def _observed_snow(out: Path, start_time: str) -> dict[str, Any]:
    """The US snow analysis at the hour of the start in place of the source's snow (``snow_analysis``); its receipt."""
    from ...snow_analysis import observed_snow
    try:
        return observed_snow(out, start_time)
    except Exception as error:
        out.unlink(missing_ok=True)
        raise RrfsInitError(f"the snow analysis could not be given to the init, which was removed: {error}") from error


def _frozen_soil(out: Path, met: Path) -> dict[str, Any]:
    """Soil that the source holds frozen and too cold, repaired after the snow is laid (``frozen_soil``); its receipt."""
    import sys

    from ...frozen_soil import repair, spoken
    try:
        receipt = repair(out, met)
    except Exception as error:
        out.unlink(missing_ok=True)
        raise RrfsInitError(f"the source's frozen soil could not be repaired and the init was removed: {error}") from error
    if line := spoken(receipt):
        print(line, file=sys.stderr, flush=True)
    return receipt


def _ridge_temperature(out: Path, met: Path) -> dict[str, Any]:
    """Skin and upper soil of ground above the source's own, by the fall of the source's air (``ridge_temperature``); its
    receipt."""
    from ...ridge_temperature import carry
    try:
        return carry(out, met)
    except BaseException as error:
        out.unlink(missing_ok=True)
        raise RrfsInitError(f"the temperature of high ground could not be given to the init, which was removed: {error}") from error


def _column_cloud(out: Path, met: Path, wanted: bool = True) -> dict[str, Any]:
    """The cloud of a source that publishes it for the whole column, put into the start's levels (``column_cloud``)."""
    from ... import numerics
    from ...column_cloud import place_cloud
    try:
        return place_cloud(out, met, wanted=wanted and not numerics.is_strict())
    except Exception as error:
        out.unlink(missing_ok=True)
        raise RrfsInitError(f"the source's cloud could not be placed and the init was removed: {error}") from error


def _open_water(out: Path, met: Path, start_time: str, sfc_met: Path | None = None) -> dict[str, Any]:
    """Open water takes the source's own water temperature, and a small lake that of the soil round it and the ice of
    the day's map (``water_start``); its receipt. ``sfc_met``: the surface file whose sea the worker read, which stays.
    The worker interpolates the skin over land and water alike. Strict numerics keeps
    the worker's bytes."""
    from ... import numerics
    from ...water_start import inland_water_pass

    if numerics.is_strict():
        return {"applied": False, "reason": "strict numerics: the producer's own skin temperature"}
    try:
        return inland_water_pass(out, met, {}, mask=True, start_time=start_time, sfc_met=sfc_met)
    except BaseException as error:
        out.unlink(missing_ok=True)
        raise RrfsInitError(f"the source's water temperature could not be given to the init, which was removed: "
                            f"{error}") from error


def _sea_ice_share(out: Path, met: Path, start_time: str) -> dict[str, Any]:
    """The open water between the floes where the source gives ice as yes or no (``sea_ice_share``); its receipt."""
    from ...sea_ice_share import place_share
    try:
        return place_share(out, met, start_time)
    except BaseException as error:
        out.unlink(missing_ok=True)
        raise RrfsInitError(f"the share of sea ice could not be given to the init, which was removed: {error}") from error


def _observed_lakes(out: Path, start_time: str) -> dict[str, Any]:
    """The Great Lakes' ice and water temperature from the day's lake analysis (``lake_analysis``); its receipt."""
    from ...lake_analysis import observed_lakes
    try:
        return observed_lakes(out, start_time)
    except BaseException as error:
        out.unlink(missing_ok=True)
        raise RrfsInitError(f"the lake analysis could not be written and the init was removed: {error}") from error


def init_on_template(*, suite: str, template: Path, met: Path, out: Path, start_time: str,
                     nfglevels: int, nfgsoillevels: int,
                     condensate_balance: bool | None = None) -> dict[str, Any]:
    """Case 7 on a cut of an existing producer init, retaining its vertical grid cell for cell.

    Preparing the cut again smooths its terrain with different neighbours and changes its vertical grid.
    A blend would then add fields held at different heights. The whole-mesh init already carries the
    prepare fields, so its cut serves as static, capsule and reference for case 7 alone.
    """
    producer = producer_for_suite(suite)
    if producer is None:
        raise RrfsInitError(f"{suite} names no init producer for the shared vertical template")
    key, row = producer
    missing = static_missing_fields(template, row)
    if missing:
        raise RrfsInitError(f"the cut producer template {template} lacks {', '.join(missing)}")
    worker = resolve_worker(row)
    aerosols = resolve_aerosol_table(None)
    out.parent.mkdir(parents=True, exist_ok=True)
    from ...soil_handover import handover_or_fork
    from ...init_balance import balance_choice, complete_init
    try:
        soil_met, soil_levels, soil_handover = handover_or_fork(
            met, out.parent / (out.name + ".soil-normalized.met"),
            target_depths=row["soil"].get("node_depths_m"), requested=nfgsoillevels)
    except ValueError as error:
        raise RrfsInitError(f"soil handover: {error}") from error
    case7_met, soil_levels, soil_note = fork_soil_first_guess(row, Path(soil_met), int(soil_levels),
                                                              out.parent / "template-init-soil")
    case7_met, soil_levels, build_soil = _four_layer_soil(row, met, case7_met, soil_levels,
                                                          out.parent / "template-init-ruc-soil")
    jobs = case7_jobs(row, static=template, met=case7_met, start_time=start_time,
                     nfglevels=nfglevels, nfgsoillevels=soil_levels, artifact=template,
                     out=out, levels_file=out.parent / "unused-levels.txt", aerosols=aerosols,
                     regional=True)[1:]
    asked, jobs = jobs, switches_worker_takes(worker, jobs)
    repairs = _start_repairs(asked, jobs)
    stages = run_jobs(worker, jobs, out.parent / "template-init-logs")
    shutil.rmtree(out.parent / "template-init-soil", ignore_errors=True)
    _refuse_cold_land_soil(out, row, soil_levels)
    source_soil = build_soil(out) if build_soil else None
    water = _open_water(out, Path(met), start_time)
    share = _sea_ice_share(out, Path(met), start_time)
    lakes = _observed_lakes(out, start_time)
    density: dict[str, Any] = {}
    snow = _snow_by_height(out, met, (source_soil or {}).get("ruc_soil_step"), density)
    depth = _snow_depth(out, met, density)
    seen_snow = _observed_snow(out, start_time)
    ridges = _ridge_temperature(out, Path(met))
    frozen = _frozen_soil(out, Path(met))
    thickness = _ice_thickness(out, met)
    ice_column = _ice_column(out, met)
    cloud = _column_cloud(out, met)
    shutil.rmtree(out.parent / "template-init-ruc-soil", ignore_errors=True)
    balance_enabled, balance_by = balance_choice(
        None if condensate_balance is None else ("yes" if condensate_balance else "no"))
    try:
        balance_receipt = {**complete_init(out, enabled=balance_enabled), "chosen_by": balance_by}
    except ValueError as error:
        out.unlink(missing_ok=True)
        raise RrfsInitError(f"the condensate balance refused this init and the incomplete file was removed: {error}") from error
    from ...start_two_metre import keep
    two_metre = keep(out, met)
    if Path(soil_met) != Path(met):
        Path(soil_met).unlink()
    result = {"producer": key, "vertical_template": str(template), "stages": stages,
              "first_guess": {"nfglevels": nfglevels, "nfgsoillevels": soil_levels},
              "soil_handover": soil_handover, "condensate_balance": balance_receipt, "snow_by_height": snow,
              "snow_depth": depth, "observed_snow": seen_snow, "ridge_temperature": ridges, "frozen_soil": frozen,
              "ice_thickness": thickness,
              "ice_column": ice_column, "column_cloud": cloud, "start_two_metre": two_metre, "open_water": water,
              "sea_ice_share": share, "observed_lakes": lakes, start_corrections.RECEIPT: repairs}
    if soil_note:
        result["first_guess_soil"] = soil_note
    if source_soil:
        result["source_soil"] = source_soil
    out.with_name(out.name + ".provenance.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def aerosol_selection(job: Mapping[str, Any], result: Any) -> dict[str, Any] | None:
    """Name the case-7 source actually used, including older worker receipts.

    The worker's ``aerosols.source_present`` describes the GOCART file, not
    the first guess. Its native branch emits both scalars and leaves that
    GOCART audit empty. Do not label a missing/unknown audit as native.
    """
    if job.get("stage") != "case7" or not isinstance(result, dict):
        return None
    audit = result.get("aerosols")
    if not isinstance(audit, dict):
        return None
    cfg = job["config"]
    record = {"tempo_rap": cfg["tempo_rap"], "fields": {"nwfa": "QNWFA", "nifa": "QNIFA"}}
    if audit.get("records_read", 0) > 0 and audit.get("source_present"):
        return dict(record, selected="climatology", source=audit["source"],
                    reason="native pair unavailable to worker" if cfg["tempo_rap"] else "tempo_rap disabled")
    emitted = set(result.get("emit", {}).get("computed", []))
    if (cfg["tempo_rap"] and {"nwfa", "nifa"} <= emitted
            and audit.get("records_read") == 0 and audit.get("source") == ""
            and audit.get("source_present") is False):
        return dict(record, selected="native", source=cfg["met_path"],
                    interpolation="scalar horizontal interpolation; nonnegative donors; linear height, constant ends")
    return dict(record, selected="unknown", reason="worker audit does not establish the source")


#: A path the whole-mesh init publishes its prepared vertical template to (a hard link of the ``prepare`` stage's
#: artifact) the moment that stage ends, before ``case7`` runs: a blended start cuts its inside template from it while
#: the outside's case 7 is still running (woof.hex.blend_start, the zoom arm's start beside the outside).  Unset: nothing
#: is published and the init runs as before.
PREPARED_TEMPLATE_ENV = "WOOF_HEX_PREPARED_TEMPLATE"


def publish_prepared(target: str | None, artifact: Path):
    """``run_jobs``'s ``after`` hook: link ``artifact`` to ``target`` once the ``prepare`` stage has written it, then
    write ``target.ready``; None when no target is named."""

    if not target:
        return None

    def after(job: Mapping[str, Any]) -> None:
        if job.get("stage") != "prepare" or not artifact.is_file():
            return
        destination = Path(target)
        partial = destination.with_name(destination.name + ".linking")
        partial.unlink(missing_ok=True)
        try:
            import os
            os.link(artifact, partial)
        except OSError:
            shutil.copyfile(artifact, partial)
        partial.replace(destination)
        destination.with_name(destination.name + ".ready").write_text(str(artifact) + "\n", encoding="utf-8")

    return after


def run_jobs(worker: Path, jobs: Sequence[Mapping[str, Any]], logs: Path, after=None) -> list[dict[str, Any]]:
    """Run each job through the worker (its stdin is the job); every stage is Rust on all cores.  ``after(job)`` runs
    once each job has ended well (publish_prepared).

    A worker from before the repairs of the start lays the static's pixels as the fork does and refuses the word for it, and
    an exact start beside it would stop there; it gets the job without the word."""
    if any("native_subpixels" in job.get("config", ()) for job in jobs) and "corrections" not in _capabilities(worker):
        jobs = [{**job, "config": {k: v for k, v in job.get("config", {}).items() if k != "native_subpixels"}}
                for job in jobs]
    receipts = []
    logs.mkdir(parents=True, exist_ok=True)
    for index, job in enumerate(jobs):
        started = time.monotonic()
        log = logs / f"{index:02d}-{job['stage']}.log"
        with log.open("wb") as stream:
            completed = subprocess.run([str(worker)], input=json.dumps(job).encode(),
                                       stdout=subprocess.PIPE, stderr=stream)
        if completed.returncode:
            raise RrfsInitError(f"RRFS producer stage {job['stage']} failed (rc {completed.returncode}); "
                                f"its log is {log}")
        try:
            result = json.loads(completed.stdout or b"null")
        except json.JSONDecodeError:
            result = {"stdout": completed.stdout.decode("utf-8", "replace")[-4000:]}
        receipt = {"stage": job["stage"], "seconds": round(time.monotonic() - started, 3),
                   "log": str(log), "result": result}
        selection = aerosol_selection(job, result)
        if selection is not None:
            receipt["aerosol_selection"] = selection
        receipts.append(receipt)
        if after is not None:
            after(job)
    return receipts


def run_boundary_jobs(worker:Path,jobs:list[dict[str,Any]],logs:Path,*,wait_for_all:bool=False)->list[dict[str,Any]]:
    """Return after the initial interpolation pair; the producer owns later hours.

    Old workers retain their synchronous contract. The new worker publishes the
    consumer's existing atomic schedule and durable, hashed per-file markers.
    """
    import os
    import sys
    from ...lbc_stream import READY, atomic_json, file_name

    jobs=switches_worker_takes(worker,jobs)
    probe=subprocess.run([str(worker),"--capabilities"],capture_output=True,text=True)
    try:
        streaming=probe.returncode==0 and json.loads(probe.stdout).get("lbc_ready_markers") is True
    except (ValueError,AttributeError):
        streaming=False
    if wait_for_all or not streaming or len(jobs[-1]["config"]["intervals"])<2:
        return run_jobs(worker,jobs,logs)
    receipts=run_jobs(worker,jobs[:-1],logs)
    job=json.loads(json.dumps(jobs[-1]))
    output=Path(job["config"]["out_dir"])
    work=output/".rrfs-producer"
    if (work/"running.json").exists() and not (work/"complete.json").exists() and not (output/"lbc-failed.json").exists():
        previous=json.loads((work/"running.json").read_text())
        try:
            os.kill(previous["pid"],0)
        except ProcessLookupError:
            pass
        else:
            raise RrfsInitError(f"a boundary producer is still using {output} (pid {previous['pid']})")
    if work.exists():
        shutil.rmtree(work)
    (work/"met").mkdir(parents=True)
    # Inputs survive a caller's preparation cleanup. Hard links keep the same
    # immutable bytes without copying weather arrays or retaining open handles.
    for index,interval in enumerate(job["config"]["intervals"]):
        original=Path(interval["met_path"])
        pinned=work/"met"/f"{index:04d}"
        try:
            os.link(original,pinned)
        except OSError:
            # Separate filesystems cannot retain inputs by hard link. Keep
            # the original synchronous contract, without a bulk copy stage.
            shutil.rmtree(work)
            return receipts+run_jobs(worker,jobs[-1:],logs)
        interval["met_path"]=str(pinned)
    (output/"lbc-failed.json").unlink(missing_ok=True)
    for interval in job["config"]["intervals"]:
        (output/(file_name(interval["valid_time"])+".ready.json")).unlink(missing_ok=True)
    specification=work/"job.json"
    specification.write_text(json.dumps(job)+"\n")
    started=time.monotonic()
    with (work/"producer.log").open("wb") as log:
        child=subprocess.Popen([sys.executable,"-m","woof.hex.mpasphys.rrfs.lbc_background",str(worker),str(specification)],
                               stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    atomic_json(work/"running.json",{"pid":child.pid,"worker":str(worker)})
    for interval in job["config"]["intervals"][:2]:
        when=interval["valid_time"]
        marker=output/(file_name(when)+".ready.json")
        print(f"init: waiting for complete boundary {when}; producer pid {child.pid}",file=sys.stderr,flush=True)
        while not marker.is_file():
            failure=output/"lbc-failed.json"
            if failure.exists() or child.poll() is not None:
                raise RrfsInitError(f"boundary producer failed; {failure if failure.exists() else work/'producer.log'}")
            if time.monotonic()-started>1800:
                raise RrfsInitError(f"timed out waiting for boundary {when}; log {work/'producer.log'}")
            time.sleep(0.05)
        record=json.loads(marker.read_text())
        # The worker has already synced and hashed the file. The forecast
        # independently verifies the digest when it admits each endpoint.
        if record.get("schema")!=READY or record.get("valid_time")!=when or (output/file_name(when)).stat().st_size!=record.get("bytes"):
            raise RrfsInitError(f"invalid complete boundary receipt {marker}")
    receipts.append({"stage":"case9","seconds":round(time.monotonic()-started,3),"log":str(work/"producer.log"),
                     "result":{"background_pid":child.pid,"series":str(output/"lbc-series.json"),
                               "complete_receipt":str(work/"complete.json"),"forecast_ready_times":2}})
    return receipts


def resolve_aerosol_table(explicit: Path | None) -> Path:
    """The monthly TEMPO aerosol climatology the fork reads when the first guess has none."""

    from woof.ingest.wif_climatology import resolve_wif_climatology

    resolution = resolve_wif_climatology(explicit)
    if not resolution.resolved:
        from woof.table_assets import stage_wif_dataset
        from woof.ingest.wif_dataset import resolve_wif_data_root, WIF_DATASET_FILE

        if stage_wif_dataset() != 0:
            raise RrfsInitError("the RRFS init needs QNWFA_QNIFA_SIGMA_MONTHLY.dat for TEMPO's nwfa/nifa when "
                                "the first guess carries none, and staging it failed; pass --wif-climatology")
        resolution = resolve_wif_climatology(resolve_wif_data_root() / WIF_DATASET_FILE)
    if not resolution.resolved:
        raise RrfsInitError("QNWFA_QNIFA_SIGMA_MONTHLY.dat did not resolve; pass --wif-climatology")
    return Path(resolution.path)


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


# The init door's numerical switches that the RRFS producer takes from its row (``case7``), never from the command
# line: (flag, argparse attribute, case7 key, how the command-line word is read as the row's value).
_yes = lambda word: {"yes": True, "no": False}.get(str(word), word)
RECIPE_SWITCHES = (
    ("--extrap-airtemp", "extrap_airtemp", "extrap_airtemp", str),
    ("--use-spechumd", "use_spechumd", "use_spechumd", _yes),
    ("--theta-adv-order", "theta_adv_order", "theta_adv_order", int),
    ("--coef-3rd-order", "coef_3rd_order", "coef_3rd_order", float),
    ("--virtual-factor", "virtual_factor", "virtual_factor", str),
    ("--deep-soil-moisture", "deep_soil_moisture", "deep_moisture", str),
    ("--landuse-table", "landuse_table", "landuse_table", str),
    ("--frac-seaice", "frac_seaice", "frac_seaice", _yes),
    ("--tsk-seaice-threshold", "tsk_seaice_threshold", "tsk_seaice_threshold", float),
    ("--oned-underflow", "oned_underflow", "oned_underflow", str),
)


def without_recipe_switches(argv: Sequence[Any]) -> list[str]:
    """``argv`` with the recipe switches (and their values) taken out, for an init whose producer runs its own recipe.

    THE BREAKAGE THIS PREVENTS (render-anywhere item 42, all five places, 22 Nov 2026): init-source handed every init
    the v8.4.2 run switches from its own table, so every hrrrv5 start told the user "these switches are NOT used:
    --extrap-airtemp constant ...; --use-spechumd no ...; --landuse-table ...; --tsk-seaice-threshold 100.0 ...
    Drop them", naming words nobody had typed. A door now hands a producer suite's init none of them, so the note
    names only switches a caller set."""
    flags = {flag for flag, *_ in RECIPE_SWITCHES}
    out: list[str] = []
    words = [str(word) for word in argv]
    index = 0
    while index < len(words):
        word = words[index]
        if word in flags:
            index += 2
            continue
        if word.split("=", 1)[0] in flags:
            index += 1
            continue
        out.append(word)
        index += 1
    return out


def recipe_switches_given(arguments: Any, row: Mapping[str, Any]) -> dict[str, Any]:
    """Each recipe switch the caller gave, checked against the producer row. The row's value always runs; a switch
    with another value is not used, and the init says so once (stderr) and records it in its provenance.

    THE BREAKAGE IT PREVENTS (model audit D22, 15 Nov 2026): Oklahoma's 6 km start was made with
    ``--extrap-airtemp constant --tsk-seaice-threshold 100.0 --landuse-table MODIFIED_IGBP_MODIS_NOAH`` on the
    command line, and the producer ran lapse-rate, 271.4 and MODIFIED_IGBP_MODIS_NOAH_15s from its row with rc 0
    and no word: the command line misstated the recipe that ran. Not a refusal: the regional, init-source and
    moving-member doors hand the v8.4.2 run switches to every init, the RRFS suites included, and a refusal would
    stop those routes on a switch the producer never reads.

    -> {"equal": {flag: value}, "ignored": {flag: {"given": value, "recipe": row value}}}"""

    case7, given, ignored = row["case7"], {}, {}
    for flag, attribute, key, read in RECIPE_SWITCHES:
        value = getattr(arguments, attribute, None)
        if value is None or key not in case7:
            continue
        try:
            word = read(value)
        except (TypeError, ValueError):
            word = value
        same = (abs(float(word) - float(case7[key])) <= 1e-9 * max(1.0, abs(float(case7[key])))
                if read is float else word == case7[key])
        if same:
            given[flag] = value
        else:
            ignored[flag] = {"given": value, "recipe": case7[key]}
    if ignored:
        import sys

        print(f"init: --physics-suite {arguments.physics_suite} initializes with the RRFS producer's own recipe "
              f"({row['source_pin'][:8]}, row case7); these switches are NOT used: "
              + "; ".join(f"{flag} {v['given']} (the recipe runs {v['recipe']!r})" for flag, v in ignored.items())
              + ". Drop them; the provenance records them as ignored_switches", file=sys.stderr)
    return {"equal": given, "ignored": ignored}


def run_rrfs_init(arguments: Any, producer: tuple[str, Mapping[str, Any]]) -> int:
    """``woof hex init --physics-suite <RRFS suite>``: the fork's case-7 init (and case-9 boundaries)."""

    from ... import __version__

    key, row = producer
    started = time.monotonic()
    # A grid with no static is a static that lacks every field the suite reads: the fork static is built from the
    # grid and the geography (render-anywhere item 6: `--grid --geog` with no --static was refused).
    for flag, value in (("--met", arguments.met), ("--static", arguments.static or arguments.grid),
                        ("--out", arguments.out), ("--start-time", arguments.start_time),
                        ("--nfglevels", arguments.nfglevels)):
        if value is None:
            raise RrfsInitError(f"{flag} was not given; the RRFS producer cannot infer it")
    if getattr(arguments, "land_surface", None) not in (None, row["soil"]["land_surface"]):
        raise RrfsInitError(f"--physics-suite {arguments.physics_suite} runs {row['soil']['land_surface']} "
                            f"on {row['soil']['n_soil_layers']} soil levels; drop --land-surface "
                            f"{arguments.land_surface}")
    given_switches = recipe_switches_given(arguments, row)
    out = Path(arguments.out).expanduser().absolute()
    if not out.parent.is_dir():
        raise RrfsInitError(f"output directory {out.parent} does not exist; create it first")
    from ...init_door import resolve_met_source

    met = resolve_met_source(Path(arguments.met).expanduser()).resolve()
    static = Path(arguments.static or arguments.grid).expanduser().absolute()
    grid = Path(arguments.grid).expanduser().absolute() if arguments.grid else None
    from ...hrrr_intermediate import uncovered_cells_refusal

    uncovered = uncovered_cells_refusal(met, grid or static)
    if uncovered:
        raise RrfsInitError(uncovered)
    geog = Path(arguments.geog).expanduser().absolute() if getattr(arguments, "geog", None) else None
    work = out.with_name(out.name + ".rrfs-work")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    worker = resolve_worker(row, getattr(arguments, "rrfs_worker", None))
    jobs: list[dict[str, Any]] = []
    stored_static = fork = None
    missing = static_missing_fields(static, row)
    if missing and geog is None and grid is not None:
        # The geography the mesh's own static was built from (woof's fetch-geog ladder): a stock install has one,
        # and the datasets the fork static adds are fetched into it (stage_missing_static_geog, item 2).
        geog = default_static_geog()
    if missing:
        if geog is None or grid is None:
            raise RrfsInitError(
                f"{static} lacks {', '.join(missing)}, which --physics-suite {arguments.physics_suite} reads "
                "(RUC: landusef/soilf, driver_lsm.F:471-514; the surface update: lai12m, update_surface.F:101-140). "
                # render-anywhere item 6 (hex 0.6.2, 22 Nov 2026): this said "Pass --grid and --geog", and doing
                # just that (no --static) was refused with "--static is required to build the init".
                f"Keep --grid {grid if grid is not None else 'GRID'} and --static {static}, and add --geog ROOT "
                "(a WPS geography root with MODIS 15 s land use, modis_landuse_20class_15s, BNU soils and MODIS LAI: "
                "`woof fetch-geog --root ROOT --datasets modis_landuse_20class_15s --source ncar` adds the land use); "
                "the init then builds the fork static first. Or pass a static the fork's init_atmosphere made")
        rrfs_static = out.with_name(out.name + ".rrfs-static.nc")
        choice, chosen = deep_soil_choice(row, getattr(arguments, "deep_soil_temperature", None))
        if chosen.get("licence_hold"):
            import sys
            print(f"init: deep-soil temperature {chosen['dataset']} selected by name: {chosen['licence_hold']}",
                  file=sys.stderr)
        deep_soil = {"choice": choice, "built_here": True, **chosen}
        # THE BREAKAGE THIS PREVENTS (hrrrv5 937.5 m region, a recorded run, 2026-10-31): a cell narrower than
        # a 30-arc-second pixel owns no sample at the recipe's factor 1, so its terrain is 0/0. 1,134 of 14,875 cells came
        # out NaN, terrain smoothing spread it, and the init refused 4,367 land cells as "soil temperature of 0 K". The
        # hex static takes the same factor from the same helper; a mesh with no such cell keeps the recipe's bytes.
        from ...mesh_point import thirty_second_supersample

        fork = static_job(row, grid=grid, geog=geog, out=rrfs_static, valid_time=arguments.start_time,
                          deep_soil=choice, supersample_30s=thirty_second_supersample(grid))
        # The preparation store's copy of this exact job, when one is configured and holds it (FORK_STATIC_KIND).
        stored_static = fetch_fork_static(fork, worker, key, row)
        if stored_static is None:
            jobs.append(fork)
        static = rrfs_static
    else:
        deep_soil = {"built_here": False,
                     "about": f"the given static {static.name} carries its own deep-soil temperature (soiltemp); "
                              "no fork static was built, so none was chosen here"}
    levels = work / "ZETA_LEVELS.txt"
    levels.write_text(specified_levels_text(row))
    aerosols = resolve_aerosol_table(getattr(arguments, "wif_climatology", None))
    regional = mesh_is_regional(static if not missing else (grid or static))
    # Soil count is a property of the records, not of a caller's stale flag.
    # In particular, the no-suite projected intermediate retains native RUC
    # nodes alongside four layers. Select the nodes before the worker reads it.
    from ...soil_handover import handover_or_fork
    try:
        soil_met, soil_levels, soil_handover = handover_or_fork(
            met, work / "soil-normalized.met", target_depths=row["soil"].get("node_depths_m"),
            requested=getattr(arguments, "nfgsoillevels", None))
    except ValueError as error:
        raise RrfsInitError(f"soil handover: {error}") from error
    soil_handover["normalized_met_sha256"] = _sha256(soil_met)
    case7_met, soil_levels, soil_note = fork_soil_first_guess(row, Path(soil_met), int(soil_levels),
                                                              work / "first-guess-soil")
    case7_met, soil_levels, build_soil = _four_layer_soil(
        row, met, case7_met, soil_levels, work, named=getattr(arguments, "ruc_soil_step", None),
        remap=getattr(arguments, "soil_remap", None) or "auto")
    jobs += case7_jobs(row, static=static, met=case7_met, start_time=arguments.start_time,
                       nfglevels=arguments.nfglevels, nfgsoillevels=soil_levels,
                       artifact=work / "artifact.nc", out=out, levels_file=levels, aerosols=aerosols,
                       regional=regional, sfc_met=getattr(arguments, "sfc_met", None),
                       seaice_met=getattr(arguments, "seaice_met", None), version=__version__)
    asked, jobs = jobs, switches_worker_takes(worker, jobs)
    repairs = _start_repairs(asked, jobs)
    import os
    receipts = run_jobs(worker, jobs, work / "logs",
                        after=publish_prepared(os.environ.get(PREPARED_TEMPLATE_ENV), work / "artifact.nc"))
    if fork is not None and stored_static is None:
        stage_fork_static(fork, worker, key, row, receipts[0])
    if stored_static is not None:
        receipts.insert(0, stored_static)
    # The re-layered copy is rebuilt from the source's intermediate on every run.
    shutil.rmtree(work / "first-guess-soil", ignore_errors=True)
    _refuse_cold_land_soil(out, row, soil_levels)
    source_soil = build_soil(out) if build_soil else None
    water = _open_water(out, Path(met), arguments.start_time, getattr(arguments, "sfc_met", None))
    share = _sea_ice_share(out, Path(met), arguments.start_time)
    lakes = _observed_lakes(out, arguments.start_time)
    density: dict[str, Any] = {}
    snow = _snow_by_height(out, met, (source_soil or {}).get("ruc_soil_step"), density)
    depth = _snow_depth(out, met, density)
    seen_snow = _observed_snow(out, arguments.start_time)
    ridges = _ridge_temperature(out, Path(met))
    frozen = _frozen_soil(out, Path(met))
    thickness = _ice_thickness(out, met, getattr(arguments, "sfc_met", None))
    ice_column = _ice_column(out, met)
    cloud = _column_cloud(out, met, getattr(arguments, "first_guess_hydrometeors", None) != "no")
    from ...init_balance import balance_choice, complete_init
    balance_enabled, balance_by = balance_choice(getattr(arguments, "condensate_balance", None))
    try:
        balance_receipt = {**complete_init(out, enabled=balance_enabled), "chosen_by": balance_by}
    except ValueError as error:
        # The balance writes block by block: a refusal part way leaves a half-balanced file.
        out.unlink(missing_ok=True)
        raise RrfsInitError(f"the condensate balance refused this init and the incomplete file was removed: {error}") from error
    from ...start_two_metre import keep
    two_metre = keep(out, met)
    lbc_files: list[str] = []
    lbc_met = list(getattr(arguments, "lbc_met", None) or [])
    _, boundary_record = boundary_recipe(row, getattr(arguments, "boundary_recipe", None), [])
    if lbc_met:
        intervals = []
        for spec in lbc_met:
            when, _, path = str(spec).partition("=")
            if not path:
                raise RrfsInitError(f"--lbc-met {spec!r} is not TIME=MET_PATH")
            intervals.append((when, resolve_met_source(Path(path).expanduser()).resolve()))
        row, boundary_record = boundary_recipe(row, getattr(arguments, "boundary_recipe", None), intervals)
        lbc_dir = Path(arguments.lbc_dir).expanduser().absolute() if getattr(arguments, "lbc_dir", None) \
            else out.parent
        lbc_dir.mkdir(parents=True, exist_ok=True)
        receipts += run_boundary_jobs(worker, case9_jobs(row, init=out, start_time=arguments.start_time,
                                                intervals=intervals, nfglevels=arguments.nfglevels,
                                                out_dir=lbc_dir, carrier=work / "carrier.nc", aerosols=aerosols,
                                                hydrometeors=getattr(arguments, "first_guess_hydrometeors", None),
                                                condensate_load=balance_enabled,
                                                start_repairs=repairs["applied"]),
                                                work / "logs-lbc",
                                                wait_for_all=getattr(arguments,"wait_for_all_boundaries",False))
        lbc_files = sorted(str(p) for p in lbc_dir.glob("lbc.*.nc") if p.with_name(p.name+".ready.json").exists()) \
            if any(r.get("result",{}).get("background_pid") for r in receipts) else sorted(str(p) for p in lbc_dir.glob("lbc.*.nc"))
    oro = _gsl_orography(row, grid=grid, geog=geog, out=out.parent / row["gwd"]["file"],
                         choice=getattr(arguments, "ugwp_oro", None) or row["gwd"]["default"], work=work)
    payload = {
        "schema": "gpuwm-hex.init-provenance/rrfs-v1",
        "tool": "woof hex init",
        "door_version": __version__,
        "physics_suite": arguments.physics_suite,
        "producer": {"key": key, "source_pin": row["source_pin"], "worker": str(worker),
                     "worker_sha256": _sha256(worker), "abi": row["worker"]["abi"]},
        "recipe": {name: row[name] for name in ("soil", "vertical", "case7", "aerosols", "hydrometeors", "lbc")},
        "given_switches": given_switches["equal"],
        "ignored_switches": given_switches["ignored"],
        "inputs": {"met": str(met), "met_sha256": _sha256(met), "static": str(static),
                   "aerosol_climatology": str(aerosols), "aerosol_climatology_sha256": _sha256(aerosols)},
        "deep_soil_temperature": deep_soil,
        "soil_handover": soil_handover,
        **({"first_guess_soil": soil_note} if soil_note else {}),
        **({"source_soil": source_soil} if source_soil else {}),
        "snow_by_height": snow,
        "snow_depth": depth, "observed_snow": seen_snow,
        "ridge_temperature": ridges,
        "frozen_soil": frozen,
        "ice_thickness": thickness,
        "ice_column": ice_column,
        "column_cloud": cloud,
        "open_water": water,
        "sea_ice_share": share,
        "observed_lakes": lakes,
        "start_two_metre": two_metre,
        "stages": receipts,
        start_corrections.RECEIPT: repairs,
        "condensate_balance": balance_receipt,
        "output": {"path": str(out), "bytes": out.stat().st_size, "sha256": _sha256(out)},
        "lbc": lbc_files,
        "boundary_recipe": boundary_record,
        "ugwp_oro": oro,
        "seconds": round(time.monotonic() - started, 3),
    }
    receipt = Path(arguments.receipt).expanduser() if getattr(arguments, "receipt", None) \
        else out.with_name(out.name + ".provenance.json")
    receipt.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    # The carriers are intermediate files the producer rebuilds on every run.
    (work / "artifact.nc").unlink(missing_ok=True)
    (work / "carrier.nc").unlink(missing_ok=True)
    if Path(soil_met) != Path(met):
        Path(soil_met).unlink()
    return 0


def _refuse_cold_land_soil(out: Path, row: Mapping[str, Any], nfgsoillevels: int) -> None:
    """Refuse (and remove) an init whose land soil the producer left at its cold zeros.

    THE BREAKAGE IT PREVENTS (hrrrv5 from ICON, 2026-10-29): the fork's init_soil_properties_ruc builds RUC's
    nine levels from Noah's four first-guess layers or copies RUC's own nine nodes; ICON's eight soil levels
    take neither branch, and every land cell started at 0 K through all nine levels with rc 0 (HRDPS's one
    slab did the same before its deep-soil donor)."""

    from netCDF4 import Dataset
    import numpy as np

    try:
        with NETCDF, Dataset(out) as dataset:
            if "tslb" not in dataset.variables or "landmask" not in dataset.variables:
                return
            soil = np.asarray(dataset.variables["tslb"][0], dtype=np.float64)
            land = np.asarray(dataset.variables["landmask"][:]).reshape(-1) == 1
    except OSError:
        return  # not a netCDF init (a test worker's stand-in): nothing here to read
    cold = land & ~(soil > 0.0).all(axis=1)
    if cold.any():
        out.unlink(missing_ok=True)
        raise RrfsInitError(
            f"the producer left {int(cold.sum())} of {int(land.sum())} land cells with a soil temperature of 0 K: "
            f"the first guess carries {nfgsoillevels} soil levels, and {row['soil']['recipe']} builds "
            f"{row['soil']['land_surface']}'s column only from Noah's four layers or its own "
            f"{row['soil']['n_soil_layers']} nodes. The init was removed; give the source row those soil layers "
            "(a deep-soil donor, or its layers interpolated to Noah's four)")


#: The first-guess soil counts the fork's init_soil_properties_ruc reads, by producer soil recipe: Noah's four layers
#: (interpolated onto RUC's nine) or RUC's own nine nodes (copied). Any other count leaves every land column at its
#: cold zeros with rc 0 (rw-mpas rrfs_init/soil.rs soil_chunk, the fork's initialize_real.F:384-849 at 1d6e370e).
FORK_FIRST_GUESS_SOIL_COUNTS = {"fork-ruc9": (4, 9)}
#: Noah's four first-guess layers (top and bottom, cm): the set GFS hands the fork, under the names its case 7 reads.
NOAH_FIRST_GUESS_LAYERS_CM = ((0, 10), (10, 40), (40, 100), (100, 200))


def _wps_groups(handle: Any):
    """(field name, version, endian, raw records with their markers) for each field of a WPS intermediate."""

    import struct

    first = handle.read(4)
    if len(first) != 4:
        raise RrfsInitError(f"{handle.name} is empty or truncated; it is not a WPS intermediate")
    endian = ">" if struct.unpack(">i", first)[0] == 4 else "<"
    handle.seek(0)

    def record() -> bytes | None:
        head = handle.read(4)
        if not head:
            return None
        length = struct.unpack(endian + "i", head)[0]
        body = handle.read(length)
        tail = handle.read(4)
        if len(body) != length or tail != head:
            raise RrfsInitError(f"{handle.name} has a truncated or mismatched record at byte {handle.tell()}")
        return head + body + tail

    while (version_record := record()) is not None:
        version = struct.unpack(endian + "i", version_record[4:8])[0]
        parts = [version_record] + [record() for _ in range(4 if version == 5 else 3)]
        if any(part is None for part in parts):
            raise RrfsInitError(f"{handle.name} ends inside a field")
        name_at = 4 + 24 + 4 + (0 if version == 3 else 32)
        yield parts[1][name_at:name_at + 9].decode("ascii").strip(), version, endian, parts


def _soil_level(name: str) -> tuple[str, float] | None:
    """("T" or "M", depth in cm) of a first-guess soil field, by the WPS naming the fork's soil_endpoint reads:
    SOILTnnn / SOILMnnn is a node nnn cm down; STaaabbb / SMaaabbb a layer from aaa to bbb cm, at its middle."""

    import re

    node = re.fullmatch(r"SOIL([TM])(\d{3})", name)
    if node:
        return node.group(1), float(node.group(2))
    layer = re.fullmatch(r"S([TM])(\d{3})(\d{3})", name)
    if layer and int(layer.group(3)) > int(layer.group(2)):
        return layer.group(1), 0.5 * (int(layer.group(2)) + int(layer.group(3)))
    return None


def _column_at(depths: Sequence[float], slabs: Sequence[Any], target: float, valid: Any) -> Any:
    """The column linearly interpolated in depth to ``target`` at every point, from its valid levels only: the
    bracketing pair where both are valid, else the nearest valid level (the shallowest or deepest beyond the ends).
    A point with no valid level (the source's masked sea: ICON writes 0 there) keeps the nearest level's value,
    which case 7's land-sea mask replaces as it does for every source."""

    import numpy as np

    out = np.full(slabs[0].shape, np.nan, dtype=np.float64)
    above = [k for k in range(len(depths)) if depths[k] <= target]
    below = [k for k in range(len(depths)) if depths[k] >= target]
    if above and below:
        a = max(above, key=lambda k: depths[k])
        b = min(below, key=lambda k: depths[k])
        weight = 0.0 if depths[b] == depths[a] else (target - depths[a]) / (depths[b] - depths[a])
        both = valid(slabs[a]) & valid(slabs[b])
        out[both] = (1.0 - weight) * slabs[a][both] + weight * slabs[b][both]
    nearest = sorted(range(len(depths)), key=lambda k: abs(depths[k] - target))
    for k in nearest:
        fill = np.isnan(out) & valid(slabs[k])
        out[fill] = slabs[k][fill]
    hole = np.isnan(out)
    out[hole] = slabs[nearest[0]][hole]
    return out


def fork_soil_first_guess(row: Mapping[str, Any], met: Path, nfgsoillevels: int,
                          work: Path) -> tuple[Path, int, dict[str, Any] | None]:
    """The first guess the producer's case 7 reads, its soil-level count, and what was done (None: nothing).

    A first guess whose soil count the producer's recipe reads is passed untouched, byte for byte (GFS, IFS, ERA5
    and AIFS: four layers; HRRR and RRFS: RUC's nine nodes). Any other column is moved onto Noah's four layers in
    a copy (ST000010 .. ST100200, SM000010 .. SM100200), the set GFS hands the fork, which then builds RUC's nine
    from it as it does for GFS: each layer takes the source column linearly interpolated to its mid-depth (5, 25,
    70 and 150 cm), from the levels valid at that point (temperature above 0 K, moisture not negative). Every
    other field is copied byte for byte.

    THE BREAKAGE IT FIXES (hrrrv5 from ICON, 2026-10-29): ICON's eight TERRA levels (SOILT001 .. SOILT999 and
    SOILM001 .. SOILM999, nodes 0.5 cm to 14.6 m) take neither branch of the fork's init_soil_properties_ruc, and
    their names are not RUC's, so case 7 read no soil at all and every land cell started at 0 K through all nine
    RUC levels with rc 0. A column that cannot be moved (no temperature or moisture levels, or none reaching
    1 m) is refused here, before the producer runs."""

    import hashlib

    import numpy as np

    counts = FORK_FIRST_GUESS_SOIL_COUNTS.get(str((row.get("soil") or {}).get("recipe")))
    if counts is None or int(nfgsoillevels) in counts:
        return met, int(nfgsoillevels), None
    started = time.monotonic()
    columns: dict[str, dict[float, Any]] = {"T": {}, "M": {}}
    template = None
    with Path(met).open("rb") as handle:
        for name, version, endian, parts in _wps_groups(handle):
            level = _soil_level(name)
            if level is None:
                continue
            kind, depth = level
            columns[kind][depth] = np.frombuffer(parts[-1][4:-4], dtype=np.dtype(endian + "f4")).astype(np.float64)
            if template is None:
                template = (version, endian, parts)
    found = {kind: sorted(levels) for kind, levels in columns.items()}
    if template is None or not found["T"] or not found["M"] or max(found["T"]) < 100.0 or max(found["M"]) < 100.0:
        raise RrfsInitError(
            f"{met.name} carries {int(nfgsoillevels)} first-guess soil levels (temperature at {found['T']} cm, "
            f"moisture at {found['M']} cm); {row['soil']['recipe']} reads Noah's four layers or RUC's own nine "
            "nodes, and this column cannot be moved onto Noah's four without levels reaching 1 m. Give the source "
            "row a deep-soil donor")
    version, endian, parts = template
    dtype = np.dtype(endian + "f4")
    name_at = 4 + 24 + 4 + (0 if version == 3 else 32)
    valid = {"T": lambda v: np.isfinite(v) & (v > 0.0), "M": lambda v: np.isfinite(v) & (v >= 0.0)}
    words = {"T": ("K", "Soil temperature, {a}-{b} cm"), "M": ("m3 m-3", "Soil moisture, {a}-{b} cm")}

    def group(kind: str, top: int, bottom: int) -> bytes:
        depths = found[kind]
        values = _column_at(depths, [columns[kind][d] for d in depths], 0.5 * (top + bottom), valid[kind])
        units, about = words[kind]
        metadata = bytearray(parts[1])
        text = f"S{kind}{top:03d}{bottom:03d}".ljust(9) + units.ljust(25) + about.format(a=top, b=bottom).ljust(46)
        metadata[name_at:name_at + 80] = text.encode("ascii")
        slab = parts[-1][:4] + values.astype(dtype).tobytes() + parts[-1][-4:]
        return b"".join([parts[0], bytes(metadata), *parts[2:-1], slab])

    work.mkdir(parents=True, exist_ok=True)
    out = work / met.name
    digest = hashlib.sha256()
    with Path(met).open("rb") as source, out.open("wb") as sink:
        written = False
        for name, _, _, field in _wps_groups(source):
            if _soil_level(name) is None:
                blocks = field
            elif written:
                continue
            else:
                blocks = [group(kind, top, bottom) for kind in ("T", "M")
                          for top, bottom in NOAH_FIRST_GUESS_LAYERS_CM]
                written = True
            for block in blocks:
                sink.write(block)
                digest.update(block)
    return out, len(NOAH_FIRST_GUESS_LAYERS_CM), {
        "moved_to": "noah-four-layers", "layers_cm": [list(pair) for pair in NOAH_FIRST_GUESS_LAYERS_CM],
        "source_levels_cm": found, "source_nfgsoillevels": int(nfgsoillevels),
        "why": f"{row['soil']['recipe']} reads {' or '.join(str(c) for c in counts)} first-guess soil levels",
        "method": "linear in depth to each layer's mid-depth, valid levels only (T > 0 K, moisture >= 0)",
        "out_sha256": digest.hexdigest(), "seconds": round(time.monotonic() - started, 3)}


def run_rrfs_lbc(producer: tuple[str, Mapping[str, Any]], *, init: Path, intervals: Sequence[tuple[str, Path]],
                 nfglevels: int, out_dir: Path, worker: str | Path | None = None,
                 wif_climatology: Path | None = None, recipe: str | None = None,
                 wait_for_all: bool = False, hydrometeors: str | None = None) -> dict[str, Any]:
    """The producer's case-9 boundaries alone, on a carrier made from its own case-7 init.

    ``intervals`` are ``(YYYY-MM-DD_HH:MM:SS, WPS intermediate)`` from the start time through the stop
    time.  THE BREAKAGE IT CLOSES: a limited-area run on a producer suite (hrrrv5) got rw_mpas_lbc's
    MPAS-A v8.4.2 case-9 series, on the v8.4.2 fields, for an init made on the fork's L60 grid with its
    hydrometeor and aerosol rows; the fork's own case 9 writes the boundaries that init expects.  The
    first-guess spacing is the series' own (a source with 6-hourly leads drives with 6-hourly files).
    """

    from datetime import datetime

    key, row = producer
    if len(intervals) < 2:
        raise RrfsInitError("a boundary series needs at least two times (the start and the stop)")
    moments = [datetime.strptime(when, "%Y-%m-%d_%H:%M:%S") for when, _ in intervals]
    gaps = {int((b - a).total_seconds()) for a, b in zip(moments, moments[1:])}
    if len(gaps) != 1 or gaps.pop() <= 0:
        raise RrfsInitError("the boundary intermediates are not evenly spaced in time; case 9 reads one "
                            "first-guess interval")
    spacing = int((moments[1] - moments[0]).total_seconds())
    row = dict(row, lbc=dict(row["lbc"], fg_interval_seconds=spacing))
    row, boundary_record = boundary_recipe(row, recipe, intervals)
    out_dir = Path(out_dir).expanduser().absolute()
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / ".rrfs-lbc-work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    started = time.monotonic()
    resolved = resolve_worker(row, worker)
    aerosols = resolve_aerosol_table(wif_climatology)
    receipts = run_boundary_jobs(resolved, case9_jobs(row, init=Path(init), start_time=intervals[0][0],
                                             intervals=list(intervals), nfglevels=int(nfglevels),
                                             out_dir=out_dir, carrier=work / "carrier.nc", aerosols=aerosols,
                                             hydrometeors=hydrometeors),
                        work / "logs",wait_for_all=wait_for_all)
    (work / "carrier.nc").unlink(missing_ok=True)
    background=any(r.get("result",{}).get("background_pid") for r in receipts)
    files = sorted(p for p in out_dir.glob("lbc.*.nc") if not background or p.with_name(p.name+".ready.json").exists())
    if len(files) < (2 if any(r.get("result",{}).get("background_pid") for r in receipts) else len(intervals)):
        raise RrfsInitError(f"the RRFS producer's case 9 wrote {len(files)} boundary files for {len(intervals)} "
                            f"times; its logs are in {work / 'logs'}")
    return {"producer": {"key": key, "source_pin": row["source_pin"], "worker": str(resolved),
                         "worker_sha256": _sha256(resolved), "abi": row["worker"]["abi"]},
            "boundary_recipe": boundary_record,
            "fg_interval_seconds": spacing, "stages": receipts, "seconds": round(time.monotonic() - started, 3),
            "files": [str(path) for path in files]}


def _gsl_orography(row: Mapping[str, Any], *, grid: Path | None, geog: Path | None, out: Path,
                   choice: str, work: Path) -> dict[str, Any]:
    """ugwp_oro_data.nc from the GSL generator (the RRFS default), or the record of who makes it."""

    if choice != "gsl-oro":
        return {"method": choice, "made_here": False,
                "note": "the forecast door makes it with hex's own method (woof.hex.ugwp_oro)"}
    needed = row["gwd"]["geog"]
    if grid is None or geog is None or any(not (geog / name).exists() for name in needed):
        return {"method": "gsl-oro", "made_here": False,
                "note": f"needs --grid and a --geog holding {', '.join(needed)}; the forecast door makes "
                        "it with hex's own method otherwise"}
    engine = resolve_gsl_oro(None)
    log = work / "gsl-oro.log"
    with log.open("wb") as stream:
        completed = subprocess.run([str(engine), "--grid", str(grid), "--geog", str(geog), "--out", str(out),
                                    "--clobber"], stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RrfsInitError(f"rw_mpas_gsl_oro failed (rc {completed.returncode}); its log is {log}")
    return {"method": "gsl-oro", "made_here": True, "path": str(out), "sha256": _sha256(out)}


def select_initial_state_stream(configs: Mapping[str, Any]) -> str:
    """The one initial-state stream the fork core reads.

    MPAS-Model-rrfs/src/core_atmosphere/mpas_atm_core.F:139-150 at 1d6e370e: restart when
    config_do_restart, the DA state when config_do_DAcycling, else the cold-start input
    stream this module's init writes.
    """

    from ...restart_rrfs import RestartControl
    configs = {key.casefold(): value for key, value in configs.items()}
    return RestartControl(bool(configs.get("config_do_restart")),
                          bool(configs.get("config_do_dacycling"))).initial_stream


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m woof.hex.mpasphys.rrfs.cold_start_rrfs stage-fork-static``: build a mesh's fork static and stage it.

    For a library bake: with WOOF_HEX_PREP_STORE_OUTBOX set, the file goes into the store under the key an init on
    the same grid and geography computes, so that init fetches it (fetch_fork_static) instead of building it."""
    import argparse
    import tempfile

    from ...prep_store import outbox

    parser = argparse.ArgumentParser(prog="python -m woof.hex.mpasphys.rrfs.cold_start_rrfs")
    sub = parser.add_subparsers(dest="command", required=True)
    stage = sub.add_parser("stage-fork-static", help="build one grid's fork static and stage it in the outbox")
    stage.add_argument("--suite", required=True)
    stage.add_argument("--grid", type=Path, required=True)
    stage.add_argument("--geog", type=Path, required=True)
    stage.add_argument("--valid-time", default="2000-01-01_00:00:00",
                       help="xtime of the staged file; a fetch restamps it to the init's own time")
    stage.add_argument("--deep-soil-temperature", default=None)
    stage.add_argument("--physics-pin-set", default=None)
    args = parser.parse_args(argv)
    if outbox() is None:
        parser.error("set WOOF_HEX_PREP_STORE_OUTBOX: the fork static is built to be staged")
    found = producer_for_suite(args.suite, pin_set=args.physics_pin_set)
    if found is None:
        parser.error(f"--suite {args.suite} has no init producer, so no fork static")
    key, row = found
    from ...mesh_point import thirty_second_supersample

    grid, geog = args.grid.expanduser().absolute(), args.geog.expanduser().absolute()
    worker = resolve_worker(row)
    with tempfile.TemporaryDirectory(prefix="fork-static-", dir=grid.parent) as tmp:
        out = Path(tmp) / "init.nc.rrfs-static.nc"
        choice, _ = deep_soil_choice(row, args.deep_soil_temperature)
        job = static_job(row, grid=grid, geog=geog, out=out, valid_time=args.valid_time, deep_soil=choice,
                         supersample_30s=thirty_second_supersample(grid))
        receipt = run_jobs(worker, [job], Path(tmp) / "logs")[0]
        where = stage_fork_static(job, worker, key, row, receipt)
    print(json.dumps({"staged": str(where), "seconds": receipt["seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

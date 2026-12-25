"""One table-driven path from any initial-condition source to a hex init.

Every source hex can start from is a row of ``data/init-sources.v1.json``
or the generated-model extension ``earth2_init_rows.json``.
The path is the same for all of them:

1. **acquire** the row's declared products (whole files, or the records an
   index selects, optionally a member's records only), or take them from a
   staging directory, or generate the row's forecast through the shared
   Earth-2 inference runner;
2. **decode** them into ONE WPS intermediate through the Rust GRIB writer
   or the engine's mapped composer, as declared by the row. Generated forecasts
   use the shared Rust NetCDF composition and WPS export instead;
3. **init** through the source-agnostic init door (:mod:`woof.hex.init_door`)
   with the row's first-guess declarations and the table's run switches;
4. optionally **order** the init for a mesh case and write a case JSON that
   names it.

There is no branch on a source id anywhere in this module.  Adding a model
is a table row and, when its parameter codes are new, a Vtable: the
arbitrary acceptance test (2026-08-16).  A row may declare
``status: refused`` with a ``refusal`` sentence when its bytes cannot travel
this path; asking for it refuses with that sentence.
"""

from __future__ import annotations

from .met_names import met_name
import argparse
import bz2
import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .errors import MpasPortError
from .netcdf_lock import NETCDF

TABLE_SCHEMA = "gpuwm-hex.init-sources/v1"
TABLE_PATH = Path(__file__).with_name("data") / "init-sources.v1.json"
GENERATED_TABLE_PATH = Path(__file__).with_name("earth2_init_rows.json")
#: Vtable paths in the table are relative to the package's ``data/``
#: directory, where ``vtables/`` lives and from where the wheel and the sdist
#: carry it.  THE BREAKAGE THIS PREVENTS, measured on a clean pip install of
#: the 0.4.0 candidate (g16 fresh-install QA, 2026-10-12): the root was the
#: REPOSITORY root (``parents[3]`` of this file), the Vtables lived outside
#: ``tree/`` and shipped in no artifact, so every row refused
#: "Vtable <venv>/lib/vtables/Vtable.GFS does not exist" after its download.
VTABLE_ROOT = Path(__file__).resolve().with_name("data")
RECEIPT_SCHEMA = "gpuwm-hex.init-source-receipt/v1"

_ROW_KEYS = {"id", "aliases", "engine_source_id", "display_name", "role", "license", "grid",
             "products", "decode", "vertical", "first_guess", "surface", "limits", "members",
             "status", "refusal", "sets", "remap", "archive", "posting", "forecast", "surface_series",
             "generation", "attribution", "coverage", "intermediate", "cold_soil", "deep_soil", "upper_air",
             "upper_air_donor", "cycles", "surface_input", "tc_composition", "coverage_window", "coverage_label", "boundaries", "blend",
             "gfs_v17_start", "label", "ruc_soil_needs_gpuwm", "ruc_soil_row", "map_credit"}
#: ``ruc_soil_row``: the row a start with RUC as its land surface is made from in place of this one, whose file has fewer
#: than four soil layers (:func:`ruc_soil_row`): the same fields with the missing layers from a donor.
#: ``map_credit``: the credit the start data's licence asks for on every map (``{year}`` the start's year); the door
#: that starts from the row sets it as ``$WOOF_HEX_SOURCE_CREDIT`` unless the host names one (woof.hex.cli).
#: ``label``: the short source word a map or sounding names the start by (``REFS``); a row without one is named
#: from its display name (``products_door.brand_source``).
#: ``gfs_v17_start``: the row file of the gfs_v17 start (woof/hex/gfs_v17_rows/<row>.py, read by
#: woof.hex.gfs_v17_builder): {"row": "<file>"} or {"row": "gfs", "passthrough": true} for the GFS analysis itself,
#: or {"row": null, "why": "..."} for a source that starts no global run.
#: ``surface_input``: products of one declared role, decoded with their OWN Vtable into a second WPS intermediate
#: that the init reads as MPAS's surface input (``--sfc-met``, MPAS config_input_sst / config_sfc_prefix): its
#: SEAICE is interpolated with that file's own LANDSEA mask, so a companion analysis on another grid fills a
#: field the primary does not publish.  THE BREAKAGE THIS PREVENTS (ECMWF IFS open data, 0.25 and 0.1 degree,
#: indexes checked 2026-10-28): the publication carries sea-ice thickness but no concentration, so every IFS init
#: started with no sea ice anywhere.  A same-grid donor fed to the primary writer is unsafe (the init shares the
#: primary LANDSEA by array index for soil and ice); the separate surface input is the native path that is not.
_SURFACE_INPUT_KEYS = {"product_role", "vtable", "map_source", "basis"}
#: ``cycles``: the publication's own cycle window, as a row declares it.  ``first`` is the earliest cycle the
#: publisher posted; ``refused`` lists half-open windows ``[from, until)`` of posted cycles that cannot make an
#: init, each with the sentence that says why and what to use instead.  THE BREAKAGE THIS PREVENTS (gpuwm 2.9.9,
#: an RTX 4090 host, 2026-10-29, the same publication on the ArWen route): ECMWF's first 0.1-degree cycle, 2026-10-20 06Z,
#: publishes no soil layers, and a start from it moved the whole download before decode refused for missing
#: soil.  Both checks run on the table alone, before any byte moves.
#: ``low_top``: the cycles ``until`` one (null: every cycle) whose pressure levels end at ``hpa``, and the row that has the air above
#: (``instead``, or null); read only for a suite that cannot start from such a column (:func:`admit_column_top`). ``woof``, where
#: woof's table gives a packaged row the air above: the first woof whose table does.
_CYCLES_KEYS = {"first", "refused", "basis", "hours", "low_top"}
_CYCLES_LOW_TOP_KEYS = {"until", "hpa", "instead", "basis"}
_CYCLES_REFUSED_KEYS = {"from", "until", "refusal"}
# tc_composition: the row's canonical composition for TC inner-core initialization (woof.hex.tc_vortex.composition)
_TC_COMPOSITION_KEYS = {"profile", "use_spechumd", "in_band_supplement_role", "mapping_fields",
                        "surface_policy", "about"}
_PRODUCT_KEYS = {"role", "transport", "filename", "url", "index", "cds", "codec", "fields", "reason", "fetch_args",
                 "id", "expand", "remap", "streams", "request", "until", "area"}
#: A product's ``area`` (``[S, W, N, E]`` degrees, engine-fetch only): the box its ``{area}`` fetch word asks for when
#: no window is given (ERA5: the whole sphere, -90,0,90,360).  A region's boundary time gives its window instead
#: (``--remap-window``, plan_products), so the fetch reads the region and not the globe.  THE BREAKAGE THIS PREVENTS
#: (a 3 km Kentucky region from ERA5, 3 Dec 2026): every boundary hour fetched and decoded the whole sphere, 2.3 GB
#: a time, and the region sat 18 minutes in its intermediate stage with nothing written.
#: A product's ``until`` (``YYYY-MM-DDTHH``, optional): the product is planned only for cycles before that one, a
#: companion standing in for a field its publisher did not publish yet.  THE BREAKAGE THIS PREVENTS: ECMWF open data
#: carried no snow (sd) before the 2025-11-20 12Z run, so every IFS start before it began with no snow anywhere; the
#: ifs rows take the same cycle's GFS snow until then and their own sd from then on (one SNOW record, never two).
_REMAP_KEYS = {"tool", "mesh_cells", "centre", "target", "coordinates", "about"}
_REMAP_METHODS = {"idw4", "surface-idw4", "nearest", "soil-nearest", "seaice-nearest"}
_CODECS = {"bz2"}
_TRANSPORTS = {"https", "cds", "engine-fetch", "zarr"}
_INDEX_FORMATS = {"ecmwf-jsonl", "ncep-idx"}
#: Parallel range requests a product takes when neither ``--jobs`` nor the
#: product's own ``streams`` says otherwise (open-data hosts that throttle
#: bursts answer 503 Slow Down, which the retry ladder absorbs).
DEFAULT_STREAMS = 3
#: Objects :func:`acquire` fetches at once when each arrives on one stream (a row codec such as bz2, or a product that
#: declares ``streams: 1``; no index): DWD's ICON open data is about 120 objects a lead. THE BREAKAGE THIS PREVENTS
#: (measured 2026-11-13): ICON's objects came one after another at 0.4-0.6 MB/s each, 992 s for one lead, so a hex
#: region's hourly boundaries from ICON took hours; 8 at once moved 2.7 MB/s from the same host (16 at once, 2.9 MB/s).
#: DWD's v1 tree (from 1 Dec 2026 the only one) serves each object as one plain GRIB2 message of 1-4 MB, below one
#: range piece, so its rows declare ``streams: 1``: without it the codec-less objects went one after another again
#: (one host, 25 Nov 2026 18Z ICON-EU: 31 objects in the first two minutes, against 207 for the bz2 tree 8 at once).
#: 12 at once, each on its one stream. THE BREAKAGE THIS PREVENTS (zoom globes from ICON, 12 Dec 2026): the start's 121
#: objects (377 MB) came 8 at once, each cut into the door's --jobs 8 range pieces although each is below one piece,
#: and the fetch was the start's long pole. Measured on one host, ICON 12 Dec 12Z, alternating runs, fetch seconds:
#: before 39.6 / 124.1 / 43.7; 12 at once 14.2 / 10.7 / 12.3; 16 at once 41.5 / 14.1 / 9.9; 32 at once 21.4 / 30.6 /
#: 9.6: more than 12 bought nothing. The count is kept modest because every start of one cycle reads the same host, and
#: a host that answers 429 or 503 or resets connections halves it for the rest of the fetch (_SlowdownGate).
#: WOOF_HEX_SOURCE_OBJECTS_AT_ONCE names another count; --objects-at-once overrides both.
SINGLE_STREAM_OBJECTS_AT_ONCE = max(1, int(os.environ.get("WOOF_HEX_SOURCE_OBJECTS_AT_ONCE") or "12"))
#: The fewest objects at once a fetch is halved down to when its host asks it to slow down.
SLOWDOWN_OBJECTS_FLOOR = 2
#: The most objects one process takes at once when its caller names a count (``--objects-at-once``: a region's
#: streamed boundaries give each of the two hours in flight the streams eight hours used to share).
OBJECTS_AT_ONCE_MAX = 64
# The inference runner derives its Torch/BLAS pools from CPU affinity, ignoring
# OMP_NUM_THREADS. Bound its child affinity so a container exposing more CPUs
# than its allocation cannot create hundreds of competing loader threads.
DEFAULT_GENERATION_WORKERS = 14
#: Largest single range request.  A selected or whole object is cut into
#: pieces of this size so every stream stays busy; the bytes written are the
#: same bytes in the same order whatever the piece size.
RANGE_PIECE_BYTES = 4 << 20
#: Where a source's meteorology exists.  A ``limited_area`` row (a projected
#: regional product) initialises a limited-area cull through the regional door
#: and its intermediate row; it never initialises a global mesh, which would
#: have no meteorology outside the source's domain.
COVERAGES = ("global", "limited_area")
_RUN_SWITCHES = ("extrap_airtemp", "theta_adv_order", "coef_3rd_order", "virtual_factor",
                 "deep_soil_moisture", "landuse_table", "frac_seaice", "tsk_seaice_threshold",
                 "oned_underflow")


class InitSourceRefusal(MpasPortError):
    """A named refusal: what would go wrong, then the remedy."""


def _refuse(message: str) -> None:
    raise InitSourceRefusal(message)


# ---------------------------------------------------------------------------
# table
# ---------------------------------------------------------------------------
def load_table(path: Path | None = None) -> dict[str, Any]:
    """The source table, schema-checked; every row is validated on load."""

    table_path = Path(path) if path is not None else TABLE_PATH
    table = json.loads(table_path.read_text(encoding="utf-8"))
    if table.get("schema") != TABLE_SCHEMA:
        _refuse(f"{table_path} declares schema {table.get('schema')!r}, not {TABLE_SCHEMA}; "
                "a reader of another schema would misread its rows")
    missing = [key for key in _RUN_SWITCHES if key not in table.get("run_switches", {})]
    if missing:
        _refuse(f"{table_path} run_switches lacks {', '.join(missing)}; the init door has no default "
                "for them and two sources would be initialised under different run settings")
    # Extension rows leave the shared physical-source registry append-only.
    # Explicit alternate tables are self-contained (including test fixtures).
    if path is None:
        generated = json.loads(GENERATED_TABLE_PATH.read_text(encoding="utf-8"))
        if generated.get("schema") != "gpuwm-hex.earth2-init-rows/v1":
            _refuse(f"{GENERATED_TABLE_PATH}: unknown generated-source schema")
        table["sources"].extend(generated["sources"])
        table["_extensions"] = [{"path": str(GENERATED_TABLE_PATH),
                                 "sha256": _sha256_file(GENERATED_TABLE_PATH)}]
    seen: dict[str, str] = {}
    for row in table["sources"]:
        validate_row(row)
        for name in (row["id"], *row.get("aliases", ())):
            key = _norm(name)
            if key in seen:
                _refuse(f"source name {name!r} is claimed by both {seen[key]!r} and {row['id']!r}; "
                        "a request by that name would pick one silently")
            seen[key] = row["id"]
    table["_path"] = str(table_path)
    table["_sha256"] = hashlib.sha256(table_path.read_bytes()).hexdigest()
    return table


def _norm(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def validate_row(row: dict[str, Any]) -> None:
    unknown = set(row) - _ROW_KEYS
    if not unknown and "tc_composition" in row:
        unknown = {f"tc_composition.{k}" for k in set(row["tc_composition"]) - _TC_COMPOSITION_KEYS}
    if not unknown and "gfs_v17_start" in row:
        column = row["gfs_v17_start"]
        unknown = ({f"gfs_v17_start.{k}" for k in set(column) - {"row", "passthrough", "why"}}
                   if isinstance(column, dict) else {"gfs_v17_start (not an object)"})
    if unknown:
        _refuse(f"source row {row.get('id')!r} carries unknown keys {sorted(unknown)}; a misspelt key "
                "would be ignored and its declaration lost")
    if row.get("upper_air_donor") is not None:
        from woof.ingest.upper_air_donor import validate_upper_air_donor
        try:
            validate_upper_air_donor(row["upper_air_donor"])
        except (TypeError, ValueError) as error:
            _refuse(f"source row {row.get('id')!r}: {error}")
    posting = row.get("posting")
    if posting is not None:
        hours = posting.get("cycle_hours")
        if (not isinstance(hours, list) or not hours
                or any(type(h) is not int or not 0 <= h <= 23 for h in hours)):
            _refuse(f"source row {row.get('id')!r}: posting.cycle_hours must list the UTC hours (0-23) the "
                    "source runs; `--cycle latest` would otherwise pick a cycle that never exists")
        if not isinstance(posting.get("lag_minutes"), (int, float)) or posting["lag_minutes"] < 0:
            _refuse(f"source row {row.get('id')!r}: posting.lag_minutes must be the measured minutes from "
                    "cycle time to the step-0 products answering")
        rows = posting.get("lead_minutes", [])
        if (not isinstance(rows, list) or any(len(r) != 2 or r[0] <= 0 or r[1] < posting["lag_minutes"] for r in rows)
                or [r[0] for r in rows] != sorted({r[0] for r in rows})):
            _refuse(f"source row {row.get('id')!r}: posting.lead_minutes must be [forecast hour, minutes after the cycle] "
                    "rows in rising hours, none earlier than the step-0 lag")
    cycles = row.get("cycles")
    if cycles is not None:
        _validate_cycles(row.get("id"), cycles)
    if row.get("blend") is not None and row.get("status") != "refused":
        from .blend_start import blend_block
        blend_block(row)
        if row.get("coverage", "global") != "global":
            _refuse(f"source row {row['id']!r}: a blend needs global outside coverage")
        return
    if row.get("status") == "refused":
        if not str(row.get("refusal", "")).strip():
            _refuse(f"source row {row['id']!r} is refused without naming the breakage")
        return
    first_guess = row.get("first_guess", {})
    for key in ("nfglevels", "nfgsoillevels", "use_spechumd"):
        if key not in first_guess:
            _refuse(f"{row['id']}: first_guess.{key} is required; the init door refuses without it")
    if first_guess["use_spechumd"] not in ("yes", "no"):
        _refuse(f"{row['id']}: first_guess.use_spechumd must be yes or no for the init door")
    generation = row.get("generation")
    if generation is not None:
        if generation.get("backend") != "earth2studio":
            _refuse(f"{row['id']}: unknown generation backend")
        for key in ("model", "profile", "channels", "bindings", "weights_revision"):
            if not generation.get(key):
                _refuse(f"{row['id']}: generation.{key} is required")
        step = generation.get("step_hours")
        spinup = generation.get("spinup_hours")
        if type(step) is not int or step < 1 or type(spinup) is not int or spinup < step or spinup % step:
            _refuse(f"{row['id']}: generation needs positive whole forecast steps")
        if [binding.get("channel") for binding in generation["bindings"]] != generation["channels"]:
            _refuse(f"{row['id']}: every output channel needs one explicit hex binding or exclusion")
        for key in ("decode", "first_guess", "license"):
            if not row.get(key):
                _refuse(f"{row['id']}: {key} is required")
        donor = generation.get("global_donor")
        if donor is not None and (donor.get("area") != [-90, -180, 90, 180]
                or any(not donor.get(key) for key in ("provider", "acquisition_receipt", "data_role"))):
            _refuse(f"{row['id']}: global_donor must declare the complete global extent and acquisition role")
        return
    intermediate = row.get("intermediate", {})
    if intermediate.get("backend") == "mapped-composition":
        if not intermediate.get("profile") or not intermediate.get("row"):
            _refuse(f"{row['id']}: mapped intermediate requires profile and row")
        cadence = intermediate.get("cadence_hours")
        if type(cadence) is not int or cadence < 1:
            _refuse(f"{row['id']}: intermediate cadence must be positive whole hours")
        guess = intermediate.get("first_guess", first_guess)
        if (type(guess.get("nfglevels")) is not int or guess["nfglevels"] < 2
                or type(guess.get("nfgsoillevels")) is not int or guess["nfgsoillevels"] < 1
                or guess.get("use_spechumd") not in ("yes", "no")):
            _refuse(f"{row['id']}: invalid intermediate first_guess")
    coverage = row.get("coverage", "global")
    if coverage not in COVERAGES:
        _refuse(f"source row {row.get('id')!r}: coverage {coverage!r} is not one of {list(COVERAGES)}")
    if coverage == "limited_area":
        # A projected regional source travels its intermediate row, not the
        # Vtable path, so it declares that row instead of products and decode.
        # A limited-area row may instead travel the table road (products, remap, Vtable) as a global row does:
        # DWD's ICON-EU and ICON-D2 on their native grids (gdt101_remap onto a fixed regional window). It must
        # then declare its coverage_window, the region check the regional door makes before any mesh or download.
        if not str((row.get("intermediate") or {}).get("row", "")).strip():
            if not row.get("products"):
                _refuse(f"source row {row.get('id')!r} covers a limited area and names no intermediate.row; "
                        "the regional door has no way to write its WPS intermediates")
            if not row.get("coverage_window"):
                _refuse(f"source row {row.get('id')!r} covers a limited area on the table road and declares no "
                        "coverage_window; a region past its domain would be found only after the mesh and the "
                        "download, when the init finds cells with no meteorology")
        else:
            return
    for key in ("products", "decode", "first_guess"):
        if not row.get(key):
            _refuse(f"source row {row.get('id')!r} declares no {key}; the path cannot run without it")
    if row["decode"].get("snow_density") is not None:
        from .snow_depth import DENSITY_STORES
        if row["decode"]["snow_density"] not in DENSITY_STORES:
            _refuse(f"{row['id']}: decode.snow_density {row['decode']['snow_density']!r} is not a store this build "
                    f"reads ({', '.join(DENSITY_STORES)})")
    if row["decode"].get("snow_map") is not None:
        from .seen_snow import MAPS
        if row["decode"]["snow_map"] not in MAPS:
            _refuse(f"{row['id']}: decode.snow_map {row['decode']['snow_map']!r} is not a map this build reads "
                    f"({', '.join(MAPS)})")
    gravity = row["decode"].get("geopotential_gravity")
    if gravity is not None and (type(gravity) not in (int, float) or not 9.7 < gravity < 9.9):
        # Heights read from z are divided by it (heights_from_geopotential): a mistyped value moves every height.
        _refuse(f"{row['id']}: decode.geopotential_gravity {gravity!r} is not a gravity in m s-2")
    for product in row["products"]:
        unknown = set(product) - _PRODUCT_KEYS
        if unknown:
            _refuse(f"{row['id']}: product keys {sorted(unknown)} are unknown")
        if product.get("transport") not in _TRANSPORTS:
            _refuse(f"{row['id']}: transport {product.get('transport')!r} is not one of {sorted(_TRANSPORTS)}")
        if product["transport"] == "https" and not product.get("url"):
            _refuse(f"{row['id']}: an https product needs a url template")
        if product["transport"] == "cds" and not product.get("cds", {}).get("dataset"):
            _refuse(f"{row['id']}: a cds product needs cds.dataset")
        if product["transport"] == "engine-fetch":
            args = product.get("fetch_args")
            if not isinstance(args, list) or not args or not all(isinstance(a, str) for a in args):
                _refuse(f"{row['id']}: an engine-fetch product needs a nonempty fetch_args string list")
            asks = sum("{area}" in a for a in args)
            if ("area" in product) != (asks == 1):
                _refuse(f"{row['id']}: an engine-fetch product declares an area exactly when one fetch word "
                        "carries {area}")
            if "area" in product:
                try:
                    parse_remap_window(",".join(str(x) for x in product["area"]))
                except (argparse.ArgumentTypeError, TypeError):
                    _refuse(f"{row['id']}: product area {product['area']!r} is not [S, W, N, E] degrees")
        elif "area" in product:
            _refuse(f"{row['id']}: a product area is a fetch word of an engine-fetch product")
        if product["transport"] == "zarr":
            request = product.get("request", {})
            if not request.get("store") or not request.get("fields"):
                _refuse(f"{row['id']}: a zarr product needs a native request with store and fields")
        if product.get("codec") is not None and product["codec"] not in _CODECS:
            _refuse(f"{row['id']}: codec {product['codec']!r} is not one of {sorted(_CODECS)}")
        if product.get("expand") is not None and product["expand"] not in row.get("sets", {}):
            _refuse(f"{row['id']}: product expands over set {product['expand']!r}, which the row does not declare")
        if "until" in product:
            _table_cycle(row["id"], "products.until", product["until"])
        if product.get("remap") is not None:
            if "remap" not in row:
                _refuse(f"{row['id']}: a product declares a remap but the row declares no remap stage")
            if product["remap"].get("method") not in _REMAP_METHODS:
                _refuse(f"{row['id']}: remap method {product['remap'].get('method')!r} is not one of "
                        f"{sorted(_REMAP_METHODS)}")
            if len(str(product["remap"].get("selector", "")).split(",")) != 7:
                _refuse(f"{row['id']}: a remap selector is seven comma-separated values (discipline, "
                        "category, parameter, first level type and value, second level type and value)")
            if product["remap"].get("lead") not in (None, "{lead}"):
                _refuse(f"{row['id']}: a remap lead is \"{{lead}}\" (the record carries the endpoint's forecast "
                        "hour) or absent (a time-invariant record, lead 0)")
        index = product.get("index")
        if index is not None and index.get("format") not in _INDEX_FORMATS:
            _refuse(f"{row['id']}: index format {index.get('format')!r} is not one of {sorted(_INDEX_FORMATS)}")
        if index is not None and index.get("select") == "member" and "members" not in row:
            _refuse(f"{row['id']}: a product selects by member but the row declares no members")
        if index is not None and index.get("format") == "ecmwf-jsonl" and index.get("select") != "member":
            select = index.get("select")
            clauses = select if isinstance(select, list) else [select]
            if not clauses or any(
                    not isinstance(clause, dict) or not clause
                    or any(not (isinstance(value, str) and value) and not (
                        isinstance(value, list) and value and all(isinstance(v, str) and v for v in value))
                        for value in clause.values())
                    for clause in clauses):
                _refuse(f"{row['id']}: an ecmwf-jsonl index selects with 'member', a key-to-value clause or a "
                        "list of clauses (a value is a string or a non-empty list of strings); anything else "
                        "would select no record or every record")
        if index is not None and index.get("format") == "ncep-idx":
            select = index.get("select")
            records = select.get("records") if isinstance(select, dict) else None
            if (not isinstance(records, list) or not records
                    or any(not isinstance(r, list) or len(r) != 2 or not all(isinstance(x, str) for x in r)
                           for r in records)):
                _refuse(f"{row['id']}: an ncep-idx index selects with select.records, a list of "
                        "[variable regex, level regex] pairs; without it no record would be fetched")
            for variable, level in records:
                try:
                    re.compile(variable)
                    re.compile(level)
                except re.error as error:
                    _refuse(f"{row['id']}: ncep-idx selector {[variable, level]} is not a valid regex ({error})")
        streams = product.get("streams")
        if streams is not None and (type(streams) is not int or streams < 1):
            _refuse(f"{row['id']}: product streams must be a positive integer (parallel range requests)")
    surface_input = row.get("surface_input")
    if surface_input is not None:
        if not isinstance(surface_input, dict) or set(surface_input) != _SURFACE_INPUT_KEYS:
            _refuse(f"{row['id']}: surface_input declares exactly {sorted(_SURFACE_INPUT_KEYS)}")
        if not any(product.get("role") == surface_input["product_role"] for product in row["products"]):
            _refuse(f"{row['id']}: surface_input.product_role {surface_input['product_role']!r} names no product "
                    "of the row, so the init would read no surface input")
        if not all(str(surface_input[key]).strip() for key in ("vtable", "map_source", "basis")):
            _refuse(f"{row['id']}: surface_input needs its vtable, map_source and basis")
    blocks = [("forecast", row.get("forecast")), ("surface_series", row.get("surface_series")),
              ("surface_series.forecast", row.get("surface_series", {}).get("forecast"))]
    for block_name, block in blocks:
        if block is None:
            continue
        is_forecast = block_name.endswith("forecast")
        allowed = {"interval_hours", "products", "decode"} | ({"max_hours", "ladders"} if is_forecast else {"forecast"})
        if set(block) - allowed:
            _refuse(f"{row['id']}: unknown {block_name} keys {sorted(set(block) - allowed)}")
        if type(block.get("interval_hours")) is not int or block["interval_hours"] < 1:
            _refuse(f"{row['id']}: {block_name}.interval_hours must be a positive integer")
        if is_forecast and (type(block.get("max_hours")) is not int or block["max_hours"] < 1):
            _refuse(f"{row['id']}: {block_name}.max_hours must be a positive integer")
        if is_forecast and "ladders" in block:
            _validate_ladders(row["id"], block)
        if "products" in block:
            nested = {key: value for key, value in row.items() if key not in ("forecast", "surface_series")}
            nested["products"] = block["products"]
            if "decode" in block:
                nested["decode"] = block["decode"]
            validate_row(nested)
        elif block_name == "surface_series":
            _refuse(f"{row['id']}: surface_series needs products")
    remap = row.get("remap")
    if remap is not None:
        unknown = set(remap) - _REMAP_KEYS
        if unknown:
            _refuse(f"{row['id']}: remap keys {sorted(unknown)} are unknown")
        ids = {product.get("id") for product in row["products"]}
        for role in ("latitude", "longitude", "land_fraction"):
            coordinate = remap.get("coordinates", {}).get(role)
            if not coordinate or coordinate.get("product") not in ids:
                _refuse(f"{row['id']}: remap.coordinates.{role} must name a product id of this row; the "
                        "plan is built from the mesh's own coordinate and land-fraction records")
    decode = row["decode"]
    if "mapping" in decode:
        if Path(decode["mapping"]).name != decode["mapping"] or not decode.get("composition"):
            _refuse(f"{row['id']}: mapped decode needs a packaged mapping filename and composition")
        if type(decode.get("workers")) is not int or decode["workers"] < 1:
            _refuse(f"{row['id']}: mapped decode workers must be a positive integer")
    if decode.get("format") == "regular-netcdf":
        fields = decode.get("fields")
        if (not isinstance(fields, list) or not fields
                or any(not all(isinstance(f.get(k), str) and f[k] for k in ("name", "field", "units"))
                       for f in fields)):
            _refuse(f"{row['id']}: regular NetCDF decode requires name, field and units for each field")
    else:
        if len(str(decode.get("file_label") or "").encode()) > 32:
            _refuse(f"{row['id']}: decode.file_label holds at most 32 characters, a WPS record's field")
        for key in ("vtable", "map_source"):
            if not decode.get(key):
                _refuse(f"{row['id']}: decode.{key} is required; met_intermediate has no default for it")
    first_guess = row["first_guess"]
    for key in ("nfglevels", "nfgsoillevels", "use_spechumd"):
        if key not in first_guess:
            _refuse(f"{row['id']}: first_guess.{key} is required; the init door refuses without it")


def resolve_source(table: dict[str, Any], name: str, accepted_licences=(), *, coverage: str = "global") -> dict[str, Any]:
    wanted = _norm(name)
    for row in table["sources"]:
        if wanted in {_norm(n) for n in (row["id"], *row.get("aliases", ()))}:
            if row.get("status") == "refused":
                _refuse(f"source {row['id']!r} is declared refused: {row['refusal']}")
            require_source_licences(row, accepted_licences)
            held = row.get("coverage", "global")
            if coverage == "limited_area" and row.get("intermediate", {}).get("backend") == "mapped-composition":
                # The same global fields can initialize a covered regional mesh.
                # A row may declare different humidity/level conventions for
                # its canonical exporter without changing its global path.
                return {**row, "first_guess": row["intermediate"].get("first_guess", row["first_guess"])}
            if held != coverage:
                if held == "limited_area":
                    _refuse(f"source {row['id']!r} covers a limited area ({row.get('display_name')}); a global "
                            "mesh initialised from it would have no meteorology outside that domain.  Run it "
                            f"with `woof hex regional --source {row['id']} --point LAT,LON ...`")
                _refuse(f"source {row['id']!r} is a global source; the regional door takes a limited-area "
                        "row (`woof hex sources` lists each row's coverage)")
            return row
    from difflib import get_close_matches
    names = {_norm(n): row["id"] for row in table["sources"] for n in (row["id"], *row.get("aliases", ()))}
    near = list(dict.fromkeys(names[n] for n in get_close_matches(wanted, names, n=4, cutoff=0.6)))
    _refuse(f"no init source is named {name!r}{'; near it: ' + ', '.join(near) if near else ''}. "
            "`woof hex sources` lists them all")
    raise AssertionError("unreachable")


#: THE BREAKAGE THIS PREVENTS (hex 0.7.7 over gpuwm 3.0.14, a real-case box, 12 Dec 2026): an ICON, ICON-EU or
#: ICON-D2 start on a suite with the RUC land surface (rrfs_v2_dev, hrrrv5) was prepared in full and then died in
#: woof's rw_mpas_init ("cell 0: RUC requires finite samples on increasing source depths") under a generic
#: "refused or failed" line that a user cannot act on.  gpuwm 3.0.15's rw_mpas_init carries the RUC soil-start fix
#: for ICON's soil levels.  A table row declares the woof its soil needs to feed RUC (``ruc_soil_needs_gpuwm``), and
#: with an older woof the doors refuse such a start before any preparation, by name.


def installed_gpuwm_version() -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("recast-woof")
    except PackageNotFoundError:
        return None


def icon_ruc_refusal(source: str | None, suite: str | None, *, land_surface: str | None = None,
                     gpuwm_version: str | None = None, table: dict[str, Any] | None = None) -> str | None:
    """The one-line refusal of an ICON-family start on a RUC land surface with a woof older than 3.0.15, else None."""

    if not source:
        return None
    wanted = _norm(str(source))
    row = next((row for row in (table or load_table())["sources"]
                if wanted in {_norm(n) for n in (row["id"], *row.get("aliases", ()))}), None)
    needs = None if row is None else row.get("ruc_soil_needs_gpuwm")
    if not needs:
        return None
    if land_surface is None:
        from .init_physics import init_selection
        land_surface = init_selection(suite, None).get("land_surface")
    if land_surface != "ruc":
        return None
    installed = gpuwm_version if gpuwm_version is not None else installed_gpuwm_version()
    have = re.match(r"(\d+)\.(\d+)\.(\d+)", str(installed or ""))
    floor = tuple(int(n) for n in str(needs).split("."))
    if have and tuple(int(n) for n in have.groups()) >= floor:
        return None
    # The source by its short name (ICON, ICON-EU, ICON-D2), never its long display name: the line is read whole.
    name = str(row["id"]).upper()
    article = "An" if name[:1] in "AEIOU" else "A"
    return (f"{article} {name} start cannot feed the RUC land surface of {suite or 'this suite'} with woof "
            f"{installed or '(not installed)'}: rw_mpas_init before woof {needs} refuses {name}'s soil levels. "
            f"Install woof {needs} or later, start from GFS or IFS, or choose a suite without RUC "
            "(convection_permitting, mesoscale_reference, gfs_v17).")


def require_icon_ruc_engine(source: str | None, suite: str | None, **keywords: Any) -> None:
    message = icon_ruc_refusal(source, suite, **keywords)
    if message:
        _refuse(message)


#: What :func:`ruc_soil_row` has printed in this process: a door asks more than once.
_SAID: set[str] = set()


def ruc_soil_row(table: dict[str, Any], row: dict[str, Any], *, suite: str | None = None, profile: str | None = None,
                 picks: "list[str] | None" = None) -> dict[str, Any]:
    """The row a run of this physics starts from: ``row``, or its ``ruc_soil_row`` where the land surface is RUC and the
    row's file has fewer than four soil layers. Called beside ``admit_cycle``, before the mesh and any download.

    THE BREAKAGE THIS PREVENTS (AIFS ensemble and AIFS, 3 km region on hrrrv5, 23 Dec 2026): AIFS publishes soil to 28 cm,
    two layers. RUC's nine levels are made from four, so the start stopped after ten minutes of mesh and download, although
    the table had a row of the single AIFS with ECMWF's own soil below 28 cm. A row that names no such row is refused here."""
    layers = (row.get("first_guess") or {}).get("nfgsoillevels")
    if layers is None or layers >= 4 or (suite is None and profile is None and not picks):
        return row
    from .init_physics import init_selection
    if init_selection(suite, None, profile=profile, overrides=picks).get("land_surface") != "ruc":
        return row
    physics, name = profile or suite or "this physics", row.get("ruc_soil_row")
    if name is None:
        _refuse(f"source {row['id']!r} has {layers} soil layers, and the RUC land surface of {physics} is started from four "
                "that reach 1 m: start from another source, or choose a suite without RUC (convection_permitting)")
    other = resolve_source(table, name, coverage=row.get("coverage", "global"))
    line = f"{row['id']} has {layers} soil layers and {physics} needs four: the start is {other['id']}, {other['display_name']}"
    if line not in _SAID:
        _SAID.add(line)
        print(line, file=sys.stderr, flush=True)
    return other


def require_source_licences(row: dict[str, Any], accepted=()) -> None:
    """Check model code AND weights before acquiring inputs or opening a card."""
    if not row.get("generation"):
        return
    policy = row["license"]
    # CC BY 4.0 allows sale with its credit shipped (the row's ``attribution``, in every start receipt); its weights
    # still need ``default_enabled``, so the research rows that carry it keep their opt-in.
    permissive = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "public domain", "CC BY 4.0"}
    for role in ("code", "weights"):
        grant = policy[role]
        if not grant.get("source"):
            _refuse(f"{row['id']}: {role} licence has no source citation")
        restricted = grant["name"] not in permissive or (role == "weights" and not policy["default_enabled"])
        if restricted and grant["name"] not in accepted:
            _refuse(f"{row['id']}: research-only {role}, licence {grant['name']}; "
                    f"explicitly opt in with --accept-licence {grant['name']!r}")


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Cycle:
    when: datetime

    @classmethod
    def parse(cls, text: str) -> "Cycle":
        for fmt in ("%Y-%m-%dT%H", "%Y-%m-%dT%H:%M", "%Y-%m-%d_%H:%M:%S", "%Y%m%d%H"):
            try:
                return cls(datetime.strptime(text, fmt).replace(tzinfo=timezone.utc))
            except ValueError:
                continue
        _refuse(f"--cycle {text!r} is not YYYY-MM-DDTHH; the products and the init clock both derive from it")
        raise AssertionError("unreachable")

    @property
    def start_time(self) -> str:
        return self.when.strftime("%Y-%m-%d_%H:%M:%S")

    @property
    def wps_date(self) -> str:
        return self.when.strftime("%Y-%m-%d_%H:%M:%S")


def _table_cycle(row_id: Any, label: str, text: Any) -> datetime:
    if not isinstance(text, str):
        _refuse(f"source row {row_id!r}: cycles.{label} must be a YYYY-MM-DDTHH string")
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
    except ValueError:
        _refuse(f"source row {row_id!r}: cycles.{label} {text!r} is not YYYY-MM-DDTHH")
    raise AssertionError("unreachable")


def _validate_cycles(row_id: Any, cycles: Any) -> None:
    """The row's ``cycles`` block (see ``_CYCLES_KEYS``): a misspelt or empty declaration would admit every cycle."""
    if not isinstance(cycles, dict) or set(cycles) - _CYCLES_KEYS:
        _refuse(f"source row {row_id!r}: cycles declares only {sorted(_CYCLES_KEYS)}")
    if "first" in cycles:
        _table_cycle(row_id, "first", cycles["first"])
    hours = cycles.get("hours")
    if hours is not None and (not isinstance(hours, list) or not hours
            or any(type(h) is not int or not 0 <= h <= 23 for h in hours)
            or len(set(hours)) != len(hours)):
        _refuse(f"source row {row_id!r}: cycles.hours must list distinct UTC hours 0-23")
    low_top = cycles.get("low_top")
    if low_top is not None:
        if not isinstance(low_top, dict) or set(low_top) - {"gpuwm"} != _CYCLES_LOW_TOP_KEYS:
            _refuse(f"source row {row_id!r}: cycles.low_top declares exactly {sorted(_CYCLES_LOW_TOP_KEYS)}")
        if low_top["until"] is not None:
            _table_cycle(row_id, "low_top.until", low_top["until"])
    refused = cycles.get("refused", [])
    if not isinstance(refused, list):
        _refuse(f"source row {row_id!r}: cycles.refused must be a list of windows")
    for index, window in enumerate(refused):
        if not isinstance(window, dict) or set(window) != _CYCLES_REFUSED_KEYS:
            _refuse(f"source row {row_id!r}: cycles.refused[{index}] declares exactly {sorted(_CYCLES_REFUSED_KEYS)}")
        start = _table_cycle(row_id, f"refused[{index}].from", window["from"])
        until = _table_cycle(row_id, f"refused[{index}].until", window["until"])
        if until <= start:
            _refuse(f"source row {row_id!r}: cycles.refused[{index}] ends before it starts")
        if not str(window["refusal"]).strip():
            _refuse(f"source row {row_id!r}: cycles.refused[{index}] refuses without naming the breakage")


def admit_cycle(row: dict[str, Any], cycle: "Cycle | datetime") -> None:
    """Refuse, from the table alone, a source cycle the row's publisher never posted or posted without what an
    init needs (the row's ``cycles`` block).  Called before any acquisition, so a refused cycle moves no byte."""
    cycles = row.get("cycles")
    if not cycles:
        return
    when = cycle.when if isinstance(cycle, Cycle) else cycle
    when = when.replace(tzinfo=timezone.utc) if when.tzinfo is None else when.astimezone(timezone.utc)
    label = when.strftime("%Y-%m-%dT%H")
    hours = cycles.get("hours")
    if hours is not None and (when.hour not in hours or when.minute or when.second):
        _refuse(f"source {row['id']!r} has no full state at cycle {label}; choose UTC hours {hours}")
    first = cycles.get("first")
    if first is not None and when < _table_cycle(row["id"], "first", first):
        _refuse(f"source {row['id']!r} cycle {label} predates the publication: its first cycle is {first}")
    for window in cycles.get("refused", ()):
        if (_table_cycle(row["id"], "from", window["from"]) <= when
                < _table_cycle(row["id"], "until", window["until"])):
            _refuse(f"source {row['id']!r} cycle {label} {window['refusal']}")


def _generated_low_top(row: dict[str, Any]) -> dict[str, Any] | None:
    """The low top of a row an AI model generates, from the pressure levels its channels name; None with a donor above."""
    channels = (row.get("generation") or {}).get("channels") or ()
    levels = [int(name[1:]) for name in channels if name[:1] == "t" and name[1:].isdigit()]
    if not levels or row.get("upper_air_donor"):
        return None
    with_air_above = next((other["id"] for other in load_table()["sources"]
                           if other.get("generation") and other.get("upper_air_donor")), None)
    return {"until": None, "hpa": min(levels), "instead": with_air_above}


def _engine_puts_no_air_above(row: dict[str, Any]) -> bool:
    """Whether the installed woof packages this row's source without the air above its top (woof before 3.1)."""
    try:
        from woof.source_adapters import get_source_adapter
        from woof.source_authorities import packaged_composition
        return "upper_air_donor" not in packaged_composition(get_source_adapter(row["engine_source_id"]).packaged_profile)
    except Exception:  # noqa: BLE001 - no woof here (a plan on another machine): the row's word stands
        return False


def admit_column_top(row: dict[str, Any], cycle: "Cycle | datetime", suite: str | None) -> None:
    """Refuse, from the table alone, a cycle whose pressure levels end below the suite's model top.

    THE BREAKAGE THIS PREVENTS (hrrrv5 over France from IFS of 2026-01-15 00Z, 20 Dec 2026): ECMWF's open data ended at
    50 hPa, about 20 km, until its 2026-05-12 06Z run. hrrrv5's start program does not extrapolate temperature to its
    25.2 km top, so the start failed after the mesh and the whole download with "temperature extrapolation above the
    first-guess column top", naming no start that works. Called beside ``admit_cycle``, before any of it.

    The AI models' starts end at 50 hPa in every cycle (their 13 levels), and their rows named no top, so the same
    failure came after the inference as well. A packaged row whose air above comes from woof's table (``woof``)
    needs a woof that has it: with 3.0.20 the Alaska HRRR and the NAM stopped there after mesh and download.
    """
    low = (row.get("cycles") or {}).get("low_top") or _generated_low_top(row)
    target = _producer_mass_heights(suite) if low else None
    if target is None:
        return
    # The height of that pressure in the standard atmosphere's cold layer (11 to 20 km, 216.65 K) is within 300 m up to 10 hPa.
    if 11000.0 + 6341.6 * math.log(226.32 / float(low["hpa"])) >= target[1][-1]:
        return
    when = cycle.when if isinstance(cycle, Cycle) else cycle
    when = when.replace(tzinfo=timezone.utc) if when.tzinfo is None else when.astimezone(timezone.utc)
    if low["until"] is not None and when >= _table_cycle(row["id"], "low_top.until", low["until"]):
        if low.get("gpuwm") and _engine_puts_no_air_above(row):
            _refuse(f"{suite} from source {row['id']!r} needs an engine of gpuwm {low['gpuwm']} or later, which puts GFS's air above the "
                    f"source's {low['hpa']:g} hPa top (python -m pip install --upgrade recast-woof); "
                    "or run another suite")
        return
    short = (f"source {row['id']!r} cycle {when:%Y-%m-%dT%H} ends at {low['hpa']:g} hPa, below {suite}'s model top "
             f"({target[1][-1] / 1000:.1f} km), so {suite} cannot start from it; ")
    if low["until"] is None:
        _refuse(short + (f"start from --source {low['instead']}, or " if low["instead"] else "") + "run another suite")
    instead = f"start from --source {low['instead']}, which takes the air above from GFS, or " if low["instead"] else ""
    _refuse(f"{short}{instead}use a cycle from {low['until']} on, whose levels reach the model top")


def _validate_ladders(row_id: str, forecast: dict[str, Any]) -> None:
    """``forecast.ladders``: the leads a publisher posts, per cycle hour, as [until, every] steps.

    The breakage it prevents: one interval for the whole range either refused real leads (IFS posts 3-hourly
    to 144 h, then 6-hourly to 360 h, and its 06/18 UTC runs stop at 144 h) or admitted leads that are never
    posted and failed later as a missing object. The first entry whose ``cycle_hours`` holds the cycle's
    hour (or is null) decides. ``interval_hours`` is a spacing every ladder posts; a boundary series takes the
    finest spacing the ladder posts over its window (:func:`boundary_step`), not ``interval_hours``.

    ``until`` (``YYYY-MM-DDTHH``, optional): the ladder holds only for cycles before that one, a publisher's past
    range. THE BREAKAGE IT PREVENTS: ECMWF's 00/12 UTC runs reached 240 h and its 06/18 UTC runs 90 h before the
    2024-11-12 06Z run, so a 2024 IFS region ending past f240 planned on the 360 h ladder and failed on a rented box
    with HTTP 404 at its first boundary file past f240.
    """
    ladders = forecast["ladders"]
    if not isinstance(ladders, list) or not ladders:
        _refuse(f"{row_id}: forecast.ladders must be a non-empty list")
    top = 0
    for ladder in ladders:
        if not isinstance(ladder, dict) or set(ladder) - {"cycle_hours", "steps", "until"}:
            _refuse(f"{row_id}: a forecast ladder declares only cycle_hours, steps and until")
        if "until" in ladder:
            _table_cycle(row_id, "forecast.ladders.until", ladder["until"])
        hours = ladder.get("cycle_hours")
        if hours is not None and (not isinstance(hours, list) or not hours
                                  or any(type(h) is not int or not 0 <= h <= 23 for h in hours)):
            _refuse(f"{row_id}: ladder cycle_hours must list UTC hours 0-23, or be null for every other cycle")
        steps = ladder.get("steps")
        previous = 0
        if not isinstance(steps, list) or not steps:
            _refuse(f"{row_id}: a forecast ladder needs [until, every] steps")
        for step in steps:
            if (not isinstance(step, list) or len(step) != 2 or any(type(v) is not int or v < 1 for v in step)
                    or step[0] <= previous or (step[0] - previous) % step[1]):
                _refuse(f"{row_id}: ladder step {step} must be [until, every] with until rising and reached "
                        "in whole steps")
            previous = step[0]
        top = max(top, previous)
    if top != forecast["max_hours"]:
        _refuse(f"{row_id}: forecast.max_hours {forecast['max_hours']} differs from the ladders' last lead {top}")


def ladder_for(forecast: dict[str, Any], cycle: "int | datetime | Cycle") -> dict[str, Any] | None:
    """The ladder that decides a cycle's leads: the first whose ``cycle_hours`` holds the cycle's hour (or is null)
    and, for a ladder with ``until``, whose cycle is before it. ``cycle`` may be the cycle itself or only its UTC hour;
    an hour alone skips the dated ladders (the publisher's current range)."""
    when = cycle.when if isinstance(cycle, Cycle) else cycle
    hour = when.hour if isinstance(when, datetime) else int(when)
    if isinstance(when, datetime) and when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    for ladder in forecast.get("ladders") or ():
        if ladder.get("cycle_hours") is not None and hour not in ladder["cycle_hours"]:
            continue
        if "until" in ladder and not (isinstance(when, datetime)
                                      and when < _table_cycle("forecast", "ladders.until", ladder["until"])):
            continue
        return ladder
    return None


def ladder_words(ladder: dict[str, Any]) -> str:
    """A ladder in words: "every 3 h to f144, then every 6 h to f240"."""
    return ", then ".join(f"every {every} h to f{until:03d}" for until, every in ladder["steps"])


def _lead_posted(forecast: dict[str, Any], cycle_hour: "int | datetime", lead_hours: int) -> bool:
    if not forecast.get("ladders"):
        return lead_hours <= forecast["max_hours"] and lead_hours % forecast["interval_hours"] == 0
    ladder = ladder_for(forecast, cycle_hour)
    if ladder is None:
        return False
    start = 0
    for until, every in ladder["steps"]:
        if lead_hours <= until:
            return (lead_hours - start) % every == 0
        start = until
    return False


def boundary_leads(lead_hours: int, hours: float, step: int) -> list[int]:
    """A boundary series' source leads on ``step``: ``lead_hours`` through the first lead at or past the run's end."""
    import math

    return [int(lead_hours) + index * int(step) for index in range(math.ceil(hours / step) + 1)]


def boundary_step(forecast: dict[str, Any], cycle_hour: int, lead_hours: int, hours: float, *,
                  requested: int | None = None, whole: bool = False) -> int:
    """The step of a boundary series read from a forecast row's own leads; 0 when no step fits.

    The finest of ``interval_hours`` and its divisors at which every boundary lead (:func:`boundary_leads`) is a lead
    the source posts (its ``ladders``, :func:`_lead_posted`), or ``requested`` (``--boundary-interval-hours``) when
    every lead on it is posted. ``whole``: the run must also end on a boundary time (``hours`` a multiple of the
    step), as the regional door's series does.

    THE BREAKAGE THIS PREVENTS (HRDPS hex sheets, 2026-10-29): every door took ``interval_hours`` (6 for gfs, ifs,
    ifs-0p1, ifs-ens and gefs) as the boundary step, though the same rows' ladders say GFS posts every hour to 120 h
    and IFS every 3 h to 144 h. A 6 h hex region from GFS got its start and end boundaries only, and ``--hours`` had
    to be a multiple of 6.
    """
    if requested is not None:
        candidates = [int(requested)] if int(requested) >= 1 else []
    else:
        interval = int(forecast.get("interval_hours") or 0)
        candidates = [step for step in range(1, interval + 1) if interval % step == 0]
    for step in candidates:
        if whole and hours % step:
            continue
        cycle = cycle_hour if isinstance(cycle_hour, (datetime, Cycle)) else int(cycle_hour)
        if all(_lead_posted(forecast, cycle, lead) for lead in boundary_leads(lead_hours, hours, step)):
            return step
    return 0


def template_context(cycle: Cycle, row: dict[str, Any], member: int | None, lead_hours: int = 0) -> dict[str, Any]:
    admit_cycle(row, cycle)
    if lead_hours < 0:
        _refuse("forecast lead must be nonnegative")
    forecast = row.get("forecast", {})
    if lead_hours and (not forecast or not _lead_posted(forecast, cycle.when, lead_hours)):
        # The ladder that holds for THIS cycle, in words (a dated ladder is the publisher's past range: IFS 00/12 UTC
        # runs stopped at f240 before 2024-11-12 06Z).
        chosen = ladder_for(forecast, cycle) if forecast.get("ladders") else None
        ladder = (ladder_words(chosen) + (f" (its range before the {chosen['until']} UTC run)"
                                           if "until" in chosen else "") if chosen else
                  f"ladders {forecast['ladders']}" if forecast.get("ladders") else
                  f"every {forecast['interval_hours']} h to {forecast['max_hours']} h" if forecast else
                  "no forecast hours (an analysis source)")
        _refuse(f"{row['id']}: lead {lead_hours} is outside the row's forecast cadence/range: the "
                f"{cycle.when:%Y-%m-%d %H} UTC cycle posts {ladder}")
    valid = cycle.when + timedelta(hours=lead_hours)
    context: dict[str, Any] = {
        "lead": lead_hours, "valid_yyyymmddhh": valid.strftime("%Y%m%d%H"),
        "yyyymmddhh": cycle.when.strftime("%Y%m%d%H"),
        "yyyymmdd": cycle.when.strftime("%Y%m%d"),
        "hh": cycle.when.strftime("%H"),
        "yyyy": cycle.when.strftime("%Y"),
        "mm": cycle.when.strftime("%m"),
        "dd": cycle.when.strftime("%d"),
    }
    members = row.get("members")
    if members is None:
        if member is not None:
            _refuse(f"source {row['id']!r} declares no members; --member {member} would be ignored and the "
                    "receipt would name a member that does not exist")
        context["member"] = 0
        return context
    control = members.get("control")
    if member is None and row.get("generation") and control is not None:
        member = control["number"]
    declared = ((f"control is {control['number']}, " if control else "no control member is published, ")
                + f"perturbed {members['perturbed']['first']}..{members['perturbed']['last']}")
    if member is None:
        _refuse(f"source {row['id']!r} is an ensemble; pass --member ({declared}) so the receipt "
                "names the state it starts from")
    if control is not None and member == control["number"]:
        block = control
    elif members["perturbed"]["first"] <= member <= members["perturbed"]["last"]:
        block = members["perturbed"]
    else:
        _refuse(f"member {member} is outside {row['id']!r}'s declared members ({declared})")
    context["member"] = member
    context["member_tag"] = str(block.get("tag", "")).format(member=member)
    # A list value (the member's parameters a vtable reads) matches any of its members.
    context["member_select"] = {key: ([str(v) for v in value] if isinstance(value, list)
                                      else str(value).format(member=member))
                                for key, value in block.get("index_select", {}).items()}
    return context


def _templates(value: str | list[str] | None, context: dict[str, Any]) -> list[str]:
    if value is None:
        return []
    return [template.format(**context) for template in ([value] if isinstance(value, str) else value)]


@dataclass
class ProductPlan:
    role: str
    transport: str
    filename: str
    url: str | None
    index_url: str | None
    index_select: dict[str, str] | None = None
    cds: dict[str, Any] | None = None
    codec: str | None = None
    fields: list[str] | None = None
    reason: str | None = None
    #: Further addresses of the same bytes, tried in order when the first
    #: refuses or throttles (a row declares url as a list of templates).
    url_mirrors: tuple[str, ...] = ()
    index_mirrors: tuple[str, ...] = ()
    product_id: str | None = None
    remap: dict[str, str] | None = None
    index_format: str | None = None
    streams: int | None = None
    fetch_args: list[str] | None = None
    request: dict[str, Any] | None = None
    #: Per address (url, then url_mirrors): the UTC time from which that address can hold the object, for an archive
    #: that takes a cycle some hours after it runs (the row's archive.delayed), else None.
    url_ready: tuple[str | None, ...] = ()
    #: When the source usually posts this cycle's first hour (the row's posting block), UTC ISO, or None.
    due_utc: str | None = None
    #: The row's posting lag, minutes (the same block), for the refusal's words.
    lag_minutes: float | None = None
    #: "<source> <cycle> f<lead>", what a refusal names.
    label: str | None = None


def _url_ready(row: dict[str, Any], cycle: Cycle, urls: list[str]) -> tuple[str | None, ...]:
    """When each address can hold the cycle: an archive the row's archive.delayed lists ({prefix, delay_hours}) takes a
    cycle delay_hours after it runs; any other address, from the start."""

    delayed = (row.get("archive") or {}).get("delayed") or [] if isinstance(row.get("archive"), dict) else []
    out = []
    for url in urls:
        rule = next((d for d in delayed if url.startswith(d["prefix"])), None)
        out.append((cycle.when + timedelta(hours=float(rule["delay_hours"]))).isoformat() if rule else None)
    return tuple(out)


def windows(row: dict[str, Any]) -> bool:
    """Whether a region's boundary time can be read around the region only (``--remap-window``): a row remapped from
    an unstructured grid (ICON) cuts its target lattice, a row whose engine fetch takes an ``area`` (ERA5) fetches the
    window."""
    return bool(row.get("remap")) or any("area" in product for product in row.get("products", ()))


#: The widest window a fetch ``area`` takes, degrees of longitude: the engine fetch reads a box wider than half the
#: sphere as the box around the other side (woof.fetch.parse_area), so a wider window fetches the product's own area.
FETCH_AREA_MAX_LON_SPAN = 180.0


def fetch_area(product: dict[str, Any], window: tuple[float, float, float, float] | None) -> str:
    """The ``{area}`` word of an engine-fetch product: ``window`` (S, W, N, E) when given and at most
    FETCH_AREA_MAX_LON_SPAN wide, else the product's own area."""
    def number(value: float) -> str:
        return f"{float(value):.4f}".rstrip("0").rstrip(".") if float(value) != int(value) else str(int(value))
    box = window if window is not None and window[3] - window[1] <= FETCH_AREA_MAX_LON_SPAN else product["area"]
    return ",".join(number(x) for x in box)


def fetch_window_applies(row: dict[str, Any], window: tuple[float, float, float, float] | None) -> bool:
    """Whether window cuts a fetch area of the row (fetch_area): its frame is then a region's, which the mapped
    WPS export writes as regional coverage (a whole-sphere export refuses a cropped frame by name)."""
    if window is None:
        return False
    products = list(row.get("products", ())) + list(row.get("forecast", {}).get("products", ()))
    return any(fetch_area(product, window) != fetch_area(product, None) for product in products if "area" in product)


def plan_products(row: dict[str, Any], cycle: Cycle, member: int | None, lead_hours: int = 0,
                  window: tuple[float, float, float, float] | None = None) -> list[ProductPlan]:
    """Every product of the row for one time.  ``window`` (S, W, N, E): a region's boundary time, which a product
    with a fetch ``area`` reads around the region only (fetch_area)."""
    base_context = template_context(cycle, row, member, lead_hours)
    plans = []
    expanded = []
    for product in (row.get("forecast", {}).get("products", row["products"]) if lead_hours else row["products"]):
        if "until" in product and cycle.when >= _table_cycle(row["id"], "products.until", product["until"]):
            continue  # the publisher's own field from that cycle on (_PRODUCT_KEYS, ``until``)
        entries = row.get("sets", {}).get(product["expand"], []) if product.get("expand") else [{}]
        for entry in entries:
            area = {"area": fetch_area(product, window)} if "area" in product else {}
            expanded.append((product, {**base_context, **entry, **area}))
    for product, context in expanded:
        index = product.get("index")
        select = None
        if index is not None:
            select = (context["member_select"] if index["select"] == "member"
                      else json.loads(json.dumps(index["select"])))
        urls = _templates(product.get("url"), context)
        index_urls = _templates(index["url"] if index else None, context)
        plans.append(ProductPlan(
            role=product["role"],
            fetch_args=_templates(product.get("fetch_args"), context),
            request=product.get("request"),
            transport=product["transport"],
            filename=product["filename"].format(**context),
            url=urls[0] if urls else None,
            index_url=index_urls[0] if index_urls else None,
            url_mirrors=tuple(urls[1:]),
            index_mirrors=tuple(index_urls[1:]),
            index_select=select,
            cds=product.get("cds"),
            codec=product.get("codec"),
            fields=product.get("fields"),
            reason=product.get("reason"),
            product_id=product.get("id"),
            remap=({key: str(value).format(**context) for key, value in product["remap"].items()}
                   if product.get("remap") else None),
            index_format=index["format"] if index else None,
            streams=product.get("streams"),
            url_ready=_url_ready(row, cycle, urls),
            due_utc=((cycle.when + timedelta(minutes=float(row["posting"]["lag_minutes"]))).isoformat()
                     if (row.get("posting") or {}).get("lag_minutes") is not None else None),
            lag_minutes=(row.get("posting") or {}).get("lag_minutes"),
            label=f"{row['id']} {cycle.when:%Y-%m-%dT%H} f{lead_hours:03d}",
        ))
    names = [plan.filename for plan in plans]
    if len(names) != len(set(names)):
        _refuse(f"{row['id']}: two products expand to the same filename; one would overwrite the other")
    return plans


# ---------------------------------------------------------------------------
# acquisition
# ---------------------------------------------------------------------------
_RETRY_STATUS = {429, 500, 502, 503, 504}
#: The answers by which an archive asks for a lower request rate: 429, and 503 as S3 gives its "SlowDown".
_THROTTLE_STATUS = {429, 503}
#: A read that is told to slow down keeps trying this many times (the usual backoff, at most 30 s apart: about 18
#: minutes), where any other failure keeps the caller's count.  A caller that probes an address with fewer than
#: ten attempts keeps its own count for both.  THE BREAKAGE THIS PREVENTS (front-door runs of the 0.6.0 candidate,
#: 2026-11-15): the public ECMWF archive answered SlowDown to about three requests in four for an evening; a 2024
#: IFS region reads an index and several byte ranges of three files, each needing ten answers in a row to fail, so
#: every start was refused after 5 to 11 minutes with "could not be read after 10 attempts (HTTP Error 503)" on
#: objects that were there.
FETCH_THROTTLE_ATTEMPTS = 40
#: Answers by which a host asks for fewer requests at once, counted for every read of this process (_note_slowdown):
#: a 429 or 503 status, or a connection the host reset without answering.
_SLOWDOWNS = [0]
_SLOWDOWNS_LOCK = threading.Lock()


def _is_slowdown(error: BaseException) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code in _THROTTLE_STATUS
    reason = getattr(error, "reason", None) if isinstance(error, urllib.error.URLError) else error
    return isinstance(reason, ConnectionResetError)


def _note_slowdown() -> None:
    with _SLOWDOWNS_LOCK:
        _SLOWDOWNS[0] += 1


def _slowdowns() -> int:
    with _SLOWDOWNS_LOCK:
        return _SLOWDOWNS[0]


class _SlowdownGate:
    """At most ``limit`` objects in flight; each slow-down answer the process has had since the last look (429, 503,
    a reset) halves the limit, to SLOWDOWN_OBJECTS_FLOOR at the least, for the rest of this fetch. Each read still
    backs off and retries on its own (_hedged); this keeps the whole fetch from going on at the rate the host refused."""

    def __init__(self, limit: int):
        self.limit, self.active, self.seen = max(1, int(limit)), 0, _slowdowns()
        self.cond = threading.Condition()

    def __enter__(self):
        with self.cond:
            while True:
                now = _slowdowns()
                if now > self.seen:
                    lower = max(SLOWDOWN_OBJECTS_FLOOR, self.limit // 2)
                    if lower < self.limit:
                        print(f"init-source: the host asked to slow down ({now - self.seen} answer(s)); "
                              f"{lower} objects at once from here (was {self.limit})", file=sys.stderr, flush=True)
                    self.seen, self.limit = now, min(self.limit, lower)
                if self.active < self.limit:
                    self.active += 1
                    return self
                self.cond.wait(0.5)

    def __exit__(self, *exc):
        with self.cond:
            self.active -= 1
            self.cond.notify_all()
        return False


#: A host that cannot be reached at all (connection refused, no route, a name that does not resolve, a proxy that
#: refuses) is tried this many times, about 5 s with the backoff, and then refused by name.  THE BREAKAGE THIS
#: PREVENTS (a runner on the published woof hex 0.7.6, 9 Dec 2026): with no route out, `init-source` retried every
#: read ten times with a growing backoff and printed nothing for minutes (3 min 49 s seen; 120 s reproduced, 0 lines).
FETCH_UNREACHABLE_ATTEMPTS = 3


def _unreachable(error: BaseException) -> BaseException | None:
    """The reason when ``error`` says the host cannot be reached at all (not an HTTP answer, a timeout or a reset)."""
    import errno
    import socket
    if isinstance(error, urllib.error.HTTPError):
        return None
    reason = getattr(error, "reason", error)
    if isinstance(reason, (ConnectionRefusedError, socket.gaierror)):
        return reason
    if isinstance(reason, OSError) and getattr(reason, "errno", None) in (errno.ENETUNREACH, errno.EHOSTUNREACH):
        return reason
    return None

_USER_AGENT = "gpuwm-hex-init-source/1"

#: Every https read of every row (index, record ranges, whole objects, the HEAD that sizes them) goes through
#: :func:`_hedged`.  A request whose connections have delivered no byte for this long is stalled: the same request
#: starts again on a NEW connection beside it, and the first copy that finishes is kept.  THE BREAKAGE THIS
#: PREVENTS (hex LAM vs zoom-globe measurement, reference system, 2026-10-27): one GFS f006 byte-range request stalled on its
#: S3 connection and the region's boundaries waited the full 300 s socket timeout before retrying it, 300 s of a
#: 557 s prep.  A 4 MiB piece from the NOAA, ECMWF or DWD buckets normally finishes well inside a second.
FETCH_STALL_SECONDS = 10.0
#: A connection with no byte for this long is closed by its socket timeout and counts as one failed attempt.
#: A hedge started at FETCH_STALL_SECONDS has normally finished long before.
FETCH_DEAD_SECONDS = 60.0
#: Copies of one request in flight at once: the first and up to two hedges.
FETCH_MAX_COPIES = 3
#: Bytes asked of the socket per read; progress (the stall clock) is measured at this grain.
_READ_BYTES = 1 << 18
#: Every hedge this process started, for the acquisition receipt (``stalls_hedged``).
_HEDGES: list[dict[str, Any]] = []
_HEDGES_LOCK = threading.Lock()


class _MemorySink:
    """A copy's body in memory: an index or one range piece.  A body shorter than the range asked for, or than the
    Content-Length the host declared, is a cut connection (http.client returns a short body without raising)."""

    def __init__(self, expect: int | None = None, check_length: bool = True):
        self.expect, self.check_length, self.blocks = expect, check_length, []

    def write(self, block: bytes) -> None:
        self.blocks.append(block)

    def finish(self, headers) -> tuple[Any, bytes]:
        body = b"".join(self.blocks)
        declared = headers.get("Content-Length") if self.check_length else None
        if self.expect is not None and len(body) != self.expect:
            raise OSError(f"returned {len(body)} bytes of the {self.expect} asked for")
        if declared is not None and declared.isdigit() and len(body) != int(declared):
            raise OSError(f"returned {len(body)} of the {declared} bytes it declared")
        return headers, body

    def discard(self) -> None:
        self.blocks = []


class _FileSink:
    """A copy's whole object streamed to its own ``.part<n>`` file, decoded on the way when the row declares a codec
    (a bz2 object may hold several concatenated streams, as ``bz2.BZ2File`` reads them)."""

    def __init__(self, path: Path, codec: str | None):
        self.path, self.codec, self.raw = path, codec, 0
        self.handle = path.open("wb")
        self.decoder = bz2.BZ2Decompressor() if codec == "bz2" else None
        self.streams, self.open_stream, self.trailing = 0, False, False

    def write(self, block: bytes) -> None:
        self.raw += len(block)
        if self.decoder is None:
            self.handle.write(block)
            return
        while block and not self.trailing:
            try:
                self.handle.write(self.decoder.decompress(block))
            except OSError:
                if self.streams == 0 or self.open_stream:
                    raise
                self.trailing = True  # bytes after the last whole stream: ignored, as bz2.BZ2File ignores them
                return
            self.open_stream = not self.decoder.eof
            if self.decoder.eof:
                self.streams += 1
                block = self.decoder.unused_data
                self.decoder = bz2.BZ2Decompressor()
            else:
                block = b""

    def finish(self, headers) -> Path:
        self.handle.close()
        declared = headers.get("Content-Length")
        if declared is not None and declared.isdigit() and self.raw != int(declared):
            raise OSError(f"returned {self.raw} of the {declared} bytes it declared")
        if self.decoder is not None and (self.open_stream or self.streams == 0):
            raise OSError(f"the {self.codec} stream ended part way ({self.raw} bytes read)")
        return self.path

    def discard(self) -> None:
        try:
            self.handle.close()
        finally:
            self.path.unlink(missing_ok=True)


class _Copy:
    """One connection's attempt at a request: when it started, when its last byte arrived, and its socket once open
    (so a decided race can cut a loser's read short)."""

    def __init__(self, number: int):
        self.number = number
        self.started = self.last = time.monotonic()
        self.received = 0
        self.cancelled = False
        self.sock = None

    def cut(self) -> None:
        """Wake a read blocked on this copy's socket: the race is decided, the copy drops its bytes and file now.
        THE BREAKAGE THIS PREVENTS (hex 0.7.7 fold, kept-alive reads): a stalled losing copy on a kept-alive
        connection is never closed by the host, so its read waited FETCH_DEAD_SECONDS (60 s) and its ``.part``
        file stayed in the work folder; when the command finished first, the file stayed for good."""
        sock = self.sock
        if sock is None:
            return
        try:
            import socket  # noqa: PLC0415
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


class _Race:
    """The copies of one request.  ``decided`` is set under the lock once a copy has won (or the request is
    refused); a copy that reports after that drops its own bytes, so a late loser leaves no file behind."""

    def __init__(self):
        self.lock = threading.Lock()
        self.decided = False
        self.results: queue.SimpleQueue = queue.SimpleQueue()


#: Requests go over kept-alive connections, one idle pool per scheme, host and port in this process (KEPT_ALIVE):
#: a connection that finished a whole answer takes the next request instead of a new TCP and TLS handshake.
#: THE BREAKAGE THIS PREVENTS (hex region from ICON, 24 h, a recorded run and its home reproduction,
#: 12 Dec 2026): each of a lead's 121 DWD objects opened its own TLS connection; from a home host the handshake and
#: first byte took 2.1 s of an object's 7.7 s, and a 24 h region reads 3,025 objects. WOOF_HEX_KEEP_ALIVE=off (or a
#: proxy in the environment, which only urllib honours) goes back to one connection per request.
KEPT_ALIVE = os.environ.get("WOOF_HEX_KEEP_ALIVE", "on").strip().lower() not in ("off", "0", "no", "false")
_IDLE: dict[tuple[str, str, int], list] = {}
_IDLE_LOCK = threading.Lock()
_IDLE_MAX = 32
_REDIRECTS = (301, 302, 303, 307, 308)


def _keepalive_key(url: str):
    """(scheme, host, port) of a URL the kept-alive path serves, or None (urllib serves it)."""
    import urllib.parse
    parts = urllib.parse.urlsplit(url)
    if not KEPT_ALIVE or parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    if any(os.environ.get(name) for name in (f"{parts.scheme}_proxy", f"{parts.scheme.upper()}_PROXY",
                                             "all_proxy", "ALL_PROXY")):
        return None
    return parts.scheme, parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)


def _take_connection(key):
    """An idle kept-alive connection for ``key`` (reused True), else a new one (reused False)."""
    import http.client
    with _IDLE_LOCK:
        idle = _IDLE.get(key)
        if idle:
            return idle.pop(), True
    scheme, host, port = key
    if scheme == "https":
        import ssl
        return http.client.HTTPSConnection(host, port, timeout=FETCH_DEAD_SECONDS,
                                           context=ssl.create_default_context()), False
    return http.client.HTTPConnection(host, port, timeout=FETCH_DEAD_SECONDS), False


def _give_connection(key, connection) -> None:
    with _IDLE_LOCK:
        idle = _IDLE.setdefault(key, [])
        if len(idle) < _IDLE_MAX:
            idle.append(connection)
            return
    connection.close()


def _kept_response(url: str, method: str, headers: dict[str, str], key):
    """(connection, response) for one request on a kept-alive connection; a reused connection the host has closed
    meanwhile is replaced once by a new one before anything counts as a failed attempt."""
    import http.client
    import urllib.parse
    parts = urllib.parse.urlsplit(url)
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    while True:
        connection, reused = _take_connection(key)
        try:
            connection.request(method, path, headers=headers)
            return connection, connection.getresponse()
        except (http.client.RemoteDisconnected, http.client.BadStatusLine, ConnectionResetError, BrokenPipeError,
                ConnectionAbortedError):
            connection.close()
            if not reused:
                raise
        except BaseException:
            connection.close()
            raise


def _run_copy(url: str, method: str, headers: dict[str, str], copy: _Copy, sink, race: _Race) -> None:
    outcome, error = None, None
    key = _keepalive_key(url)
    try:
        connection = None
        if key is not None:
            connection, response = _kept_response(url, method, headers, key)
            copy.sock = connection.sock
            if response.status in _REDIRECTS:
                response.read()
                connection.close()
                key = connection = None     # a moved object is read the old way, through urllib's redirect handling
            elif not 200 <= response.status < 300:
                connection.close()
                raise urllib.error.HTTPError(url, response.status, response.reason, response.headers, None)
        if connection is None:
            request = urllib.request.Request(url, method=method, headers=headers)
            response = urllib.request.urlopen(request, timeout=FETCH_DEAD_SECONDS)
            copy.sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
        if copy.cancelled:
            copy.cut()
        with response:
            copy.last = time.monotonic()
            read = getattr(response, "read1", response.read)
            while not copy.cancelled:
                block = read(_READ_BYTES)
                if not block:
                    break
                sink.write(block)
                copy.received += len(block)
                copy.last = time.monotonic()
            if not copy.cancelled:
                outcome = sink.finish(response.headers)
        if connection is not None:
            if outcome is not None and response.isclosed() and not response.will_close:
                _give_connection(key, connection)
            else:
                connection.close()
    except BaseException as caught:  # HTTPError, URLError, timeouts and resets (OSError), IncompleteRead, codec errors
        error = caught
        if connection is not None:
            connection.close()
    with race.lock:
        report = not race.decided and not copy.cancelled
        if report:
            race.results.put((copy, outcome, error, sink))
    if not report:
        sink.discard()


def _end_race(race: _Race, live: list[_Copy]) -> None:
    with race.lock:
        race.decided = True
    for copy in live:
        copy.cancelled = True
        copy.cut()
    while True:
        try:
            _copy, _outcome, _error, sink = race.results.get_nowait()
        except queue.Empty:
            return
        sink.discard()


def _hedged(url: str, *, sink_factory, method: str = "GET", headers: dict[str, str] | None = None,
            attempts: int = 10, label: str = "") -> tuple[Any, dict[str, Any]]:
    """One HTTP request that a stalled connection cannot hold up.

    The request runs on its own connection.  When no live copy has delivered a byte for ``FETCH_STALL_SECONDS``
    a new copy starts on a new connection (up to ``FETCH_MAX_COPIES`` at once) and the first copy to finish is
    kept; the others are dropped.  A copy that fails (5xx, reset, socket timeout after ``FETCH_DEAD_SECONDS``
    without a byte, a short body) counts one attempt; when no copy is left the request starts again after the
    usual backoff.  A non-retryable HTTP answer refuses at once, naming the address.  Returns the winning sink's
    result and how it was won (copies started, hedges, the winning copy)."""

    headers = {"User-Agent": _USER_AGENT, **(headers or {})}
    race = _Race()
    live: list[_Copy] = []
    started = 0
    hedges = 0
    failures = 0
    throttles = 0
    unreachable = 0
    patience = max(attempts, FETCH_THROTTLE_ATTEMPTS) if attempts >= 10 else attempts
    last_error: BaseException | None = None
    delay = 2.0
    poll = max(0.05, min(1.0, FETCH_STALL_SECONDS / 4.0))

    def launch() -> None:
        nonlocal started
        started += 1
        copy = _Copy(started)
        sink = sink_factory(started)
        live.append(copy)
        threading.Thread(target=_run_copy, args=(url, method, headers, copy, sink, race), daemon=True,
                         name=f"hex-fetch-{started}").start()

    launch()
    while True:
        try:
            copy, outcome, error, sink = race.results.get(timeout=poll)
        except queue.Empty:
            now = time.monotonic()
            quiet = now - max(item.last for item in live)
            if len(live) < FETCH_MAX_COPIES and quiet >= FETCH_STALL_SECONDS:
                hedges += 1
                event = {"url": url, "range": headers.get("Range"), "label": label,
                         "no_byte_for_s": round(quiet, 1), "copy": started + 1}
                with _HEDGES_LOCK:
                    _HEDGES.append(event)
                print(f"init-source: no byte for {quiet:.0f} s from {_host(url)} ({headers.get('Range') or 'whole'}"
                      f" of {url.rsplit('/', 1)[-1]}); copy {started + 1} started on a new connection",
                      file=sys.stderr, flush=True)
                launch()
            continue
        live.remove(copy)
        if error is None:
            _end_race(race, live)
            return outcome, {"copies": started, "hedges": hedges, "winner": copy.number,
                             "seconds": round(time.monotonic() - copy.started, 3)}
        sink.discard()
        if isinstance(error, urllib.error.HTTPError) and error.code not in _RETRY_STATUS:
            _end_race(race, live)
            _refuse(f"{url} answered HTTP {error.code}; the product is not published at that address")
        failures += 1
        last_error = error
        if _is_slowdown(error):
            _note_slowdown()
        cannot = _unreachable(error)
        if cannot is not None:
            unreachable += 1
            if unreachable == 1:
                print(f"init-source: cannot reach {_host(url)} ({cannot}); trying {FETCH_UNREACHABLE_ATTEMPTS} times",
                      file=sys.stderr, flush=True)
            if unreachable >= min(attempts, FETCH_UNREACHABLE_ATTEMPTS):
                _end_race(race, live)
                _refuse(f"cannot reach {_host(url)} ({cannot}) after {unreachable} attempts: this machine has no route "
                        f"to it (offline, a firewall, or a proxy that refuses; HTTPS_PROXY is "
                        f"{'set' if os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') else 'not set'})")
        if isinstance(error, urllib.error.HTTPError) and error.code in _THROTTLE_STATUS:
            throttles += 1
            if throttles == attempts and patience > attempts:   # said once, when the usual count would have given up
                print(f"init-source: {_host(url)} keeps answering HTTP {error.code} (slow down) for "
                      f"{url.rsplit('/', 1)[-1]}; still trying, up to {patience} times, at most 30 s apart",
                      file=sys.stderr, flush=True)
        if failures - throttles >= attempts or throttles >= patience:
            _end_race(race, live)
            _refuse(f"{url} could not be read after {failures} attempts ({last_error}); no partial product is kept")
        if not live:
            time.sleep(delay)
            delay = min(delay * 1.6, 30.0)
            launch()


def _hedges_for(urls: set[str], since: int) -> list[dict[str, Any]]:
    with _HEDGES_LOCK:
        return [event for event in _HEDGES[since:] if event["url"] in urls]


def _http_get(url: str, *, byte_range: tuple[int, int | None] | None = None, attempts: int = 10) -> bytes:
    headers: dict[str, str] = {}
    expect = None
    if byte_range is not None:
        last_byte = "" if byte_range[1] is None else str(byte_range[1])
        headers["Range"] = f"bytes={byte_range[0]}-{last_byte}"
        expect = None if byte_range[1] is None else byte_range[1] - byte_range[0] + 1
    (_headers, body), _how = _hedged(url, headers=headers, attempts=attempts,
                                     sink_factory=lambda _n: _MemorySink(expect))
    return body


def _clause_matches(record: dict[str, Any], clause: dict[str, Any]) -> bool:
    for key, value in clause.items():
        if str(record.get(key)) not in (value if isinstance(value, list) else [value]):
            return False
    return True


def select_index_records(index_text: str, select: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The records of an ECMWF JSON-lines index a row's ``select`` keeps.

    ``select`` is one clause or a list of clauses; a record is kept when every key of ANY clause matches,
    and a list value matches any of its members.  So a row names the records its vtable reads (the
    pressure-level fields, the surface fields and the soil layers) and nothing else moves.
    """
    clauses = select if isinstance(select, list) else [select]
    records = []
    for line in index_text.splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if any(_clause_matches(record, clause) for clause in clauses):
            records.append(record)
    return records


def select_ncep_idx_records(index_text: str, select: dict[str, Any]) -> list[dict[str, Any]]:
    """The records of an NCEP ``.idx`` inventory (``n:offset:d=...:VAR:LEVEL:...``) a row's
    ``select.records`` pairs match, as ``{"_offset", "_length", "record"}`` (the last record of the
    file has ``_length`` None: it runs to the end of the object).  A pair is two regexes matched in
    full against VAR and LEVEL, so the selection is table data, never code."""

    rules = [(re.compile(v), re.compile(lv)) for v, lv in select["records"]]
    rows = [line.split(":") for line in index_text.splitlines() if line.strip()]
    for position, row in enumerate(rows):
        if len(row) < 5:
            _refuse(f"index line {position + 1} has {len(row)} fields; an NCEP inventory line has at least five")
    offsets = [int(row[1]) for row in rows]
    if any(a > b for a, b in zip(offsets, offsets[1:])):
        _refuse("NCEP inventory offsets decrease")
    chosen = []
    position = 0
    while position < len(rows):
        end = position + 1
        while end < len(rows) and offsets[end] == offsets[position]:
            end += 1
        selected = [row for row in rows[position:end]
                    if any(v.fullmatch(row[3]) and lv.fullmatch(row[4]) for v, lv in rules)]
        if selected:
            following = offsets[end] if end < len(rows) else None
            chosen.append({"_offset": offsets[position],
                           "_length": None if following is None else following - offsets[position],
                           "record": ";".join(f"{row[3]}:{row[4]}" for row in selected)})
        position = end
    return chosen


def coalesce_spans(spans: list[tuple[int, int | None]],
                   piece: int = RANGE_PIECE_BYTES) -> list[tuple[int, int | None]]:
    """Byte ranges merged where they touch, then cut into pieces of at most ``piece`` bytes.
    Concatenating the pieces in order yields exactly the bytes of the input ranges in order."""

    merged: list[list[int | None]] = []
    for first, last in sorted(spans, key=lambda span: span[0]):
        if merged and merged[-1][1] is not None and merged[-1][1] + 1 == first:
            merged[-1][1] = last
        elif merged and (merged[-1][1] is None or first <= merged[-1][1]):
            _refuse(f"index records overlap at byte {first}; an inventory with overlapping records is corrupt")
        else:
            merged.append([first, last])
    pieces: list[tuple[int, int | None]] = []
    for first, last in merged:
        if last is None:
            pieces.append((first, None))
            continue
        start = first
        while start <= last:
            end = min(last, start + piece - 1)
            pieces.append((start, end))
            start = end + 1
    return pieces


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _moment_words(moment: datetime, now: datetime) -> str:
    """``03:30Z`` on the day of ``now``, ``2026-11-20 03:30Z`` on any other.

    THE BREAKAGE THIS PREVENTS (gpuwm 3.0.3 candidate check, 2026-11-15, the same door in WOOF-ArWen): a cycle typed
    five days ahead was answered "usually posts around 03:30Z, and it is 16:00Z", which reads as later today."""

    return f"{moment:%H:%M}Z" if moment.date() == now.date() else f"{moment:%Y-%m-%d %H:%M}Z"


def _span_words(span: timedelta) -> str:
    """A wait in words: ``4 d 11 h``, ``5 h 20 min``, ``40 min`` (days to the nearest hour)."""

    minutes = max(0, int(round(span.total_seconds() / 60.0)))
    if minutes >= 24 * 60:
        days, hours = divmod(int(round(minutes / 60.0)), 24)
        return f"{days} d {hours} h"
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} h {minutes} min" if minutes else f"{hours} h"
    return f"{minutes} min"


def _host(url: str) -> str:
    return (re.match(r"https?://([^/]+)", url) or [None, url])[1]


def _ladder(plan: ProductPlan, pairs: list[tuple[str, str | None]], fetch, now: datetime | None = None) -> dict[str, Any]:
    """Try each address in order (the row's primary first); an archive that cannot hold the cycle yet (url_ready) is
    skipped. When none has it, the refusal names every address and its answer, the primary first, and when the cycle
    usually posts. THE BREAKAGE THIS PREVENTS (a recorded run, 2026-10-26 07:29Z): GFS 06Z asked
    for before it posted (about 09:30Z) was refused as "https://data.gdex.ucar.edu/... answered HTTP 404", the last
    address tried, an archive that takes a cycle about two days after it runs, while NOAA's own bucket, the address
    that matters, was never named."""

    now = now or _utcnow()
    said: list[str] = []
    for position, (data_url, index_url) in enumerate(pairs):
        ready = plan.url_ready[position] if position < len(plan.url_ready) else None
        if ready is not None and datetime.fromisoformat(ready) > now:
            said.append(f"{_host(data_url)}: skipped, an archive that holds this cycle from {ready[:16]}Z")
            continue
        try:
            return fetch(data_url, index_url)
        except InitSourceRefusal as refusal:
            text = str(refusal)
            code = re.search(r"answered HTTP (\d+)", text)
            said.append(f"{_host(data_url)}: {'HTTP ' + code.group(1) if code else text}")
    due = datetime.fromisoformat(plan.due_utc) if plan.due_utc else None
    when = (f" It is not posted yet: this cycle usually posts around {_moment_words(due, now)} (posting lag "
            f"{plan.lag_minutes:g} min), and it is {_moment_words(now, now)}: {_span_words(due - now)} from now."
            if due and due > now else "")
    _refuse(f"{plan.label or plan.filename}: no address has it ({'; '.join(said)}).{when}")
    raise AssertionError("unreachable")


def _fetch_selected(plan: ProductPlan, target: Path, jobs: int) -> dict[str, Any]:
    # A mirror past the last index template is an archive that publishes the object with no index (GDEX's GFS
    # holdings): that address is read whole.  Breakage it prevents: a 2015-2020 GFS cycle is on GDEX only, and
    # zip() dropped every mirror without an index, so the row refused cycles the engine's own archive table serves.
    urls = [plan.url, *plan.url_mirrors]
    indexes = [plan.index_url, *plan.index_mirrors]
    pairs = [(url, indexes[k] if k < len(indexes) else None) for k, url in enumerate(urls)]

    def fetch(data_url: str, index_url: str | None) -> dict[str, Any]:
        if index_url is None:
            if jobs > 1 and plan.codec is None:
                parallel = _fetch_whole_parallel(target, data_url, jobs)
                if parallel is not None:
                    return {"url": data_url, "index_url": None, **parallel}
            return {"url": data_url, "index_url": None, **_fetch_whole_from(plan, target, data_url)}
        return _fetch_selected_from(plan, target, jobs, data_url, index_url)

    return _ladder(plan, pairs, fetch)


def _fetch_selected_from(plan: ProductPlan, target: Path, jobs: int, data_url: str,
                         index_url: str) -> dict[str, Any]:
    index_text = _http_get(index_url).decode("utf-8")
    if plan.index_format == "ncep-idx":
        records = select_ncep_idx_records(index_text, plan.index_select or {})
    else:
        records = select_index_records(index_text, plan.index_select or {})
    if not records:
        _refuse(f"the index {index_url} has no record matching {plan.index_select}; "
                "an empty product would decode to a missing field")
    records.sort(key=lambda record: int(record["_offset"]))
    spans = [(int(r["_offset"]),
              None if r["_length"] is None else int(r["_offset"]) + int(r["_length"]) - 1) for r in records]
    pieces = coalesce_spans(spans)
    partial = target.with_name(f"{target.name}.{uuid.uuid4().hex}.part")
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool, partial.open("wb") as handle:
        # map() yields in submission order: the pieces land in file order while
        # every stream keeps working ahead.
        for body in pool.map(lambda span: _http_get(data_url, byte_range=span), pieces):
            handle.write(body)
    with partial.open("rb") as handle:
        head = handle.read(4)
    if head != b"GRIB":
        partial.unlink(missing_ok=True)
        _refuse(f"the records {index_url} selects do not start a GRIB message; that index does not "
                f"describe {data_url}")
    partial.replace(target)
    return {"url": data_url, "index_url": index_url, "index_format": plan.index_format or "ecmwf-jsonl",
            "select": plan.index_select, "records": len(records), "requests": len(pieces), "streams": jobs,
            "index_sha256": hashlib.sha256(index_text.encode("utf-8")).hexdigest()}


def _fetch_whole(plan: ProductPlan, target: Path, jobs: int = 1) -> dict[str, Any]:
    def fetch(url: str, _index: str | None) -> dict[str, Any]:
        if plan.codec is None and jobs > 1:
            parallel = _fetch_whole_parallel(target, url, jobs)
            if parallel is not None:
                return {"url": url, **parallel}
        return {"url": url, **_fetch_whole_from(plan, target, url)}

    return _ladder(plan, [(url, None) for url in [plan.url, *plan.url_mirrors]], fetch)


def _object_size(url: str) -> int | None:
    """The object's byte count when the host serves byte ranges, else None (one stream then)."""

    try:
        (headers, _body), _how = _hedged(url, method="HEAD", attempts=3,
                                         sink_factory=lambda _n: _MemorySink(check_length=False))
    except InitSourceRefusal:
        return None
    size = headers.get("Content-Length")
    ranges = (headers.get("Accept-Ranges") or "").lower()
    return int(size) if size and size.isdigit() and int(size) > 0 and ranges == "bytes" else None


def _fetch_whole_parallel(target: Path, url: str, jobs: int) -> dict[str, Any] | None:
    """One whole object as parallel range pieces written at their offsets; None when the host
    does not say it serves ranges (the single-stream path takes it then)."""

    size = _object_size(url)
    if size is None:
        return None
    pieces = coalesce_spans([(0, size - 1)])
    partial = target.with_name(f"{target.name}.{uuid.uuid4().hex}.part")
    with partial.open("wb") as handle:
        handle.truncate(size)
    descriptor = os.open(partial, os.O_WRONLY)
    try:
        def one(span: tuple[int, int | None]) -> int:
            body = _http_get(url, byte_range=span)
            os.pwrite(descriptor, body, span[0])
            return len(body)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            written = sum(pool.map(one, pieces))
    except BaseException:
        os.close(descriptor)
        partial.unlink(missing_ok=True)
        raise
    os.close(descriptor)
    if written != size:
        partial.unlink(missing_ok=True)
        _refuse(f"{url}: {written} of {size} bytes arrived; no partial product is kept")
    partial.replace(target)
    return {"mode": "parallel-range", "requests": len(pieces), "streams": jobs}


def _fetch_whole_from(plan: ProductPlan, target: Path, url: str) -> dict[str, Any]:
    """One object on one stream (a host without ranges, or a row codec such as bz2), hedged like every request:
    each copy streams to its own ``.part<n>`` file and the first complete one becomes the product."""

    path, how = _hedged(url, attempts=10, label=plan.filename,
                        sink_factory=lambda n: _FileSink(target.with_name(f"{target.name}.{uuid.uuid4().hex}.part{n}"), plan.codec))
    path.replace(target)
    return {"attempts": how["copies"], "hedges": how["hedges"]}


def _fetch_cds(plan: ProductPlan, target: Path, cycle: Cycle) -> dict[str, Any]:
    try:
        import cdsapi  # noqa: PLC0415 - optional provider client
    except ImportError:
        _refuse(f"{plan.filename} is a Copernicus CDS product and the cdsapi client is not installed here; "
                "stage the file with --staged DIR (fetched where the CDS key lives) instead")
    request = {key: value for key, value in plan.cds.items() if key != "dataset"}
    request.update({"product_type": ["reanalysis"], "year": [cycle.when.strftime("%Y")],
                    "month": [cycle.when.strftime("%m")], "day": [cycle.when.strftime("%d")],
                    "time": [cycle.when.strftime("%H:00")], "data_format": "grib",
                    "download_format": "unarchived"})
    partial = target.with_name(f"{target.name}.{uuid.uuid4().hex}.part")
    cdsapi.Client(quiet=True).retrieve(plan.cds["dataset"], request, str(partial))
    partial.replace(target)
    return {"dataset": plan.cds["dataset"]}


def _streams(plan: ProductPlan, jobs: int | None) -> int:
    """``--jobs`` when given, else the product's declared ``streams``, else the default."""

    return max(1, jobs if jobs is not None else (plan.streams or DEFAULT_STREAMS))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def acquire(plans: list[ProductPlan], dest: Path, cycle: Cycle, *, staged: list[Path] = (),
            jobs: int | None = None, objects: int | None = None) -> list[dict[str, Any]]:
    """Every product as a local file, with how it got here and its digest."""

    dest.mkdir(parents=True, exist_ok=True)
    one_stream: set[int] = set()

    def one(plan: ProductPlan) -> dict[str, Any]:
        target = dest / plan.filename
        how: dict[str, Any]
        found = next((directory / plan.filename for directory in staged
                      if (directory / plan.filename).is_file()), None)
        if found is not None:
            if found.resolve() != target.resolve():
                target.unlink(missing_ok=True)
                os.symlink(found.resolve(), target)
            how = {"staged_from": str(found.resolve())}
        elif target.is_file() and plan.transport != "engine-fetch":
            # the index the file's records came from is recorded too: THE BREAKAGE THIS PREVENTS (4 Dec, 60 km,
            # GFS 3 Dec 00Z): an init re-run over its own products recorded no index_url, so the gfs_v17 start,
            # which fetches the analysis ozone by byte range through that index, stopped on the re-run init
            how = {"reused": True, **({"index_url": plan.index_url} if plan.index_url is not None else {})}
        elif plan.transport == "zarr":
            from woof.zarr_bridge import extract_regular_zarr
            request = {**plan.request, "times": [cycle.when.strftime("%Y-%m-%dT%H:%M:%SZ")]}
            native = extract_regular_zarr(request,
                request_path=dest / (plan.filename + ".request.json"), output=target)
            how = {"request": request, "native": native}
        elif plan.transport == "engine-fetch":
            workers = _streams(plan, jobs)
            argv = [sys.executable, "-m", "woof", "fetch", *plan.fetch_args,
                    "--out", str(dest)]
            env = {**os.environ, "GPUWM_RW_ZARR_WORKERS": str(workers)}
            completed = subprocess.run(argv, env=env, text=True, capture_output=True)
            log = dest / (plan.filename + ".fetch.log")
            log.write_text(completed.stdout + completed.stderr, encoding="utf-8")
            if completed.returncode:
                _refuse(f"engine fetch refused (rc {completed.returncode}); see {log}: "
                        f"{completed.stderr.strip()[-2000:]}")
            if not target.is_file():
                _refuse(f"engine fetch did not publish declared product {target}; see {log}")
            how = {"argv": argv, "workers": workers, "log": str(log)}
        elif plan.transport == "cds":
            how = _fetch_cds(plan, target, cycle)
        else:
            with _HEDGES_LOCK:
                since = len(_HEDGES)
            if plan.index_url is not None:
                how = _fetch_selected(plan, target, _streams(plan, jobs))
            else:
                # An object that comes on one stream (it goes several at once, below) is never cut into --jobs pieces.
                how = _fetch_whole(plan, target, 1 if id(plan) in one_stream else _streams(plan, jobs))
            hedged = _hedges_for({plan.url, *plan.url_mirrors, *([plan.index_url] if plan.index_url else []),
                                  *plan.index_mirrors}, since)
            if hedged:
                how = {**how, "stalls_hedged": hedged}
        if target.stat().st_size == 0:
            _refuse(f"{target} is empty; an empty product decodes to missing fields")
        # A reused or staged product records the addresses its plan names, as a fetched one records those it used.
        # THE BREAKAGE THIS PREVENTS (0.7.4 user run, 4 Dec): an init stage run again after a first attempt reused
        # the downloaded pgrb2 and its receipt named no index, so the gfs_v17 start (the plain global default from a
        # GFS start) stopped with "the init receipt names no pgrb2 URL" before fetching the analysis ozone.
        return {"role": plan.role, "file": str(target), "bytes": target.stat().st_size,
                "sha256": _sha256_file(target), "url": how.get("url", plan.url),
                "index_url": how.get("index_url", plan.index_url), "transport": plan.transport,
                "fields": plan.fields, "reason": plan.reason, "id": plan.product_id,
                "remap": plan.remap, **how}

    # Objects that each come on one stream go several at once (SINGLE_STREAM_OBJECTS_AT_ONCE); every other product
    # keeps its own parallel range streams and goes one after another. The receipt keeps the plans' order.
    single = [plan for plan in plans if plan.transport == "https" and plan.index_url is None
              and (plan.codec is not None or plan.streams == 1)]
    one_stream.update(id(plan) for plan in single if len(single) > 1)
    done: dict[int, dict[str, Any]] = {}
    if len(single) > 1:
        at_once = max(1, min(OBJECTS_AT_ONCE_MAX, int(objects))) if objects else SINGLE_STREAM_OBJECTS_AT_ONCE
        gate = _SlowdownGate(at_once)

        def gated(plan: ProductPlan) -> dict[str, Any]:
            with gate:
                return one(plan)

        with ThreadPoolExecutor(max_workers=min(len(single), at_once)) as pool:
            done = dict(zip(map(id, single), pool.map(gated, single)))
    return [done[id(plan)] if id(plan) in done else one(plan) for plan in plans]


# ---------------------------------------------------------------------------
# remap (unstructured source grids)
# ---------------------------------------------------------------------------
def resolve_remapper(explicit: Path | None) -> Path:
    """gdt101_remap through the one engine ladder (flag, env, woof's bridges, PATH)."""

    from .engines import GDT101_REMAP, resolve  # noqa: PLC0415 - the shared ladder

    return resolve(GDT101_REMAP, explicit)


def parse_remap_window(text: str) -> tuple[float, float, float, float]:
    """``--remap-window S,W,N,E`` in degrees: south below north, inside -90..90; west below east, east at most 360
    degrees past west."""
    try:
        south, west, north, east = (float(x) for x in str(text).split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not S,W,N,E in degrees") from None
    if not (-90.0 <= south < north <= 90.0 and west < east <= west + 360.0):
        raise argparse.ArgumentTypeError(f"{text!r} is not a window: S < N inside -90..90, W < E within 360 degrees")
    return south, west, north, east


def windowed_target(target: str, window: tuple[float, float, float, float] | None) -> str:
    """The row's regular target grid ("LON0 LAT0 DLON DLAT NX NY") cut to the points that cover ``window`` (S, W, N,
    E): the same lattice, so every kept point is a point of the whole grid at the same longitude and latitude, and a
    remapped value there is the one the whole grid has (each target point is remapped from its own nearest source
    cells). A whole-sphere grid's longitudes repeat every 360 degrees, so its cut may start west of LON0. None, or a
    window that leaves no point out, returns the row's grid unchanged."""
    if window is None:
        return target
    import math
    lon0, lat0, dlon, dlat = (float(x) for x in target.split()[:4])
    nx, ny = (int(x) for x in target.split()[4:6])
    south, west, north, east = window
    whole_lon = abs(nx * dlon - 360.0) < 1e-6
    j0 = max(0, math.floor((south - lat0) / dlat + 1e-9))
    j1 = min(ny - 1, math.ceil((north - lat0) / dlat - 1e-9))
    i0 = math.floor((west - lon0) / dlon + 1e-9)
    i1 = math.ceil((east - lon0) / dlon - 1e-9)
    if not whole_lon:
        i0, i1 = max(0, i0), min(nx - 1, i1)
    if j1 < j0 or i1 < i0 or i1 - i0 + 1 >= nx and j1 - j0 + 1 >= ny:
        return target
    count = min(nx, i1 - i0 + 1)

    def number(value: float) -> str:
        return f"{value:.10f}".rstrip("0").rstrip(".") or "0"
    start = lon0 + i0 * dlon
    if whole_lon:
        # gdt101_remap plans a regional window only from a first longitude in -180..180 (it may run east past 180).
        # THE BREAKAGE THIS PREVENTS (woof hex 0.7.7 on gpuwm 3.0.14 and 3.0.15, 13 Dec 2026): a region from ICON west
        # of Greenwich kept the row's 0..360 longitudes ("251.75 32.25 0.25 0.25 83 59"), and every boundary hour was
        # refused: "target exceeds the regional, non-polar or memory envelope". The same points written from -108.25
        # plan. The kept points are the same lattice points; only the longitude's spelling moves by 360.
        start = (start + 180.0) % 360.0 - 180.0
    return f"{number(start)} {number(lat0 + j0 * dlat)} {target.split()[2]} {target.split()[3]} {count} {j1 - j0 + 1}"


def remap(row: dict[str, Any], products: list[dict[str, Any]], cycle: Cycle, out_dir: Path,
          remapper: Path, *, window: tuple[float, float, float, float] | None = None) -> dict[str, Any]:
    """Put every remap-declared product on the row's regular target grid.

    The mesh's own coordinate and land-fraction records build one plan; each
    declared record is then remapped with the method its row names.  The
    tool refuses a record whose grid identity, centre, reference time,
    lead, parameter or level disagrees with what the row declared.

    ``cycle`` is the SOURCE cycle, the records' reference time. A product's lead is its remap block's ``lead``
    (``"{lead}"`` in the row: the endpoint's forecast hour); a time-invariant record declares none (lead 0).
    THE BREAKAGE THIS PREVENTS (2026-11-13, every hex region from ICON): every job was stamped with the init's
    valid time and lead 0, so gdt101_remap could read only ICON's step 0, and a region from ICON had no
    boundaries at all.

    ``window`` (``--remap-window``, S W N E degrees) keeps only the target points that cover it (windowed_target):
    a region's boundary hour reads its intermediate only around the region. THE BREAKAGE THIS PREVENTS (hex region
    from ICON, 24 h, 12 Dec 2026): every hourly boundary was remapped to the whole sphere and decoded whole, 16-30 s
    and 23-31 s a lead, for a cut that reached 79 km from its centre.
    """

    spec = row["remap"]
    grid = windowed_target(spec["target"], window)
    by_id = {product["id"]: product for product in products if product.get("id")}
    work = out_dir / "remap"
    if work.exists():
        shutil.rmtree(work)
    (work / "out").mkdir(parents=True)
    target = work / "target.txt"
    target.write_text(grid + "\n", encoding="utf-8")
    plan = work / "plan.bin"
    stamp = cycle.when.strftime("%Y%m%d%H")
    coordinates = spec["coordinates"]
    plan_argv = [str(remapper), "plan"]
    for role in ("latitude", "longitude", "land_fraction"):
        plan_argv += [by_id[coordinates[role]["product"]]["file"], coordinates[role]["selector"]]
    plan_argv += [str(target), str(plan), stamp, str(spec["mesh_cells"]), str(spec["centre"])]
    completed = subprocess.run(plan_argv, capture_output=True, text=True)
    if completed.returncode != 0:
        _refuse(f"gdt101_remap plan refused {row['id']}: {completed.stderr.strip()[-2000:]}")
    jobs = []
    outputs = []
    for product in products:
        if not product.get("remap"):
            continue
        output = work / "out" / Path(product["file"]).name
        lead_seconds = str(int(product["remap"].get("lead") or 0) * 3600)
        jobs.append("\t".join([product["file"], str(output), *product["remap"]["selector"].split(","),
                               product["remap"]["method"], stamp, lead_seconds]))
        outputs.append(str(output))
    (work / "jobs.tsv").write_text("\n".join(jobs) + "\n", encoding="utf-8")
    completed = subprocess.run([str(remapper), "apply", str(plan), str(work / "jobs.tsv")],
                               capture_output=True, text=True)
    if completed.returncode != 0:
        _refuse(f"gdt101_remap apply refused {row['id']}: {completed.stderr.strip()[-2000:]}")
    receipt = {"plan_argv": plan_argv, "plan_sha256": _sha256_file(plan), "jobs": len(jobs),
               "remapper_sha256": _sha256_file(remapper), "target": grid,
               **({"window": list(window), "row_target": spec["target"]} if grid != spec["target"] else {})}
    plan.unlink()
    return {**receipt, "outputs": outputs}


# ---------------------------------------------------------------------------
# decode and init
# ---------------------------------------------------------------------------
def resolve_writer(explicit: Path | None) -> Path:
    """met_intermediate through the one engine ladder (flag, env, woof's bridges, PATH)."""

    from .engines import MET_INTERMEDIATE, resolve  # noqa: PLC0415 - the shared ladder

    return resolve(MET_INTERMEDIATE, explicit)


def _resolve_mapped_writer(spec: dict[str, Any], explicit: Path | None) -> Path:
    """Check the packaged authority and WPS capability before acquiring bytes."""
    import woof
    from woof.mapped_engine_bridge import require_engine

    mapping = Path(woof.__file__).with_name("authorities") / spec["mapping"]
    if not mapping.is_file():
        _refuse(f"mapped authority {mapping} is missing; install an engine carrying this mapping")
    writer = Path(explicit) if explicit else require_engine()
    completed = subprocess.run([str(writer), "capabilities"], capture_output=True, text=True)
    if completed.returncode or not json.loads(completed.stdout.splitlines()[-1]).get("wps_intermediate_v5"):
        _refuse(f"{writer} lacks WPS intermediate v5 export; install a current mapped engine")
    return writer


def resolve_vtable(row: dict[str, Any], vtable_root: Path = VTABLE_ROOT) -> Path:
    vtable = (vtable_root / row["decode"]["vtable"]).resolve()
    if not vtable.is_file():
        _refuse(f"{row['id']}: Vtable {vtable} does not exist")
    return vtable


def _generation_differs(declaration: dict[str, Any], installed: dict[str, Any]) -> str | None:
    """The first part of a generated row's model contract that the installed engine's model does not match, or None."""
    for key, actual in (("channels", installed.get("channels")),
                        ("profile", installed.get("profile")),
                        ("weights_revision", installed.get("weights", {}).get("revision"))):
        if declaration[key] != actual:
            return key
    return None


def generated_engine_refusal(row: dict[str, Any]) -> str | None:
    """The sentence when the installed woof is older than ``generation.engine_minimum`` and does not have the row's
    model, else None.  An engine branch that already has the model is taken whatever its version says.

    THE BREAKAGE THIS PREVENTS (19 Dec 2026, gpuwm 3.0.17): ``weathernext2`` names another model there (WeatherNext 2
    Cyclones), so its start was refused with words about metadata, its other three models with a list of model names,
    and a regional run built its whole mesh first."""
    declaration = row["generation"]
    if not declaration.get("engine_minimum"):
        return None
    from .packaged_intermediate import older_gpuwm

    version = older_gpuwm(declaration["engine_minimum"])
    if version is None:
        return None   # what still differs on such an engine is named by generation_preflight
    try:
        from woof.earth2_run import model_declaration
        if _generation_differs(declaration, model_declaration(declaration["model"])[1]) is None:
            return None
    except (ImportError, ValueError):
        pass
    return (f"{row['id']} needs woof {declaration['engine_minimum']} or later; this install has woof {version} "
            f"(python -m pip install --upgrade 'recast-woof>={declaration['engine_minimum']},<4')")


def require_engine_for(row: dict[str, Any]) -> None:
    """Refuse a row whose engine this install does not have, at the plan: before a mesh, a download or a card."""
    from .packaged_intermediate import engine_minimum_refusal

    refusal = engine_minimum_refusal(row)
    if refusal:
        _refuse(refusal)


def generation_preflight(row: dict[str, Any], accepted=()) -> None:
    """Resolve the shared inference and Rust composition contracts before I/O."""
    from woof.earth2_run import model_declaration
    from woof.mapped_engine_bridge import require_engine
    from woof.source_authorities import packaged_authorities

    require_engine_for(row)
    require_source_licences(row, accepted)
    declaration = row["generation"]
    _, installed = model_declaration(declaration["model"])
    key = _generation_differs(declaration, installed)
    if key:
        _refuse(f"{row['id']}: installed engine {key} differs from the hex binding; "
                "update the metadata against the installed model contract before inference")
    if installed.get("weights", {}).get("licence") != row["license"]["weights"]["name"]:
        _refuse(f"{row['id']}: installed weight licence differs from the cited hex grant")
    mapping = json.loads(Path(packaged_authorities(declaration["profile"])["mapping"]).read_text())
    for binding in declaration["bindings"]:
        if binding.get("field") is None:
            continue
        source_field = mapping["fields"].get(binding["source_field"], {})
        selectors = source_field.get("selectors", [])
        selected = [selector for selector in selectors if binding["channel"] in selector.get("name", [])]
        if not selected or ("pressure_pa" in binding and not any(
                selector.get("level_value", -1) * 100 == binding["pressure_pa"] for selector in selected)):
            _refuse(f"{row['id']}: {binding['channel']} differs from the installed Rust field/level mapping")
    # run_model checks the inference runtime before acquisition. Verified
    # forecast reuse needs the model contract and Rust reader, not that runtime.
    engine = require_engine()
    probe = subprocess.run([str(engine), "capabilities"], capture_output=True, text=True, check=True)
    if not json.loads(probe.stdout.splitlines()[-1]).get("wps_intermediate_v5"):
        _refuse(f"{engine}: missing Rust WPS intermediate export; refusing before inference")


def generate(row: dict[str, Any], source_cycle: Cycle, lead: int, member: int | None,
             out_dir: Path, accepted=(), workers: int | None = None,
             earth2_input: Path | str | None = None) -> dict[str, Any]:
    """One table-driven inference call; the requested hex clock is its valid time.

    The positive spinup is intentional: a bare global source request consumes a
    real forecast, including when the caller asks for source lead zero.
    """
    from woof.earth2_licensing import licence_scope
    from woof.earth2_run import run_model

    template_context(source_cycle, row, member, lead)
    declaration = row["generation"]
    spinup = declaration["spinup_hours"]
    inference_cycle = source_cycle.when - timedelta(hours=spinup)
    workers = workers or int(os.environ.get("RAYON_NUM_THREADS", DEFAULT_GENERATION_WORKERS))
    if workers < 1:
        _refuse("generated initialization needs a positive worker budget")
    affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    selected = set(sorted(affinity)[:workers]) if affinity else None
    reused = False
    cached = out_dir / "earth2-run.json"
    if cached.is_file():
        prior = json.loads(cached.read_text())
        expected_members = [0 if member is None else member]
        model = prior.get("model_row", {})
        if (prior.get("model") != declaration["model"]
                or not _same_instant(prior.get("cycle"), inference_cycle)
                or prior.get("hours") != spinup + lead
                or prior.get("members") != expected_members
                or prior.get("initial_condition_source") != declaration["ic_source"]
                or prior.get("forecast_start_hour") != 0
                or model.get("channels") != declaration["channels"]
                or model.get("profile") != declaration["profile"]
                or model.get("weights", {}).get("revision") != declaration["weights_revision"]
                or model.get("weights", {}).get("licence") != row["license"]["weights"]["name"]):
            _refuse(f"{cached}: existing generation belongs to a different request")
        files = prior["runner"]["files"]
        if (not files or set(prior["forecast"]) != {f["path"] for f in files}
                or not any(f.get("lead_hours") == spinup + lead
                           and f.get("member") == expected_members[0] for f in files)):
            _refuse(f"{cached}: forecast inventory differs from the runner receipt")
        for product in files:
            path = Path(product["path"])
            if (not path.is_file() or path.stat().st_size != product["bytes"]
                    or _sha256_file(path) != product["sha256"]):
                _refuse(f"{cached}: generated forecast bytes changed: {path}")
        receipt, reused = prior, True
    root = None
    if not reused and earth2_input is not None:
        # A sealed forecast made before (woof fetch, or another start's generation folder): read in place, no card.
        with licence_scope(accepted):
            receipt = reuse_earth2_input(row, earth2_input, inference_cycle, spinup + lead, member, out_dir)
        root, reused = str(Path(earth2_input).expanduser().resolve()), True
    try:
        if selected is not None:
            os.sched_setaffinity(0, selected)
        if not reused:
            with licence_scope(accepted):
                receipt = run_model(model=declaration["model"], cycle=inference_cycle,
                                    hours=spinup + lead, area=None, out=out_dir,
                                    ic_source=declaration["ic_source"], member=member)
    finally:
        if affinity is not None:
            os.sched_setaffinity(0, affinity)
    receipt["hex_binding"] = {"inference_cycle": inference_cycle.isoformat(),
                              "forecast_lead_hours": spinup + lead,
                              "valid_time": Cycle(source_cycle.when + timedelta(hours=lead)).start_time,
                              "workers": len(selected) if selected else workers,
                              "cpu_affinity": sorted(selected) if selected else None,
                              "reused_verified_forecast": reused,
                              "earth2_input": root,
                              "bindings": declaration["bindings"]}
    return receipt


def _same_instant(text: Any, when: datetime) -> bool:
    """Whether an ISO time written by the engine (with or without its UTC offset) is ``when``."""
    try:
        value = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return False
    value = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    return value == when.astimezone(timezone.utc)


def reuse_earth2_input(row: dict[str, Any], root: Path | str, inference_cycle: datetime, hours: int,
                        member: int | None, out_dir: Path) -> dict[str, Any]:
    """A sealed generated forecast read in place: the start's frames out of a forecast made before, with no inference.

    ``root`` is a folder holding the engine's ``earth2-run.json`` (``woof fetch --source earth2-<model>``, any member
    list and length, or an earlier start's ``generation`` folder). The engine's own reuse check
    (``woof.earth2_run.reuse_completed``) admits it: the same model row as the installed engine, byte for byte, the
    same table, initial-condition source and inference cycle, the member, frames 0 to ``hours`` on the row's clock, and
    every frame's and the donor's SHA-256. THE BREAKAGE THIS PREVENTS: every hex start from a generated row ran its own
    inference (a region one per boundary hour, an ensemble one per member), so a WN2 forecast already made on a card
    was made again for each, and a forecast made elsewhere could not start hex at all. A root that does not hold the
    request is refused with what it holds; it never falls back to a new inference the caller did not ask for.
    """
    from woof.earth2_run import RECEIPT, resolve_model, reuse_completed

    declaration = row["generation"]
    root = Path(root).expanduser().resolve()
    sealed = root / RECEIPT
    if not sealed.is_file():
        _refuse(f"--earth2-input {root}: no {RECEIPT} there; name the folder a `woof fetch --source "
                f"{row['engine_source_id']}` wrote")
    model_id, model_row = resolve_model(declaration["model"])
    members = [0 if member is None else int(member)]
    try:
        receipt = reuse_completed(root=root, out=out_dir, model_id=model_id, row=model_row, cycle=inference_cycle,
                                  hours=hours, crop=None, ic_source=declaration["ic_source"], members=members,
                                  forecast_start_hour=0)
    except (ValueError, OSError) as error:
        _refuse(f"--earth2-input {root}: {error}")
        raise AssertionError("unreachable")
    if receipt is None:
        _refuse(f"--earth2-input {root} does not hold this start: "
                + earth2_input_mismatch(json.loads(sealed.read_text(encoding="utf-8")), model_id, model_row,
                                         declaration["ic_source"], inference_cycle, hours, members))
    return receipt


def earth2_input_mismatch(saved: dict[str, Any], model_id: str, model_row: dict[str, Any], ic_source: str,
                           inference_cycle: datetime, hours: int, members: list[int]) -> str:
    """Why a sealed forecast cannot serve a start, in the words of what it holds against what the start needs."""
    held = (f"it holds {saved.get('source')} from {saved.get('cycle')} ({saved.get('initial_condition_source')} "
            f"start), members {saved.get('members')}, hours {saved.get('forecast_start_hour')} to "
            f"{(saved.get('forecast_start_hour') or 0) + (saved.get('hours') or 0)}")
    needed = (f"this start needs earth2-{model_id} from {inference_cycle.isoformat()} ({ic_source} start), member "
              f"{members[0]}, hours 0 to {hours}")
    why = []
    if saved.get("schema") != "gpuwm-earth2-fetch-v2":
        why.append(f"its receipt schema is {saved.get('schema')!r}, not gpuwm-earth2-fetch-v2")
    if saved.get("model") != model_id:
        why.append("another model")
    elif saved.get("model_row") != model_row:
        why.append("it was made with another engine row for this model (install the woof it was made with, or "
                   "make the forecast again with this one)")
    if saved.get("initial_condition_source") != ic_source:
        why.append("another initial-condition source")
    if not _same_instant(saved.get("cycle"), inference_cycle):
        why.append("another inference cycle")
    if not set(members).issubset(saved.get("members") or []):
        why.append("not this member")
    first = int(saved.get("forecast_start_hour") or 0)
    if first > 0 or first + int(saved.get("hours") or 0) < hours:
        why.append("too short")
    if saved.get("area") is not None:
        why.append("a cropped area, not the globe")
    if not (saved.get("donor") or {}).get("sha256"):
        why.append("its donor analysis carries no SHA-256")
    if not why and "model_table_sha256" in saved:
        # An engine that seals the whole model table (gpuwm 3.0.18 and before) refuses a forecast made under any
        # other table, though this model's row is the same.
        from woof.earth2_run import TABLE

        if saved["model_table_sha256"] != hashlib.sha256(Path(TABLE).read_bytes()).hexdigest():
            why.append("it was made under another engine model table, which this woof compares whole (install the "
                       "woof it was made with)")
    return f"{held}; {needed}" + (f" ({'; '.join(why)})" if why else "")


def generated_member(generated: dict[str, Any]) -> dict[str, Any]:
    """The generated member and seed this start read, from the inference receipt's frame at the start's lead.

    Written into every start's receipt (``source_member``) so an ensemble's hex member k names the model member and
    the noise seed it was started from."""
    binding = generated.get("hex_binding") or {}
    runner = generated.get("runner") or {}
    lead = binding.get("forecast_lead_hours")
    frames = [frame for frame in runner.get("files") or () if frame.get("lead_hours") == lead]
    frame = frames[0] if len(frames) == 1 else {}
    return {"member": frame.get("member"), "seed": frame.get("seed", runner.get("seed")) if frame else None,
            "inference_cycle": binding.get("inference_cycle"), "forecast_lead_hours": lead,
            "frame": frame.get("path"), "frame_sha256": frame.get("sha256"),
            "earth2_input": binding.get("earth2_input")}


def global_surface_donor(row: dict[str, Any], generated: dict[str, Any], out_dir: Path) -> None:
    """Keep a global donor global, without a string corner parser's dateline heuristic.

    The engine's historical default (-180, 179.75) is interpreted as a narrow
    dateline box by its corner parser. Reuse its declared native acquisition
    request, selecting surface fields and the row's explicit full-band extent.
    Rust owns all acquisition, field reads, derivation and writing.
    """
    spec = row["generation"].get("global_donor")
    donor = generated["donor"]
    if not spec or donor.get("provider") != spec["provider"]:
        return
    from woof.zarr_bridge import extract_regular_zarr

    acquisition = Path(donor["analysis"]).parent / spec["acquisition_receipt"]
    original = json.loads(acquisition.read_text())
    request = dict(original["request"]["native_request"])
    request["area"] = spec["area"]
    request["fields"] = [f for f in request["fields"] if not f.get("pressure")]
    fields = {f["output"] for f in request["fields"]}
    request["derived"] = [f for f in request.get("derived", [])
                          if f.get("inputs") and set(f["inputs"]) <= fields]
    root = out_dir / "global-donor"
    root.mkdir(parents=True, exist_ok=True)
    target = root / "surface.nc"
    receipt_path = root / "receipt.json"
    started = time.perf_counter()
    if receipt_path.is_file():
        prior = json.loads(receipt_path.read_text())
        if (prior["request"] != request or not target.is_file()
                or target.stat().st_size != prior["bytes"]
                or _sha256_file(target) != prior["sha256"]):
            _refuse(f"{receipt_path}: existing global donor differs from the requested bytes")
        result = prior
    else:
        native = extract_regular_zarr(request, request_path=root / "request.json", output=target)
        result = {"request": request, "native": native, "path": str(target),
                  "bytes": target.stat().st_size, "sha256": _sha256_file(target),
                  "seconds": round(time.perf_counter() - started, 3),
                  "parallelism": donor.get("parallelism")}
        receipt_path.write_text(json.dumps(result, indent=2) + "\n")
    donor["supplements"][spec["data_role"]] = str(target)
    generated["hex_binding"]["global_donor"] = result


def donor_roles(generated: dict[str, Any]) -> dict[str, Any]:
    """Every supplement role the generated forecast's composition profile binds, by path: the engine's one rule.

    The receipt's ``donor.supplements`` names the donor analysis (and a global donor hex added); a profile may bind more
    roles the donor's fetch route took beside the analysis, named in that folder's ``prep-arguments.json``.  The
    engine's ``woof.earth2_run.donor_supplements`` resolves them for WOOF-ArWen's prep, and hex asks the same function, so
    the two engines compose one donor.  THE BREAKAGE THIS PREVENTS (18 Dec 2026): the IFS donor's sea ice is the same
    cycle's GFS ICEC record (role seaice_data; ECMWF open data publishes no concentration), which the receipt does not
    list, so a hex start from a WeatherNext 2 or AIFS row passed only the analysis and stopped at "donor lacks requested
    sea_ice_fraction".  An engine without the function binds only what the receipt lists, as before."""
    donor = generated["donor"]
    roles = dict(donor.get("supplements") or {})
    try:
        from woof.earth2_run import donor_supplements
    except ImportError:
        return roles
    if not donor.get("analysis"):
        return roles
    profile = generated.get("profile") or donor.get("profile")
    try:
        return donor_supplements(donor["analysis"], profile, roles)
    except ValueError as error:
        _refuse(f"the generated forecast's donor does not hold what its profile {profile} binds: {error}")


def decode_generated(row: dict[str, Any], generated: dict[str, Any], cycle: Cycle,
                     out_dir: Path, workers: int, accepted=()) -> dict[str, Any]:
    """The existing mapped Rust engine owns NetCDF reads, transforms and WPS writes."""
    global_surface_donor(row, generated, out_dir)
    met = out_dir / met_name("MET", cycle.when.strftime('%Y-%m-%d_%H'))
    argv = [sys.executable, "-m", "woof.hex.packaged_export",
            "--source", row["engine_source_id"], "--profile", generated["profile"],
            "--valid-time", cycle.when.strftime("%Y-%m-%dT%H:%M:%S"),
            "--out", str(met), "--work-dir", str(out_dir / "composition"),
            "--workers", str(workers)]
    for licence in accepted:
        argv += ["--accept-licence", licence]
    for filename in generated["forecast"]:
        argv += ["--input", str(filename)]
    for role, filenames in donor_roles(generated).items():
        for filename in ([filenames] if isinstance(filenames, str) else filenames):
            argv += ["--supplement", f"{role}={filename}"]
    with (out_dir / "source-intermediate.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        _refuse(f"Rust source composition exited {completed.returncode}; "
                f"see {out_dir / 'source-intermediate.log'}")
    # The surface and the soil are the donor analysis's: the file carries the name that donor's own row gives it.
    donor = (generated.get("donor") or {}).get("id")
    named = next((other for other in load_table()["sources"] if donor in (other["id"], *other.get("aliases", ()))), {})
    name_source(met, (named.get("decode") or {}).get("file_label"))
    export = json.loads(met.with_name(met.name + ".receipt.json").read_text())
    return {"argv": argv, "met": str(met), "met_sha256": _sha256_file(met),
            "met_bytes": met.stat().st_size, "export": export}


def met_pmin_for_vertical_spec(path: Path | str | None) -> float | None:
    """The met_intermediate ``--pmin`` a vertical declaration needs: every source level for a lid above 50 km, else
    None (the writer's WPS default, 100 Pa, as before).

    THE BREAKAGE THIS PREVENTS (hex 0.7.0 candidate, 28 Nov 2026): a 127-level grid with its lid at 64.7 km started
    from GFS 2026-11-25 12Z with its top levels 27 to 32 K too warm against the GFS analysis at 0.12-0.15 hPa at
    t=0, because the writer dropped GFS's eight levels from 0.7 to 0.01 hPa and the init extrapolated above 1 hPa.
    """
    if path is None:
        return None
    from .vertical_spec import INIT_ALL_LEVELS_ABOVE_M, INIT_ALL_LEVELS_PMIN_PA, VerticalSpec, resolve_spec_path

    resolved = resolve_spec_path(path)
    if not resolved.is_file():
        return None  # the init stage reads the declaration, and refuses a missing one, after the decode
    spec = VerticalSpec.from_file(resolved)
    return INIT_ALL_LEVELS_PMIN_PA if spec.ztop_m > INIT_ALL_LEVELS_ABOVE_M else None


def name_source(met: Path, label: str | None) -> None:
    """Write ``label`` (a row's ``decode.file_label``) as the source of every record of a WPS file; None leaves it.

    THE BREAKAGE THIS PREVENTS: the reader names the centre, so ERA5's file read "ECMWF" as the 9 km IFS's does, and the
    start read ERA5's soil water against the IFS's map of soils. ERA5's own map differs from it on 9 % of land."""
    if not label:
        return
    from .wps_intermediate import WpsIntermediateReader
    at, places = 0, []
    with WpsIntermediateReader(met) as reader:
        for _ in reader.iter_fields(load_values=False):
            places.append(at + _WPS_SOURCE_AT)
            at = reader._handle.tell()
    with Path(met).open("r+b") as handle:
        for place in places:
            handle.seek(place)
            handle.write(label.encode("ascii").ljust(32))


#: Where a WPS record holds its source's name: past the version record (12 bytes), a marker, the valid time (24 bytes)
#: and the forecast hour (4).
_WPS_SOURCE_AT = 12 + 4 + 24 + 4


def decode(row: dict[str, Any], inputs: list[str], cycle: Cycle, out_dir: Path,
           writer: Path, vtable_root: Path = VTABLE_ROOT, *, pmin_pa: float | None = None,
           coverage: str = "global") -> dict[str, Any]:
    """coverage "regional": the inputs were fetched around a region (fetch_window_applies); a mapped decode
    exports that lattice as it is."""
    if "mapping" in row["decode"]:
        if pmin_pa is not None:
            _refuse(f"{row['id']}: this source's decode keeps no isobaric levels above 1 hPa, which a lid above "
                    f"50 km needs; start that grid from a GRIB source (gfs)")
        return _decode_mapped(row, inputs, cycle, out_dir, writer, coverage=coverage)
    vtable = resolve_vtable(row, vtable_root)
    met = out_dir / met_name("MET", cycle.when.strftime('%Y-%m-%d_%H'))
    argv = [str(writer), "--vtable", str(vtable), "--date", cycle.wps_date,
            "--map-source", row["decode"]["map_source"], "--out", str(met),
            *(["--pmin", f"{pmin_pa:g}"] if pmin_pa is not None else []), *inputs]
    completed = subprocess.run(argv, capture_output=True, text=True)
    (out_dir / "met_intermediate.stdout.json").write_text(completed.stdout, encoding="utf-8")
    (out_dir / "met_intermediate.stderr.txt").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        _refuse(f"met_intermediate refused {row['id']} (rc {completed.returncode}): "
                f"{completed.stderr.strip()[-2000:]}")
    from .snow_depth import keep_published
    from .start_vapour import from_source
    rules = json.loads(completed.stdout).get("rules", ())
    kept = keep_published(met, rules)
    vapour = from_source(row, met, rules)
    name_source(met, row["decode"].get("file_label"))
    return {"argv": argv, "met": str(met), "vtable_sha256": _sha256_file(vtable),
            "writer_sha256": _sha256_file(writer), "met_sha256": _sha256_file(met),
            "met_bytes": met.stat().st_size, **({} if kept is None else {"gfs_snow_water": kept}),
            **({} if vapour is None else {"vapour": vapour})}


def upper_air(row: dict[str, Any], met: Path, cycle: Cycle, source_cycle: Cycle, out_dir: Path) -> dict[str, Any] | None:
    """The row's declared upper-air donor on its WPS intermediate (woof.ingest.upper_air_donor), or None.

    THE BREAKAGE IT PREVENTS: a source whose isobaric column stops below the RRFS v2 L60 top (25.9 km; ICON at
    30 hPa) could not start hrrrv5: the producer's lapse-rate case 7 refuses to extrapolate above the first-guess
    top.  The donor's levels above the source's top, and its blend of the top layer, are the row's declaration."""

    block = row.get("upper_air_donor")
    if not block:
        return None
    from woof.ingest.upper_air_donor import append_upper_air_to_wps, validate_upper_air_donor
    from .start_vapour import from_donor, own_levels

    own = own_levels(row, met)
    try:
        receipt = append_upper_air_to_wps(met, validate_upper_air_donor(block),
                                          valid_time=cycle.when.replace(tzinfo=None),
                                          primary_cycle=source_cycle.when.replace(tzinfo=None),
                                          cache_dir=out_dir / "upper-air")
    except (ValueError, RuntimeError) as error:
        _refuse(f"{row['id']}: upper-air donor: {error}")
        raise AssertionError("unreachable")
    vapour = from_donor(row, met, receipt, own)
    return receipt if vapour is None else {**receipt, "vapour": vapour}


# ---------------------------------------------------------------------------
# the decoded first guess, read before the init (ENGINE-GAPS 10a)
# ---------------------------------------------------------------------------
#: WPS levels that are not on the atmosphere's column: the surface (200100 Pa) and mean sea level (201300 Pa).
_WPS_OFF_COLUMN_LEVELS = (200100.0, 201300.0)
#: The writer's divisor when it derives HGT from GEOPT (met_intermediate hgt_from_geopt; WPS ungrib's GEOPT / 9.81).
WRITER_GEOPOTENTIAL_GRAVITY = 9.81
#: The table of ECMWF's open data, whose centre publishes the height ``gh`` too: a ``z`` there reads as that height.
GH_VTABLE = "vtables/Vtable.ECMWF-OD.rw"
#: A WPS slab value at or below this is the writer's masked-point fill (-1e30), not a height.
_WPS_FILL_BELOW = -1.0e29


def _first_guess_levels(met: Path) -> dict[str, set[float]]:
    """Field name -> the levels it is written on in a WPS intermediate (heights read as GHT, as the init reads them)."""

    from .wps_intermediate import WpsIntermediateReader

    found: dict[str, set[float]] = {}
    with WpsIntermediateReader(met) as reader:
        for record in reader.iter_fields(load_values=False):
            found.setdefault(record.field, set()).add(float(record.level))
    return found


def heights_from_geopotential(row: dict[str, Any], met: Path) -> dict[str, Any] | None:
    """The row's own gravity for heights the writer derived from pressure-level geopotential.

    A row whose source publishes height as ``gh = z / g`` (ECMWF: g = 9.80665) declares ``decode.geopotential_gravity``.
    When a file carries ``z`` and no ``gh`` on its pressure levels, the Vtable's GEOPT row hands ``z`` to the writer,
    which writes HGT = GEOPT / 9.81 (WPS ungrib's divisor); this rewrites those heights as GEOPT / g in place, so a
    start from ``z`` reads the heights a start from the same file's ``gh`` reads.  THE BREAKAGE THIS PREVENTS
    (ENGINE-GAPS 10a, 9 Dec 2026): AIFS files with z, q, t, u, v (no gh) given by --staged decoded no height at all,
    and hrrrv5's producer failed 90 s later in case 7 at "cell 0 level 0".

    AIFS-ENS, ERA5 (cds) and ICON publish ``z`` only. The source's ground (SOILHGT) is ``z / 9.81`` in the same way,
    1 m low at 3000 m, and is rewritten too. Strict numerics keeps WPS's divisor wherever the centre publishes no
    ``gh`` beside the ``z``: on the ground, and on the levels of those sources.
    """

    gravity = row["decode"].get("geopotential_gravity")
    if gravity is None:
        return None
    from . import numerics
    stdout = met.with_name("met_intermediate.stdout.json")
    written = json.loads(stdout.read_text(encoding="utf-8")) if stdout.is_file() else {}
    rules = {item.get("rule"): item for item in written.get("rules", ()) if item.get("applied")}
    strict = numerics.is_strict()
    rule = rules.get("hgt_from_geopt") if not strict or row["decode"].get("vtable") == GH_VTABLE else None
    ground = _ground_from_geopotential(met, float(gravity)) if "soilhgt_from_soilgeo" in rules and not strict else None
    if not rule:
        return None if ground is None else {"applied": False, "gravity": float(gravity), "why": "the file has gh", **ground}
    from .wps_intermediate import WpsIntermediateReader

    factor = WRITER_GEOPOTENTIAL_GRAVITY / float(gravity)
    slabs: list[tuple[int, int, str]] = []
    column_points = 0
    with WpsIntermediateReader(met) as reader:
        for record in reader.iter_fields(include={"GHT"}, load_values=False):
            end = reader._handle.tell()  # just past the slab record's trailing marker
            if float(record.level) in _WPS_OFF_COLUMN_LEVELS:
                continue
            count = record.nx * record.ny
            slabs.append((end - 4 - 4 * count, count, reader.endian))
            column_points += count
    if column_points != int(rule.get("points", -1)):
        # Some levels carried gh and others only z: the writer's rule does not say which it derived.
        return {"applied": False, "gravity": float(gravity),
                "why": f"the writer derived {rule.get('points')} height points from z, and the file holds "
                       f"{column_points} pressure-level height points: heights left at GEOPT / "
                       f"{WRITER_GEOPOTENTIAL_GRAVITY:g}", **(ground or {})}
    _rescale_slabs(met, slabs, factor)
    return {"applied": True, "gravity": float(gravity), "writer_gravity": WRITER_GEOPOTENTIAL_GRAVITY,
            "levels": len(slabs), "detail": f"HGT = GEOPT / {float(gravity):g} on {len(slabs)} levels", **(ground or {})}


def _rescale_slabs(met: Path, slabs: list[tuple[int, int, str]], factor: float) -> None:
    """Multiply the slabs at (offset, points, endian) in place, points without a value apart."""
    import numpy as np

    with met.open("r+b") as handle:
        for offset, count, endian in slabs:
            handle.seek(offset)
            values = np.frombuffer(handle.read(4 * count), dtype=np.dtype(f"{endian}f4")).astype(np.float64)
            keep = values > _WPS_FILL_BELOW
            values[keep] *= factor
            handle.seek(offset)
            handle.write(values.astype(np.dtype(f"{endian}f4")).tobytes())


def _ground_from_geopotential(met: Path, gravity: float) -> dict[str, Any]:
    """The source's ground as its geopotential over ``gravity``, in place of the writer's 9.81."""
    from .wps_intermediate import WpsIntermediateReader

    slabs = []
    with WpsIntermediateReader(met) as reader:
        for record in reader.iter_fields(include={"SOILHGT"}, load_values=False):
            count = record.nx * record.ny
            slabs.append((reader._handle.tell() - 4 - 4 * count, count, reader.endian))
    _rescale_slabs(met, slabs, WRITER_GEOPOTENTIAL_GRAVITY / gravity)
    return {"ground": f"SOILHGT = SOILGEO / {gravity:g}"}


def _producer_mass_heights(suite: str | None) -> tuple[str, list[float]] | None:
    """The suite's producer and its model's mass-level heights over flat ground, when its case 7 cannot extrapolate
    temperature above the first-guess top (extrap_airtemp lapse-rate); None for every other init."""

    if not suite:
        return None
    from .mpasphys.rrfs.cold_start_rrfs import _profile, producer_for_suite

    found = producer_for_suite(suite)
    if found is None:
        return None
    key, producer = found
    if producer.get("case7", {}).get("extrap_airtemp") != "lapse-rate":
        return None
    interfaces = [float(x) for x in _profile(producer["vertical"]["specified_levels"])["specified_interfaces_m"]]
    return key, [0.5 * (low + high) for low, high in zip(interfaces, interfaces[1:])]


def _mesh_lat_lon(grid: Path) -> tuple[Any, Any] | None:
    """The mesh's cell centres in degrees, or None when the file holds none."""

    import numpy as np
    from netCDF4 import Dataset

    with NETCDF, Dataset(str(grid)) as data:
        if "latCell" not in data.variables or "lonCell" not in data.variables:
            return None
        lat = np.degrees(np.asarray(data.variables["latCell"][:], dtype=np.float64))
        lon = np.degrees(np.asarray(data.variables["lonCell"][:], dtype=np.float64))
    return lat, lon


def _column_top(met: Path, grid: Path | None) -> dict[str, Any] | None:
    """The lowest first-guess column top (the highest height on each column) over the mesh's cells, or over the
    whole source grid when no mesh is given or the source grid is not a regular latitude-longitude grid."""

    import numpy as np

    from .wps_intermediate import WpsIntermediateReader

    top = None
    levels: list[float] = []
    projection = None
    with WpsIntermediateReader(met) as reader:
        for record in reader.iter_fields(include={"GHT"}, load_values=True):
            if float(record.level) in _WPS_OFF_COLUMN_LEVELS:
                continue
            values = np.where(record.values > _WPS_FILL_BELOW, record.values, -np.inf)
            top = values if top is None else np.maximum(top, values)
            levels.append(float(record.level))
            projection = record.projection
    if top is None:
        return None
    over = "the whole source grid"
    columns = top
    if grid is not None and projection is not None and projection.code == 0 and projection.delta_longitude:
        mesh = _mesh_lat_lon(Path(grid))
        if mesh is not None:
            lat, lon = mesh
            nx, ny = top.shape
            fi = (lon - projection.start_longitude) / projection.delta_longitude
            wraps = nx * abs(projection.delta_longitude) >= 359.0
            fi = fi % (360.0 / abs(projection.delta_longitude)) if wraps else np.clip(fi, 0.0, nx - 1.0)
            fj = np.clip((lat - projection.start_latitude) / projection.delta_latitude, 0.0, ny - 1.0)
            i0 = np.floor(fi).astype(np.int64)
            j0 = np.floor(fj).astype(np.int64)
            corners = [top[i % nx if wraps else np.clip(i, 0, nx - 1), np.clip(j, 0, ny - 1)]
                       for i in (i0, i0 + 1) for j in (j0, j0 + 1)]
            columns = np.minimum.reduce(corners)
            over = f"the mesh's {lat.size:,} cells"
    lowest = float(np.min(columns))
    return {"lowest_top_m": lowest, "highest_top_m": float(np.max(columns)), "over": over,
            "top_level_hpa": min(levels) / 100.0}


def check_first_guess(row: dict[str, Any], met: Path, *, suite: str | None = None,
                      grid: Path | None = None) -> dict[str, Any]:
    """Refuse, in one line, a decoded first guess the init cannot start from; else what was read.

    Heights, temperature, wind and humidity must be on the pressure levels, and for a suite whose producer cannot
    extrapolate temperature above the first-guess top (hrrrv5 and the rrfs suites: case 7, lapse-rate) the columns
    must reach the model's top level.  With a mesh the top is read over its cells; without one (the decode run beside
    the mesh) only a first guess that no column of the whole source grid lifts to the model top is refused.
    THE BREAKAGE THIS PREVENTS (ENGINE-GAPS 10a/10b, woof hex 0.7.6, 9 Dec 2026): staged AIFS files with z and no gh,
    and GFS files cut at 50 mb, were decoded, then failed about 90 s later inside the producer ("RRFS producer stage
    case7 failed (rc 1)": "temperature extrapolation above the first-guess column top is not implemented for the
    lapse-rate mode; cell 0 level 0 / level 54 asked for it"), naming neither the field nor the level.
    """

    levels = _first_guess_levels(met)

    def column(name: str) -> set[float]:
        return {level for level in levels.get(name, ()) if level not in _WPS_OFF_COLUMN_LEVELS}

    words = {"GHT": "height (gh, or geopotential z, on pressure levels)", "TT": "temperature (t)",
             "UU": "u wind (u)", "VV": "v wind (v)"}
    missing = [words[name] for name in ("GHT", "TT", "UU", "VV") if not column(name)]
    if not column("RH") and not column("SPECHUMD"):
        missing.append("humidity (r or q)")
    if missing:
        _refuse(f"{row['id']}: the decoded first guess has no {', '.join(missing)} on its pressure levels, which the "
                f"init interpolates from; the given file(s) do not carry them (decoded with "
                f"{row['decode'].get('vtable', row['decode'].get('mapping'))})")
    report: dict[str, Any] = {"fields": sorted(levels), "pressure_levels": len(column("GHT"))}
    target = _producer_mass_heights(suite)
    if target is None:
        return report
    producer, mass = target
    found = _column_top(met, grid)
    assert found is not None  # heights are present: checked above
    report["column_top"] = found
    if grid is None:
        # Beside the mesh: only a first guess that no column anywhere lifts to the model top is certain to fail.
        if found["highest_top_m"] >= mass[-1]:
            return report
        lowest = found["highest_top_m"]
        where = f"at most {lowest:,.0f} m on every column of the whole source grid"
    else:
        if found["lowest_top_m"] >= mass[-1]:
            return report
        lowest = found["lowest_top_m"]
        where = f"as low as {lowest:,.0f} m over {found['over']}"
    first = next(index for index, height in enumerate(mass) if height > lowest)
    _refuse(f"{row['id']}: the decoded first guess tops at {found['top_level_hpa']:g} hPa, {where}, "
            f"below {suite}'s model levels {first}-{len(mass) - 1} ({mass[first]:,.0f}-{mass[-1]:,.0f} m), and the "
            f"{producer} producer does not extrapolate temperature above the first-guess top; give pressure levels "
            f"up to the model top (GFS's full ladder reaches 0.4 hPa) or use a row with an upper-air donor "
            f"(ifs-gfs-top: IFS with GFS above 50 hPa)")


def humidity_from_decode(row: dict[str, Any], met: Path) -> dict[str, Any]:
    """The row with ``first_guess.use_spechumd`` "yes" when the decode wrote specific humidity and no relative humidity
    on the pressure levels (a staged file with q and no r), so the init reads q instead of a missing RH."""

    if str(row["first_guess"].get("use_spechumd", "no")).lower() == "yes":
        return row
    levels = _first_guess_levels(met)
    on_column = {name for name, found in levels.items() if any(level not in _WPS_OFF_COLUMN_LEVELS for level in found)}
    if "SPECHUMD" in on_column and "RH" not in on_column:
        return {**row, "first_guess": {**row["first_guess"], "use_spechumd": "yes"}}
    return row


def resolve_surface_input_vtable(row: dict[str, Any], vtable_root: Path = VTABLE_ROOT) -> Path | None:
    """The row's surface-input Vtable (``surface_input``), resolved before any download; None without one."""
    spec = row.get("surface_input")
    if not spec:
        return None
    vtable = (vtable_root / spec["vtable"]).resolve()
    if not vtable.is_file():
        _refuse(f"{row['id']}: surface-input Vtable {vtable} does not exist")
    return vtable


def surface_input_products(products: list[dict[str, Any]], row: dict[str, Any]) -> list[dict[str, Any]]:
    """The acquired products the row's ``surface_input`` decodes; they never enter the primary decode, whose
    LANDSEA the init shares with soil by array index."""
    role = (row.get("surface_input") or {}).get("product_role")
    return [product for product in products if role is not None and product["role"] == role]


def decode_surface_input(row: dict[str, Any], inputs: list[str], analysis: Cycle, out_dir: Path,
                         writer: Path, vtable_root: Path = VTABLE_ROOT) -> dict[str, Any]:
    """The surface input as its own WPS intermediate, dated at the analysis it is (the init reads it whatever
    the start lead, as MPAS reads config_sfc_prefix)."""
    spec = row["surface_input"]
    vtable = resolve_surface_input_vtable(row, vtable_root)
    work = out_dir / "surface-input"
    work.mkdir(parents=True, exist_ok=True)
    met = work / f"SFC:{analysis.when.strftime('%Y-%m-%d_%H')}"
    argv = [str(writer), "--vtable", str(vtable), "--date", analysis.wps_date,
            "--map-source", spec["map_source"], "--out", str(met), *inputs]
    completed = subprocess.run(argv, capture_output=True, text=True)
    (work / "met_intermediate.stdout.json").write_text(completed.stdout, encoding="utf-8")
    (work / "met_intermediate.stderr.txt").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        _refuse(f"met_intermediate refused {row['id']}'s surface input (rc {completed.returncode}): "
                f"{completed.stderr.strip()[-2000:]}")
    return {"argv": argv, "met": str(met), "vtable_sha256": _sha256_file(vtable), "basis": spec["basis"],
            "writer_sha256": _sha256_file(writer), "met_sha256": _sha256_file(met),
            "met_bytes": met.stat().st_size}


def surface_input_init_flags(decoded: dict[str, Any] | None) -> list[str]:
    """``--sfc-met`` for a decoded surface input, checked against the SHA-256 its decode recorded."""
    if not decoded:
        return []
    met = Path(decoded["met"])
    if not met.is_file() or _sha256_file(met) != decoded["met_sha256"]:
        _refuse(f"surface input {met} is missing or differs from the SHA-256 its decode recorded")
    return ["--sfc-met", str(met)]


def _decode_mapped(row: dict[str, Any], inputs: list[str], cycle: Cycle,
                   out_dir: Path, writer: Path, coverage: str = "global") -> dict[str, Any]:
    """Compose a declared mapping and export WPS, with all arrays kept in Rust."""
    import woof
    from woof.mapped_authoring import author_input_manifest
    from woof.mapped_engine_bridge import run_engine
    from woof.ingest.preparation_workers import worker_environment

    spec = row["decode"]
    mapping = Path(woof.__file__).with_name("authorities") / spec["mapping"]
    work = out_dir / "mapped"
    work.mkdir(exist_ok=True)
    packaged_mapping_sha256 = _sha256_file(mapping)
    if spec.get("mapping_fields"):
        metadata = json.loads(mapping.read_text(encoding="utf-8"))
        metadata["fields"].update(spec["mapping_fields"])
        mapping = work / "mapping.json"
        mapping.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    composition = work / "composition.json"
    composition.write_text(json.dumps(spec["composition"], indent=2) + "\n", encoding="utf-8")
    supplements = {}
    provenance = {}
    in_band = work / "in-band-provenance.json"
    if spec.get("in_band_supplements"):
        in_band.write_text(json.dumps({"schema": "gpuwm-hex.in-band-inputs/v1",
            "inputs": [{"path": name, "sha256": _sha256_file(Path(name))} for name in inputs],
            "mapping_sha256": _sha256_file(mapping)}, indent=2) + "\n", encoding="utf-8")
        for data_role, provenance_role in spec["in_band_supplements"].items():
            supplements[data_role] = inputs
            provenance[provenance_role] = in_band
    manifest = author_input_manifest(work / "inputs.json", mapping_path=mapping,
        composition_path=composition, primary_files=inputs,
        supplement_files=supplements, provenance_files=provenance)
    composed = run_engine("compose", mapping=mapping, files=inputs, composition=composition,
        supplements=supplements, provenance=provenance,
        input_manifest=manifest["manifest"]["path"],
        input_manifest_sha256=manifest["manifest"]["sha256"], output=work / "composed",
        engine=writer, threads=spec["workers"], lead_batch=True)
    met = out_dir / met_name("MET", cycle.when.strftime('%Y-%m-%d_%H'))
    pending = work / "intermediate.part"
    pending.unlink(missing_ok=True)
    contract = Path(woof.__file__).with_name("authorities") / "wps-intermediate-fields.v1.json"
    argv = [str(writer), "wps", "--frameset", str(work / "composed"),
            "--composition", str(composition), "--contract", str(contract),
            "--valid-time", cycle.when.strftime("%Y-%m-%dT%H:%M:%S"), "--out", str(pending),
            *(["--coverage", "regional"] if coverage == "regional" else [])]
    completed = subprocess.run(argv, capture_output=True, text=True,
                               env=worker_environment(spec["workers"]))
    (out_dir / "mapped-wps.stdout.json").write_text(completed.stdout, encoding="utf-8")
    (out_dir / "mapped-wps.stderr.txt").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode:
        _refuse(f"mapped WPS export refused {row['id']}: {completed.stderr.strip()[-2000:]}")
    native = json.loads(completed.stdout.splitlines()[-1])
    for key in ("nfglevels", "nfgsoillevels"):
        if native[key] != row["first_guess"][key]:
            _refuse(f"{row['id']}: WPS {key}={native[key]} disagrees with row {row['first_guess'][key]}")
    name_source(pending, row["decode"].get("file_label"))
    pending.replace(met)
    return {"argv": argv, "met": str(met), "mapping_sha256": _sha256_file(mapping),
            "packaged_mapping_sha256": packaged_mapping_sha256,
            "composition_sha256": _sha256_file(composition), "workers": spec["workers"],
            "compose": composed["receipt"], "native": native,
            "writer_sha256": _sha256_file(writer), "met_sha256": _sha256_file(met),
            "met_bytes": met.stat().st_size}


def init_argv(table: dict[str, Any], row: dict[str, Any], *, met: Path, grid: Path, static: Path,
              vertical_spec: Path, out: Path, cycle: Cycle) -> list[str]:
    switches = table["run_switches"]
    first_guess = row["first_guess"]
    vertical = ["--vertical-spec", str(vertical_spec)] if vertical_spec is not None else []
    return [
        "init", "--met", str(met), "--grid", str(grid), "--static", str(static),
        *vertical, "--out", str(out), "--start-time", cycle.start_time,
        "--nfglevels", str(first_guess["nfglevels"]),
        "--nfgsoillevels", str(first_guess["nfgsoillevels"]),
        "--use-spechumd", first_guess["use_spechumd"],
        "--extrap-airtemp", switches["extrap_airtemp"],
        "--theta-adv-order", str(switches["theta_adv_order"]),
        "--coef-3rd-order", repr(float(switches["coef_3rd_order"])),
        "--virtual-factor", switches["virtual_factor"],
        "--deep-soil-moisture", switches["deep_soil_moisture"],
        "--landuse-table", switches["landuse_table"],
        "--frac-seaice", switches["frac_seaice"],
        "--tsk-seaice-threshold", repr(float(switches["tsk_seaice_threshold"])),
        "--oned-underflow", switches["oned_underflow"],
    ]


def producer_geog_flags(arguments: Any) -> list[str]:
    """``--geog`` for the init when the run's suite initializes through its own producer, else nothing.

    THE BREAKAGE THIS PREVENTS (96 -> 3 km zoom globe + hrrrv5 from IFS, 2026-10-31): init-source took no
    geography, so ``mesh-plan --global-mesh --run --forecast-arg=--physics-suite=hrrrv5`` refused at its init
    ("mesh.static.nc lacks landusef, soilf, lai12m, which --physics-suite hrrrv5 reads ... Pass --grid and --geog"):
    the RRFS producer builds the fork's own static from the geography, and nothing handed it one.  A geography
    given for a suite with no producer would be accepted and never read, so it is refused by name.
    """
    geog = getattr(arguments, "geog", None)
    if geog is None:
        return []
    from .physics_default import init_producer
    suite = getattr(arguments, "physics_suite", None)
    if not suite or not init_producer(suite):
        _refuse(f"--geog {geog} is read only by a suite whose init has its own producer (hrrrv5, rrfs_*); "
                f"{'--physics-suite ' + suite if suite else 'this init'} builds no static of its own, so the "
                "geography would be accepted and never read")
    return ["--geog", str(Path(geog).expanduser().absolute())]


def prepare_producer_geog(arguments: Any) -> Path | None:
    """For a suite whose init has its own producer (hrrrv5, rrfs_*): the geography its static reads, staged BEFORE the
    source is fetched. Returns the root handed to the init (also set as ``arguments.geog``), or None when none is read.

    With no --geog the root is the one a stock install's mesh static reads (woof's fetch-geog ladder); the datasets
    the fork static adds and that root lacks are fetched from their pinned public source into it
    (cold_start_rrfs.stage_missing_static_geog). THE BREAKAGE THIS PREVENTS (render-anywhere item 2, hex 0.6.2):
    every hrrrv5 init-source on a stock install fetched GFS for about 1.5 minutes and then stopped for want of
    modis_landuse_20class_15s; with no --geog it stopped for want of a geography it never looked for.
    """
    suite = getattr(arguments, "physics_suite", None)
    grid = getattr(arguments, "grid", None)
    if not suite or grid is None:
        return None
    from .mpasphys.rrfs.cold_start_rrfs import (RrfsInitError, default_static_geog, producer_for_suite,
                                                refuse_missing_static_geog, stage_missing_static_geog,
                                                static_missing_fields)
    try:
        found = producer_for_suite(suite, pin_set=getattr(arguments, "physics_pin_set", None))
    except Exception:
        return None
    if found is None:
        return None
    static = getattr(arguments, "static", None)
    if static is not None and Path(static).expanduser().is_file() and not static_missing_fields(
            Path(static).expanduser(), found[1]):
        return None   # the given static already carries the fork's fields; no geography is read
    geog = getattr(arguments, "geog", None)
    root = Path(geog).expanduser().absolute() if geog is not None else default_static_geog()
    if root is None:
        _refuse(f"--physics-suite {suite} builds its own static from a WPS geography, and none was found: pass "
                "--geog ROOT, or stage one with `woof fetch-geog --datasets mesh` (the init then fetches the "
                "datasets the suite adds)")
    deep = getattr(arguments, "deep_soil_temperature", None)
    try:
        stage_missing_static_geog(found[1], root, deep)
        refuse_missing_static_geog(found[1], root, deep)
    except RrfsInitError as error:
        _refuse(str(error))
    arguments.geog = root
    return root


def run_init(argv: list[str]) -> int:
    from .cli import main as cli_main  # noqa: PLC0415 - the init door, unchanged

    return int(cli_main(argv))


def order_and_case(*, init: Path, order_map: Path, hex_order: Path, case_template: Path,
                   case_out: Path, row: dict[str, Any], cycle: Cycle, member: int | None) -> dict[str, Any]:
    ordered = init.with_name("ordered.init.nc")
    log = init.with_name("order.log")
    with log.open("w") as handle:
        for argv in ([str(hex_order), "--apply", str(order_map), str(init), str(ordered)],
                     [str(hex_order), "--record-donor", str(order_map), str(ordered)]):
            rc = subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                _refuse(f"{' '.join(argv)} failed (rc {rc}); see {log}")
    case = json.loads(case_template.read_text(encoding="utf-8"))
    if case.get("start") not in (None, cycle.start_time):
        _refuse(f"case template {case_template} starts {case.get('start')}, not {cycle.start_time}; the "
                "forecast would run a clock its init does not carry")
    case["init"] = str(ordered)
    label = row["display_name"] + (f", member {member}" if member is not None else "")
    case["init_source"] = f"{label}; {cycle.start_time}; table row {row['id']}"
    case_out.write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
    return {"ordered_init": str(ordered), "case": str(case_out)}


def _decoded_receipt(out_dir: Path, receipt: dict[str, Any]) -> dict[str, Any]:
    """The ``--stop-after decode`` receipt in OUT_DIR that ``--from-decoded`` builds the init from.

    Refused unless it was decoded for this very request (row, member, cycle, lead and table bytes) and its WPS
    intermediate still has the SHA-256 it recorded: an init bound to another request's meteorology is the
    breakage."""
    path = out_dir / "init-source-receipt.json"
    if not path.is_file():
        _refuse(f"--from-decoded: {path} does not exist; run this command with --stop-after decode into the "
                "same --out-dir first")
    prior = json.loads(path.read_text(encoding="utf-8"))
    for key in ("schema", "source", "member", "source_cycle", "lead_hours", "valid_time"):
        if prior.get(key) != receipt.get(key):
            _refuse(f"--from-decoded: {path} was decoded for {key}={prior.get(key)!r}, not {receipt.get(key)!r}")
    if (prior.get("table") or {}).get("sha256") != receipt["table"]["sha256"]:
        _refuse(f"--from-decoded: {path} was decoded from another init-source table")
    if prior.get("failed") or "decode" not in prior or "init" in prior:
        _refuse(f"--from-decoded: {path} is not the receipt of a completed --stop-after decode")
    if prior.get("remap_window"):
        # A boundary hour's window holds no meteorology outside it: an init on the whole mesh would read fill there.
        _refuse(f"--from-decoded: {path} was decoded for the window {prior['remap_window']}, not the whole grid")
    met = Path(prior["decode"]["met"])
    if not met.is_file() or _sha256_file(met) != prior["decode"]["met_sha256"]:
        _refuse(f"--from-decoded: {met} is missing or differs from the SHA-256 its decode recorded")
    return prior


# ---------------------------------------------------------------------------
# door
# ---------------------------------------------------------------------------
def add_init_source_parser(commands: Any) -> None:
    parser = commands.add_parser(
        "init-source",
        help="build a hex init from any source row of the init-source table",
        description=("Acquire, decode and initialise from one row of data/init-sources.v1.json. "
                     "Every source travels the same path; the row supplies its products, Vtable, "
                     "map-source label and first-guess declarations."),
    )
    parser.add_argument("--source", help="source id or alias (see --list)")
    parser.add_argument("--coverage", choices=COVERAGES, default="global",
                        help="the coverage the caller's mesh needs (default global); the regional door passes "
                             "limited_area for a limited-area row on the table road (ICON-EU, ICON-D2), which a "
                             "global mesh refuses")
    parser.add_argument("--physics-profile", help="profile initialization row, including verified monthly aerosols")
    parser.add_argument("--physics-suite", help="suite initialization row")
    parser.add_argument("--physics", action="append", default=None, metavar="KEY=VALUE",
                        help="a single scheme choice over a WOOF-ArWen-route suite, repeatable; passed to the init")
    parser.add_argument("--soil-remap", choices=("auto", "on", "off"), default="auto",
                        help="table-selected cold soil conversion: auto (default) applies it where its contract "
                             "holds and otherwise keeps the source's own soil, naming why; on refuses instead; off "
                             "retains legacy raw soil")
    parser.add_argument("--accept-licence", action="append", default=[], metavar="LICENCE",
                        help="research-only opt-in naming each exact model code/weight licence")
    parser.add_argument("--cycle", help="YYYY-MM-DDTHH, or latest: the newest cycle the source has posted")
    from .global_cycle import add_cycle_arguments
    add_cycle_arguments(parser)
    parser.add_argument("--lead-hours", type=int, default=0, help="forecast lead from source cycle; init clock is cycle + lead")
    parser.add_argument("--member", type=int, default=None,
                        help="ensemble member (ensemble rows only); for a named blend, the inside row's member "
                             "(refs-gfs, refs-gefs: REFS m001..m005 as 1..5)")
    parser.add_argument("--outside-member", type=int, default=None, metavar="N",
                        help="for a named blend whose outside row is an ensemble (hrrr-gefs, refs-gefs): that row's "
                             "member (GEFS 0..30); experimental")
    parser.add_argument("--start-condensate", choices=("auto", "source", "companion"), default=None,
                        help="for a named blend over REFS (refs-gfs, refs-gefs): auto (default) gives the REFS member, "
                             "whose files carry none, the deterministic RRFS's cloud and precipitation; source leaves "
                             "it dry, as published; companion is auto, refused when they cannot be used")
    parser.add_argument("--earth2-input", type=Path, default=None, metavar="DIR",
                        help="for a generated row (earth2-*, e.g. earth2-weathernext2): a sealed forecast folder "
                             "(the earth2-run.json of `woof fetch --source earth2-<model>`, any members and length) "
                             "whose frames this start reads in place, verified by SHA-256 and the installed model "
                             "row, with no inference; refused, with what it holds, when it does not hold this start")
    parser.add_argument("--source-cache", type=Path, default=None, metavar="DIR",
                        help="for a named blend over REFS: a fetch cache for companion objects shared between "
                             "members of one cycle and lead")
    parser.add_argument("--out-dir", type=Path, help="directory for products, intermediate, init and receipt")
    parser.add_argument("--grid", type=Path)
    parser.add_argument("--static", type=Path)
    parser.add_argument("--vertical-spec", type=Path)
    parser.add_argument("--geog", type=Path, default=None,
                        help="WPS geography root for a suite whose init has its own producer (hrrrv5, rrfs_*): "
                             "that suite builds its own static from it when --static lacks the fields it reads")
    parser.add_argument("--staged", type=Path, action="append", default=[],
                        help="directory already holding product files by their table filename")
    parser.add_argument("--writer", type=Path, default=None, help="met_intermediate executable")
    parser.add_argument("--remapper", type=Path, default=None,
                        help="gdt101_remap executable (rows whose source grid is unstructured)")
    parser.add_argument("--table", type=Path, default=None, help="alternative table (tests)")
    parser.add_argument("--jobs", type=int, default=None,
                        help="parallel range requests per product (default: the product's declared streams, "
                             f"else {DEFAULT_STREAMS}; open-data hosts throttle bursts with 503 Slow Down)")
    parser.add_argument("--objects-at-once", type=int, default=None, metavar="N",
                        help=f"objects fetched at once when each comes on one stream (DWD's ICON); default "
                             f"{SINGLE_STREAM_OBJECTS_AT_ONCE}, at most {OBJECTS_AT_ONCE_MAX}")
    parser.add_argument("--remap-window", type=parse_remap_window, default=None, metavar="S,W,N,E",
                        help="for a row remapped from an unstructured grid (ICON): remap and decode only the target "
                             "points covering this window, in degrees (a region's boundary hour); for a row whose "
                             "engine fetch takes an area (ERA5): fetch and decode this window; default the row's "
                             "whole grid")
    parser.add_argument("--stop-after", choices=("acquire", "decode", "init"), default=None)
    parser.add_argument("--from-decoded", action="store_true",
                        help="build the init from the products and WPS intermediate an earlier --stop-after decode "
                             "of this same request wrote into --out-dir (the zoom-globe door decodes beside its "
                             "mesh and static)")
    parser.add_argument("--order-map", type=Path, default=None)
    parser.add_argument("--hex-order", type=Path, default=None)
    parser.add_argument("--case-template", type=Path, default=None)
    parser.add_argument("--keep-unordered", action="store_true",
                        help="keep init.nc after ordering (default: removed; its digest stays in the provenance)")
    parser.add_argument("--list", action="store_true", help="print the table's rows and exit")
    parser.add_argument("--blend-fallback", choices=("refuse", "outside"), default="refuse")
    parser.add_argument("--boundary-cycle", metavar="YYYY-MM-DDTHH",
                        help="for a named blend: outside source cycle, with its lead counted to the start")
    parser.add_argument("--blend-core", type=_blend_core, metavar="LAT,LON,KM")
    parser.add_argument("--outside-init", type=Path, default=None, metavar="INIT.nc",
                        help="for a named blend on a limited-area mesh (conus3km): the whole mesh's init, already "
                             "built with its boundaries by the regional or deck producer, used as the outside half "
                             "instead of running the outside row; the inside half is cut from its vertical grid")
    parser.set_defaults(handler=run_init_source_command)


def _blend_core(text):
    try:
        lat, lon, radius = map(float, text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not LAT,LON,KM") from None
    return (lat, lon), radius


def cold_soil_products(products, policy):
    """Select the native donor by role, including resumed decode receipts (none when it was not staged)."""
    donors = [p for p in products if policy and p['role'] == policy['product_role']]
    if policy and len(donors) > 1:
        _refuse("cold soil policy names more than one co-located donor product")
    return donors


def acquire_with_cold_soil(plans, policy, dest, cycle, *, staged=(), jobs=None, mode="auto", objects=None):
    """acquire() for PLANS, the cold-soil donor last and on its own: (products, why the donor is absent or None).

    The donor is an addition to the source's own soil, not the source. THE BREAKAGE THIS PREVENTS: a cycle whose
    archive lacks the donor (gfs.tHHz.sfcanl.nc) failed the whole init; it now starts from the source's own soil, as
    every init did before the cold-soil remap. ``mode`` "on" (--soil-remap on) keeps the refusal.
    """
    donor_plans = [p for p in plans if policy and p.role == policy["product_role"]]
    products = acquire([p for p in plans if p not in donor_plans], dest, cycle, staged=staged, jobs=jobs,
                       objects=objects)
    if not donor_plans:
        return products, None
    try:
        return products + acquire(donor_plans, dest, cycle, staged=staged, jobs=jobs, objects=objects), None
    except InitSourceRefusal as error:
        if mode == "on":
            _refuse(f"--soil-remap on: the cold soil donor could not be acquired: {error}")
        return products, f"the cold soil donor could not be acquired: {error}"


def cold_soil_init_flags(products, policy, mode="auto"):
    """Bind the unchanged categorical remap to its acquired, hashed native donor.

    No usable donor (not staged: a forecast-hour start, a donor the archive lacks; or its bytes are gone or differ
    from the acquisition receipt) leaves the donor's remap out of this init, with the reason on stderr, instead of
    refusing it; ``mode`` "on" refuses. The init door is not told ``--soil-remap off``: that word is the caller's, and it
    also stops the move onto RUC's soils, which needs no donor.
    """
    donors = cold_soil_products(products, policy)
    if not policy:
        return []
    why = None
    if not donors:
        why = "no cold soil donor was staged for this init"
    elif not Path(donors[0]["file"]).is_file() or _sha256_file(Path(donors[0]["file"])) != donors[0]["sha256"]:
        why = "the cold soil donor is missing or differs from the acquisition receipt"
    if why:
        if mode == "on":
            _refuse(f"--soil-remap on: {why}")
        print(f"init-source: cold soil remap off: {why}", file=sys.stderr)
        return []
    return ["--soil-contract", policy["contract"], "--soil-donor", str(Path(donors[0]["file"]))]


def _soil_remap_off(arguments: Any, reason: str) -> str:
    """The remap cannot serve this init: it starts from the source's own interpolated soil, as every init did before
    the cold-soil remap.  The door gets no donor and says so itself.  Refusing instead stopped every GFS hex run
    started from a later forecast hour and every GFS limited-area region at its first boundary hour (WOOF woof hex
    0.4.10 bake, 2026-10-30).  --soil-remap on is the opt-in that refuses.  Returns the reason."""
    if getattr(arguments, "soil_remap", "auto") == "on":
        _refuse(f"--soil-remap on: the cold soil remap does not apply: {reason}")
    print(f"init-source: cold soil remap off: {reason}", file=sys.stderr)
    arguments.soil_remap, arguments.soil_donor_absent = "off", True
    return reason


def check_init_options(arguments: Any, table: Mapping[str, Any], *, building: bool, vertical: bool = True) -> None:
    """Every refusal of the init stage that the options alone decide, made before anything is fetched.

    ``building``: this command goes on to the init, so the files it reads must be named and there (a command that stops
    after the decode runs beside the mesh that is still being made).  ``vertical``: the init constructs its vertical
    grid from --vertical-spec (a blend over a given outside init takes that init's).

    THE BREAKAGE THIS PREVENTS (an hrrr-gfs start with convection_permitting, 19 Dec 2026): a start ordered with no
    --vertical-spec fetched and decoded GFS and HRRR and then stopped at "--vertical-spec is required to build the
    init"; ordered again with it, and with a --geog that suite does not read, it fetched everything once more and
    stopped at that."""
    from .errors import MpasPortError
    from .init_physics import init_selection
    from .physics_default import init_producer

    suite = getattr(arguments, "physics_suite", None)
    producer = bool(suite and init_producer(suite))
    producer_geog_flags(arguments)
    try:
        init_selection(suite, None, profile=getattr(arguments, "physics_profile", None),
                       pin_set=getattr(arguments, "physics_pin_set", None),
                       overrides=getattr(arguments, "physics", None))
    except MpasPortError:
        raise
    except (RuntimeError, ValueError) as error:
        _refuse(str(error))
    # A suite with its own producer (hrrrv5, rrfs_*) builds its vertical grid from its producer row and never reads a
    # vertical spec; asking for one made every hrrrv5 init-source (and the hrrr-gfs blend's outside half on conus3km)
    # refuse for a file it would not open.  Such a suite also builds its own static from the grid and the geography when
    # no static is given (render-anywhere item 6: ``--grid --geog`` with no --static was refused, after the fetch).
    spec = getattr(arguments, "vertical_spec", None)
    if building:
        for flag in ("grid",) if producer else ("grid", "static", *(("vertical_spec",) if vertical else ())):
            if getattr(arguments, flag, None) is None:
                _refuse(f"--{flag.replace('_', '-')} is required to build the init")
        for flag in ("grid", "static"):
            given = getattr(arguments, flag, None)
            if given is not None and not Path(given).expanduser().is_file():
                _refuse(f"--{flag} {given} is not a file")
        if getattr(arguments, "case_template", None) is not None:
            for flag in ("order_map", "hex_order"):
                if getattr(arguments, flag, None) is None:
                    _refuse(f"--{flag.replace('_', '-')} is required with --case-template")
            for flag in ("case_template", "order_map", "hex_order"):
                if not Path(getattr(arguments, flag)).expanduser().is_file():
                    _refuse(f"--{flag.replace('_', '-')} {getattr(arguments, flag)} is not a file")
    if spec is not None and not producer:
        from .init_door import _validate_spec_switch_agreement
        from .vertical_spec import missing_spec_words, resolve_spec_path

        resolved = resolve_spec_path(spec)
        if resolved.is_file():
            switches = table["run_switches"]
            _validate_spec_switch_agreement(argparse.Namespace(
                vertical_spec=resolved, theta_adv_order=switches["theta_adv_order"],
                coef_3rd_order=float(switches["coef_3rd_order"])))
        elif building:
            _refuse(missing_spec_words(spec))


def check_before_fetch(arguments: argparse.Namespace, table: dict[str, Any], row: dict[str, Any]) -> SimpleNamespace:
    """Everything one source row's command can refuse without moving a byte, and what it resolved on the way: the
    cycle, lead and options admitted, this install's tools found, the soil remap settled, the products planned."""
    accepted = getattr(arguments, "accept_licence", ())
    source_cycle = Cycle.parse(arguments.cycle)
    admit_cycle(row, source_cycle)
    admit_column_top(row, source_cycle, getattr(arguments, "physics_suite", None))
    lead = getattr(arguments, "lead_hours", 0)
    cycle = Cycle(source_cycle.when + timedelta(hours=lead))
    if getattr(arguments, "boundary_cycle", None):
        _refuse("--boundary-cycle applies to a named blend source")
    # Words only a blend reads: dropped here, the receipt would name an outside member or a wet start that this
    # single row never built.
    if getattr(arguments, "outside_member", None) is not None:
        _refuse(f"--outside-member applies to a named blend source; {row['id']} is one row (its member is --member)")
    if getattr(arguments, "start_condensate", None) == "companion":
        _refuse(f"--start-condensate {arguments.start_condensate} applies to a named blend over REFS (refs-gfs, "
                f"refs-gefs); {row['id']} has no companion that carries cloud and precipitation")
    # Everything the later stages need from this install is resolved BEFORE
    # the download: a missing writer, remapper or Vtable found after the
    # acquire stage costs the user the whole transfer and then refuses.  So is
    # every refusal of the init stage that the options alone decide.
    stop = arguments.stop_after
    if getattr(arguments, "remap_window", None) is not None and (stop != "decode" or not windows(row)):
        # A window decodes a boundary hour around a region: no init is built from it, and a row with neither a remap
        # to cut nor a fetch area to ask decodes the whole grid while the receipt would name a window.
        _refuse(f"--remap-window applies to --stop-after decode of a row remapped from an unstructured grid or whose "
                f"engine fetch takes an area; {row['id']} with --stop-after {stop} is not one")
    generation = row.get("generation")
    if generation:
        generation_preflight(row, accepted)
    if stop != "acquire" and not generation and "mapping" in row["decode"]:
        writer = _resolve_mapped_writer(row["decode"], arguments.writer)
    else:
        writer = resolve_writer(arguments.writer) if stop != "acquire" and not generation else None
    remapper = (resolve_remapper(arguments.remapper)
                if row.get("remap") and stop != "acquire" else None)
    if stop != "acquire" and not generation:
        resolve_vtable(row)
        resolve_surface_input_vtable(row)
    if not generation and getattr(arguments, "earth2_input", None) is not None:
        _refuse(f"--earth2-input names a generated forecast; {row['id']} is a published source (use --staged)")
    if generation and getattr(arguments, "staged", None):
        _refuse("generated initialization owns inference provenance; --staged is for downloaded products")
    check_init_options(arguments, table, building=stop not in ("acquire", "decode"))
    declared_soil_policy = row.get("cold_soil")
    soil_off_reason = None

    def soil_remap_off(reason: str) -> None:
        nonlocal soil_off_reason
        soil_off_reason = _soil_remap_off(arguments, reason)

    if declared_soil_policy and getattr(arguments, "soil_remap", "auto") != "off":
        from .cycle.soil_wetness import first_cycle_mismatch, source_contract
        if declared_soil_policy.get("analysis_only") and lead != 0:
            soil_remap_off(f"the {row['id']} donor is analysis-only and this init is at f{lead:03d}")
        else:
            early = first_cycle_mismatch(source_contract((), declared_soil_policy["contract"]), source_cycle.when)
            if early:
                soil_remap_off(early)
    soil_policy = declared_soil_policy if getattr(arguments, "soil_remap", "auto") != "off" else None
    plans = (plan_products(row, source_cycle, arguments.member, lead, window=getattr(arguments, "remap_window", None))
             if not generation else [])
    if declared_soil_policy and soil_policy is None:
        plans = [p for p in plans if p.role != declared_soil_policy["product_role"]]
    return SimpleNamespace(source_cycle=source_cycle, lead=lead, cycle=cycle, stop=stop, generation=generation,
                           writer=writer, remapper=remapper, plans=plans, declared_soil_policy=declared_soil_policy,
                           soil_policy=soil_policy, soil_off_reason=soil_off_reason)


def run_init_source_command(arguments: argparse.Namespace) -> int:
    table = load_table(arguments.table)
    if arguments.list:
        for row in table["sources"]:
            state = row.get("status", "runnable")
            print(f"{row['id']:10s} {state:9s} {row['display_name']}")
        return 0
    for flag in ("source", "cycle", "out_dir"):
        if getattr(arguments, flag) is None:
            _refuse(f"--{flag.replace('_', '-')} is required")
    started = time.time()
    accepted = getattr(arguments, "accept_licence", ())
    row = resolve_source(table, arguments.source, accepted, coverage=getattr(arguments, "coverage", "global"))
    row = ruc_soil_row(table, row, suite=getattr(arguments, "physics_suite", None), picks=getattr(arguments, "physics", None),
                       profile=getattr(arguments, "physics_profile", None))
    if str(arguments.cycle).lower() == "latest":
        from .global_cycle import CycleDriverError, resolve_cycle_argument
        try:
            resolve_cycle_argument(arguments, row=row, lead_hours=int(arguments.lead_hours or 0),
                                   say=lambda text: print(f"init-source: {text}", file=sys.stderr, flush=True))
        except CycleDriverError as error:
            _refuse(str(error))
    if row.get("blend"):
        from .blend_start import run_blend
        return run_blend(arguments, table, row)
    ready = check_before_fetch(arguments, table, row)
    source_cycle, lead, cycle, generation = ready.source_cycle, ready.lead, ready.cycle, ready.generation
    writer, remapper, plans = ready.writer, ready.remapper, ready.plans
    soil_policy, soil_off_reason = ready.soil_policy, ready.soil_off_reason
    if ready.stop != "acquire":
        prepare_producer_geog(arguments)
    out_dir = arguments.out_dir.expanduser().absolute()
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = getattr(arguments, "physics_suite", None)

    def soil_remap_off(reason: str) -> None:
        nonlocal soil_off_reason
        soil_off_reason = _soil_remap_off(arguments, reason)

    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "table": {"path": table["_path"], "sha256": table["_sha256"]},
        "source": row["id"], "member": arguments.member, "cycle": source_cycle.start_time,
        "source_cycle": source_cycle.start_time, "lead_hours": lead, "valid_time": cycle.start_time,
        "row": row, "run_switches": table["run_switches"],
        "table_extensions": table.get("_extensions", []),
        "remap_window": list(arguments.remap_window) if getattr(arguments, "remap_window", None) else None,
    }
    if row.get("attribution"):
        # Licence attribution the source requires (ERA5: Licence to Use Copernicus Products).
        receipt["attribution"] = row["attribution"]
    stages: dict[str, float] = {}

    def write_receipt() -> None:
        if soil_off_reason:
            receipt["cold_soil_remap_off"] = soil_off_reason
        receipt["stage_seconds"] = stages
        receipt["seconds"] = round(time.time() - started, 3)
        # Written whole or not at all (temporary file, then rename): a full disk once left a 0-byte receipt
        # beside a finished-looking init.nc (fit16-rows s2s2, 2026-11-07), which every reader then refused.
        final = out_dir / "init-source-receipt.json"
        partial = final.with_name(final.name + ".part")
        partial.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        partial.replace(final)

    def first_guess_gate(checked_row: dict[str, Any], stage: str) -> None:
        # ENGINE-GAPS 10a: the decoded first guess is read before the init, and a file the init cannot start from is
        # refused in one line naming the field or the level (check_first_guess), not 90 s later inside the producer.
        if generation or "mapping" in checked_row["decode"]:
            return
        try:
            receipt["first_guess_check"] = {"stage": stage, **check_first_guess(
                checked_row, Path(receipt["decode"]["met"]), suite=suite, grid=getattr(arguments, "grid", None))}
        except InitSourceRefusal as error:
            receipt["failed"] = str(error)
            write_receipt()
            raise

    prior = _decoded_receipt(out_dir, receipt) if getattr(arguments, "from_decoded", False) else None
    if prior is not None:
        # THE BREAKAGE THIS PREVENTS (U-H6, a recorded run, 2026-10-26): the zoom-globe door
        # fetched and decoded its source (13.4 s) only after the mesh and static, although neither stage needs
        # the mesh. The door now runs this command with --stop-after decode beside them, then again with
        # --from-decoded once the static is written: the products and the WPS intermediate are taken from that
        # first receipt (verified by SHA-256 above), never fetched or decoded twice.
        for key in ("products", "generation", "source_member", "remap", "decode", "surface_input",
                    "effective_first_guess"):
            if key in prior:
                receipt[key] = prior[key]
        if soil_policy and not any(p["role"] == soil_policy["product_role"] for p in receipt.get("products", ())):
            # The decode this init resumes kept no donor (its acquisition failed, and that run said why).
            soil_remap_off(prior.get("cold_soil_remap_off") or "the decode this init resumes holds no cold soil donor")
            soil_policy = None
        if "effective_first_guess" in prior:
            row = {**row, "first_guess": prior["effective_first_guess"]}
        if getattr(arguments, "grid", None) is not None:
            first_guess_gate(row, "init")
        stages.update({f"{name}_beside_mesh": seconds for name, seconds in (prior.get("stage_seconds") or {}).items()})
        receipt["decoded_beside_mesh"] = {"created_utc": prior.get("created_utc"),
                                          "seconds": prior.get("seconds"),
                                          "stage_seconds": prior.get("stage_seconds")}
    else:
        t0 = time.time()
        if generation:
            try:
                root = getattr(arguments, "earth2_input", None)
                receipt["generation"] = generate(row, source_cycle, lead, arguments.member,
                                                 out_dir / "generation", accepted, arguments.jobs,
                                                 **({"earth2_input": root} if root is not None else {}))
            except Exception as error:
                stages["acquire"] = round(time.time() - t0, 3)
                receipt["failed"] = f"{type(error).__name__}: {error}"
                write_receipt()
                raise
            receipt["products"] = receipt["generation"]["runner"]["files"]
            receipt["source_member"] = generated_member(receipt["generation"])
        else:
            receipt["products"], missing = acquire_with_cold_soil(
                plans, soil_policy, out_dir / "products", cycle,
                staged=[p.expanduser().absolute() for p in arguments.staged], jobs=arguments.jobs,
                mode=getattr(arguments, "soil_remap", "auto"), objects=getattr(arguments, "objects_at_once", None))
            if missing:
                soil_remap_off(missing)
                soil_policy = None
        stages["acquire"] = round(time.time() - t0, 3)
        if arguments.stop_after == "acquire":
            write_receipt()
            return 0
        donors = cold_soil_products(receipt["products"], soil_policy)
        companions = surface_input_products(receipt["products"], row)
        inputs = [product["file"] for product in receipt["products"]
                  if product not in donors and product not in companions] if not generation else []
        if row.get("remap"):
            t0 = time.time()
            receipt["remap"] = remap(row, receipt["products"], source_cycle, out_dir, remapper,
                                     window=getattr(arguments, "remap_window", None))
            inputs = receipt["remap"].pop("outputs")
            stages["remap"] = round(time.time() - t0, 3)
        t0 = time.time()
        if generation:
            workers = arguments.jobs or int(os.environ.get("RAYON_NUM_THREADS", DEFAULT_GENERATION_WORKERS))
            try:
                receipt["decode"] = decode_generated(row, receipt["generation"], cycle, out_dir, workers, accepted)
            except Exception as error:
                stages["decode"] = round(time.time() - t0, 3)
                receipt["failed"] = f"{type(error).__name__}: {error}"
                write_receipt()
                raise
            # These counts come from the actual Rust export, including its surface
            # slab. A nominal pressure-level count can silently drop the top level.
            export = receipt["decode"]["export"]
            row = {**row, "first_guess": {**row["first_guess"],
                                         "nfglevels": export["nfglevels"],
                                         "nfgsoillevels": export["nfgsoillevels"]}}
            receipt["effective_first_guess"] = row["first_guess"]
            # A generated row's declared upper-air donor, as for a published row; its cycle is the model's own issue
            # time, so a live start never asks for a donor cycle later than the forecast it reads.  THE BREAKAGE
            # THIS PREVENTS: a generated ladder that stops at 50 hPa (WeatherNext 2) could not start hrrrv5, the
            # zoom globe's suite (the producer's case 7 refuses to extrapolate above the first-guess top).
            upper = upper_air(row, Path(receipt["decode"]["met"]), cycle,
                              Cycle(datetime.fromisoformat(receipt["generation"]["hex_binding"]["inference_cycle"])),
                              out_dir) if row.get("upper_air_donor") else None
            if upper is not None:
                receipt["decode"]["upper_air"] = upper
                receipt["decode"]["met_sha256"] = _sha256_file(Path(receipt["decode"]["met"]))
                receipt["decode"]["met_bytes"] = Path(receipt["decode"]["met"]).stat().st_size
                row = {**row, "first_guess": {**row["first_guess"], "nfglevels": int(row["first_guess"]["nfglevels"])
                                              + int(upper["appended_levels"])}}
                receipt["effective_first_guess"] = row["first_guess"]
        else:
            pmin = met_pmin_for_vertical_spec(getattr(arguments, "vertical_spec", None))
            fetched_window = fetch_window_applies(row, getattr(arguments, "remap_window", None))
            receipt["decode"] = decode(row, inputs, cycle, out_dir, writer,
                                       **({} if pmin is None else {"pmin_pa": pmin}),
                                       **({"coverage": "regional"} if fetched_window else {}))
            heights = heights_from_geopotential(row, Path(receipt["decode"]["met"]))
            if heights is not None:
                receipt["decode"]["heights_from_geopotential"] = heights
                receipt["decode"]["met_sha256"] = _sha256_file(Path(receipt["decode"]["met"]))
            from .snow_depth import add_stored_density
            density = add_stored_density(row, Path(receipt["decode"]["met"]), cycle.when, out_dir)
            if density is not None:
                receipt["decode"]["snow_density"] = density
                receipt["decode"]["met_sha256"] = _sha256_file(Path(receipt["decode"]["met"]))
                receipt["decode"]["met_bytes"] = Path(receipt["decode"]["met"]).stat().st_size
            from .seen_snow import keep_seen_snow
            seen = keep_seen_snow(row, Path(receipt["decode"]["met"]), cycle.when)
            if seen is not None:
                receipt["decode"]["snow_map"] = seen
                receipt["decode"]["met_sha256"] = _sha256_file(Path(receipt["decode"]["met"]))
            if pmin is not None:
                # Every isobaric level the writer kept, plus the surface: the init reads them all.
                written = json.loads((out_dir / "met_intermediate.stdout.json").read_text(encoding="utf-8"))
                levels = max(int(item["levels"]) for item in written["fields"]) + 1
                receipt["decode"]["pmin_pa"] = pmin
                if levels > int(row["first_guess"]["nfglevels"]):
                    row = {**row, "first_guess": {**row["first_guess"], "nfglevels": levels}}
                    receipt["effective_first_guess"] = row["first_guess"]
            upper = upper_air(row, Path(receipt["decode"]["met"]), cycle, source_cycle, out_dir)
            if upper is not None:
                # The donor's levels sit above the source's top in the file; the init reads them all.
                receipt["decode"]["upper_air"] = upper
                receipt["decode"]["met_sha256"] = _sha256_file(Path(receipt["decode"]["met"]))
                receipt["decode"]["met_bytes"] = Path(receipt["decode"]["met"]).stat().st_size
                row = {**row, "first_guess": {**row["first_guess"], "nfglevels": int(row["first_guess"]["nfglevels"])
                                              + int(upper["appended_levels"])}}
                receipt["effective_first_guess"] = row["first_guess"]
            if companions:
                receipt["surface_input"] = decode_surface_input(
                    row, [product["file"] for product in companions], source_cycle, out_dir, writer)
            if "mapping" not in row["decode"]:
                read = humidity_from_decode(row, Path(receipt["decode"]["met"]))
                if read is not row:
                    row = read
                    receipt["effective_first_guess"] = row["first_guess"]
                    receipt["decode"]["humidity"] = "specific humidity: the decode wrote q and no r on the pressure levels"
            stages["decode"] = round(time.time() - t0, 3)
            first_guess_gate(row, "decode")
        if row.get("remap"):
            # The regular-grid copies are an intermediate step; their digests are
            # not needed once the WPS intermediate (hashed above) exists.
            shutil.rmtree(out_dir / "remap" / "out", ignore_errors=True)
        stages["decode"] = round(time.time() - t0, 3)
        if arguments.stop_after == "decode":
            write_receipt()
            return 0
    from .physics_default import init_producer
    init = out_dir / "init.nc"
    argv = init_argv(table, row, met=Path(receipt["decode"]["met"]), grid=arguments.grid,
                     static=arguments.static or arguments.grid, vertical_spec=arguments.vertical_spec, out=init,
                     cycle=cycle)
    if suite and init_producer(suite):
        # The producer runs its row's recipe; the door's v8.4.2 switches would only be named back as unused (item 42).
        from .mpasphys.rrfs.cold_start_rrfs import without_recipe_switches
        argv = without_recipe_switches(argv)
    argv += producer_geog_flags(arguments)
    for name in ("physics_suite", "physics_profile"):
        if getattr(arguments, name, None):
            argv += ["--" + name.replace("_", "-"), getattr(arguments, name)]
    for override in getattr(arguments, "physics", None) or ():
        argv += ["--physics", str(override)]
    # "off" is passed on only when the caller said it: a start without the donor still moves its water to RUC's soils.
    argv += ["--soil-remap", "auto" if getattr(arguments, "soil_donor_absent", False)
             else getattr(arguments, "soil_remap", "auto")]
    argv += cold_soil_init_flags(receipt["products"], soil_policy, getattr(arguments, "soil_remap", "auto"))
    argv += surface_input_init_flags(receipt.get("surface_input"))
    receipt["init_argv"] = argv
    t0 = time.time()
    rc = run_init(argv)
    stages["init"] = round(time.time() - t0, 3)
    if rc != 0:
        write_receipt()
        return rc
    receipt["init"] = {"path": str(init), "provenance": str(init.with_name(init.name + ".provenance.json"))}
    if arguments.stop_after != "init" and arguments.case_template is not None:
        t0 = time.time()
        receipt["case"] = order_and_case(init=init, order_map=arguments.order_map,
                                         hex_order=arguments.hex_order,
                                         case_template=arguments.case_template,
                                         case_out=out_dir / "case.json", row=row, cycle=cycle,
                                         member=arguments.member)
        stages["order"] = round(time.time() - t0, 3)
        if not arguments.keep_unordered:
            # 6.2 GB per 30 km init: the ordered copy is what a forecast reads,
            # and the init provenance receipt keeps the unordered file's digest.
            receipt["init"]["unordered_removed_bytes"] = init.stat().st_size
            init.unlink()
    write_receipt()
    print(json.dumps({"source": row["id"], "member": arguments.member, "init": str(init),
                      "case": receipt.get("case", {}).get("case"), "seconds": receipt["seconds"]}, indent=2))
    return 0

"""Ensemble maps and the MRMS scoring manifest from any hex ensemble (experimental, opt-in).

``woof hex products --ensemble RUN`` (and the regional door's ``ensemble-products`` stage after ``--members``)
reads ``RUN/ensemble.json`` -- the regional door's ``gpuwm-hex.regional-ensemble/v1`` or the global door's
``gpuwm-hex.global-ensemble/v1`` -- and draws the ensemble's aggregate maps through the engine's own ensemble
product path, with no new diagnostic or reduction code here:

1. every member's history frames go through ``rw_mpas_convert`` onto ONE lattice (the members share one mesh, so
   one window gives one lattice; a member on another lattice is refused before anything is drawn);
2. each converted frame is handed, member by member and hour by hour, to the engine's
   ``HeadlineDiagnosticCollector`` -- the ordinary writer callback WOOF-ArWen ensembles use -- which diagnoses the
   headline fields on the GPU (10 m wind, rain since the start and the 1/3/6 h windows, 2 m dewpoint and humidity,
   composite reflectivity, gust and updraft helicity where the frame carries them; with ``--ensemble-gust`` the
   gust is made from the frame's columns) and spools them through
   ``NativeDiagnosticSpool``;
3. a complete hour is reduced on the GPU and drawn by the Rust ensemble renderer (``rw_ensbatch``): mean, spread,
   min, max, exceedance probability over ``batch_products.DEFAULT_THRESHOLDS``, paintball, spaghetti, postage
   stamps and the probability-matched mean (refl, rain_total), plus any product slug the installed renderer
   advertises from :data:`OPTIONAL_RENDER_PRODUCTS` (neighbourhood probability and localized PMM when the engine
   ships them);
4. ``RUN/ensemble-products/d01/ensemble-manifest.json`` (``gpuwm-ensemble-output.v2``) is written by the spool
   itself, and the converted member frames it lists (``member_files``) stay beside it, so
   ``woof ensemble-products RUN/ensemble-products --out OUT`` scores the ensemble against MRMS unchanged.

A member the ensemble record lists as missing is named in this stage's receipt and left out of the roster: the maps
say how many members they are made of (``Init REFS 2026-12-07 00Z x14``), and an hour a running member lacks is
retired as incomplete by the spool, never published as a partial-roster probability.  Nothing here runs unless
``--ensemble`` is given; ``products`` without it is unchanged.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import datetime as _dt
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from . import moving_ensemble
from .products_door import ProductDoorError
from .start_credit import for_maps, joined, on_source

#: The two ensemble records this stage reads.
REGIONAL_SCHEMA = "gpuwm-hex.regional-ensemble/v1"
GLOBAL_SCHEMA = "gpuwm-hex.global-ensemble/v1"
#: The zoom-globe ensemble's record (``mesh-plan --global-mesh --members``, global_ensemble.ZoomEnsemble): region-door
#: member rows (``key``, ``outcome``) and ``missing``; its maps are drawn once per view (--ensemble-window).
ZOOM_SCHEMA = "gpuwm-hex.zoom-ensemble/v1"
#: This stage's own receipt, beside the spool's manifest.
RECEIPT_SCHEMA = "gpuwm-hex.ensemble-products/v1"
RECEIPT_NAME = "ensemble-products.json"
#: Everything this stage (and the engine spool under it) writes in its output folder.
OWN_OUTPUTS = {"d01", "maps", "members", ".convert-scratch", ".ensemble-diagnostics", "ensemble", "soundings",
               "ensemble-history-ledger.json", RECEIPT_NAME}
#: The forecast domain of a hex ensemble: one mesh, one domain (the manifest's ``<domain>`` folder).
DOMAIN = "d01"
#: The source line an ensemble map holds (the worker's ENPROD slot): ``Init REFS 2026-12-07 00Z x14`` is 28.
LABEL_SLOT = 33
#: What every complete hour draws.  The engine's own default list, in its order.
RENDER_PRODUCTS = ("mean", "spread", "min", "max", "prob", "paintball", "postage", "pmm", "spaghetti")
#: Product slugs drawn when the installed ensemble renderer advertises them in its ``--ensemble-products-abi``
#: line (a table of products, not code paths): neighbourhood ensemble probability, localized PMM, and the
#: percentiles across members (10th, 25th, median, 75th, 90th of precipitation, 10 m wind and gust).
OPTIONAL_RENDER_PRODUCTS = {"nmep": "nmep", "lpmm": "lpmm", "percentile": "percentile"}
#: Optional rows drawn only when the door is asked (``--ensemble-percentiles``; experimental, off by default).
#: WHAT BREAKAGE THIS PREVENTS: a new capability on by default; with the row unconditional, every hex ensemble
#: drawn with a renderer that has percentiles would draw 30 more maps an hour and change its manifest.
ASKED_RENDER_PRODUCTS = frozenset({"percentile"})
#: The rows the engine types precipitation and adds up snow, sleet and rain from (``woof.ensemble.precip_type``): the
#: frozen counters, the ground, and the height of the column the sleet test and the Kuchera ratio read.
#: THE BREAKAGE THIS PREVENTS: they were left out of :data:`FRAME_FIELDS`, so a winter storm on a hex ensemble had
#: chances of rain, wind and temperature and none of snow, sleet or type, though every converted frame holds the snow
#: counter and the engine's collector draws them.
WINTER_FRAME_FIELDS = ("SNOWNC", "GRAUPELNC", "TSK", "SNOWH", "SNOWFALLAC", "HGT", "PH", "PHB")
#: Converted-frame variables the engine's headline collector reads (``HeadlineDiagnosticCollector._submit`` and
#: ``woof.ensemble.visibility.diagnose``).  Only these are read from a frame; an absent one makes its field
#: unavailable in the manifest, never invented.
FRAME_FIELDS = ("U10", "V10", "T2", "Q2", "PSFC", "RAINNC", "RAINC", "RAINSH", "REFD_MAX", "REFC", "REFL_10CM",
                "GUST", "WIND_GUST", "UP_HELI_MAX", "UP_HELI_MAX01", "UP_HELI_MAX02", "UP_HELI_MAX03",
                "P", "PB", "T", "QVAPOR", "QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP", *WINTER_FRAME_FIELDS,
                # what the engine makes each member's gust, CAPE, helicity, shear, tornado parameter, sea-level pressure,
                # 500 hPa height and hail from. THE BREAKAGE THIS PREVENTS: they were not handed over, so a hex ensemble
                # had none of these maps, each listed unavailable, with every one of the rows in its frames.
                "U", "V", "UST", "HFX", "QFX", "LH", "HAILCAST_DIAM_MAX")
#: The rows the engine's opt-in member gust (``HeadlineDiagnosticCollector(gust=True)``, ``woof.ensemble.gust``) reads
#: beside the :data:`FRAME_FIELDS` (its heights are :data:`WINTER_FRAME_FIELDS` too): the single-run
#: ``10m_wind_gusts`` formula on the same converted frame (the surface field set carries U and V restaggered, PH zero,
#: PHB g * zgrid, HGT, the surface fluxes and the converter's friction velocity UST; T, QVAPOR, T2, Q2 and PSFC are read
#: already). PBLH is what gpuwm 3.0.16 to 3.0.19 read, only when a gust map is asked for.
GUST_FRAME_FIELDS = ("U", "V", "PH", "PHB", "HGT", "UST", "HFX", "QFX", "LH", "PBLH")
#: The default rows the gust reads too: a percentile pass that draws gust does not leave them out.
GUST_DEFAULT_FIELDS = ("T", "QVAPOR", "T2", "Q2", "PSFC", "U10", "V10")
#: The 2-D planes a kept member frame holds (``woof.ensemble.family_products._read_history`` reads the
#: reflectivity, helicity and rain ones; the rest are the other headline inputs).
MEMBER_FRAME_FIELDS = ("REFD_MAX", "REFC", "RAINNC", "RAINC", "RAINSH", "UP_HELI_MAX", "UP_HELI_MAX01",
                       "UP_HELI_MAX02", "UP_HELI_MAX03", "T2", "Q2", "PSFC", "U10", "V10")
#: The converter field set: ``surface`` carries the 2-D headline fields and the columns the maps need, its rain, snow and
#: graupel (visibility, precipitation type) from the converter of 0.8 (:func:`frame_field_set`).
FIELD_SET = "surface"
TIME_FORMAT = "%Y-%m-%d_%H:%M:%S"
#: Where the members' frames come from (``--ensemble-frames``): ``export`` (the default) reads the frames the global
#: door's own export step already converted for each member (``members/<run_id>/export``) on the lattice asked for,
#: converting only the frames no export holds (:func:`member_export_frames`); ``convert`` converts every member's
#: history again.
#: ``export-only`` is ``export`` that converts nothing: a member frame no export holds stops the stage before any
#: conversion (the site's percentile pass, whose cost and told time rest on the export route; a refusal there is the
#: pass skipped, never the old conversion cost behind the run's maps).
FRAME_SOURCES = ("export", "convert", "export-only")
#: The export a frame is taken from must be the converter call this stage makes itself (FIELD_SET, cdf5) with the
#: export's remap, on one grid.
EXPORT_REMAP = "product"
EXPORT_FORMAT = "netcdf4"
#: The words a receipt may have for it: before 0.7.15 an export's receipt said cdf5 of the same compressed file.
EXPORT_FORMAT_WORDS = (EXPORT_FORMAT, "cdf5")


class EnsembleProductsError(ProductDoorError):
    """A plan refusal of ``products --ensemble``: one sentence naming the thing and the remedy."""

    def __init__(self, sentence: str):
        super().__init__(f"products: {sentence}")


# --------------------------------------------------------------------------------------- the renderer pair


def renderer_pairs() -> tuple[set[tuple[str, str]], set[str], set[str]]:
    """The (rw_ensbatch, rw_wrfbatch) sha256 pairs this wheel pins as one build (``data/engine-bridges.json``
    ``source_prebuilts``: rw_wrfbatch's provenance names the rw_ensbatch built beside it), and the two sets of known
    hashes."""
    from importlib import resources

    pins = json.loads(resources.files("woof.hex").joinpath("data/engine-bridges.json").read_text(encoding="utf-8"))
    files = ((pins.get("source_prebuilts") or {}).get("files") or {})
    wrf = files.get("rw_wrfbatch") or {}
    ens_of_wrf = ((wrf.get("provenance") or {}).get("ensemble_renderer") or {}).get("sha256")
    pairs = {(ens_of_wrf, wrf["sha256"])} if ens_of_wrf and wrf.get("sha256") else set()
    ens = {(files.get("rw_ensbatch") or {}).get("sha256")} - {None}
    return pairs, ens | {e for e, _ in pairs}, {w for _, w in pairs}


def renderer_record(ensbatch: Path) -> dict:
    """``ensbatch_exe``/``renderer_exe`` and their sha256 for the receipt: rw_ensbatch, and the rw_wrfbatch it launches
    beside itself (``current_exe().with_file_name``), which draws the postage stamps. The member products' render
    manifests named their renderer, and ensemble-products.json named neither binary (REFS door, 8 Dec 2026)."""

    ensbatch = Path(ensbatch).resolve()
    sibling = ensbatch.with_name("rw_wrfbatch.exe" if ensbatch.suffix == ".exe" else "rw_wrfbatch")
    return {"ensbatch_exe": str(ensbatch), "ensbatch_exe_sha256": _sha256(ensbatch),
            "renderer_exe": str(sibling) if sibling.is_file() else None,
            "renderer_exe_sha256": _sha256(sibling) if sibling.is_file() else None}


def require_one_renderer_build(ensbatch: Path) -> None:
    """Refuse an rw_ensbatch whose sibling rw_wrfbatch is not from the same build, in one line, before any map.

    rw_ensbatch launches the rw_wrfbatch beside it (``current_exe().with_file_name``) for the postage stamps and
    other panels; nothing in either binary checks that the other is its own build. THE BREAKAGE THIS PREVENTS (7 Dec
    2026): an rw_ensbatch built from a newer engine beside the 0.7.5 rw_wrfbatch left every postage
    stamp black and empty and cut the titles, with exit 0. A pair is judged only when one of the two is a binary this
    wheel pins; two builds from a source tree (tools/build_s2s_diagnostics.sh builds both at once) pass."""
    ensbatch = Path(ensbatch)
    sibling = ensbatch.with_name("rw_wrfbatch.exe" if ensbatch.suffix == ".exe" else "rw_wrfbatch")
    if not sibling.is_file():
        return
    pairs, known_ens, known_wrf = renderer_pairs()
    ens_sha, wrf_sha = _sha256(ensbatch), _sha256(sibling)
    if (ens_sha in known_ens or wrf_sha in known_wrf) and (ens_sha, wrf_sha) not in pairs:
        raise EnsembleProductsError(
            f"{ensbatch} (sha256 {ens_sha[:12]}) and the rw_wrfbatch beside it (sha256 {wrf_sha[:12]}) are not one "
            "build, so the postage stamps would come out empty; reinstall the woof hex wheel, or build both with "
            "tools/build_s2s_diagnostics.sh from one source tree")


# --------------------------------------------------------------------------------------------- the ensemble record


def _member_rows(record: dict) -> tuple[list[dict], list[dict]]:
    """(members that ran, members the record lists as missing), each in record order.

    Regional rows carry ``outcome`` (``ran``/``missing``); global rows carry a ``missing`` block whose stage is
    ``init`` or ``forecast`` when the member has no forecast (a failed products, export or score pass of a member
    leaves its forecast in the ensemble, as the global door says)."""

    ran, missing = [], []
    for row in record.get("members") or ():
        if not isinstance(row, dict):
            raise EnsembleProductsError("ensemble.json lists a member that is not a record; rerun the ensemble door")
        lost = row.get("missing")
        if row.get("outcome") == "missing" or (isinstance(lost, dict) and lost.get("stage") in ("init", "forecast")):
            missing.append(row)
        elif row.get("forecast"):
            ran.append(row)
        else:
            missing.append({**row, "missing": {"stage": "forecast", "reason": "ensemble.json names no forecast folder"}})
    return ran, missing


def member_key(row: dict) -> str:
    """The member's name in folders and receipts: the regional key (``m003``, ``m003-l06``, ``rrfs``) or the global
    run id (``mem001``)."""

    key = row.get("key") or row.get("run_id")
    if not key:
        raise EnsembleProductsError("an ensemble.json member has neither key nor run_id; rerun the ensemble door")
    return str(key)


def missing_reason(row: dict, record: dict) -> dict:
    """``{key, stage, reason}`` of a member left out: the record's ``missing`` list (regional), else the member's
    own ``missing`` block (global)."""

    key = member_key(row)
    for entry in record.get("missing") or ():
        if isinstance(entry, dict) and (entry.get("key") or entry.get("run_id")) == key:
            return {"key": key, "stage": entry.get("stage"), "reason": entry.get("reason")}
    own = row.get("missing") if isinstance(row.get("missing"), dict) else {}
    return {"key": key, "stage": own.get("stage", "forecast"), "reason": own.get("reason", "outcome missing")}


def member_family(row: dict, record: dict) -> str:
    """The source family the engine's family products split by: ``provenance['parent_family']`` first, then top-level
    ``parent_family``, the member's start row (``rrfs-ens``, ``rrfs``, ``hrrr``), else the ensemble's source row."""

    provenance = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
    family = (provenance.get("parent_family") or row.get("parent_family") or row.get("row")
              or provenance.get("source") or record.get("source") or record.get("row") or "hex")
    return "".join(c if c.isalnum() or c in "_.-" else "-" for c in str(family)) or "hex"


def member_stamp_label(key: str, row: dict, record: dict) -> str:
    """``m001 12Z``: the member's key and the cycle it started from, the title of its postage stamps.

    The renderer draws a stamp's title from the member's label and its subtitle from the member's family and the valid
    time, so a stamp said ``m001`` and ``rrfs-ens | valid ...`` and never when the member started; in a lagged
    ensemble the members of one page start from different cycles. The cycle is the member's ``source_cycle``
    (``2026-12-08T12``), else the ensemble's start; a cycle on another day than the ensemble's start names its day
    (``m003-l06 07/18Z``). Lead hours past that cycle are added (``+6h``) when the key does not already carry its lag."""

    cycle = str(row.get("source_cycle") or "")
    start = str(record.get("start_time") or "")
    try:
        when = _dt.datetime.strptime(cycle[:13], "%Y-%m-%dT%H") if cycle else None
    except ValueError:
        when = None
    if when is None:
        try:
            when = _dt.datetime.strptime(start[:19].replace("T", "_"), TIME_FORMAT)
        except ValueError:
            return key
    hour = f"{when.hour:02d}Z"
    if start[:10] and when.strftime("%Y-%m-%d") != start[:10]:
        hour = f"{when.day:02d}/{hour}"
    lead = row.get("lead_hours")
    if isinstance(lead, (int, float)) and lead and not re.search(r"-l\d+$", key):
        hour += f"+{lead:g}h"
    return f"{key} {hour}"


def build_member_metadata(rows: list[dict], inputs: list[dict], record: dict) -> list[dict]:
    """Assemble engine ``member_metadata`` rows, preserving ``provenance`` (and any ``perturbation`` block) whole."""

    families: dict[str, int] = {}
    for row in rows:
        family = member_family(row, record)
        families[family] = families.get(family, 0) + 1
    metadata = []
    for index, (row, item) in enumerate(zip(rows, inputs)):
        family = member_family(row, record)
        raw_provenance = row.get("provenance") if isinstance(row.get("provenance"), dict) else None
        provenance = raw_provenance or {}
        entry = {
            "member_id": index,
            "key": item["key"],
            # the postage stamp's title (the engine takes ``label`` before ``key``): the member and its start cycle
            "label": member_stamp_label(item["key"], row, record),
            "family": family,
            # family products weigh each family by its share of the members, so "combined" is the
            # equal-member ensemble these maps draw
            "family_weight": families[family] / len(rows),
            "row": row.get("row") or provenance.get("source") or record.get("source"),
            "member_tag": row.get("member_tag"),
            "member": row.get("member"),
            "source_cycle": row.get("source_cycle") or provenance.get("source_cycle"),
            "lead_hours": row.get("lead_hours", provenance.get("lead_hours")),
            "lag_hours": row.get("lag_hours"),
        }
        if raw_provenance:
            entry["provenance"] = copy.deepcopy(raw_provenance)
        perturbation = row.get("perturbation") if isinstance(row.get("perturbation"), dict) else provenance.get("perturbation")
        if isinstance(perturbation, dict) and perturbation:
            entry["perturbation"] = copy.deepcopy(perturbation)
        metadata.append(entry)
    return metadata


def read_ensemble(run: Path) -> tuple[dict, list[dict], list[dict]]:
    path = Path(run) / "ensemble.json" if Path(run).is_dir() else Path(run)
    if Path(run).is_dir() and not path.is_file() and (Path(run) / moving_ensemble.RECEIPT).is_file():
        path = Path(run) / moving_ensemble.RECEIPT
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise EnsembleProductsError(f"{path} does not exist; give the ensemble's run folder (the door's --work-dir), "
                                    "which holds ensemble.json") from None
    except (OSError, ValueError) as error:
        raise EnsembleProductsError(f"{path} is unreadable ({error}); rerun the ensemble door's last stage") from None
    schema = record.get("schema") if isinstance(record, dict) else None
    if schema == moving_ensemble.SCHEMA:
        record = moving_ensemble.record(record, path.parent)
    elif schema not in (REGIONAL_SCHEMA, GLOBAL_SCHEMA, ZOOM_SCHEMA):
        raise EnsembleProductsError(f"{path} is schema {schema!r}, not {REGIONAL_SCHEMA}, {GLOBAL_SCHEMA} or "
                                    f"{ZOOM_SCHEMA}; give the run folder of woof hex regional --members, "
                                    "woof hex global --members or woof hex mesh-plan --global-mesh --members, or the "
                                    "--out folder of woof hex moving-ensemble")
    ran, missing = _member_rows(record)
    if not ran:
        named = ", ".join(member_key(row) for row in missing[:6]) or "none listed"
        raise EnsembleProductsError(f"{path} has no member with a forecast (missing: {named}); "
                                    "run the ensemble's forecast stage first")
    return record, ran, missing


# ------------------------------------------------------------------------------------------------- one member's run


#: Engine field -> the model's word of it, for the rotation maps: the largest value since the model last started it again.
ROTATION_WORDS = {"uh": "updraft_helicity_max", "uh01": "updraft_helicity_max_01", "uh02": "updraft_helicity_max_02",
                  "uh03": "updraft_helicity_max_03"}


def window_times(forecast: Path, frames: dict) -> dict:
    """{engine field: the times the model started its largest rotation again at}: at its diagnostics files for a word
    they carry (PhysicsStreams.window_owner), else at each history frame (uh_layers). A field in neither, or a folder
    whose files name no time, has no row: its maps name no time.

    THE BREAKAGE THIS PREVENTS (science check, 23 Dec 2026): a map of "2-5 km updraft helicity" was the largest value of
    15 minutes, an hour or three by how often the run wrote its files, and no map said which."""

    from woof.netcdf_bridge import open_dataset

    def stamp(name):
        found = re.search(r"(\d{4}-\d\d-\d\d)_(\d\d)[.:](\d\d)[.:](\d\d)", name)
        return found and _dt.datetime.strptime(f"{found[1]}_{found[2]}:{found[3]}:{found[4]}", TIME_FORMAT)

    times: dict = {}
    # The diagnostics files last: a word both files carry is started again at those.
    for paths in (sorted(Path(path) for path in frames.values()), sorted(Path(forecast).glob("diag.*.nc"))):
        try:
            with open_dataset(paths[-1]) as dataset:
                names = set(dataset.variables)
        except Exception:  # noqa: BLE001 - a title without its time; the maps' own reader says what is wrong with a file
            continue
        closed = [at for at in (stamp(path.name) for path in paths) if at is not None]
        times.update({field: closed for field, word in ROTATION_WORDS.items() if word in names})
    return times


def member_inputs(row: dict) -> dict:
    """The forecast folder, its frames, mesh, init and start, read as the products door reads one run."""

    from . import products_door as door
    from .run_vertical import resolve_init

    key = member_key(row)
    forecast = Path(row["forecast"])
    if not forecast.is_dir():
        raise EnsembleProductsError(f"member {key}: its forecast folder {forecast} is gone; rerun its forecast stage")
    receipt = door.forecast_receipt(forecast)
    histories = door.discover_histories(forecast)
    if not histories:
        raise EnsembleProductsError(f"member {key}: {forecast} holds no history frame; rerun its forecast stage")
    mesh_text = row.get("grid") or door.receipt_text(receipt, "mesh", "grid")
    if not mesh_text or not Path(mesh_text).is_file():
        raise EnsembleProductsError(f"member {key}: the grid its forecast names ({mesh_text}) is not there; "
                                    "the converter places cells from it")
    init, _ = resolve_init(row.get("init"), door.receipt_text(receipt, "init", "path"), forecast, histories)
    if init is not None and not Path(init).is_file():
        init = None
    start = door.simulation_start(None, forecast, histories)
    frames = {}
    for path in histories:
        stamp = door.frame_stamp(path)
        if stamp:
            frames[stamp] = Path(path)
    return {"key": key, "forecast": forecast, "mesh": Path(mesh_text), "init": None if init is None else Path(init),
            "start": start, "frames": frames, "windows": window_times(forecast, frames)}


def same_lattice(asked: str, exported: str, schema: str) -> bool:
    """Whether an export made with the converter window ``exported`` holds the lattice the ensemble maps are asked for
    (``--ensemble-window``). On a uniform globe the whole-mesh windows are one lattice; any other export must name the
    asked window itself.

    THE BREAKAGE THIS PREVENTS: a zoom globe's maps of ``refined-core`` drawn from its members' whole-globe export."""
    whole = ("mesh", "global", "global-mesh")
    return asked == exported or (schema == GLOBAL_SCHEMA and asked in whole and exported in whole)


def member_export_frames(item: dict, root: Path, start: str) -> tuple[dict, dict | None]:
    """``({stamp: frame}, call)``: the frames the global door's export step converted for this member
    (``ROOT/members/<run_id>/export``, its ``export-receipt.json`` and ``export-ready.jsonl``) that are the frames
    this stage would convert itself, and the converter call that made them (``window``, ``remap``, ``nc_format``) so
    a frame no export holds is converted onto the same lattice. ``({}, None)`` when the member has no such export.

    A frame is taken only when the export is this member's (its forecast folder, mesh, init and start), it is the
    converter call this stage makes (field set FIELD_SET, cdf5, the product remap, one grid), and the history it was
    converted from is the member's frame of that time, unchanged since (size and modification time, as the export
    door itself keeps them). THE BREAKAGE THIS PREVENTS: percentile maps drawn from an export that is not of the
    member's history as it stands (another forecast, a member forecast again after its export, another field set
    or grid), beside enprod's maps of the same export."""

    folder = Path(root) / "members" / item["key"] / "export"
    try:
        receipt = json.loads((folder / "export-receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, None
    if not isinstance(receipt, dict):
        return {}, None

    def same(a, b) -> bool:
        try:
            return a is not None and b is not None and Path(a).resolve() == Path(b).resolve()
        except OSError:
            return False

    def own_start(path) -> bool:
        """The member's start, or the physics start its forecast wrote from it beside the forecast folder
        (``<forecast>.physics-init.nc``, :func:`woof.hex.multi_member` and the forecast door), which the forecast's
        receipt names and the door's export therefore converts against: the same heights (zgrid) the converter reads.

        THE COST THIS REMOVES (8 GEFS members x global-60km gfs_v17, 21 Dec 2026): every member's export named its
        physics start, the stage asked for ``members/<run_id>/init/init.nc``, so no export was taken and all 56 frames
        were converted again."""
        if path is None:
            return item["init"] is None
        forecast = Path(item["forecast"])
        return same(path, item["init"]) or same(path, forecast.with_name(forecast.name + ".physics-init.nc"))

    stack = receipt.get("stack") or []
    if (receipt.get("field_set") != FIELD_SET or receipt.get("remap") != EXPORT_REMAP
            or receipt.get("nc_format") not in EXPORT_FORMAT_WORDS or len(stack) != 1
            or not same(receipt.get("forecast"), item["forecast"]) or not same(receipt.get("mesh"), item["mesh"])
            or not own_start(receipt.get("init"))
            or str(receipt.get("simulation_start") or "")[:19] != start[:19] or not receipt.get("window")):
        return {}, None
    by_history = {}
    try:
        lines = (folder / "export-ready.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("frame") and row.get("history"):
            by_history[str(Path(row["history"]).resolve())] = row
    listed = {str(Path(row.get("frame", "")).resolve()) for row in receipt.get("frames") or () if isinstance(row, dict)}
    frames = {}
    for stamp, history in item["frames"].items():
        row = by_history.get(str(Path(history).resolve()))
        if (row is None or (row.get("field_set"), row.get("remap")) != (FIELD_SET, EXPORT_REMAP)
                or row.get("nc_format") not in EXPORT_FORMAT_WORDS):
            continue
        frame = Path(row["frame"])
        try:
            st = Path(history).stat()
            ok = (list(row.get("history_identity") or ()) == [st.st_size, st.st_mtime_ns]
                  and str(frame.resolve()) in listed and frame.stat().st_size == int(row.get("bytes") or -1)
                  and frame_time(frame) == stamp)
        except (OSError, TypeError, ValueError):
            ok = False
        if ok:
            frames[stamp] = frame
    return frames, {"window": str(receipt["window"]), "remap": EXPORT_REMAP, "nc_format": EXPORT_FORMAT}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def check_one_mesh(inputs: list[dict]) -> Path:
    """One lattice needs one mesh: the members' grids are the same file, or the same bytes."""

    first = inputs[0]["mesh"]
    digest = None
    for item in inputs[1:]:
        if item["mesh"].resolve() == first.resolve():
            continue
        digest = digest or _sha256(first)
        if _sha256(item["mesh"]) != digest:
            raise EnsembleProductsError(
                f"member {item['key']} ran on {item['mesh']}, not the mesh of member {inputs[0]['key']} ({first}); "
                "ensemble maps reduce members on one lattice, so give an ensemble built on one mesh")
    return first


def check_one_start(inputs: list[dict]) -> str:
    starts = sorted({item["start"] for item in inputs})
    if len(starts) != 1:
        raise EnsembleProductsError(
            "the members start at different times (" + ", ".join(starts[:4]) + "); an ensemble map compares members "
            "at one valid time from one start, so give members of one forecast start (lagged members start at it too)")
    return starts[0]


# ----------------------------------------------------------------------------------------------------------- words


def _row_label(source: str | None) -> str | None:
    """The short source word on a map: the init-sources row's ``label`` (``REFS``), else the model words of its
    display name (``GEFS``), else the row id in capitals."""

    if not source:
        return None
    try:
        from . import init_sources
        from .products_door import _source_short_name
        table = init_sources.load_table()
    except Exception:  # noqa: BLE001 - no table: the id is the word
        return str(source).upper()
    token = str(source).strip().lower().replace("_", "-")
    for row in table.get("sources") or ():
        names = {str(n).strip().lower().replace("_", "-") for n in (row.get("id"), *row.get("aliases", ())) if n}
        if token in names:
            return (str(row.get("label") or "").strip() or _source_short_name(str(row.get("display_name") or ""))
                    or str(row["id"]).upper())
    return str(source).upper()


def init_words(source: str | None, start: str, members: int) -> str:
    """``Init REFS 2026-12-07 00Z x14``: the line an ensemble map carries in its source slot (at most 33)."""

    when = _dt.datetime.strptime(start[:19].replace("T", "_"), TIME_FORMAT)
    hour = f"{when.hour:02d}Z" if when.minute == 0 else f"{when.hour:02d}:{when.minute:02d}Z"
    label = _row_label(source)
    words = " ".join(part for part in ("Init", label, when.strftime("%Y-%m-%d"), hour, f"x{members}") if part)
    if len(words) > LABEL_SLOT and label:
        # A long row name gives way first; the time and the member count are what the map is read for.
        words = " ".join(("Init", when.strftime("%Y-%m-%d"), hour, f"x{members}"))
    return words


# ------------------------------------------------------------------------------------------------- engine plumbing


def _engine_percentiles_asked() -> bool:
    """Whether the host asked the engine for ensemble percentiles (WOOF_ENSEMBLE_PERCENTILES=on), as the engine
    itself reads it; False with an engine that has no percentiles."""

    try:
        from woof.ensemble.production import products_percentile
    except ImportError:
        return False
    return bool(products_percentile())


def _needs_newer_gpuwm(what: str) -> str:
    """``what`` needs the woof the support file names for the percentile and gust maps, and which one is installed."""
    from .engine_pin import feature_needs, installed_version

    return (f"{what} woof {feature_needs('ensemble-percentiles')} or later, and this install has woof "
            f"{installed_version() or 'of unknown version'}; install it with pip install -U recast-woof")


def _too_few_for_percentiles(members: int) -> str | None:
    """Why an ensemble of ``members`` gets no percentile maps from the installed woof, or None when it has enough
    (``woof.ensemble.batch_products.PERCENTILE_MIN_MEMBERS``: with fewer, a 10th percentile lies between two or three
    members, and woof makes none).

    THE BREAKAGE THIS PREVENTS (hex 0.7.8 release check, 16 Dec 2026): woof left the percentiles of a four-member
    ensemble out hour by hour, while the door's receipt said they were drawn."""
    from woof.ensemble import batch_products

    least = int(getattr(batch_products, "PERCENTILE_MIN_MEMBERS", 0))
    return None if members >= least else (f"percentile maps need at least {least} members, and this ensemble has "
                                          f"{members}")


def percentiles_not_drawn(members: int) -> str | None:
    """Why an ensemble of ``members`` will have no percentile maps on this install, as far as the woof installed and
    the member count tell, so a door can say it before a member runs; None when neither stands in the way."""
    from woof.ensemble import batch_products

    if not hasattr(batch_products, "with_percentiles"):
        return _percentiles_absent()
    return _too_few_for_percentiles(members)


def _percentiles_absent(engine_has_levels: bool = False) -> str:
    """Why this install draws no percentile maps, and what to install.

    ``engine_has_levels``: the installed woof takes percentile levels, so it is the renderer that cannot draw them.
    THE BREAKAGE THIS PREVENTS (hex 0.7.8 release check, 16 Dec 2026): with a renderer that had no percentiles beside
    gpuwm 3.0.16, the sentence read "percentile maps need gpuwm 3.0.16 or later, and this install has gpuwm 3.0.16"."""

    if engine_has_levels:
        return ("the ensemble renderer in use draws no percentile maps (its --ensemble-products-abi line does not name "
                "percentile); reinstall the woof hex wheel, or leave out --renderer-exe")
    return _needs_newer_gpuwm("percentile maps need")


def _engine_percentile_levels() -> tuple:
    """The percentile levels the host asked for, as the engine reads them (WOOF_ENSEMBLE_PERCENTILES=10,50,90: those;
    on, or the door's flag alone: every level of the engine's table)."""

    from woof.ensemble import batch_products
    try:
        from woof.ensemble.production import percentile_levels
    except ImportError:
        return tuple(batch_products.PERCENTILE_LEVELS)
    return percentile_levels() or tuple(batch_products.PERCENTILE_LEVELS)


def _optional_render_products(renderer: Path, asked: tuple[str, ...] = ()) -> tuple[str, ...]:
    try:
        line = subprocess.run([str(renderer), "--ensemble-products-abi"], capture_output=True, text=True,
                              timeout=60).stdout.strip().split("\t")
    except (OSError, subprocess.SubprocessError):
        return ()
    return tuple(slug for token, slug in OPTIONAL_RENDER_PRODUCTS.items()
                 if token in line[1:] and (token not in ASKED_RENDER_PRODUCTS or token in asked))


def credited_label(label: str, inputs: list[dict]) -> tuple[str, str]:
    """The words in the maps' source slot, and the credit they end with: what the licences of the members' own starts
    ask for, each once. The renderer draws the whole line on the region and the globe canvas.

    THE BREAKAGE THIS PREVENTS (19 Dec 2026): ensemble maps from ECMWF open data or CC BY 4.0 weights named the start
    and no licence holder; only the members' own maps did."""

    credit = joined(for_maps(item["init"], list(item["frames"].values())[:1], item["forecast"]) for item in inputs)
    return on_source(label, credit), credit


@contextlib.contextmanager
def labelled_maps(label: str):
    """Ensemble maps carry ``label`` in their source slot when the engine collector takes one
    (``HeadlineDiagnosticCollector(..., source_label=...)``, which hands it to the spool's renderer call).  An
    engine without that keyword draws the renderer's own stamp (``WOOF <engine version>``); nothing in the installed
    engine is replaced at run time to change that."""

    from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector

    if "source_label" in inspect.signature(HeadlineDiagnosticCollector.__init__).parameters:
        yield {"source_label": label}
    else:
        yield {}


@contextlib.contextmanager
def _environment(values: dict[str, str]):
    prior = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, old in prior.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


class _Frame:
    """A converted member frame, offered to the engine's collector as a streamed output frame."""

    def __init__(self, fields: dict):
        self._fields = fields

    def history_fields(self):
        return self._fields


def frame_spacing(path: Path) -> float | None:
    """The lattice grid spacing in metres a converted frame declares (its ``DX`` attribute)."""

    from woof.netcdf_bridge import open_dataset

    with open_dataset(path) as dataset:
        value = getattr(dataset, "DX", None)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def neighbourhood_spacing(latitude, longitude, declared: float | None) -> tuple[float | None, str | None]:
    """``(spacing in metres, None)``, or ``(declared, why)`` when this lattice has no "within 40 km" chances and no
    localized PMM: the engine's own rule for its own grids (``woof.ensemble.pool.lattice_spacing_m`` and the two-cell
    floor of ``batch_products.default_neighbourhood_requests``), read from the lattice's coordinates.

    THE BREAKAGE THIS PREVENTS (science check, 23 Dec 2026): the frame's ``DX`` of a latitude-longitude window is its
    north-south spacing, so a zoom globe's 0.2 degree view counted a circle of 18 km east-west by 22 km north-south at
    36 N under the title "within 40 km", and a 60 km globe's held the point alone."""

    from woof.ensemble import batch_products

    try:
        from woof.ensemble.pool import lattice_spacing_m
        radius = float(batch_products.DEFAULT_NEIGHBOURHOOD_KM)
    except (ImportError, AttributeError):
        return declared, None   # an engine without the rule keeps the declared spacing
    try:
        spacing = lattice_spacing_m(latitude, longitude)
    except ValueError as error:
        return declared, str(error)
    if radius * 1000.0 < 2.0 * spacing:
        return declared, f"{radius:g} km holds fewer than two cells of this {spacing / 1000.0:.1f} km grid"
    return spacing, None


#: Fields whose member planes are another field's planes. The engine diagnoses ``temperature2_below_freezing`` as the
#: member's T2 itself (its own product is the "lt" 0 C probability), so its postage page rendered every member's 2 m
#: temperature again. THE BREAKAGE THIS PREVENTS (REFS door, 8 Dec 2026): ``ens_postage_temperature2_below_freezing``
#: was byte-identical to ``ens_postage_temperature2`` at every hour. Its mean, probability, paintball and the rest stay.
POSTAGE_DUPLICATES = ("temperature2_below_freezing",)


def product_requests(products: tuple, spacing_m: float | None) -> tuple:
    """The collector's requests: the engine's headline table (with its neighbourhood table when the renderer draws
    ``nmep``/``lpmm``, and its percentile levels when it draws ``percentile``), with no postage page for a field in
    ``POSTAGE_DUPLICATES``."""

    import dataclasses
    from woof.ensemble import batch_products

    requests = neighbourhood_requests(products, spacing_m)
    if requests is None:
        requests = batch_products.default_product_requests(batch_products.DEFAULT_THRESHOLDS)[0]
    if "percentile" in products:
        requests = batch_products.with_percentiles(requests, levels=_engine_percentile_levels())
    return tuple(dataclasses.replace(r, postage_stamp=False) if r.field in POSTAGE_DUPLICATES and r.postage_stamp
                 else r for r in requests)


#: The converter field set of the maps on a converter whose ``surface`` set leaves out rain, snow and graupel.
WHOLE_FIELD_SET = "full"
#: The rows visibility and precipitation type are read from, as such a converter's usage text does not name them.
CONDENSATE = ("QRAIN", "QSNOW", "QGRAUP")


def frame_field_set(convert_exe: Path) -> str:
    """The set the members' frames are converted with: ``surface``, or ``full`` on a converter whose ``surface`` frames
    hold no rain, snow or graupel. THE BREAKAGE THIS PREVENTS: the engine counts an absent one as zero, so the
    visibility maps of a snowstorm or a downpour showed clear air."""

    from .render_door import engine_accepts
    return FIELD_SET if engine_accepts(convert_exe, " ".join(CONDENSATE)) else WHOLE_FIELD_SET


def frames_hold_condensate(exported: dict[str, dict]) -> bool:
    """Whether the frames the door exported hold rain, snow and graupel: the first of each member's is opened."""

    from woof.netcdf_bridge import open_dataset

    firsts = [frames[min(frames)] for frames in exported.values() if frames]
    for path in firsts:
        with open_dataset(path) as dataset:
            if not set(CONDENSATE) <= set(dataset.variables):
                return False
    return bool(firsts)


def percentile_only_requests(requests: tuple) -> tuple:
    """The requests that carry percentile levels, alone (``--ensemble-percentiles-only``): the other fields are
    neither reduced nor drawn."""

    return tuple(r for r in requests if getattr(r, "percentiles", ()))


def neighbourhood_requests(products: tuple, spacing_m: float | None):
    """The engine's product requests with its neighbourhood table attached (NMEP radii, localized PMM), when the
    renderer draws ``nmep``/``lpmm`` and the engine has the table; ``None`` keeps the collector's own requests."""

    if not {"nmep", "lpmm"} & set(products):
        return None
    from woof.ensemble import batch_products

    attach = getattr(batch_products, "with_neighbourhood_products", None)
    if attach is None:
        return None
    if spacing_m is None:
        raise EnsembleProductsError("the converted frames declare no grid spacing (DX), which neighbourhood "
                                    "probabilities need; reinstall the woof hex wheel")
    requests = batch_products.default_product_requests(batch_products.DEFAULT_THRESHOLDS)[0]
    # The 24 and 48 h rain has its chance within 40 km too, as the engine's own ensembles draw it.
    long_rain = {field: {"nmep_km": (batch_products.DEFAULT_NEIGHBOURHOOD_KM,)}
                 for field in getattr(batch_products, "LONG_RAIN_WINDOWS", ())}
    if long_rain:
        return tuple(attach(requests, grid_spacing_m=spacing_m,
                            table={**long_rain, **batch_products.DEFAULT_NEIGHBOURHOODS}))
    return tuple(attach(requests, grid_spacing_m=spacing_m))


#: The 3-D rows of a converted frame the engine collector reads only for products a percentile pass never asks:
#: visibility (the cloud and humidity columns; T and QVAPOR are read when its gust is drawn), ice accretion and
#: precipitation type (the rain, snow and height columns), the severe-weather fields (the wind columns), hail and
#: composite reflectivity from REFL_10CM (the surface frame carries REFD_MAX). ``--ensemble-percentiles-only`` does not
#: read them (those of :data:`GUST_FRAME_FIELDS` only for its gust); every other pass does.
PERCENTILE_UNUSED_FIELDS = ("P", "PB", "T", "QVAPOR", "QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP", "REFL_10CM",
                            "U", "V", "UST", "HFX", "QFX", "LH", "HAILCAST_DIAM_MAX", *WINTER_FRAME_FIELDS)


#: What reading a frame holds at its highest, in sizes of the rows it hands over (binary32), the reader program included:
#: measured 24 Dec 2026 on a whole globe at 0.25 degree and 55 levels, 8.5 GB for 2.86 GB of rows and 7.1 for 2.41.
READ_FRAME_SIZES = 3.0


def frames_ahead(rows_bytes: int, read_jobs: int, available: int | None = None) -> int:
    """How many frames of ``rows_bytes`` are read before the card needs them: up to two for each of ``read_jobs``, as
    many as half of the free memory holds, and always one.

    THE BREAKAGE THIS PREVENTS (24 Dec 2026): the number did not look at a frame's size. The whole-globe view of a
    three-member zoom ensemble read its six frames at once, 37 GB on a computer of 31 GB, and the step was ended; a
    longer run asked for sixteen at once."""

    from . import first_look

    most = 2 * read_jobs
    if available is None:
        available = first_look.available_memory_bytes()
    if available is None:
        return min(2, most)     # a system that does not say: one read, one waiting
    return max(1, min(most, int(available / 2 / max(1.0, READ_FRAME_SIZES * rows_bytes))))


def read_frame(path: Path, extra: tuple = (), skip: tuple = ()):
    """(fields, latitude, longitude) of one converted frame, read by the engine's Rust NetCDF reader: the
    :data:`FRAME_FIELDS` and the ``extra`` rows (:data:`GUST_FRAME_FIELDS` with ``--ensemble-gust``), without the rows
    in ``skip``, every row decoded in one run of the reader (``Dataset.prefetch``;
    an engine without it reads them one by one, the same values).

    THE COST ONE RUN REMOVES (31 GEFS members x global-60km, the site's percentile pass, 14 Dec 2026): one
    ``rw_netcdf`` run per row, 23 a surface frame with ten 3-D columns, was 2.2 s a member frame, 97% of the pass once
    the frames came from the door's export. Until 0.7.15 the ensemble maps read every frame that way."""

    import numpy as np
    from woof.netcdf_bridge import open_dataset

    with open_dataset(path) as dataset:
        names = dataset.variables
        wanted = [name for name in dict.fromkeys(("XLAT", "XLONG") + FRAME_FIELDS + tuple(extra))
                  if name in names and name not in skip]
        if "REFL_10CM" in wanted and ("REFC" in wanted or "REFD_MAX" in wanted):
            # The echo of an ensemble map is the model's own column maximum. THE BREAKAGE THIS PREVENTS: the engine takes
            # a volume first, and this one's levels were each blended between cells before the maximum was taken: a 3 km
            # Florida hour (20 Aug 2026 18:30Z) lost 16 % of its 40 dBZ area and 25 % of its 50 dBZ area.
            wanted.remove("REFL_10CM")
        if hasattr(dataset, "prefetch"):
            dataset.prefetch(wanted)
        # Each variable is let go as its row is made. THE BREAKAGE THIS PREVENTS (24 Dec 2026): a woof dataset and its
        # variables hold each other, so an hour's decoded 64-bit values (5.7 GB of a whole globe) stayed until Python's
        # cycle collector ran: six member hours read one at a time still took 30 GB.
        latitude = np.asarray(names.pop("XLAT")[:], np.float32)
        longitude = np.asarray(names.pop("XLONG")[:], np.float32)
        if latitude.ndim == 3:
            latitude, longitude = latitude[0], longitude[0]
        fields = {}
        for name in wanted:
            if name not in ("XLAT", "XLONG"):
                values = np.asarray(names.pop(name)[:], np.float32)
                if values.ndim >= 3 and values.shape[0] == 1:
                    values = values[0]
                fields[name] = np.ascontiguousarray(values)
    if "REFC" in fields:
        # REFC is refl10cm_max and, where a cumulus scheme runs, that scheme's rain as echo: what the single run's map
        # draws. The engine's collector knows the plane as REFD_MAX.
        fields["REFD_MAX"] = fields["REFC"]
    return fields, latitude, longitude


_FRAME_TIME = re.compile(r"(\d{4}-\d\d-\d\d)[_T](\d\d)[_:.](\d\d)[_:.](\d\d)")


def frame_time(path: Path) -> str | None:
    """``wrfout_d01_2026-12-07_01_00_00`` -> ``2026-12-07_01:00:00``."""

    match = _FRAME_TIME.search(Path(path).name)
    return None if match is None else f"{match[1]}_{match[2]}:{match[3]}:{match[4]}"


def write_member_frame(path: Path, fields: dict, latitude, longitude, valid: str) -> Path:
    """The member's 2-D frame on the ensemble lattice, kept beside the manifest (its ``member_files``).

    ``woof ensemble-products`` reads a retained member file as a history: composite reflectivity, updraft
    helicity and rain counters on (Time, south_north, west_east), with XLAT/XLONG.  Only those planes and the
    other 2-D headline inputs are kept (a few MB an hour), not the converted 3-D frame (44 MB an hour at 3 km
    r220), which is removed once read."""

    from woof.io.classic_product import ClassicProduct

    pending = path.with_name(path.name + ".pending")
    with ClassicProduct(pending) as writer:
        writer.createDimension("Time", 1)
        writer.createDimension("south_north", latitude.shape[0])
        writer.createDimension("west_east", latitude.shape[1])
        writer.setncattr("valid_time", valid)
        writer.setncattr("member_frame", "2-D planes of a converted hex member frame on the ensemble lattice")
        dims = ("Time", "south_north", "west_east")
        writer.createVariable("XLAT", "float32", dims)[:] = latitude[None]
        writer.createVariable("XLONG", "float32", dims)[:] = longitude[None]
        for name in MEMBER_FRAME_FIELDS:
            values = fields.get(name)
            if values is not None and values.shape == latitude.shape:
                writer.createVariable(name, "float32", dims)[:] = values[None]
    pending.replace(path)
    return path


#: Rain counters the engine collector reads (``_record_rain``).
RAIN_COUNTERS = ("RAINNC", "RAINC", "RAINSH")


def masked_rain_options(batch_product_output) -> dict:
    """Collector keywords that make the engine keep off-mesh rain counters NaN (a static off-domain mask), when the
    engine has them: ``MASKED_RAIN_COUNTERS`` and ``HeadlineDiagnosticCollector(..., masked_rain_counters=True)``.
    Without them the rain counters off the mesh are zeroed (``off_mesh_rain``) and rain NMEP spills off the domain."""

    import inspect

    collector = getattr(batch_product_output, "HeadlineDiagnosticCollector", None)
    if not getattr(batch_product_output, "MASKED_RAIN_COUNTERS", False) or collector is None:
        return {}
    if "masked_rain_counters" not in inspect.signature(collector).parameters:
        return {}
    return {"masked_rain_counters": True}


def gust_options(batch_product_output, gust: bool) -> dict:
    """The collector keyword for the opt-in member gust (``--ensemble-gust``): ``{}`` when it is not asked; refused in
    one line when asked of an engine whose collector makes none, instead of drawing the maps without the gust the
    run asked for."""

    if not gust:
        return {}
    collector = getattr(batch_product_output, "HeadlineDiagnosticCollector", None)
    if collector is None or "gust" not in inspect.signature(collector).parameters:
        raise EnsembleProductsError(_needs_newer_gpuwm("--ensemble-gust needs"))
    return {"gust": True}


def planned_options(batch_product_output, members: int, planned: int) -> dict:
    """The collector keyword that makes the maps say "7 of 8 members" when members of the set have no forecast.

    THE BREAKAGE THIS PREVENTS (24 Dec 2026): a chance over seven members of eight was drawn as "7 members", as if seven had
    been asked for. An engine without the keyword (gpuwm before 3.1) draws "7 members" as before."""

    collector = getattr(batch_product_output, "HeadlineDiagnosticCollector", None)
    if planned <= members or collector is None or "members_planned" not in inspect.signature(collector).parameters:
        return {}
    return {"members_planned": int(planned)}


def off_mesh_rain(fields: dict, masked_counters: bool) -> int:
    """Cells of the lattice that lie off a limited-area mesh carry no value (NaN) in every field of a converted
    frame.  The engine collector refuses a nonfinite rain counter (``member cumulative precipitation is nonfinite;
    QPF would be invalid``, measured on the 3 km r220 real case: 33,511 of 64,515 lattice cells off the mesh) unless
    it takes a static off-domain mask (``batch_product_output.MASKED_RAIN_COUNTERS``).  Without that, the rain
    counters of the off-mesh cells -- only the cells where 2 m temperature is off the mesh too -- read zero, so rain
    maps there show no rain while every other field stays masked.  Returns the count of cells set."""

    if masked_counters:
        return 0
    import numpy as np

    probe = fields.get("T2")
    count = 0
    for name in RAIN_COUNTERS:
        values = fields.get(name)
        if values is None:
            continue
        off = ~np.isfinite(values)
        if probe is not None and probe.shape == values.shape:
            off &= ~np.isfinite(probe)
        if off.any():
            values = values.copy()
            values[off] = 0.0
            fields[name] = values
            count = max(count, int(off.sum()))
    return count


def _require_netcdf_reader() -> None:
    """Converted frames are read by the engine's Rust NetCDF reader (``rw_netcdf``).  Without it the stage stopped
    with a traceback after taking a card and converting the first block; it is refused here in one line first."""

    from woof import netcdf_bridge

    try:
        netcdf_bridge.resolve_netcdf_bin()
    except netcdf_bridge.NetcdfBridgeMissing as error:
        first = next((line.strip() for line in str(error).splitlines() if line.strip()), "rw_netcdf is missing")
        raise EnsembleProductsError(f"{first.rstrip('.')}; ensemble maps read the converted member frames with it, "
                                    "so run woof fetch-bridges (or set WOOF_RW_NETCDF)") from None


def _cuda():
    try:
        import cupy
        count = int(cupy.cuda.runtime.getDeviceCount())
    except Exception as error:  # noqa: BLE001 - any CUDA failure is the same refusal
        raise EnsembleProductsError(
            f"ensemble maps diagnose and reduce the members on a CUDA card and none is usable here ({error}); "
            "run this stage with a card (on the nodes: through the pool runner)") from None
    if count < 1:
        raise EnsembleProductsError("ensemble maps diagnose and reduce the members on a CUDA card and this process "
                                    f"sees none (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}); "
                                    "run this stage with a card (on the nodes: through the pool runner)")
    # The reductions' CuPy kernels come from hex's packs. THE BREAKAGE THIS PREVENTS (21 Dec 2026): this stage is a
    # process of its own that never loaded them, so the first ensemble of an install compiled 42 kernels (5.6 s).
    from .cuda_backend import aot
    aot.install(cupy)
    return cupy


def _cores() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


# ----------------------------------------------------------------------------------------------------------- stage


def run_ensemble_products(run: Path, *, out: Path | None = None, source_label: str | None = None,
                          window: str = "mesh", jobs: int | None = None, keep_member_frames: bool = True,
                          convert_exe: str | None = None, renderer_exe: str | None = None,
                          valid_times: list[str] | None = None, block_hours: int = 6,
                          percentiles: bool = False, gust: bool = False, percentiles_only: bool = False,
                           frames: str = "export", points: str | None = None, soundings: bool = True,
                           brand: str | None = None, requested: tuple[float, float] | None = None) -> dict:
    """Draw the ensemble maps of ``run`` and write its manifest; returns this stage's receipt.

    ``percentiles`` (experimental, off by default) also draws the percentiles across members (10th, 25th, median,
    75th, 90th) of precipitation, 10 m wind and gust, when the installed renderer advertises them; a renderer
    without them draws the rest and the receipt says why the percentiles are absent. With percentiles the members'
    gust is made too (as with ``gust``) where the engine collector makes it.

    ``gust`` (EXPERIMENTAL, opt-in, ``--ensemble-gust``): each member's 10 m gust made by the engine collector on the
    GPU from its converted frame, with the single-run ``10m_wind_gusts`` formula, so the gust rows are drawn. Off,
    nothing more is read from a frame and every map and manifest is the one drawn without it.

    ``percentiles_only`` (``--ensemble-percentiles-only``): the percentile maps and nothing else, over the fields that
    have them, for a host that draws the ensemble's other maps by another route (the site's ``woof enprod`` maps of a
    global ensemble); refused in one line when the installed engine draws no percentiles.

    ``soundings``: the members' mean and all-member soundings at ``points`` (``'Name@LAT,LON;...'``; default the points
    the members' own pictures take), every whole hour (:mod:`woof.hex.ensemble_soundings`), with ``brand`` top right.

    ``frames`` (``--ensemble-frames``): ``export`` (default) takes each member frame the global door's export step
    already converted on the lattice asked for (:func:`member_export_frames`, :func:`same_lattice`) and converts only
    the rest, with the export's own converter call, so every frame is on one lattice; ``convert`` converts every
    member frame from its history. The maps are the same. Either way each frame is read in one run of the engine's
    reader, several at once (:func:`read_frame`)."""

    from . import render_door

    started = time.monotonic()
    if frames not in FRAME_SOURCES:
        raise EnsembleProductsError(f"--ensemble-frames {frames!r}: choose {' or '.join(FRAME_SOURCES)}")
    strict = frames == "export-only"
    source = "export" if strict else frames
    run = Path(run)
    root = run if run.is_dir() else run.parent
    record, rows, missing = read_ensemble(run)
    out = Path(out) if out else root / "ensemble-products"
    moving = record["schema"] == moving_ensemble.SCHEMA
    asked_window = window
    if moving:
        # Members that follow their own storms share no mesh: their frames meet on a window that stands still.
        if strict:
            raise EnsembleProductsError("--ensemble-frames export-only: a storm-following ensemble has no exported "
                                        "frames; leave it out")
        source = "convert"  # no export holds a window made from the members' own meshes
        inputs = [moving_ensemble.member_inputs(row, record) for row in rows]
        window = moving_ensemble.fixed_window(window, inputs, record["mesh"])
        mesh = inputs[0]["mesh"]
    else:
        inputs = [member_inputs(row) for row in rows]
        mesh = check_one_mesh(inputs)
    roster_cycle = (record.get("roster") or {}).get("cycle") if record.get("schema") == ZOOM_SCHEMA else None
    if roster_cycle:
        # A roster's members (zoom_roster) may start before its cycle (an older analysis: its hours 6-54 are the
        # product's 0-48); the product clock is the roster's cycle, and each member's frames from it are read.
        cycle_start = _dt.datetime.strptime(str(roster_cycle), "%Y-%m-%dT%H").strftime(TIME_FORMAT)
        for item in inputs:
            item["frames"] = {stamp: path for stamp, path in item["frames"].items() if stamp >= cycle_start}
            item["start"] = cycle_start
    start = check_one_start(inputs)
    times = sorted(set().union(*(item["frames"] for item in inputs)))
    if valid_times:
        wanted = {t.replace("T", "_")[:19] for t in valid_times}
        times = [t for t in times if t in wanted]
        if not times:
            raise EnsembleProductsError(f"no member has a frame at {', '.join(sorted(wanted))}; "
                                        "give --ensemble-valid-time as YYYY-MM-DD_HH:MM:SS of a written frame")
    manifest = out / DOMAIN / "ensemble-manifest.json"
    asked_for = {"window": asked_window, "percentiles": bool(percentiles), "gust": bool(gust), "frames": frames,
                 "percentiles_only": bool(percentiles_only), "valid_times": valid_times,
                 "member_frames": bool(keep_member_frames), "points": points, "soundings": bool(soundings)}
    if manifest.exists():
        # THE BREAKAGE THIS PREVENTS (20 Dec 2026): the ensemble doors draw these maps themselves, and the same
        # command given by hand afterwards was refused ("already holds this ensemble's maps"). The maps asked for are
        # kept when they are newer than every member's frames; other maps, or older ones, are set aside, not deleted.
        own_only = set(p.name for p in out.iterdir()) <= OWN_OUTPUTS
        if (out / RECEIPT_NAME).exists() and own_only:
            kept = drawn_already(out / RECEIPT_NAME, inputs, asked_for)
            if kept is not None:
                return kept
            drawn = _dt.datetime.fromtimestamp((out / RECEIPT_NAME).stat().st_mtime, _dt.timezone.utc)
            out.rename(out.with_name(f"{out.name}.before-{drawn.strftime('%Y%m%dT%H%M%SZ')}"))
        # An attempt that stopped before its receipt: its own outputs only, so start the stage again from nothing
        # (the spool never mixes two rosters).
        elif own_only:
            shutil.rmtree(out)
        else:
            raise EnsembleProductsError(f"{manifest} exists beside files this stage did not write; give "
                                        "--ensemble-out a new folder")
    _require_netcdf_reader()
    convert = render_door.resolve_convert_exe(convert_exe)
    renderer = render_door.resolve_renderer_exe(renderer_exe)
    from woof import rustwx
    try:
        ensbatch = rustwx.require_ensemble_diagnostic_reducer(rustwx.find_ensemble_product_renderer(renderer))
    except (RuntimeError, FileNotFoundError) as error:
        raise EnsembleProductsError(f"{error}; reinstall the woof hex wheel (it ships rw_ensbatch)") from None
    require_one_renderer_build(ensbatch)
    cupy = _cuda()
    label = source_label or init_words(record.get("source") or record.get("row"), start, len(inputs))
    words_on_maps, credit = credited_label(label, inputs)
    from woof.ensemble import batch_products as _engine_table
    # The host's switch counts as the door's: the engine's WOOF_ENSEMBLE_PERCENTILES=on, read by the engine's own
    # woof.ensemble.production.products_percentile (an engine without it has no percentiles to draw).
    percentiles = bool(percentiles or percentiles_only or _engine_percentiles_asked())
    # The percentile row needs the engine's percentile levels (woof.ensemble.batch_products.with_percentiles) as well
    # as a renderer that draws them; an engine without them draws the rest, and the receipt says why.
    asked = ("percentile",) if percentiles and hasattr(_engine_table, "with_percentiles") else ()
    too_few = _too_few_for_percentiles(len(inputs)) if asked else None
    percentiles_why = too_few or _percentiles_absent(bool(asked))
    products = RENDER_PRODUCTS + _optional_render_products(ensbatch, () if too_few else asked)
    if percentiles_only:
        if "percentile" not in products:
            raise EnsembleProductsError(f"--ensemble-percentiles-only: {percentiles_why}")
        products = ("percentile",)
    field_set = FIELD_SET if percentiles_only else frame_field_set(convert)
    # export: the frames the door's export step converted, per member, and the converter call that
    # made them (a frame no export holds is converted with it, onto the same lattice).
    exported: dict[str, dict] = {}
    calls: dict[str, dict] = {}
    if source == "export":
        for item in inputs:
            exported[item["key"]], call = member_export_frames(item, root, start)
            if call is not None and not same_lattice(window, call["window"], record["schema"]):
                exported[item["key"]] = {}
            elif call is not None:
                calls[item["key"]] = call
    # An older door's exported frames hold no rain, snow or graupel, which visibility and precipitation type are read
    # from: such a run is converted here, or draws neither where nothing may be converted.
    bare = not percentiles_only and any(exported.values()) and not frames_hold_condensate(exported)
    if bare and not strict:
        source, exported, calls, bare = "convert", {}, {}, False
    order = list(range(len(inputs)))
    metadata = build_member_metadata(rows, inputs, record)
    out.mkdir(parents=True, exist_ok=True)
    pictures = None
    # a storm-following ensemble's area holds the storm, not a list of cities: its soundings are at the points asked for
    if soundings and not percentiles_only and (points or not moving):
        from .ensemble_soundings import Soundings, points_for
        from .products_door import BRAND_MODEL
        pictures = Soundings(out, points_for(mesh, points, window, requested), start=start, domain=DOMAIN, threads=max(1, _cores() // 2),
                             brand=brand or f"{BRAND_MODEL} \u00b7 {len(inputs)} members \u00b7 {label}")

    # 1-3. In blocks of hours: every member's frames of the block onto the one lattice (members side by side on the
    # host's cores), then hour by hour, member by member, through the engine's collector: GPU diagnostics, spool,
    # GPU reduction, Rust maps.  A block keeps the converted 3-D frames on disk to a few hours at a time; an hour a
    # member lacks stays pending and is retired as incomplete by finish_run.
    from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector

    scratch = out / ".convert-scratch"
    workers = max(1, min(len(inputs), jobs or max(1, _cores() // 4)))
    frame_jobs = max(1, min(4, _cores() // workers))
    block = max(1, int(block_hours))
    convert_seconds = 0.0
    counts = {item["key"]: 0 for item in inputs}
    first_call = next(iter(calls.values()), None)
    taken_frames = {item["key"]: 0 for item in inputs}
    # Several frames are read ahead on the host's cores while the card diagnoses the ones before (the collector still
    # takes them one by one, in the same order); a percentile pass leaves out the 3-D rows nothing it draws reads.
    skip = PERCENTILE_UNUSED_FIELDS if percentiles_only else ("QCLOUD",) if bare else ()    # no cloud: no visibility
    read_jobs = read_at_once = max(1, min(8, _cores() // 2))

    def convert_member(item, stamps):
        own = exported.get(item["key"]) or {}
        converted = {t: own[t] for t in stamps if t in own}
        parts = moving_ensemble.groups(item, [t for t in stamps if t not in own])
        if not parts:
            return item["key"], converted
        if strict:
            raise EnsembleProductsError(
                f"member {item['key']}: {sum(len(p[2]) for p in parts)} of its frames are not in its export; "
                "--ensemble-frames export-only converts none")
        call = calls.get(item["key"]) or first_call or {"window": window, "remap": "product", "nc_format": EXPORT_FORMAT}
        shutil.rmtree(scratch / item["key"], ignore_errors=True)
        for number, (own_mesh, own_init, wanted) in enumerate(parts):
            # a storm-following member's frames of one block may be on more than one mesh
            work = scratch / item["key"] / str(number) if len(parts) > 1 else scratch / item["key"]
            render_door.convert_frames(
                convert, histories=wanted, mesh=own_mesh, scratch=work, window=call["window"], field_set=field_set,
                simulation_start=start, nc_format=call["nc_format"], init=own_init, remap=call["remap"],
                jobs=frame_jobs, explicit_jobs=True)
            for path in sorted((work / "frames").glob("wrfout*")):
                stamp = frame_time(path)
                if stamp is None:
                    raise EnsembleProductsError(f"the converter wrote {path.name}, which names no valid time; "
                                                "reinstall the woof hex wheel")
                converted[stamp] = path
        return item["key"], converted

    started_reduce = time.monotonic()
    when = _dt.datetime.strptime(start[:19], TIME_FORMAT)
    lattice = None
    from woof.ensemble import batch_product_output
    masked_options = masked_rain_options(batch_product_output)
    masked_counters = bool(masked_options)
    # The percentiles of gust need the members' gust: asked with percentiles, it is made where the engine collector
    # makes it (an engine without it draws the gust maps it can, as before), and an ensemble too small for percentiles
    # keeps its gust mean, spread, extremes and chance maps; asked on its own (--ensemble-gust), an engine without it
    # is refused.
    member_gust = gust_options(batch_product_output, gust or (
        (bool(too_few) or "percentile" in products)
        and "gust" in inspect.signature(batch_product_output.HeadlineDiagnosticCollector).parameters))
    frame_extra = GUST_FRAME_FIELDS if member_gust else ()
    if member_gust:
        skip = tuple(name for name in skip if name not in (*GUST_DEFAULT_FIELDS, *GUST_FRAME_FIELDS))
    zeroed = 0
    totals = moving_ensemble.StillTotals() if moving else None
    # {member: its moves whose two meshes' totals are not joined yet, in time order}
    moves = {item["key"]: sorted(item.get("joins") or ()) for item in inputs}

    def join_moves(item, stamp, fields):
        """Before ``stamp``'s totals are read: the member's moves up to then, each from its frame on both meshes."""
        while moves[item["key"]] and moves[item["key"]][0] <= stamp:
            when = moves[item["key"]].pop(0)
            older, own_mesh, own_init = item["joins"][when]
            call = first_call or {"window": window, "remap": "product", "nc_format": EXPORT_FORMAT}
            sides = [(older, own_mesh, own_init)]
            if when != stamp:
                sides.append((item["frames"][when], *item["sources"][when]))
            read = []
            for number, (history, side_mesh, side_init) in enumerate(sides):
                work = scratch / f"{item['key']}-join-{number}"
                shutil.rmtree(work, ignore_errors=True)
                render_door.convert_frames(
                    convert, histories=[history], mesh=side_mesh, scratch=work, window=call["window"],
                    field_set=field_set, simulation_start=start, nc_format=call["nc_format"], init=side_init,
                    remap=call["remap"], jobs=1, explicit_jobs=True)
                read.append(read_frame(next((work / "frames").glob("wrfout*")), frame_extra, skip)[0])
                shutil.rmtree(work, ignore_errors=True)
            totals.move(item["key"], read[0], read[1] if len(read) > 1 else fields, same_time=when == stamp)
    collector = None
    summary = None
    spacing = near_why = frame_bytes = None

    def open_collector(spool_label, dx, no_circle):
        kinds = tuple(kind for kind in products if no_circle is None or kind not in ("nmep", "lpmm"))
        return HeadlineDiagnosticCollector(
            out, members=len(inputs), renderer=ensbatch, start_time=when, keep_member_files=keep_member_frames,
            member_order=order, member_metadata=metadata, gpu_replay=True, array_module=cupy,
            render_products=kinds, requests=percentile_only_requests(product_requests(kinds, dx))
            if percentiles_only else product_requests(kinds, dx), **spool_label,
            **masked_options, **member_gust,
            **planned_options(batch_product_output, len(inputs), len(rows) + len(missing)))

    with (labelled_maps(words_on_maps) as spool_label, _environment({"WOOF_COLUMNS": "off"}),
          ThreadPoolExecutor(max_workers=workers) as pool,
          ThreadPoolExecutor(max_workers=read_jobs) as readers):
        label_on_maps = bool(spool_label)
        try:
            for at in range(0, len(times), block):
                stamps = times[at:at + block]
                began = time.monotonic()
                converted = dict(pool.map(lambda item: convert_member(item, stamps), inputs))
                convert_seconds += time.monotonic() - began
                # beside the card's work on the same frames; joined before the block's frames are removed
                drawing = pool.submit(pictures.draw, converted, scratch) if pictures is not None else None
                # the block's frames in the order the collector takes them, as many read ahead as the memory holds
                queue = [(stamp, item["key"], converted[item["key"]][stamp]) for stamp in stamps for item in inputs
                         if converted[item["key"]].get(stamp) is not None]
                ahead: dict = {}
                # the first frame is read alone and says how large they are
                most_ahead = frames_ahead(frame_bytes, read_jobs) if frame_bytes else 1

                def take(stamp, key, path):
                    while queue and len(ahead) < most_ahead:
                        s_, k_, p_ = queue.pop(0)
                        ahead[(s_, k_)] = readers.submit(read_frame, p_, frame_extra, skip)
                    future = ahead.pop((stamp, key), None)
                    return future.result() if future is not None else read_frame(path, frame_extra, skip)

                for stamp in stamps:
                    valid = _dt.datetime.strptime(stamp, TIME_FORMAT)
                    for index, item in enumerate(inputs):
                        path = converted[item["key"]].get(stamp)
                        if path is None:
                            continue
                        fields, latitude, longitude = take(stamp, item["key"], path)
                        if frame_bytes is None:
                            frame_bytes = sum(values.nbytes for values in fields.values())
                            most_ahead = frames_ahead(frame_bytes, read_jobs)
                        read_at_once = min(read_at_once, max(1, most_ahead))
                        if "QRAIN" not in fields:
                            fields.pop("QCLOUD", None)   # no visibility from cloud water alone: listed unavailable
                        if totals is not None:
                            join_moves(item, stamp, fields)
                            totals.hold(item["key"], fields)
                        if collector is None:
                            spacing = frame_spacing(path)
                            if {"nmep", "lpmm"} & set(products):
                                spacing, near_why = neighbourhood_spacing(latitude, longitude, spacing)
                            collector = open_collector(spool_label, spacing, near_why)
                            # The rotation maps name the time their largest value is taken over.
                            collector.member_window_times = {n: own.get("windows") or {} for n, own in enumerate(inputs)}
                        if lattice is None:
                            lattice = (latitude, longitude, item["key"])
                        elif latitude.shape != lattice[0].shape or not (
                                (latitude == lattice[0]).all() and (longitude == lattice[1]).all()):
                            raise EnsembleProductsError(
                                f"member {item['key']}'s {stamp} frame is on another lattice than member "
                                f"{lattice[2]}'s; give every member the same mesh and --ensemble-window")
                        if keep_member_frames:
                            target = out / "members" / item["key"]
                            target.mkdir(parents=True, exist_ok=True)
                            kept = write_member_frame(target / f"frame_{DOMAIN}_{stamp.replace(':', '_')}.nc",
                                                      fields, latitude, longitude, stamp)
                            collector.add_member_file(kept, member_id=index, grid_id=1)
                        zeroed = max(zeroed, off_mesh_rain(fields, masked_counters))
                        collector.submit(state=None, streamed=_Frame(fields), metadata={"XLAT": latitude,
                                         "XLONG": longitude}, refl_field=None, valid_time=valid, grid_id=1,
                                         episode=0, member_id=index)
                        if path == (exported.get(item["key"]) or {}).get(stamp):
                            taken_frames[item["key"]] += 1   # the door's export: read, never removed
                        elif drawing is None or drawing.done():
                            path.unlink()
                        counts[item["key"]] += 1
                if drawing is not None:
                    drawing.result()
                shutil.rmtree(scratch, ignore_errors=True)
        finally:
            if collector is not None:
                summary = collector.finish_run()
    if collector is None:
        raise EnsembleProductsError("no member forecast converted to a single frame; check each member's "
                                    "forecast folder in ensemble.json")
    reduce_seconds = time.monotonic() - started_reduce
    shutil.rmtree(scratch, ignore_errors=True)

    record_manifest = json.loads(manifest.read_text(encoding="utf-8"))
    frames = record_manifest.get("frames") or []
    complete = [f for f in frames if f.get("status") == "complete"]
    maps = sum(len(f.get("maps") or ()) for f in complete)
    receipt = {
        "schema": RECEIPT_SCHEMA, "ensemble": str((root / (moving_ensemble.RECEIPT if moving else "ensemble.json")).resolve()), "asked": asked_for,
        "ensemble_schema": record["schema"], "label": label, "source_credit": credit or None,
        "source": record.get("source") or record.get("row"),
        "start_time": start, "mesh": str(mesh),
        "window": (first_call or {}).get("window", window) if source == "export" else window, "field_set": field_set,
        "members": [{"member_id": i, **{k: m[k] for k in ("key", "family", "row", "member_tag", "lag_hours")},
                     "forecast": str(item["forecast"]), "frames": counts[item["key"]],
                     **({"meshes": len(set(item["sources"].values()))} if moving else {})}
                    for i, (m, item) in enumerate(zip(metadata, inputs))],
        "missing": [missing_reason(row, record) for row in missing],
        **({} if totals is None else {"totals_over_moves": totals.receipt()}),
        "manifest": str(manifest.relative_to(out)), "manifest_path": str(manifest.resolve()),
        "label_on_maps": bool(label_on_maps),
        # the two binaries that rendered the maps: rw_ensbatch, and the rw_wrfbatch it launches beside itself (the
        # postage stamps and panels), each with its sha256 to set beside engine-bridges.json's source_prebuilts
        **renderer_record(ensbatch),
        "soundings": pictures.finish() if pictures is not None else None,
        "render_products": list(products),
        **({"visibility_not_drawn": "the exported frames hold no rain, snow or graupel; draw the maps without "
                                    "--ensemble-frames export-only"} if bare else {}),
        **({"neighbourhood_products_not_drawn": near_why} if near_why else {}),
        **({"percentiles": ("drawn" if "percentile" in products else
                            f"asked, but not drawn: {percentiles_why}")} if percentiles else {}),
        "frames": [{"valid_time": f.get("valid_time"), "status": f.get("status"), "maps": len(f.get("maps") or ()),
                    "unavailable_fields": f.get("unavailable_fields"), "reason": f.get("reason")} for f in frames],
        "maps": maps, "member_frames_kept": keep_member_frames,
        "off_mesh_rain": ("masked by the engine collector" if masked_counters else
                          f"zero on the {zeroed} lattice cells off the mesh (this engine refuses nonfinite rain "
                          "counters); every other field is masked there" if zeroed else "no lattice cell off the mesh"),
        "scoring": f"woof ensemble-products {out} --out OUT (MRMS FSS/CSI)" if keep_member_frames else
                   "member frames were not kept; woof ensemble-products needs them (drop --no-member-frames)",
        "seconds": {"convert": round(convert_seconds, 1),
                    "diagnose_reduce_render": round(reduce_seconds - convert_seconds, 1),
                    "total": round(time.monotonic() - started, 1)},
        **({"member_frames_source": {"source": "export-only" if strict else "export",
                                     "taken_from_export": sum(taken_frames.values()),
                       "converted": sum(counts.values()) - sum(taken_frames.values()),
                       "members_without_export": sorted(k for k, v in taken_frames.items() if not v)}}
           if source == "export" else {}),
        "parallelism": {"convert_members": workers, "convert_frame_jobs": frame_jobs, "hours_per_block": block,
                        "frames_read_at_once": read_at_once,
                        "diagnostics_and_reduction": f"GPU {int(cupy.cuda.Device().id)}", "render": "Rust"},
        "collector": {k: summary.get(k) for k in ("pending_rosters", "unavailable_products", "aggregate_only")},
    }
    (out / RECEIPT_NAME).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # Only the run's own products folder is recorded in its ensemble.json: maps drawn elsewhere (--ensemble-out)
    # leave the run's record as it was.
    if (record["schema"] == REGIONAL_SCHEMA and Path(root / "ensemble.json").is_file()
            and out.resolve() == (root / "ensemble-products").resolve()):
        _record_manifest(root / "ensemble.json", manifest)
    if not complete:
        raise EnsembleProductsError(
            f"no hour had every member's frame, so no ensemble map was drawn (receipt {out / RECEIPT_NAME}); "
            "rerun the forecasts of the members named there")
    return receipt


def drawn_already(receipt: Path, inputs: list[dict], asked_for: dict) -> dict | None:
    """The receipt of maps already drawn, with ``reused``, when they are the maps asked for (``asked_for``), of these
    members, and newer than every member frame; None when the stage has to draw."""

    try:
        drawn = json.loads(receipt.read_text(encoding="utf-8"))
        when = receipt.stat().st_mtime
        newest = max(Path(path).stat().st_mtime for item in inputs for path in item["frames"].values())
    except (OSError, ValueError):
        return None
    if (drawn.get("asked") != asked_for or newest > when
            or [m.get("key") for m in drawn.get("members") or ()] != [item["key"] for item in inputs]):
        return None
    return {**drawn, "reused": True}


def _record_manifest(path: Path, manifest: Path) -> None:
    """``ensemble.json``'s ``products.ensemble_manifest`` names the manifest (contract 2.7a); nothing else in it
    changes, and the file is replaced atomically."""

    record = json.loads(path.read_text(encoding="utf-8"))
    products = record.get("products") if isinstance(record.get("products"), dict) else {}
    if products.get("ensemble_manifest") == str(manifest):
        return
    record["products"] = {**products, "ensemble_manifest": str(manifest)}
    pending = path.with_suffix(".json.ensemble-products")
    pending.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pending.replace(path)


def _soundings_words(drawn: dict | None) -> str:
    if not drawn:
        return ""
    if drawn.get("failed"):
        return f"; soundings stopped after {drawn['pictures']}: {drawn['failed']}"
    return f"; {drawn['pictures']} soundings at {len(drawn['points'])} points"


def run_from_args(args) -> int:
    """``woof hex products --ensemble RUN``."""

    receipt = run_ensemble_products(
        Path(args.ensemble), out=getattr(args, "ensemble_out", None), source_label=getattr(args, "source_label", None),
        window=getattr(args, "ensemble_window", "mesh") or "mesh", jobs=getattr(args, "ensemble_jobs", None),
        keep_member_frames=not getattr(args, "no_member_frames", False),
        convert_exe=getattr(args, "convert_exe", None), renderer_exe=getattr(args, "renderer_exe", None),
        valid_times=getattr(args, "ensemble_valid_time", None),
        percentiles=bool(getattr(args, "ensemble_percentiles", False)),
        gust=bool(getattr(args, "ensemble_gust", False)),
        percentiles_only=bool(getattr(args, "ensemble_percentiles_only", False)),
        frames=getattr(args, "ensemble_frames", None) or "export", points=getattr(args, "points", None),
        soundings=not getattr(args, "no_points", False), brand=getattr(args, "brand", None),
        requested=getattr(args, "requested_point", None))
    incomplete = [f["valid_time"] for f in receipt["frames"] if f["status"] != "complete"]
    print(("KEPT (drawn since the members' last frame) " if receipt.get("reused") else "")
          + f"ENSEMBLE {receipt['label']}: {receipt['maps']} maps over {len(receipt['frames'])} hours, "
          f"{len(receipt['members'])} members"
          + (f"; missing members: {', '.join(m['key'] for m in receipt['missing'])}" if receipt["missing"] else "")
          + (f"; hours without every member: {', '.join(incomplete)}" if incomplete else "")
          + (f"; percentiles {receipt['percentiles']}" if receipt.get("percentiles", "drawn") != "drawn" else "")
          + _soundings_words(receipt.get("soundings"))
          + f"; manifest {Path(args.ensemble_out or Path(args.ensemble) / 'ensemble-products') / receipt['manifest']}",
          flush=True)
    return 0


def add_ensemble_arguments(parser) -> None:
    """The ``products`` door's ensemble options (all inert unless ``--ensemble`` is given)."""

    parser.add_argument("--ensemble", default=None, metavar="RUN",
                        help="experimental: an ensemble's run folder (the --work-dir of woof hex regional --members "
                             "or global --members, holding ensemble.json, or the --out of moving-ensemble): draw its ensemble maps (mean, spread, min, "
                             "max, exceedance probability, paintball, spaghetti, postage stamps, PMM; snow and sleet "
                             "when a member has any) and its soundings (the mean, and all members with their spread; "
                             "--points names the places, --no-points draws none), and write "
                             "RUN/ensemble-products/d01/ensemble-manifest.json, which woof ensemble-products scores "
                             "against MRMS. Needs a CUDA card")
    parser.add_argument("--ensemble-out", default=None, metavar="DIR",
                        help="with --ensemble: where the maps and manifest go (default RUN/ensemble-products)")
    parser.add_argument("--ensemble-window", default="mesh", metavar="WINDOW",
                        help="with --ensemble: the converter window every member is drawn on (default mesh: the "
                             "members' shared mesh; for a storm-following ensemble the box around every member's "
                             "refined area)")
    parser.add_argument("--ensemble-jobs", type=int, default=None, metavar="N",
                        help="with --ensemble: members converted side by side (default: a quarter of the cores)")
    parser.add_argument("--no-member-frames", action="store_true",
                        help="with --ensemble: do not keep the members' converted frames beside the manifest "
                             "(woof ensemble-products needs them to score against MRMS)")
    parser.add_argument("--ensemble-valid-time", action="append", default=None, metavar="YYYY-MM-DD_HH:MM:SS",
                        help="with --ensemble: only these valid times (repeatable)")
    parser.add_argument("--ensemble-percentiles", action="store_true", default=False,
                        help="experimental, off by default: with --ensemble, also draw the 10th, 25th, 50th "
                             "(median), 75th and 90th percentiles across the members of 1, 3 and 6 h and total "
                             "precipitation, 10 m wind and gust. Needs woof 3.0.16 and at least five members; "
                             "otherwise the other maps are drawn and the receipt says why")
    parser.add_argument("--ensemble-percentiles-only", action="store_true", default=False,
                        help="experimental: with --ensemble, draw only the percentile maps (as --ensemble-percentiles "
                             "draws them), for a host that draws the other ensemble maps by another route")
    parser.add_argument("--ensemble-frames", default="export", choices=FRAME_SOURCES,
                        help="with --ensemble: export (default) takes each member frame the global door's export step "
                             "already converted (members/<run_id>/export) and converts only the frames no export "
                             "holds; convert converts every member's history again; export-only refuses a frame no "
                             "export holds")
    parser.add_argument("--ensemble-gust", action="store_true",
                        help="experimental, with --ensemble: make each member's 10 m gust from its converted frame "
                             "(the single-run 10m_wind_gusts formula) so the ensemble gust maps are drawn")

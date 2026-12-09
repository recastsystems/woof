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
   composite reflectivity, gust and updraft helicity where the frame carries them) and spools them through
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

from .products_door import ProductDoorError

#: The two ensemble records this stage reads.
REGIONAL_SCHEMA = "gpuwm-hex.regional-ensemble/v1"
GLOBAL_SCHEMA = "gpuwm-hex.global-ensemble/v1"
#: This stage's own receipt, beside the spool's manifest.
RECEIPT_SCHEMA = "gpuwm-hex.ensemble-products/v1"
RECEIPT_NAME = "ensemble-products.json"
#: Everything this stage (and the engine spool under it) writes in its output folder.
OWN_OUTPUTS = {"d01", "maps", "members", ".convert-scratch", ".ensemble-diagnostics", "ensemble",
               "ensemble-history-ledger.json", RECEIPT_NAME}
#: The forecast domain of a hex ensemble: one mesh, one domain (the manifest's ``<domain>`` folder).
DOMAIN = "d01"
#: The source line an ensemble map holds (the worker's ENPROD slot): ``Init REFS 2026-12-07 00Z x14`` is 28.
LABEL_SLOT = 33
#: What every complete hour draws.  The engine's own default list, in its order.
RENDER_PRODUCTS = ("mean", "spread", "min", "max", "prob", "paintball", "postage", "pmm", "spaghetti")
#: Product slugs drawn when the installed ensemble renderer advertises them in its ``--ensemble-products-abi``
#: line (a table of products, not code paths): neighbourhood ensemble probability and localized PMM.
OPTIONAL_RENDER_PRODUCTS = {"nmep": "nmep", "lpmm": "lpmm"}
#: Converted-frame variables the engine's headline collector reads (``HeadlineDiagnosticCollector._submit`` and
#: ``woof.ensemble.visibility.diagnose``).  Only these are read from a frame; an absent one makes its field
#: unavailable in the manifest, never invented.
FRAME_FIELDS = ("U10", "V10", "T2", "Q2", "PSFC", "RAINNC", "RAINC", "RAINSH", "REFD_MAX", "REFL_10CM",
                "GUST", "WIND_GUST", "UP_HELI_MAX", "UP_HELI_MAX01", "UP_HELI_MAX02", "UP_HELI_MAX03",
                "P", "PB", "T", "QVAPOR", "QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP")
#: The 2-D planes a kept member frame holds (``woof.ensemble.family_products._read_history`` reads the
#: reflectivity, helicity and rain ones; the rest are the other headline inputs).
MEMBER_FRAME_FIELDS = ("REFD_MAX", "REFC", "RAINNC", "RAINC", "RAINSH", "UP_HELI_MAX", "UP_HELI_MAX01",
                       "UP_HELI_MAX02", "UP_HELI_MAX03", "T2", "Q2", "PSFC", "U10", "V10")
#: The converter field set: ``surface`` carries the 2-D headline fields and the reflectivity the maps need.
FIELD_SET = "surface"
TIME_FORMAT = "%Y-%m-%d_%H:%M:%S"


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
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise EnsembleProductsError(f"{path} does not exist; give the ensemble's run folder (the door's --work-dir), "
                                    "which holds ensemble.json") from None
    except (OSError, ValueError) as error:
        raise EnsembleProductsError(f"{path} is unreadable ({error}); rerun the ensemble door's last stage") from None
    schema = record.get("schema") if isinstance(record, dict) else None
    if schema not in (REGIONAL_SCHEMA, GLOBAL_SCHEMA):
        raise EnsembleProductsError(f"{path} is schema {schema!r}, not {REGIONAL_SCHEMA} or {GLOBAL_SCHEMA}; "
                                    "give the run folder of woof hex regional --members or woof hex global --members")
    ran, missing = _member_rows(record)
    if not ran:
        named = ", ".join(member_key(row) for row in missing[:6]) or "none listed"
        raise EnsembleProductsError(f"{path} has no member with a forecast (missing: {named}); "
                                    "run the ensemble's forecast stage first")
    return record, ran, missing


# ------------------------------------------------------------------------------------------------- one member's run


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
            "start": start, "frames": frames}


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


def _optional_render_products(renderer: Path) -> tuple[str, ...]:
    try:
        line = subprocess.run([str(renderer), "--ensemble-products-abi"], capture_output=True, text=True,
                              timeout=60).stdout.strip().split("\t")
    except (OSError, subprocess.SubprocessError):
        return ()
    return tuple(slug for token, slug in OPTIONAL_RENDER_PRODUCTS.items() if token in line[1:])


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


#: Fields whose member planes are another field's planes. The engine diagnoses ``temperature2_below_freezing`` as the
#: member's T2 itself (its own product is the "lt" 0 C probability), so its postage page rendered every member's 2 m
#: temperature again. THE BREAKAGE THIS PREVENTS (REFS door, 8 Dec 2026): ``ens_postage_temperature2_below_freezing``
#: was byte-identical to ``ens_postage_temperature2`` at every hour. Its mean, probability, paintball and the rest stay.
POSTAGE_DUPLICATES = ("temperature2_below_freezing",)


def product_requests(products: tuple, spacing_m: float | None) -> tuple:
    """The collector's requests: the engine's headline table (with its neighbourhood table when the renderer draws
    ``nmep``/``lpmm``), with no postage page for a field in ``POSTAGE_DUPLICATES``."""

    import dataclasses
    from woof.ensemble import batch_products

    requests = neighbourhood_requests(products, spacing_m)
    if requests is None:
        requests = batch_products.default_product_requests(batch_products.DEFAULT_THRESHOLDS)[0]
    return tuple(dataclasses.replace(r, postage_stamp=False) if r.field in POSTAGE_DUPLICATES and r.postage_stamp
                 else r for r in requests)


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
    return tuple(attach(requests, grid_spacing_m=spacing_m))


def read_frame(path: Path):
    """(fields, latitude, longitude) of one converted frame, read by the engine's Rust NetCDF reader."""

    import numpy as np
    from woof.netcdf_bridge import open_dataset

    with open_dataset(path) as dataset:
        names = dataset.variables
        latitude = np.asarray(names["XLAT"][:], np.float32)
        longitude = np.asarray(names["XLONG"][:], np.float32)
        if latitude.ndim == 3:
            latitude, longitude = latitude[0], longitude[0]
        fields = {}
        for name in FRAME_FIELDS:
            if name in names:
                values = np.asarray(names[name][:], np.float32)
                if values.ndim >= 3 and values.shape[0] == 1:
                    values = values[0]
                fields[name] = np.ascontiguousarray(values)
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
                          valid_times: list[str] | None = None, block_hours: int = 6) -> dict:
    """Draw the ensemble maps of ``run`` and write its manifest; returns this stage's receipt."""

    from . import render_door

    started = time.monotonic()
    run = Path(run)
    root = run if run.is_dir() else run.parent
    record, rows, missing = read_ensemble(run)
    out = Path(out) if out else root / "ensemble-products"
    inputs = [member_inputs(row) for row in rows]
    mesh = check_one_mesh(inputs)
    start = check_one_start(inputs)
    times = sorted(set().union(*(item["frames"] for item in inputs)))
    if valid_times:
        wanted = {t.replace("T", "_")[:19] for t in valid_times}
        times = [t for t in times if t in wanted]
        if not times:
            raise EnsembleProductsError(f"no member has a frame at {', '.join(sorted(wanted))}; "
                                        "give --ensemble-valid-time as YYYY-MM-DD_HH:MM:SS of a written frame")
    manifest = out / DOMAIN / "ensemble-manifest.json"
    if manifest.exists():
        if (out / RECEIPT_NAME).exists():
            raise EnsembleProductsError(f"{out} already holds this ensemble's maps ({out / RECEIPT_NAME}); remove "
                                        "that folder to draw them again, or give --ensemble-out a new folder")
        # An attempt that stopped before its receipt: its own outputs only, so start the stage again from nothing
        # (the spool never mixes two rosters).
        if set(p.name for p in out.iterdir()) <= OWN_OUTPUTS:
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
    products = RENDER_PRODUCTS + _optional_render_products(ensbatch)
    order = list(range(len(inputs)))
    metadata = build_member_metadata(rows, inputs, record)
    out.mkdir(parents=True, exist_ok=True)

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

    def convert_member(item, stamps):
        wanted = [item["frames"][t] for t in stamps if t in item["frames"]]
        if not wanted:
            return item["key"], {}
        work = scratch / item["key"]
        shutil.rmtree(work, ignore_errors=True)
        render_door.convert_frames(
            convert, histories=wanted, mesh=item["mesh"], scratch=work, window=window, field_set=FIELD_SET,
            simulation_start=start, nc_format="cdf5", init=item["init"], remap="product", jobs=frame_jobs,
            explicit_jobs=True)
        converted = {}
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
    zeroed = 0
    collector = None
    summary = None
    spacing = None

    def open_collector(spool_label, dx):
        return HeadlineDiagnosticCollector(
            out, members=len(inputs), renderer=ensbatch, start_time=when, keep_member_files=keep_member_frames,
            member_order=order, member_metadata=metadata, gpu_replay=True, array_module=cupy,
            render_products=products, requests=product_requests(products, dx), **spool_label,
            **masked_options)

    with (labelled_maps(label) as spool_label, _environment({"WOOF_COLUMNS": "off"}),
          ThreadPoolExecutor(max_workers=workers) as pool):
        label_on_maps = bool(spool_label)
        try:
            for at in range(0, len(times), block):
                stamps = times[at:at + block]
                began = time.monotonic()
                converted = dict(pool.map(lambda item: convert_member(item, stamps), inputs))
                convert_seconds += time.monotonic() - began
                for stamp in stamps:
                    valid = _dt.datetime.strptime(stamp, TIME_FORMAT)
                    for index, item in enumerate(inputs):
                        path = converted[item["key"]].get(stamp)
                        if path is None:
                            continue
                        fields, latitude, longitude = read_frame(path)
                        if collector is None:
                            spacing = frame_spacing(path)
                            collector = open_collector(spool_label, spacing)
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
                        path.unlink()
                        counts[item["key"]] += 1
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
        "schema": RECEIPT_SCHEMA, "ensemble": str((root / "ensemble.json").resolve()),
        "ensemble_schema": record["schema"], "label": label, "source": record.get("source") or record.get("row"),
        "start_time": start, "mesh": str(mesh), "window": window, "field_set": FIELD_SET,
        "members": [{"member_id": i, **{k: m[k] for k in ("key", "family", "row", "member_tag", "lag_hours")},
                     "forecast": str(item["forecast"]), "frames": counts[item["key"]]}
                    for i, (m, item) in enumerate(zip(metadata, inputs))],
        "missing": [missing_reason(row, record) for row in missing],
        "manifest": str(manifest.relative_to(out)), "manifest_path": str(manifest.resolve()),
        "label_on_maps": bool(label_on_maps),
        # the two binaries that rendered the maps: rw_ensbatch, and the rw_wrfbatch it launches beside itself (the
        # postage stamps and panels), each with its sha256 to set beside engine-bridges.json's source_prebuilts
        **renderer_record(ensbatch),
        "render_products": list(products),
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
        "parallelism": {"convert_members": workers, "convert_frame_jobs": frame_jobs, "hours_per_block": block,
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


def run_from_args(args) -> int:
    """``woof hex products --ensemble RUN``."""

    receipt = run_ensemble_products(
        Path(args.ensemble), out=getattr(args, "ensemble_out", None), source_label=getattr(args, "source_label", None),
        window=getattr(args, "ensemble_window", "mesh") or "mesh", jobs=getattr(args, "ensemble_jobs", None),
        keep_member_frames=not getattr(args, "no_member_frames", False),
        convert_exe=getattr(args, "convert_exe", None), renderer_exe=getattr(args, "renderer_exe", None),
        valid_times=getattr(args, "ensemble_valid_time", None))
    incomplete = [f["valid_time"] for f in receipt["frames"] if f["status"] != "complete"]
    print(f"ENSEMBLE {receipt['label']}: {receipt['maps']} maps over {len(receipt['frames'])} hours, "
          f"{len(receipt['members'])} members"
          + (f"; missing members: {', '.join(m['key'] for m in receipt['missing'])}" if receipt["missing"] else "")
          + (f"; hours without every member: {', '.join(incomplete)}" if incomplete else "")
          + f"; manifest {Path(args.ensemble_out or Path(args.ensemble) / 'ensemble-products') / receipt['manifest']}",
          flush=True)
    return 0


def add_ensemble_arguments(parser) -> None:
    """The ``products`` door's ensemble options (all inert unless ``--ensemble`` is given)."""

    parser.add_argument("--ensemble", default=None, metavar="RUN",
                        help="experimental: an ensemble's run folder (the --work-dir of woof hex regional --members "
                             "or global --members, holding ensemble.json): draw its ensemble maps (mean, spread, min, "
                             "max, exceedance probability, paintball, spaghetti, postage stamps, PMM) and write "
                             "RUN/ensemble-products/d01/ensemble-manifest.json, which woof ensemble-products scores "
                             "against MRMS. Needs a CUDA card")
    parser.add_argument("--ensemble-out", default=None, metavar="DIR",
                        help="with --ensemble: where the maps and manifest go (default RUN/ensemble-products)")
    parser.add_argument("--ensemble-window", default="mesh", metavar="WINDOW",
                        help="with --ensemble: the converter window every member is drawn on (default mesh: the "
                             "members' shared mesh)")
    parser.add_argument("--ensemble-jobs", type=int, default=None, metavar="N",
                        help="with --ensemble: members converted side by side (default: a quarter of the cores)")
    parser.add_argument("--no-member-frames", action="store_true",
                        help="with --ensemble: do not keep the members' converted frames beside the manifest "
                             "(woof ensemble-products needs them to score against MRMS)")
    parser.add_argument("--ensemble-valid-time", action="append", default=None, metavar="YYYY-MM-DD_HH:MM:SS",
                        help="with --ensemble: only these valid times (repeatable)")

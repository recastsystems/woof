"""Resident surface probabilities and Rust output for one ensemble frame."""
from __future__ import annotations

import hashlib
import json
from operator import index
from pathlib import Path
from types import SimpleNamespace
import time
import threading
import os
import sys
import tempfile
import numpy as np
from woof.certify.kernel_manifest import record_module
from woof.ensemble.member_weights import roster_weights, weight_receipt, unequal_weights

from woof.ensemble.batch_products import (FieldProducts, prepare_product_frame,
                                           write_product_frame, product_memory_plan,
                                           without_neighbourhood,
                                           PRODUCT_CONTRACT, default_product_requests,
                                           DEFAULT_THRESHOLDS, PRODUCT_THRESHOLDS, ThresholdCondition,
                                           LONG_RAIN_WINDOWS, LONG_WINDOW_EVERY_HOURS,
                                           PreparedCompoundField, compound_memory_plan)
from woof.ensemble.physical_fields import sha256_of_file as _sha

#: Capability: ``HeadlineDiagnosticCollector(..., masked_rain_counters=True)`` takes a static off-domain mask of
#: nonfinite rain counters (a limited-area mesh remapped onto a product lattice is NaN off the mesh) and keeps every
#: rain product NaN there.  Off by default: a collector built without it refuses any nonfinite counter as before.
MASKED_RAIN_COUNTERS = True

REQUESTS = (FieldProducts("rain_total", "mm", (1.0, 5.0)),
            FieldProducts("wind10", "m s-1", (10.0, 15.0)),
            FieldProducts("temperature2", "K", (293.15, 303.15)))


def totals_stamp(value):
    """A time as an aggregate's `valid_time` spells it ("2026-12-12_00:00:00"): the `totals_since` attribute's form.

    The breakage this closes (a pooled storm-scale ensemble, 12 Dec 2026): the pooled
    rain maps read "Ensemble probability-matched mean forecast precipitation (in)" at every hour, with no period; the
    renderer names it from this attribute.
    """
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d_%H:%M:%S")
    return str(value).replace("T", "_").replace(" ", "_")[:19]


def _member_order(members, values):
    order = tuple(range(members)) if values is None else tuple(index(value) for value in values)
    if (len(order) != members or len(set(order)) != members
            or any(value < 0 or value >= (1 << 64) for value in order)):
        raise ValueError("member order must retain distinct unsigned global IDs for the complete roster")
    return order

_SOURCE = r'''
extern "C" __global__ void ensemble_surface_products(
    const float *u, const float *v, const float *rainnc, const float *rainc,
    const float *rainsh, const float *initial_rain,
    float *wind, float *rain, unsigned long long count,
    int has_rainc, int has_rainsh, int initial) {
    unsigned long long point = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (point >= count) return;
    wind[point] = __fsqrt_rn(__fadd_rn(__fmul_rn(u[point], u[point]), __fmul_rn(v[point], v[point])));
    float total = __fadd_rn(rainnc[point], has_rainc ? rainc[point] : 0.0f);
    total = __fadd_rn(total, has_rainsh ? rainsh[point] : 0.0f);
    rain[point] = initial ? total : __fsub_rn(total, initial_rain[point]);
}
'''


class PreparedEnsembleOutput:
    """All per-frame diagnostic storage is allocated before stepping.

    Supplied inputs are member-outermost contiguous float32 arrays, or
    equivalent packed column views reshaped by the caller without a copy.
    Forecast arrays are only read. The initial rain counter is retained so
    `rain_total` means precipitation since the forecast start, not source-cycle
    accumulation. Finished frame writes include only aggregate products.
    """

    def __init__(self, *, u10, v10, temperature2, rainnc, latitude, longitude,
                 members, available_bytes, rainc=None, rainsh=None,
                 requests=REQUESTS, array_module=None, member_weights=None):
        if array_module is None:
            import cupy as array_module
        self.xp = array_module
        self.members = members
        self.latitude, self.longitude = np.asarray(latitude), np.asarray(longitude)
        self.shape = (members,) + self.latitude.shape
        if self.latitude.ndim != 2 or self.longitude.shape != self.latitude.shape:
            raise ValueError("ensemble output needs matching two-dimensional static coordinates")
        self.inputs = dict(u10=u10, v10=v10, temperature2=temperature2,
                           rainnc=rainnc, rainc=rainc, rainsh=rainsh)
        for name, array in self.inputs.items():
            if array is not None and (array.shape != self.shape or array.dtype != np.dtype("float32") or not array.flags.c_contiguous):
                raise ValueError(f"{name} needs complete-roster contiguous float32 surface storage")
        diagnostic_bytes = 3 * ((int(np.prod(self.shape)) * 4 + 511) // 512) * 512
        if available_bytes < diagnostic_bytes:
            raise ValueError("ensemble diagnostic and initial-rain backings do not fit the supplied memory budget")
        self.wind = array_module.empty(self.shape, dtype=np.float32)
        self.rain = array_module.empty(self.shape, dtype=np.float32)
        self.initial_rain = array_module.empty(self.shape, dtype=np.float32)
        module = array_module.RawModule(code=_SOURCE, options=("--std=c++17",))
        self.kernel = module.get_function("ensemble_surface_products")
        record_module("woof.ensemble.batch_product_output:surface-products", source=_SOURCE,
                      options=("--std=c++17",), module=module)
        self.products = prepare_product_frame(
            dict(wind10=self.wind, rain_total=self.rain, temperature2=temperature2),
            requests, available_bytes=available_bytes - diagnostic_bytes,
            array_module=array_module, member_weights=member_weights)
        self.initialized = False
        self.frames = []

    def _diagnose(self, initial=False):
        count = int(np.prod(self.shape)); get = self.inputs.get
        # Unused precipitation pointers reuse an existing typed const input.
        self.kernel(((count + 255) // 256,), (256,),
                    (get("u10"), get("v10"), get("rainnc"),
                     get("rainc") if get("rainc") is not None else get("rainnc"),
                     get("rainsh") if get("rainsh") is not None else get("rainnc"),
                     self.initial_rain, self.wind, self.initial_rain if initial else self.rain,
                     np.uint64(count), np.int32(get("rainc") is not None),
                     np.int32(get("rainsh") is not None), np.int32(initial)))

    def capture_initial_rain(self):
        if self.initialized:
            raise ValueError("initial precipitation counter was already captured")
        self._diagnose(initial=True)
        self.initialized = True

    def __call__(self, *, path, valid_time, maps_directory, renderer, domain="d01", global_attrs=None):
        from woof import rustwx
        if not self.initialized:
            raise ValueError("forecast-start rain must be captured before an ensemble output")
        started = time.perf_counter(); self._diagnose(); self.products()
        self.xp.cuda.get_current_stream().synchronize()
        reduction_seconds = time.perf_counter() - started
        started = time.perf_counter()
        write_product_frame(path, self.products, valid_time=valid_time,
                            latitude=self.latitude, longitude=self.longitude,
                            global_attrs=global_attrs)
        write_seconds = time.perf_counter() - started
        started = time.perf_counter()
        written, transcript = rustwx.run_ensemble_product_renderer(
            renderer, path, out_dir=maps_directory, domain=domain,
            fields=tuple(request.field for request in self.products.requests))
        render_seconds = time.perf_counter() - started
        row = {"valid_time": str(valid_time), "product_path": str(path),
               "product_bytes": Path(path).stat().st_size,
               "reduction_seconds": reduction_seconds, "write_seconds": write_seconds,
               "render_seconds": render_seconds, "maps": [str(item) for item in written],
               "renderer_transcript": transcript}
        self.frames.append(row)
        return row

    def receipt(self, *, hash_artifacts=False):
        frames = [dict(row) for row in self.frames]
        if hash_artifacts:
            for row in frames:
                row["product_sha256"] = _sha(row["product_path"])
                row["map_sha256"] = {path: _sha(path) for path in row["maps"]}
        return {"contract": "gpuwm-ensemble-surface-output.v1",
                "member_history_count": 0, "probability_products": self.products.receipt(),
                "diagnostic_backings_bytes": sum(int(a.nbytes) for a in (self.wind, self.rain, self.initial_rain)),
                "diagnostic_pool_rounded_bytes": sum(((int(a.nbytes) + 511) // 512) * 512 for a in (self.wind, self.rain, self.initial_rain)),
                "rain_scope": "since forecast start, complete member roster",
                "frames": frames}


def replay_memory_plan_for_shape(requests, shape, *, members, tile_rows=32, member_weights=None):
    """Price complete-roster replay without files, a spool or a CUDA context."""
    from dataclasses import replace
    from woof.ensemble.batch_storage import BatchArraySpec, BatchMemoryPlan
    shape = tuple(index(size) for size in shape)
    members, tile_rows = index(members), index(tile_rows)
    if len(shape) != 2 or min(shape) < 1 or members < 1 or tile_rows < 1:
        raise ValueError("product replay needs positive member count, grid extents and tile rows")
    rows = min(tile_rows, shape[0])
    plans = []
    for request in requests:
        tile_request = without_neighbourhood(replace(request, postage_stamp=False))
        plan = product_memory_plan((tile_request,), {request.field: (rows, shape[1])}, members=members, member_weights=member_weights)
        plans.append(BatchMemoryPlan((BatchArraySpec(f"{request.field}:replay", (rows, shape[1]), "member"),)
                                     + plan.arrays, reserved_bytes=0))
    if not plans:
        raise ValueError("product replay needs at least one requested field")
    return max(plans, key=lambda plan: plan.required_bytes(members))


OUTPUT_SCHEMA_V2 = "gpuwm-ensemble-output.v2"
OUTPUT_SCHEMA_V3 = "gpuwm-ensemble-output.v3"
OUTPUT_SCHEMAS = (OUTPUT_SCHEMA_V2, OUTPUT_SCHEMA_V3)


def _member_perturbation_block(member):
    if not isinstance(member, dict):
        return None
    if "perturbation" in member and member["perturbation"] is not None:
        return member["perturbation"]
    prov = member.get("provenance")
    if isinstance(prov, dict) and "perturbation" in prov and prov["perturbation"] is not None:
        return prov["perturbation"]
    return None


def validate_perturbation_block(block):
    """Validate an optional per-member perturbation provenance mapping (schema v3)."""
    if not isinstance(block, dict):
        raise ValueError("member perturbation provenance must be a JSON object")
    if "method" in block and block["method"] is not None:
        if not isinstance(block["method"], str) or not block["method"].strip():
            raise ValueError("member perturbation method must be a non-empty string")
    if "pair_id" in block and block["pair_id"] is not None:
        pair_id = block["pair_id"]
        if isinstance(pair_id, bool) or not (isinstance(pair_id, int) or (isinstance(pair_id, str) and pair_id.strip())):
            raise ValueError("member perturbation pair_id must be an integer or non-empty string")
    if "sign" in block and block["sign"] is not None:
        sign = block["sign"]
        if isinstance(sign, bool) or sign not in (-1, 0, 1, -1.0, 0.0, 1.0, "+", "-"):
            raise ValueError("member perturbation sign must be -1, 0, 1, '+' or '-'")
    for key in ("bg_seed", "obs_seed", "seed"):
        if key in block and block[key] is not None:
            val = block[key]
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"member perturbation {key} must be an integer")
    for key, val in block.items():
        if key == "rms_scale" or key.startswith("rms_"):
            if val is None:
                continue
            if isinstance(val, dict):
                for sub_k, sub_v in val.items():
                    if isinstance(sub_v, bool) or not isinstance(sub_v, (int, float)) or not np.isfinite(float(sub_v)):
                        raise ValueError(f"member perturbation {key}.{sub_k} must be a finite number")
            elif isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(float(val)):
                raise ValueError(f"member perturbation {key} must be a finite number")
    try:
        json.dumps(block, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"member perturbation provenance must be finite JSON: {exc}") from None
    return block


def has_perturbation_provenance(member_metadata):
    """Validate any perturbation blocks in member_metadata and return True if any are present."""
    found = False
    for row in member_metadata or ():
        block = _member_perturbation_block(row)
        if block is not None:
            validate_perturbation_block(block)
            found = True
    return found


def _normalize_product_descriptions(rows):
    from woof.ensemble.batch_products import FieldProducts
    return [FieldProducts.from_description(row).describe() for row in (rows or ())]


def read_ensemble_output_manifest(path):
    """Read and validate a gpuwm-ensemble-output.v2 or v3 domain manifest."""
    path = Path(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{path}: ensemble output manifest must be a JSON object")
    schema = document.get("schema")
    if schema not in OUTPUT_SCHEMAS:
        raise ValueError(f"{path}: unsupported ensemble output schema {schema!r}; expected one of {OUTPUT_SCHEMAS}")
    has_perturbation_provenance(document.get("member_metadata", ()))
    return document


def _percentile_unavailable_rows(reason, requests):
    """product_availability rows for percentiles asked for and not made (an older rw_ensbatch, fewer than
    PERCENTILE_MIN_MEMBERS members, or a failed reduction or drawing); none otherwise."""
    if reason is None:
        return []
    from woof.ensemble.batch_products import PERCENTILE_FIELDS
    return [dict(field=r.field, product="percentile", status="unavailable", reason=str(reason))
            for r in requests if r.field in PERCENTILE_FIELDS]


def _gust_unavailable_rows(reason, asked, made):
    """A product_availability row for the members' in-run gust that failed this run (HeadlineDiagnosticCollector
    gust), when the hour has no gust; none otherwise."""
    if reason is None or not any(r.field == "gust" for r in asked) or any(r.field == "gust" for r in made):
        return []
    return [dict(field="gust", product="all", status="unavailable", reason=str(reason))]


def _severe_unavailable_rows(reason, asked, made):
    """A product_availability row for each field of the members' in-run severe diagnostics that failed this run
    (HeadlineDiagnosticCollector severe) and is missing from the hour; none otherwise."""
    if reason is None:
        return []
    from woof.ensemble.severe import FIELDS as SEVERE
    have = {r.field for r in made}
    return [dict(field=r.field, product="all", status="unavailable", reason=str(reason))
            for r in asked if r.field in SEVERE and r.field not in have]


def _without_percentiles(requests):
    """The same requests with no percentile levels (the switch-off requests); requests without levels are kept."""
    from dataclasses import replace
    return tuple(replace(r, percentiles=()) if r.percentiles else r for r in requests)


def _note_once(owner, key, line):
    """Print ``line`` to stderr the first time ``key`` is seen on ``owner``."""
    seen = owner.__dict__.setdefault("_notes_said", set())
    if key not in seen:
        seen.add(key)
        print(line, file=sys.stderr, flush=True)


class NativeDiagnosticSpool:
    """Bounded 2-D member replay across cards, packs and ordinary fallback.

    The spool contains requested diagnostics, never prognostic histories.
    Completed frames reduce in global member order on the GPU, with the same
    two-pass arithmetic as the all-resident reducer. A partial roster has no
    published probability. Only files created by this object are removed.
    """

    CONTRACT = OUTPUT_SCHEMA_V2
    CONTRACT_V3 = OUTPUT_SCHEMA_V3
    SUPPORTED_CONTRACTS = OUTPUT_SCHEMAS

    def __init__(self, root, *, members, requests, latitude, longitude,
                 renderer, domain="d01", keep_member_files=False,
                 unavailable_products=(), tile_rows=32, events=None,
                 member_order=None, member_metadata=(), export_coordinates=False,
                 gpu_replay=False, resume=False, source_label=None, member_pool=None, totals_since=None,
                 percentile_unavailable=None, gust_unavailable=None, severe_unavailable=None, starts=()):
        from woof.ensemble.batch_products import _positive_int
        # What the members started from (start_labels.start_label_attrs rows), kept in each member's pool folder.
        self.starts = tuple(starts)
        self.root = Path(root)
        # Why the members' in-run gust stopped (HeadlineDiagnosticCollector._contain_gust_failure), or None.
        self.gust_unavailable = None if gust_unavailable is None else str(gust_unavailable)
        # The same for the severe-weather and pressure fields (_contain_severe_failure).
        self.severe_unavailable = None if severe_unavailable is None else str(severe_unavailable)
        # Why the ensemble percentiles asked for (the `percentile` products keyword) are not made, or None: each
        # complete hour then lists them unavailable with this reason (product_availability) instead of failing.
        self.percentile_unavailable = None if percentile_unavailable is None else str(percentile_unavailable)
        # Where the totals since the run's start begin (rain_total and the winter totals): written into every
        # aggregate as `totals_since`, so the renderer titles them with their period ("24 h total precipitation
        # (since 12/12 00Z)"). None writes no start, and the titles keep their plain words.
        self.totals_since = None if totals_since is None else totals_stamp(totals_since)
        self.member_pool = None if member_pool is None else Path(member_pool)
        # The words in the source slot of the maps; None keeps the renderer stamp.
        self.source_label = source_label
        self._lock = threading.RLock()
        self.root.mkdir(parents=True, exist_ok=True)
        self.members = _positive_int(members, "members")
        self.member_order = _member_order(self.members, member_order)
        self.member_positions = {member: position for position, member in enumerate(self.member_order)}
        self.member_metadata = tuple(member_metadata)
        self.manifest_schema = self.CONTRACT_V3 if has_perturbation_provenance(self.member_metadata) else self.CONTRACT
        self.member_weights = roster_weights(self.member_order, self.member_metadata)
        self.gpu_replay = bool(gpu_replay)
        self.requests = tuple(requests)
        self.latitude, self.longitude = np.asarray(latitude), np.asarray(longitude)
        self.terrain = None  # the model's ground (m), set by the collector, for the member pools
        self.shape = self.latitude.shape
        if len(self.shape) != 2 or self.longitude.shape != self.shape or min(self.shape) < 1:
            raise ValueError("ensemble diagnostics need matching two-dimensional static coordinates")
        self.renderer, self.domain = Path(renderer), str(domain)
        if not self.domain or Path(self.domain).name != self.domain:
            raise ValueError("ensemble domain must be one safe path component")
        if not self.requests or len({r.field for r in self.requests}) != len(self.requests):
            raise ValueError("ensemble spool needs unique FieldProducts requests")
        if any(r.spaghetti for r in self.requests) and min(self.shape) < 2:
            raise ValueError("spaghetti diagnostics need at least two points per grid axis")
        self.tile_rows = max(2, _positive_int(tile_rows, "tile rows"))
        self.keep_member_files = bool(keep_member_files)
        self.unavailable_products = tuple(unavailable_products)
        self.events = dict(events or {})
        self.frames = {}
        self.deleted = []
        self.member_files = []
        self._processing = set()
        self.coordinate_file = None
        self._publish_coordinates = bool(export_coordinates)
        (self.root / self.domain).mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / self.domain / "ensemble-manifest.json"
        if self.manifest_path.exists():
            if not resume:
                raise FileExistsError("ensemble manifest already exists; use a new run output directory")
            record = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if (record.get("schema") not in self.SUPPORTED_CONTRACTS
                    or record.get("member_order") != list(self.member_order)
                    or record.get("member_metadata") != list(self.member_metadata)
                    or _normalize_product_descriptions(record.get("products")) != [request.describe() for request in self.requests]):
                raise ValueError("retained ensemble spool belongs to another member or product roster")
            self.deleted, self.member_files = record["deleted_scratch"], record["member_files"]
            from woof.ensemble.product_worker import _identity, _owned_path
            if record.get("coordinates_file") is not None:
                self.coordinate_file = dict(record["coordinates_file"])
                _identity(_owned_path(self.root, self.coordinate_file["path"]), expected=self.coordinate_file)
            for row in record["frames"]:
                row = dict(row)
                packs = []
                for pack in row.pop("diagnostic_files", ()):
                    if not {"path", "member_ids", "sha256", "bytes"} <= set(pack):
                        raise ValueError("retained ensemble diagnostic pack lacks its committed identity")
                    path = _owned_path(self.root, pack["path"])
                    _identity(path, expected=pack)
                    packs.append({**pack, "path": path, "member_ids": tuple(pack["member_ids"])})
                received = [member for pack in packs for member in pack["member_ids"]]
                if (row.get("domain") != self.domain or row.get("members_expected") != self.members
                        or any(type(member) is not int or member not in self.member_positions for member in received)
                        or len(set(received)) != len(received)
                        or (row["status"] == "pending" and sorted(received) != row["members_received"])):
                    raise ValueError("retained ensemble diagnostic packs changed their member or domain roster")
                row["packs"] = packs
                self.frames[row["valid_time"]] = row
            return
        if export_coordinates:
            self._ensure_coordinate_file()
        self._manifest()

    def _ensure_coordinate_file(self):
        """Persist static coordinates once without expanding a process request."""
        with self._lock:
            if self.coordinate_file is None:
                from woof.io.classic_product import ClassicProduct
                directory = self.root / ".ensemble-diagnostics" / self.domain
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / "coordinates.nc"
                with ClassicProduct(path) as writer:
                    writer.createDimension("south_north", self.shape[0])
                    writer.createDimension("west_east", self.shape[1])
                    for name, values in (("XLAT", self.latitude), ("XLONG", self.longitude)):
                        writer.createVariable(name, "float32", ("south_north", "west_east"))[:] = values
                self.coordinate_file = {"path": self._relative(path), "sha256": _sha(path),
                    "bytes": path.stat().st_size}
            return dict(self.coordinate_file)

    def _relative(self, path):
        return Path(path).resolve().relative_to(self.root.resolve()).as_posix()

    def _manifest(self):
        with self._lock:
            return self._manifest_locked()

    #: The domain manifest is rewritten at every pack submit, member-history
    #: registration and frame completion, under the spool lock that every
    #: member's next frame waits on. Only a snapshot is taken under the lock:
    #: each row's encoded text (a frame, a member history, a deleted-scratch
    #: entry) is kept until one of its values is replaced or resized (a pack
    #: added, a member received, the frame's completion), so a snapshot
    #: encodes what changed and joins the rest in file order. A writer thread
    #: writes the newest snapshot by temporary file and rename, then waits
    #: _MANIFEST_WRITE_INTERVAL seconds; a newer snapshot replaces one not yet
    #: written. The file is always a whole earlier state, and once flushed it
    #: holds the bytes json.dumps(record, indent=2, sort_keys=True) gives for
    #: the state at the last call. The resume save, finish_run and
    #: require_complete flush.
    #: THE BREAKAGE THIS PREVENTS (10-member 3 -> 1 km 48 h ensemble on one
    #: card, 2026-11-17/18): the d02 manifest reached 319 MB (577 frames of
    #: about 411 KB: renderer transcript, 258 map paths and 133 product
    #: availability rows each). Every rewrite encoded all of it again with the
    #: pure-Python indented encoder and wrote it under the lock; the last
    #: wave's three members stood still 10 to 25 s at nearly every frame with
    #: the card idle, about 2 h 16 min of the job.
    _MANIFEST_WRITE_INTERVAL = 2.0

    @staticmethod
    def _manifest_item_text(value, level):
        return json.dumps(value, indent=2, sort_keys=True).replace("\n", "\n" + "  " * level)

    def _frame_text(self, frame):
        cache = self.__dict__.setdefault("_manifest_frame_text", {})
        stamp = tuple((key, value if isinstance(value, (str, int, float, bool, type(None)))
                       else (id(value), len(value) if hasattr(value, "__len__") else None))
                      for key, value in frame.items())
        held = cache.get(frame["valid_time"])
        if held is None or held[0] is not frame or held[1] != stamp:
            row = {k: v for k, v in frame.items() if k != "packs"}
            row.update(weight_receipt(self.member_order, self.member_weights, frame["members_received"]))
            if frame["status"] == "pending":
                row["diagnostic_files"] = [{"path": self._relative(pack["path"]),
                    "member_ids": list(pack["member_ids"]),
                    **{key: pack[key] for key in ("sha256", "bytes") if key in pack}}
                    for pack in frame["packs"]]
            held = cache[frame["valid_time"]] = (frame, stamp, self._manifest_item_text(row, 2).encode("utf-8"))
        return held[2]

    def _entry_texts(self, entries):
        cache = self.__dict__.setdefault("_manifest_entry_text", {})
        texts = []
        for entry in entries:
            held = cache.get(id(entry))
            if held is None or held[0] is not entry:
                held = cache[id(entry)] = (entry, self._manifest_item_text(entry, 2).encode("utf-8"))
            texts.append(held[1])
        return texts

    @staticmethod
    def _manifest_list_chunks(chunks, items, level):
        if not items:
            chunks.append(b"[]")
            return
        inner = ("\n" + "  " * (level + 1)).encode("ascii")
        between = b"," + inner
        chunks.append(b"[")
        chunks.append(inner)
        for number, item in enumerate(items):
            if number:
                chunks.append(between)
            chunks.append(item)
        chunks.append(("\n" + "  " * level + "]").encode("ascii"))

    def _manifest_locked(self):
        writer = self.__dict__.get("_manifest_writer")
        if writer is not None and writer["failure"] is not None:
            raise writer["failure"]
        frame_texts = [self._frame_text(frame) for frame in self.frames.values()]
        from woof.ensemble.ice_accretion import CONTRACT as ICE_CONTRACT, FIELDS as ICE_FIELDS
        record = {"schema": getattr(self, "manifest_schema", self.CONTRACT), "members_requested": self.members,
                  **weight_receipt(self.member_order, self.member_weights),
                  "gridded_aggregate_policy": "unavailable when member coordinates differ; member products retain native coordinates",
                  "member_order": list(self.member_order),
                  "member_metadata": list(self.member_metadata),
                  "probability_denominator": ("sum of present roster masses" if unequal_weights(self.member_weights) else self.members), "spread_ddof": 1,
                  "nonfinite_policy": "mask aggregate; retain finite_count",
                  "keep_member_files": self.keep_member_files,
                  "member_files": list(self.member_files),
                  "products": [r.describe() for r in self.requests],
                  "events": self.events,
                  "unavailable_products": list(self.unavailable_products),
                  "frames": frame_texts,
                  "deleted_scratch": list(self.deleted)}
        if any(r.field in (*ICE_FIELDS, "freezing_rain_rate") for r in self.requests):
            record["ice_accretion_sampling"] = ICE_CONTRACT
        from woof.ensemble.precip_type import CONTRACT as PTYPE_CONTRACT, FIELDS as PTYPE_FIELDS
        if any(r.field in PTYPE_FIELDS for r in self.requests):
            record["precip_type_sampling"] = PTYPE_CONTRACT
        if self.coordinate_file is not None and self._publish_coordinates:
            record["coordinates_file"] = self.coordinate_file
        # The three long lists go in as slot strings and are written back as
        # their kept texts: the same bytes json.dumps(record, indent=2,
        # sort_keys=True) writes, without encoding unchanged rows again.
        slot = self.__dict__.setdefault("_manifest_slot", "gpuwm-manifest-slot-" + os.urandom(12).hex())
        lists = {json.dumps(slot + "-frames"): frame_texts,
                 json.dumps(slot + "-deleted"): self._entry_texts(self.deleted),
                 json.dumps(slot + "-members"): self._entry_texts(self.member_files)}
        text = json.dumps(dict(record, frames=slot + "-frames", deleted_scratch=slot + "-deleted",
                               member_files=slot + "-members"), indent=2, sort_keys=True)
        marks = sorted((text.index(mark), mark) for mark in lists)
        chunks, at = [], 0
        for position, mark in marks:
            chunks.append(text[at:position].encode("utf-8"))
            self._manifest_list_chunks(chunks, lists[mark], 1)
            at = position + len(mark)
        chunks.append((text[at:] + "\n").encode("utf-8"))
        self._publish_manifest(chunks)
        return record

    def _publish_manifest(self, chunks):
        writer = self.__dict__.get("_manifest_writer")
        if writer is None:
            writer = self._manifest_writer = {"condition": threading.Condition(), "requested": 0, "written": 0,
                                              "flush": 0, "snapshot": None, "thread": None, "failure": None}
        with writer["condition"]:
            writer["requested"] += 1
            writer["snapshot"] = (writer["requested"], chunks)
            writer["latest"] = chunks
            if writer["thread"] is None:
                # Not a daemon: an interpreter that exits waits for the last snapshot.
                writer["thread"] = threading.Thread(target=self._manifest_writer_run, args=(writer,),
                                                    name="gpuwm-ensemble-manifest", daemon=False)
                writer["thread"].start()
            writer["condition"].notify_all()
            first = writer["written"] == 0
        if first:
            # A spool's first manifest is on disk when its constructor returns,
            # as before (a second spool on this output refuses it).
            self.flush_manifest()

    def _manifest_writer_run(self, writer):
        condition = writer["condition"]
        while True:
            with condition:
                if writer["snapshot"] is None:
                    writer["thread"] = None
                    condition.notify_all()
                    return
                number, chunks = writer["snapshot"]
                writer["snapshot"] = None
            try:
                if os.linesep != "\n":
                    # The line ends write_text gives on this platform.
                    chunks = [chunk.replace(b"\n", os.linesep.encode("ascii")) for chunk in chunks]
                temporary = self.manifest_path.with_suffix(".json.pending")
                with open(temporary, "wb") as stream:
                    descriptor = stream.fileno()
                    for start in range(0, len(chunks), 512):
                        batch = chunks[start:start + 512]
                        done = os.writev(descriptor, batch) if hasattr(os, "writev") else 0
                        rest = memoryview(b"".join(batch))[done:]
                        while rest:
                            rest = rest[os.write(descriptor, rest):]
                temporary.replace(self.manifest_path)
            except BaseException as error:
                with condition:
                    writer["failure"], writer["snapshot"], writer["thread"] = error, None, None
                    condition.notify_all()
                return
            with condition:
                writer["written"] = number
                condition.notify_all()
                deadline = time.monotonic() + self._MANIFEST_WRITE_INTERVAL
                while writer["flush"] <= writer["written"] and time.monotonic() < deadline:
                    condition.wait(max(0.0, deadline - time.monotonic()))

    def manifest_snapshot(self):
        """The newest manifest snapshot (the bytes the file will hold, with newline line ends), or None if none was taken."""
        with self._lock:
            writer = self.__dict__.get("_manifest_writer")
            if writer is not None and writer["failure"] is not None:
                raise writer["failure"]
            return None if writer is None else writer.get("latest")

    def flush_manifest(self):
        """Wait until the newest manifest snapshot is the file on disk; a failed write raises here."""
        writer = self.__dict__.get("_manifest_writer")
        if writer is None:
            return
        with writer["condition"]:
            target = writer["requested"]
            writer["flush"] = max(writer["flush"], target)
            writer["condition"].notify_all()
            while writer["written"] < target and writer["failure"] is None:
                writer["condition"].wait()
            if writer["failure"] is not None:
                raise writer["failure"]

    def add_member_file(self, path, *, member_id, domain=None, identity=None):
        """Register an explicitly retained ordinary member history."""
        with self._lock:
            return self._add_member_file(path, member_id=member_id, domain=domain, identity=identity)

    def _add_member_file(self, path, *, member_id, domain=None, identity=None):
        if not self.keep_member_files:
            raise ValueError("member histories require keep_member_files")
        member = index(member_id)
        if member not in self.member_positions:
            raise ValueError("member history index is outside the ensemble roster")
        path = Path(path)
        if identity is None and not path.is_file():
            raise ValueError("retained member history must exist before registration")
        record = {"member_id": member, "domain": domain or self.domain,
            "path": self._relative(path), "bytes": path.stat().st_size if identity is None else identity["bytes"]}
        previous = next((row for row in self.member_files if row["path"] == record["path"]), None)
        if previous is not None:
            if previous != record:
                raise ValueError("member history path changed its recorded identity")
            return previous
        self.member_files.append(record)
        self.member_files.sort(key=lambda row: (self.member_positions[row["member_id"]], row["path"]))
        self._manifest()

    def submit(self, fields, *, member_ids, valid_time, unavailable_fields=(), array_module=None, maxima_since=None):
        """Persist a resident diagnostic pack, publishing only roster progress.

        ``maxima_since``: when each running maximum in it began ({field: time stamp}, maxima_periods), for the titles."""
        with self._lock:
            return self._submit(fields, member_ids=member_ids, valid_time=valid_time, maxima_since=maxima_since,
                                unavailable_fields=unavailable_fields, array_module=array_module)

    def _submit(self, fields, *, member_ids, valid_time, unavailable_fields=(), array_module=None, maxima_since=None):
        from woof.io.classic_product import ClassicProduct
        if array_module is None:
            import cupy as array_module
        xp = array_module
        ids = tuple(index(member) for member in member_ids)
        if not ids or len(set(ids)) != len(ids) or any(member not in self.member_positions for member in ids):
            raise ValueError("diagnostic pack member indices must be unique and within the complete roster")
        names = {request.field for request in self.requests}
        unavailable = set(unavailable_fields)
        if set(fields) | unavailable != names or set(fields) & unavailable:
            raise ValueError("diagnostic fields and explicit unavailable fields must partition the requested output contract")
        host = xp is np
        device = None if host else int(xp.cuda.runtime.getDevice())
        for name, array in fields.items():
            if (not isinstance(array, xp.ndarray) or array.dtype != np.dtype("float32")
                    or array.shape != (len(ids),) + self.shape or not array.flags.c_contiguous
                    or (not host and int(array.device.id) != device)):
                raise ValueError(f"{name} needs resident contiguous float32 (pack_member,y,x) diagnostics")
        valid = str(valid_time)
        frame = self.frames.setdefault(valid, {"valid_time": valid, "domain": self.domain,
            "status": "pending", "members_received": [], "members_expected": self.members,
            "packs": [], "products": [], "maps": [], "available_fields": sorted(fields),
            "unavailable_fields": sorted(unavailable)})
        if frame["available_fields"] != sorted(fields) or frame["unavailable_fields"] != sorted(unavailable):
            # Products are drawn only from fields every member of this frame supplied.
            common = sorted(set(frame["available_fields"]) & set(fields))
            dropped = sorted(set(frame["available_fields"]) - set(common))
            frame["available_fields"] = common
            frame["unavailable_fields"] = sorted(names - set(common))
            if dropped:
                frame.setdefault("availability_reductions", []).append(
                    {"members": list(ids), "dropped": dropped,
                     "reason": "a member lacked these diagnostics at this clock (for example a moving nest's new placement)"})
        if frame["status"] != "pending" or set(ids) & set(frame["members_received"]):
            raise ValueError("diagnostic member/time was already submitted; a duplicate would bias ensemble products")
        slug = hashlib.sha256(valid.encode("utf-8")).hexdigest()[:24]
        directory = self.root / ".ensemble-diagnostics" / self.domain / slug
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"pack-{len(frame['packs']):06d}.nc"
        if path.exists():
            raise FileExistsError("diagnostic scratch path already exists; an unowned file cannot be replaced")
        pending = path.with_suffix(".nc.pending")
        if pending.exists():
            raise FileExistsError("diagnostic pending path already exists; an unowned file cannot be replaced")
        with ClassicProduct(pending) as writer:
            writer.createDimension("pack_member", len(ids))
            writer.createDimension("south_north", self.shape[0])
            writer.createDimension("west_east", self.shape[1])
            writer.setncattr("ensemble_diagnostic_contract", "gpuwm-ensemble-diagnostic-spool.v1")
            writer.setncattr("valid_time", valid)
            writer.setncattr("ensemble_members", self.members)
            writer.createVariable("member_ids", "uint64", ("pack_member",))[:] = np.asarray(ids, np.uint64)
            for request in self.requests:
                if request.field not in fields:
                    continue
                variable = writer.createVariable(request.field, "float32", ("pack_member", "south_north", "west_east"))
                variable.units = request.units
                variable[:] = fields[request.field] if host else xp.asnumpy(fields[request.field])
        pending.replace(path)
        if self.member_pool is not None:
            from woof.ensemble.pool import write_member_frames
            write_member_frames(self.member_pool, {name: (array if host else xp.asnumpy(array))
                                                   for name, array in fields.items()},
                                member_ids=ids, valid_time=valid, requests=self.requests,
                                latitude=self.latitude, longitude=self.longitude, domain=self.domain,
                                starts=self.starts, terrain=self.terrain,
                                **({"maxima_since": maxima_since} if maxima_since else {}))
        if maxima_since:
            from woof.ensemble.maxima_periods import merged
            frame["maxima_since"] = merged(frame.get("maxima_since"), maxima_since)
        frame["packs"].append({"path": path, "member_ids": ids,
            "sha256": _sha(path), "bytes": path.stat().st_size})
        # What this hour has in it, so the products no member has anything of are left out (frame_requests).
        from woof.ensemble.batch_products import frame_signs, merged_signs
        frame["signs"] = merged_signs(frame.get("signs"), frame_signs(fields, xp))
        frame["members_received"] = sorted(frame["members_received"] + list(ids))
        self._manifest()
        return len(frame["members_received"]) == self.members

    def drop_undrawn_frame(self, valid_time):
        """Forget an hour that was filed but never drawn (its draw failed or was stopped), so it can be filed again.

        THE BREAKAGE THIS PREVENTS (24 Dec 2026): one failed draw of a pooled hour left the hour filed, the next draw of it
        ended with "diagnostic member/time was already submitted", and the set got no further map."""
        import shutil
        valid = str(valid_time)
        with self._lock:
            frame = self.frames.get(valid)
            if frame is not None and frame["status"] == "complete":
                raise ValueError("a drawn hour is not dropped")
            self.frames.pop(valid, None)
            slug = hashlib.sha256(valid.encode("utf-8")).hexdigest()[:24]
            shutil.rmtree(self.root / ".ensemble-diagnostics" / self.domain / slug, ignore_errors=True)
            self._manifest()

    def adopt_committed_pack(self, path, *, member_ids, valid_time, available_fields,
                            unavailable_fields=(), sha256, bytes=None):
        """Adopt an immutable native spill from an independent member process."""
        import shutil
        ids = tuple(index(member) for member in member_ids)
        fields, missing = sorted(available_fields), sorted(unavailable_fields)
        requested = {request.field for request in self.requests}
        if (not ids or len(set(ids)) != len(ids) or any(member not in self.member_positions for member in ids)
                or set(fields) | set(missing) != requested or set(fields) & set(missing)):
            raise ValueError("adopted native diagnostic pack has an invalid roster or field contract")
        source = Path(path)
        if not source.is_file() or source.is_symlink() or _sha(source) != sha256:
            raise ValueError("adopted diagnostic pack does not match its committed SHA-256")
        if bytes is not None and source.stat().st_size != bytes:
            raise ValueError("adopted diagnostic pack changed its committed byte size")
        valid = str(valid_time)
        from woof import netcdf_bridge
        with netcdf_bridge.Dataset(source) as reader:
            observed_ids = tuple(int(member) for member in np.asarray(reader.variables["member_ids"][:]).ravel())
            if observed_ids != ids or reader.getncattr("valid_time") != valid:
                raise ValueError("adopted diagnostic words do not match their declared member/time identity")
            for field in fields:
                if reader.variables[field].shape != (len(ids),) + self.shape:
                    raise ValueError("adopted diagnostic words do not match the receiving coordinate grid")
            from woof.ensemble.batch_products import SIGN_FIELDS, frame_signs, merged_signs
            signs = frame_signs({name: np.asarray(reader.variables[name][:], np.float32)
                                 for name in SIGN_FIELDS if name in fields}, np)
        with self._lock:
            frame = self.frames.setdefault(valid, {"valid_time": valid, "domain": self.domain,
                "status": "pending", "members_received": [], "members_expected": self.members,
                "packs": [], "products": [], "maps": [], "available_fields": fields,
                "unavailable_fields": missing})
            if frame["available_fields"] != fields or frame["unavailable_fields"] != missing:
                raise ValueError("adopted member packs disagree on diagnostic availability")
            if frame["status"] != "pending" or set(ids) & set(frame["members_received"]):
                raise ValueError("adopted diagnostic member/time was already submitted")
            slug = hashlib.sha256(valid.encode("utf-8")).hexdigest()[:24]
            directory = self.root / ".ensemble-diagnostics" / self.domain / slug
            directory.mkdir(parents=True, exist_ok=True)
            destination = directory / f"pack-{len(frame['packs']):06d}.nc"
            pending = destination.with_suffix(".nc.pending")
            if destination.exists() or pending.exists():
                raise FileExistsError("adopted diagnostic destination is already owned")
            shutil.copyfile(source, pending)
            if _sha(pending) != sha256:
                raise ValueError("adopted native diagnostic copy changed its committed SHA-256")
            pending.replace(destination)
            frame["packs"].append({"path": destination, "member_ids": ids,
                "sha256": sha256, "bytes": destination.stat().st_size})
            frame["signs"] = merged_signs(frame.get("signs"), signs)
            frame["members_received"] = sorted(frame["members_received"] + list(ids))
            self._manifest()
            return len(frame["members_received"]) == self.members

    def replay_memory_plan(self):
        """Exact maximum replay tile plus GPU outputs; host caches are separate."""
        return replay_memory_plan_for_shape(self.requests, self.shape,
                                            members=self.members, tile_rows=self.tile_rows, member_weights=self.member_weights)

    def retire_private_coordinates(self):
        """Remove the worker-only coordinate input once no hour can replay.

        ``finish_in_subprocess`` writes coordinates.nc as private input for
        the isolated Rust worker. It is published only when the spool was
        built with export_coordinates (deferred replay hands it to a later
        consumer). Otherwise it is owned scratch, and leaving it behind put a
        diagnostic NetCDF in every finished output tree. A pending hour still
        needs it, so it stays until every frame is settled.
        """
        with self._lock:
            if (self.coordinate_file is None or self._publish_coordinates
                    or self._processing
                    or any(frame["status"] == "pending" for frame in self.frames.values())):
                return None
            path = self.root / self.coordinate_file["path"]
            record = None
            if path.is_file():
                record = {"path": self._relative(path), "bytes": path.stat().st_size}
                path.unlink()
                self.deleted.append(record)
            self.coordinate_file = None
            self._manifest()
            return record

    def settle_without_replay(self, valid_time, *, reason):
        """Settle a complete roster's hour with no aggregate: no product worker, reduction or renderer.

        The hour is complete (every member committed it) and publishes nothing of its own; its packs are retired
        as a replay retires them.  Used only when no map is asked and a member pool keeps the fields
        (HeadlineDiagnosticCollector._schedule_product).
        """
        with self._lock:
            valid = str(valid_time)
            frame = self.frames[valid]
            if frame["status"] != "pending" or frame["members_received"] != sorted(self.member_order):
                raise ValueError("probability frame requires exactly the complete requested member roster")
            frame.update(status="complete", products=[], maps=[], reason=str(reason))
            self._manifest()
            for pack in frame["packs"]:
                path = pack["path"]
                if path.is_file():
                    size = path.stat().st_size
                    path.unlink()
                    self.deleted.append({"path": self._relative(path), "bytes": size})
            self._manifest()
            return {k: v for k, v in frame.items() if k != "packs"}

    def for_members(self, order):
        """This domain's spool as a set of ``order`` alone (the members that finished), on the same frames and files.

        Its maps and files count those members only, and say how many were asked for ("9 of 10 members")."""
        import copy
        if not self.gpu_replay:
            self._ensure_coordinate_file()
        kept = [self.member_positions[member] for member in order]
        view = copy.copy(self)
        view._manifest = self._manifest
        view.members_planned = max(self.members, getattr(self, "members_planned", None) or 0)
        view.members, view.member_order = len(kept), tuple(order)
        view.member_positions = {member: position for position, member in enumerate(view.member_order)}
        # Each keeps the name it has beside the others. THE BREAKAGE THIS PREVENTS (24 Dec 2026): stamps and the paintball
        # key count by place, so with member 4 of ten lost the fifth member's storms stood under "Member 4".
        from woof.ensemble.batch_products import _stamp_order_numbers, _stamp_text
        rows = (self.member_metadata if len(self.member_metadata) == self.members else
                tuple({"member_id": member} for member in self.member_order))
        numbers = _stamp_order_numbers(rows)
        view.member_metadata = tuple(
            rows[position] if any(_stamp_text(rows[position].get(key)) for key in ("member_label", "label", "key", "member_tag"))
            else {**rows[position], "member_label": f"Member {numbers[position]}"} for position in kept)
        # Every member with a weight is lost: those left count the same. THE BREAKAGE THIS PREVENTS (24 Dec 2026): with
        # --family-weights ai=1,physics=0 and the AI members lost, the physics members' maps stopped on "not all zero".
        if all(row.get("weight") == 0 for row in view.member_metadata):
            view.member_metadata = tuple({key: value for key, value in row.items() if key != "weight"}
                                         for row in view.member_metadata)
        view.member_weights = roster_weights(view.member_order, view.member_metadata)
        return view

    def leave_out(self, order):
        """Hours the members outside ``order`` did not all reach, left with the packs of ``order`` alone; their times.

        An hour every member reached is drawn already, from all of them, and stays."""
        from woof.ensemble.batch_products import SIGN_FIELDS, frame_signs, merged_signs
        from woof.netcdf_bridge import open_dataset
        order, ready = set(order), []
        with self._lock:
            for valid, frame in self.frames.items():
                kept = [pack for pack in frame["packs"] if set(pack["member_ids"]) <= order]
                received = sorted(member for pack in kept for member in pack["member_ids"])
                if frame["status"] != "pending" or received != sorted(order):
                    continue
                left = [pack for pack in frame["packs"] if pack not in kept]
                held, signs = None, None
                for pack in kept:
                    # What the hour holds and shows follows the members it is drawn from, not the one left out.
                    with open_dataset(pack["path"]) as data:
                        names = {name for name in data.variables if name != "member_ids"}
                        held = names if held is None else held & names
                        signs = merged_signs(signs, frame_signs({name: np.asarray(data.variables[name][:], np.float32)
                                                                 for name in names.intersection(SIGN_FIELDS)}, np))
                asked = {request.field for request in self.requests}
                frame.update(packs=kept, members_received=received, member_order=[m for m in self.member_order if m in order],
                             members_left_out=[m for m in self.member_order if m not in order], signs=signs,
                             available_fields=sorted(held & asked), unavailable_fields=sorted(asked - held))
                ready.append(valid)
                self._manifest()
                for pack in left:
                    size = pack["path"].stat().st_size
                    pack["path"].unlink()
                    self.deleted.append({"path": self._relative(pack["path"]), "bytes": size})
            self._manifest()
        return ready

    def retire_pending_frame(self, valid_time, *, reason, status="incomplete"):
        """Finish roster accounting without publishing a partial probability."""
        if status not in ("incomplete", "unavailable"):
            raise ValueError("retired diagnostic frame status must be incomplete or unavailable")
        with self._lock:
            frame = self.frames[str(valid_time)]
            if frame["status"] == "complete":
                return
            frame.update(status=status, reason=str(reason), products=[], maps=[],
                product_availability=[dict(field=r.field, product=kind, status=status, reason=str(reason))
                    for r in self.requests for kind in ("mean", "spread", "min", "max", "finite_count",
                        *(("probability",) if r.thresholds else ()),
                        *(("percentile",) if r.percentiles else ()),
                        *(("pmm",) if r.field in ("refl", "rain_total") else ()),
                        *(("paintball",) if r.paintball else ()),
                        *(("spaghetti",) if r.spaghetti else ()),
                        *(("nmep",) if r.nmep_km else ()),
                        *(("lpmm",) if r.lpmm_km is not None else ()))])
            self._manifest()
            for pack in frame["packs"]:
                path = pack["path"]
                if path.is_file():
                    size = path.stat().st_size
                    path.unlink()
                    self.deleted.append({"path": self._relative(path), "bytes": size})
            self._manifest()

    def finish(self, valid_time, *, available_bytes, array_module=None,
               render_products=("mean", "spread", "min", "max", "prob", "paintball", "postage", "pmm", "spaghetti")):
        """Reduce one complete-roster frame and publish its finished Rust maps."""
        valid = str(valid_time)
        with self._lock:
            if valid in self._processing:
                raise ValueError("ensemble frame already has an active replay")
            self._processing.add(valid)
        try:
            # The durable pack roster is immutable after completion. Replay
            # borrows it without holding the manifest lock over CUDA work or
            # Rust rendering, so the next hour can commit concurrently.
            return self._finish(valid, available_bytes=available_bytes,
                                array_module=array_module, render_products=render_products)
        finally:
            with self._lock:
                self._processing.remove(valid)

    def _finish(self, valid_time, *, available_bytes, array_module=None,
                render_products=("mean", "spread", "min", "max", "prob", "paintball", "postage", "pmm", "spaghetti"),
                retire_diagnostics=True):
        from dataclasses import replace
        from woof import rustwx
        if array_module is None and self.gpu_replay:
            import cupy as array_module
        xp = array_module
        valid = str(valid_time)
        frame = self.frames[valid]
        if frame["status"] != "pending" or frame["members_received"] != sorted(self.member_order):
            raise ValueError("probability frame requires exactly the complete requested member roster")
        if self.gpu_replay:
            self.replay_memory_plan().admit(self.members, available_bytes=available_bytes)
        ny, nx = self.shape
        requests = tuple(r for r in self.requests if r.field in frame["available_fields"])
        from woof.ensemble.batch_products import frame_requests
        requests, left_out = frame_requests(requests, frame.get("signs"), valid_time=valid,
                                            start=getattr(self, "totals_since", None))
        if not requests:
            frame.update(status="complete", products=[], maps=[], product_availability=left_out)
            self._manifest()
            for pack in frame["packs"] if retire_diagnostics else ():
                path = pack["path"]
                size = path.stat().st_size
                path.unlink()
                self.deleted.append({"path": self._relative(path), "bytes": size})
            self._manifest()
            return {k: v for k, v in frame.items() if k != "packs"}
        # Percentiles (experimental) never cost the hour its other products. Fewer than PERCENTILE_MIN_MEMBERS members, a
        # failed percentile reduction or a failed percentile drawing leaves every other product file of the hour as the
        # switch-off hour writes it and lists percentile unavailable with the reason. THE BREAKAGE THIS PREVENTS (fold
        # check of 13 Dec 2026, L4 and L9): a percentile failure inside the in-run product step failed the hour's
        # whole product set; a two-member "10th percentile" was 0.9 min + 0.1 max under a percentile's name.
        from woof.ensemble.batch_products import PERCENTILE_MIN_MEMBERS
        percentile_reason = getattr(self, "percentile_unavailable", None)
        if any(r.percentiles for r in requests) and len(frame["members_received"]) < PERCENTILE_MIN_MEMBERS:
            percentile_reason = f"fewer than {PERCENTILE_MIN_MEMBERS} members ({len(frame['members_received'])})"
            requests = _without_percentiles(requests)
        # A spaghetti map draws each member's own line from its values, so a field asked for its lines and not its stamps
        # keeps the members' planes for the drawing too. THE BREAKAGE THIS CLOSES (24 Dec 2026): woof hex asks for no
        # stamps of the 2 m temperature below freezing (they are the temperature's own), and its freezing lines were lost.
        lines_only = tuple(r.field for r in requests
                           if r.spaghetti and not r.postage_stamp and "spaghetti" in render_products)
        requests = tuple(replace(r, postage_stamp=True) if r.field in lines_only else r for r in requests)
        started = time.perf_counter()
        try:
            outputs, requests, plan = self._reduce_frame(frame, requests, valid, available_bytes=available_bytes,
                                                         array_module=xp)
        except Exception as error:  # noqa: BLE001 - only the percentile part is retired; the rest is reduced again
            if not any(r.percentiles for r in requests):
                raise
            percentile_reason = f"the percentile reduction failed: {type(error).__name__}: {error}"
            _note_once(self, ("percentile-reduction", valid), f"ensemble percentiles at {valid}: {percentile_reason}")
            outputs, requests, plan = self._reduce_frame(frame, _without_percentiles(requests), valid,
                                                         available_bytes=available_bytes, array_module=xp)
        # The neighbourhood products: the Rust reducer makes the chances within a distance (NMEP) with the rest; the
        # localized PMM, and the chances of a renderer without them, are GPU reductions over the whole grid.
        neighbourhood = tuple(r for r in requests if r.nmep_km or r.lpmm_km is not None)
        render_products = tuple(render_products) + tuple(kind for kind, asked in (
            ("nmep", any(r.nmep_km for r in neighbourhood)),
            ("lpmm", any(r.lpmm_km is not None for r in neighbourhood))) if asked and kind not in render_products
            and render_products)  # none asked (WOOF_ENSEMBLE_MAPS=none) stays none
        on_card = tuple(r for r in neighbourhood if r.lpmm_km is not None
                        or (r.nmep_km and f"{r.field}:nmep" not in outputs))
        if on_card:
            self._neighbourhood_replay(frame, on_card, outputs, available_bytes=available_bytes)
        reduction_seconds = time.perf_counter() - started
        metadata = {r.field: SimpleNamespace(shape=(self.members,) + self.shape) for r in requests}
        product = SimpleNamespace(calls=1, _xp=np, fields=metadata, requests=requests,
            members=self.members, outputs=outputs, member_order=self.member_order, member_weights=self.member_weights,
            member_metadata=self.member_metadata, left_out=tuple(left_out), lines_only=lines_only)
        token = valid.replace(":", "-").replace("/", "-").replace("\\", "-")
        directory = self.root / self.domain / "ensemble" / "products"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"ensemble_{token}.nc"
        pending = path.with_suffix(".nc.pending")
        started = time.perf_counter()
        # Member planes belong to the private render cache. The public
        # aggregate contains only statistics, probabilities and membership.
        public = SimpleNamespace(**vars(product))
        public.requests = tuple(replace(r, postage_stamp=False) for r in requests)
        event_attrs = {}
        from woof.ensemble.ice_accretion import CONTRACT as ICE_CONTRACT, FIELDS as ICE_FIELDS
        if any(r.field in (*ICE_FIELDS, "freezing_rain_rate") for r in requests):
            event_attrs["ice_accretion_sampling"] = json.dumps({**ICE_CONTRACT,
                "intervals_hours": frame.get("ice_sampling_intervals_hours", [])}, sort_keys=True)
        if self.member_order != tuple(range(self.members)) or self.member_metadata:
            event_attrs.update(ensemble_member_order=json.dumps(self.member_order),
                              ensemble_member_metadata=json.dumps(self.member_metadata, sort_keys=True))
        if self.events:
            event_attrs["ensemble_events"] = json.dumps(self.events, sort_keys=True)
        # getattr: a spool the isolated product worker rebuilds attribute by attribute (product_worker.py) carries it
        # only when the parent's request names it. THE BREAKAGE THIS PREVENTS (12 Dec 2026): every
        # member forecast's in-forecast product consumer raised "'NativeDiagnosticSpool' object has no
        # attribute 'totals_since'" here and the ensemble failed.
        totals_since = getattr(self, "totals_since", None)
        if totals_since is not None:
            event_attrs["totals_since"] = totals_since
        # When each running maximum began (rotation, hail, lightning): the frame's own record, so the isolated worker,
        # a resumed run and this process title them alike.
        from woof.ensemble.maxima_periods import attribute as maxima_attribute
        event_attrs.update(maxima_attribute(frame.get("maxima_since"), {r.field for r in requests}))
        # An hour drawn from the members that finished: the maps say "9 of 10 members" (rw-wrfbatch roster_words).
        planned = getattr(self, "members_planned", None)
        if planned is not None:
            event_attrs["ensemble_members_planned"] = planned
        write_product_frame(pending, public, valid_time=valid, latitude=self.latitude, longitude=self.longitude,
                            global_attrs=event_attrs or None)
        pending.replace(path)
        render_source = None
        # The stamps are the members' planes, and a spaghetti map draws each member's own line from its plane.
        if any(r.postage_stamp for r in requests) and ("postage" in render_products or "spaghetti" in render_products):
            scratch = frame["packs"][0]["path"].parent
            render_source = scratch / "aggregate-render-source.nc"
            if render_source.exists():
                raise FileExistsError("private render source already exists; an unowned cache cannot be replaced")
            write_product_frame(render_source, product, valid_time=valid,
                                latitude=self.latitude, longitude=self.longitude, global_attrs=event_attrs or None)
        write_seconds = time.perf_counter() - started
        started = time.perf_counter()
        # No product kind asked (WOOF_ENSEMBLE_MAPS=none, production.py): the aggregate frame is written, no map drawn.
        # The percentile maps are a second drawing of the same file, so the first is the switch-off drawing exactly and a
        # percentile failure takes nothing else with it.
        main_products = tuple(kind for kind in render_products if kind != "percentile")
        # (The lambda's own render_products is the kinds of one drawing.)
        draw = lambda render_products: rustwx.run_ensemble_product_renderer(self.renderer, render_source or path,
            out_dir=self.root / "maps", fields=tuple(r.field for r in requests),
            domain=self.domain, products=render_products, source_label=self.source_label)
        maps, transcript = draw(main_products) if main_products else ([], "")
        if "percentile" in render_products and any(f"{r.field}:percentile" in outputs for r in requests):
            try:
                drawn, text = draw(("percentile",))
                maps, transcript = list(maps) + list(drawn), transcript + text
            except Exception as error:  # noqa: BLE001 - the hour keeps every other product as the switch off has it
                percentile_reason = f"the percentile maps failed: {type(error).__name__}: {error}"
                _note_once(self, ("percentile-drawing", valid), f"ensemble percentiles at {valid}: {percentile_reason}")
                self._remove_percentile_maps(valid)
                for key in [key for key in outputs if key.endswith((":percentile", ":percentiles"))]:
                    del outputs[key]
                requests = _without_percentiles(requests)
                public.requests, public.outputs = tuple(replace(r, postage_stamp=False) for r in requests), outputs
                write_product_frame(pending, public, valid_time=valid, latitude=self.latitude,
                                    longitude=self.longitude, global_attrs=event_attrs or None)
                pending.replace(path)
        frame.update(status="complete", products=[self._relative(path)], maps=[self._relative(p) for p in maps],
            reduction_seconds=reduction_seconds, write_seconds=write_seconds,
            render_seconds=time.perf_counter() - started, renderer_transcript=transcript,
            weighting=weight_receipt(self.member_order, self.member_weights, frame["members_received"]),
            product_availability=[dict(field=r.field, product=kind, status="complete",
                **weight_receipt(self.member_order, self.member_weights, frame["members_received"]))
                for r in requests for kind in ("mean", "spread", "min", "max", "probability", "pmm", "paintball", "spaghetti",
                                               "nmep", "lpmm", "percentile")
                if f"{r.field}:{kind}" in outputs] + _percentile_unavailable_rows(percentile_reason, requests)
                + _gust_unavailable_rows(getattr(self, "gust_unavailable", None), self.requests, requests)
                + _severe_unavailable_rows(getattr(self, "severe_unavailable", None), self.requests, requests)
                + left_out,
            replay_backend="cuda_reference" if self.gpu_replay else "rust_cpu",
            gpu_replay_required_bytes=self.replay_memory_plan().required_bytes(self.members) if self.gpu_replay else 0,
            host_product_payload_bytes=sum(a.nbytes for a in outputs.values()),
            host_extra_replay_cache_bytes=0 if all(r.postage_stamp for r in requests) else self.members * ny * nx * 4)
        self._manifest()
        if render_source is not None:
            size = render_source.stat().st_size
            render_source.unlink()
            self.deleted.append({"path": self._relative(render_source), "bytes": size})
        for pack in frame["packs"] if retire_diagnostics else ():
            path = pack["path"]
            size = path.stat().st_size
            path.unlink()
            self.deleted.append({"path": self._relative(path), "bytes": size})
        self._manifest()
        return {k: v for k, v in frame.items() if k != "packs"}

    def _reduce_frame(self, frame, requests, valid, *, available_bytes, array_module):
        """(outputs, requests, plan) of one complete hour: the CUDA reference replay or the Rust CPU reducer."""
        from dataclasses import replace
        from woof import rustwx
        plan = product_memory_plan(requests, {r.field: self.shape for r in requests},
                                   members=self.members, include_pmm=True)
        if self.gpu_replay:
            return self._gpu_reference_replay(frame, requests, plan, available_bytes=available_bytes,
                                              array_module=array_module), requests, plan
        native = rustwx.ensemble_neighbourhood_native(self.renderer)
        plain = tuple(replace(r, lpmm_km=None) if native and r.nmep_km else without_neighbourhood(r) for r in requests)
        outputs, retired = rustwx.reduce_ensemble_diagnostics(self.renderer,
            packs=frame["packs"], member_order=self.member_order, shape=self.shape,
            valid_time=valid, requests=plain, inventory=(plan if plain == requests else product_memory_plan(
                plain, {r.field: self.shape for r in plain}, members=self.members,
                include_pmm=True)).inventory(self.members),
            scratch_directory=frame["packs"][0]["path"].parent,
            **({"member_weights": self.member_weights} if self.member_weights is not None else {}))
        self.deleted.extend({"path": self._relative(row["path"]), "bytes": row["bytes"]} for row in retired)
        return outputs, requests, plan

    def _remove_percentile_maps(self, valid):
        """Delete the ens_pct maps of this hour a failed percentile drawing left behind (its own output only)."""
        stamp = str(valid).replace(":", "_").replace("/", "_")
        folder = self.root / "maps" / self.domain
        for path in sorted(folder.glob("ens_pct*/*/*.png")) if folder.is_dir() else ():
            if path.name.endswith(f"_{stamp}.png"):
                path.unlink()
                for parent in (path.parent, path.parent.parent):
                    try:
                        parent.rmdir()
                    except OSError:
                        break

    def finish_in_subprocess(self, valid_time, *, available_bytes, consumer,
                render_products=("mean", "spread", "min", "max", "prob", "paintball", "postage", "pmm", "spaghetti")):
        """Keep product writing, hashes and render orchestration off forecast GIL."""
        from copy import deepcopy
        from woof.ensemble.product_worker import REQUEST_SCHEMA, RESULT_SCHEMA, _owned_path, _identity, _signature
        valid = str(valid_time)
        coordinate = self._ensure_coordinate_file()
        with self._lock:
            if valid in self._processing:
                raise ValueError("ensemble frame already has an active replay")
            original = self.frames[valid]
            if original["status"] != "pending" or original["members_received"] != sorted(self.member_order):
                raise ValueError("probability frame requires exactly the complete requested member roster")
            frame = deepcopy(original)
            self._processing.add(valid)
        root = self.root.resolve()
        completed = False
        directory = None
        try:
            directory = Path(tempfile.mkdtemp(prefix="product-process-", dir=frame["packs"][0]["path"].parent))
            request_path, result_path, log_path = (directory / name for name in ("request.json", "result.json", "worker.log"))
            coordinate["path"] = str(root / coordinate["path"])
            for pack in frame["packs"]:
                pack["path"] = str(Path(pack["path"]).resolve())
            request = {"schema": REQUEST_SCHEMA, "parent_pid": os.getpid(), "root": str(root),
                "domain": self.domain, "valid_time": valid, "shape": list(self.shape),
                "member_order": list(self.member_order), "member_metadata": list(self.member_metadata),
                "requests": [row.describe() for row in self.requests], "events": self.events,
                "coordinate_file": coordinate, "frame": frame, "tile_rows": self.tile_rows,
                "available_bytes": int(available_bytes), "renderer": str(self.renderer.resolve()),
                "render_products": list(render_products)}
            if getattr(self, "source_label", None) is not None:
                request["source_label"] = self.source_label
            if getattr(self, "totals_since", None) is not None:
                # The isolated worker titles the totals with their period as the parent would.
                request["totals_since"] = self.totals_since
            if getattr(self, "members_planned", None) is not None:
                request["members_planned"] = self.members_planned
            if getattr(self, "percentile_unavailable", None) is not None:
                request["percentile_unavailable"] = self.percentile_unavailable
            if getattr(self, "gust_unavailable", None) is not None:
                request["gust_unavailable"] = self.gust_unavailable
            if getattr(self, "severe_unavailable", None) is not None:
                request["severe_unavailable"] = self.severe_unavailable
            request_path.write_text(json.dumps(request, sort_keys=True) + "\n", encoding="utf-8")
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", GPUWM_NO_LOCAL_GPU="1")
            consumer.run_owned([sys.executable, "-m", "woof.ensemble.product_worker",
                str(request_path), "--result", str(result_path)], environment=environment, log_path=log_path)
            if result_path.is_symlink():
                raise ValueError("isolated ensemble result cannot be a symlink")
            result = json.loads(result_path.read_text(encoding="utf-8"))
            row = result.get("row", {})
            if (result.get("schema") != RESULT_SCHEMA or result.get("domain") != self.domain
                    or result.get("valid_time") != valid or row.get("valid_time") != valid
                    or row.get("status") != "complete" or row.get("members_received") != sorted(self.member_order)):
                raise ValueError("isolated ensemble result changed its committed hour or roster")
            expected_paths = set(row.get("products", ())) | set(row.get("maps", ()))
            records = result.get("artifactRecords", ())
            if (len(records) != len(expected_paths)
                    or {record.get("path") for record in records} != expected_paths):
                raise ValueError("isolated ensemble result omitted product hashes")
            for record in records:
                _identity(_owned_path(root, record.get("path")), expected=record)
            signatures = {pack["path"]: _identity(pack["path"], expected=pack)[1]
                for pack in original["packs"]}
            with self._lock:
                if self.frames[valid] is not original or original["status"] != "pending":
                    raise ValueError("isolated ensemble hour authority changed during replay")
                original.update(row)
                self.deleted.extend(result.get("deletedScratch", ()))
                self._manifest()
                for pack in original["packs"]:
                    path = pack["path"]
                    if _signature(path.stat()) != signatures[path]:
                        raise ValueError("diagnostic spill changed before verified retirement")
                    size = path.stat().st_size
                    path.unlink()
                    self.deleted.append({"path": self._relative(path), "bytes": size})
                self._manifest()
            completed = True
            return row
        finally:
            try:
                if directory is not None:
                    paths = (request_path, result_path, result_path.with_suffix(".json.pending"))
                    for path in (*paths, *((log_path,) if completed else ())):
                        if path.is_file() and not path.is_symlink():
                            size = path.stat().st_size
                            path.unlink()
                            self.deleted.append({"path": self._relative(path), "bytes": size})
                    if completed:
                        directory.rmdir()
            finally:
                with self._lock:
                    self._processing.remove(valid)

    def _neighbourhood_replay(self, frame, requests, outputs, *, available_bytes):
        """NMEP and LPMM of the committed packs on this process's GPU.

        These are whole-grid reductions (a disc crosses every row tile), so the
        complete member field of one request is resident at a time. A process
        without a card stops here with one line; there is no CPU fallback.
        """
        from woof import rustwx
        from woof.ensemble.batch_products import reduce_neighbourhood
        fields = ", ".join(r.field for r in requests)
        try:
            import cupy as cp
            cards = int(cp.cuda.runtime.getDeviceCount())
        except Exception as error:  # no driver, no device, CUDA_VISIBLE_DEVICES=""
            cards, reason = 0, type(error).__name__
        else:
            reason = "no visible device"
        if not cards:
            raise RuntimeError(f"NMEP/LPMM for {fields} run on the GPU and this product process has none "
                               f"({reason}); finish the frame where a card is visible, or drop nmep_km/lpmm_km")
        ny, nx = self.shape
        for request in requests:
            planes = ((len(request.nmep_km) * len(request.thresholds) * 4 if request.nmep_km else 0)
                      + (12 if request.lpmm_km is not None else 0))
            need = self.members * ny * nx * 4 + planes * ny * nx
            if need > available_bytes:
                raise MemoryError(f"NMEP/LPMM for {request.field} need {need} device bytes; {available_bytes} are available")
            stack = np.empty((self.members, ny, nx), np.float32)
            for pack in frame["packs"]:
                words = rustwx.read_ensemble_diagnostic_rows(self.renderer, pack["path"], request.field, row=0, rows=ny)
                if words.shape != (len(pack["member_ids"]), ny, nx):
                    raise ValueError("native diagnostic replay does not match the submitted member pack")
                for local, member in enumerate(pack["member_ids"]):
                    stack[self.member_positions[member]] = words[local]
            device = cp.asarray(stack)
            for name, array in reduce_neighbourhood(device, request, cp, member_weights=self.member_weights).items():
                outputs[name] = cp.asnumpy(array)
            del device, stack
        cp.cuda.get_current_stream().synchronize()

    def _gpu_reference_replay(self, frame, requests, plan, *, available_bytes, array_module):
        """Keep the existing CUDA implementation only as an exact test oracle."""
        from dataclasses import replace
        from woof import rustwx
        xp = array_module
        ny, nx = self.shape
        # The chances within a distance (NMEP) and the localized PMM are whole-grid reductions this replay does not make:
        # their rows are left out, so the frame's neighbourhood pass (_neighbourhood_replay) makes them on the card.
        # THE BREAKAGE THIS PREVENTS (hex zoom ensemble, 21 Dec 2026): every inventory row was allocated here unfilled,
        # and the frame took the presence of "<field>:nmep" for done, so uh01, uh02 and uh03 (NMEP and no LPMM) kept
        # uninitialised memory and the frame was refused as "probability ... outside [0,1]".
        neighbourhood = (":nmep", ":lpmm", ":lpmm_order")
        outputs = {row["name"]: np.empty(row["shape"], dtype=row["dtype"])
                   for row in plan.inventory(self.members) if not row["name"].endswith(neighbourhood)}
        for request in requests:
            if request.thresholds:
                outputs[f"{request.field}:thresholds"][:] = request.thresholds
            if request.percentiles:
                outputs[f"{request.field}:percentiles"][:] = request.percentiles
            rows = min(self.tile_rows, ny)
            values = xp.empty((self.members, rows, nx), dtype=np.float32)
            tile_request = without_neighbourhood(replace(request, postage_stamp=False))
            tile = prepare_product_frame({request.field: values}, (tile_request,),
                available_bytes=available_bytes - ((values.nbytes + 511) // 512) * 512, array_module=xp,
                member_weights=self.member_weights)
            # One typed read per field/pack avoids launching a decoder for
            # every row tile. This cache is at most one complete 2-D field
            # when postage is disabled; with postage it reuses its ledgered
            # headline cache. Forecast volumes never enter this replay.
            member_cache = outputs.get(f"{request.field}:members")
            if member_cache is None:
                member_cache = np.empty((self.members, ny, nx), np.float32)
            for pack in frame["packs"]:
                words = rustwx.read_ensemble_diagnostic_rows(self.renderer, pack["path"], request.field, row=0, rows=ny)
                if words.shape != (len(pack["member_ids"]), ny, nx):
                    raise ValueError("native diagnostic replay does not match the submitted member pack")
                for local, member in enumerate(pack["member_ids"]):
                    member_cache[self.member_positions[member]] = words[local]
            if request.field in ("refl", "rain_total"):
                from woof.ensemble.batch_products import counted_values, probability_matched_mean
                stack = counted_values(request.field, xp.asarray(member_cache), xp)
                outputs[f"{request.field}:pmm"][:] = xp.asnumpy(probability_matched_mean(
                    stack, (xp.mean(stack, axis=0) if self.member_weights is None or len(set(self.member_weights)) == 1 else
                        xp.sum(stack.astype(xp.float64) * xp.asarray([w/max(self.member_weights) for w in self.member_weights], dtype=xp.float64)[:,None,None], axis=0) / sum(w/max(self.member_weights) for w in self.member_weights)),
                    xp, self.member_weights))
            step = rows - 1 if request.spaghetti else rows
            for start in range(0, ny, step):
                count = min(rows, ny - start)
                if request.spaghetti and count == 1 and start > 0:
                    break
                values.fill(0)
                for member in range(self.members):
                    values[member, :count].set(member_cache[member, start:start + count])
                tile()
                for kind in ("mean", "spread", "min", "max", "finite_count", "probability", "paintball", "percentile"):
                    name = f"{request.field}:{kind}"
                    if name in tile.outputs:
                        outputs[name][..., start:start + count, :] = xp.asnumpy(tile.outputs[name])[..., :count, :]
                if request.spaghetti:
                    outputs[f"{request.field}:spaghetti"][..., start:start + count - 1, :] = xp.asnumpy(tile.outputs[f"{request.field}:spaghetti"])[..., :count - 1, :]
            del tile, values, member_cache, words
        xp.cuda.get_current_stream().synchronize()
        return outputs


_HEADLINE_SOURCE = r'''
extern "C" __global__ void ensemble_headline_diagnostics(
    const float *u, const float *v, const float *t, const float *q, const float *p,
    const float *rainnc, const float *rainc, const float *rainsh,
    const float *initial, float *wind, float *cumulative, float *rain,
    float *dewpoint, float *humidity, unsigned long long cells,
    int has_wind, int has_humidity, int has_rainc, int has_rainsh, int subtract_initial) {
    unsigned long long cell = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cells) return;
    if (has_wind) wind[cell] = __fsqrt_rn(__fadd_rn(__fmul_rn(u[cell], u[cell]), __fmul_rn(v[cell], v[cell])));
    float total = __fadd_rn(rainnc[cell], has_rainc ? rainc[cell] : 0.0f);
    total = __fadd_rn(total, has_rainsh ? rainsh[cell] : 0.0f);
    cumulative[cell] = total;
    rain[cell] = fmaxf(0.0f, subtract_initial ? __fsub_rn(total, initial[cell]) : total);
    if (has_humidity) {
        // The surface equations are the production Rust import's f64 DAG.
        // CUDA log/exp are library calls, not transcribed libm source.
        // Q2 is a mixing ratio: e = w p / (0.622 + w). The specific-humidity
        // form (0.622 + 0.378 w) read Td2 0.1-0.25 K moist
        // (lane/dewpoint-mixing-ratio).
        double moisture = (double)q[cell], pressure = (double)p[cell];
        double vapor = __ddiv_rn(__dmul_rn(moisture, pressure), __dadd_rn(0.622, moisture));
        float missing = __int_as_float(0x7fc00000);
        if (!isfinite(q[cell]) || !isfinite(p[cell]) || q[cell] <= 0.0f || p[cell] <= 0.0f)
            dewpoint[cell] = missing;
        else {
            double logarithm = log(__ddiv_rn(fmax(vapor, 1.0), 611.2));
            double td = __ddiv_rn(__dmul_rn(243.5, logarithm), __dsub_rn(17.67, logarithm));
            dewpoint[cell] = __double2float_rn(__dadd_rn(td, 273.15));
            // Never above the 2 m temperature, as the Rust import makes it (screen_dewpoint_k).
            if (dewpoint[cell] > t[cell]) dewpoint[cell] = t[cell];
        }
        if (!isfinite(t[cell]) || !isfinite(q[cell]) || !isfinite(p[cell]) || t[cell] <= 0.0f)
            humidity[cell] = missing;
        else {
            double temperature = __dsub_rn((double)t[cell], 273.15);
            double saturation = __dmul_rn(611.2, exp(__ddiv_rn(__dmul_rn(17.67, temperature), __dadd_rn(temperature, 243.5))));
            double rh = __ddiv_rn(__dmul_rn(100.0, vapor), saturation);
            humidity[cell] = isnan(rh) ? missing : __double2float_rn(fmin(fmax(rh, 0.0), 100.0));
        }
    }
}
extern "C" __global__ void ensemble_headline_rain_difference(
    const float *current, const float *earlier, float *result, unsigned long long cells) {
    unsigned long long cell = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell < cells) result[cell] = fmaxf(0.0f, __fsub_rn(current[cell], earlier[cell]));
}
extern "C" __global__ void ensemble_headline_composite(
    const float *volume, float *result, unsigned long long cells, int levels,
    unsigned long long level_stride) {
    unsigned long long cell = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cells) return;
    float maximum = __int_as_float(0x7fc00000);
    for (int level = 0; level < levels; ++level) {
        float value = volume[(unsigned long long)level * level_stride + cell];
        if (isfinite(value)) maximum = isnan(maximum) ? value : fmaxf(maximum, value);
    }
    result[cell] = maximum;
}
'''


_HOUR_US = 3_600_000_000
#: Every rain window of the default table and its hours: each frame's own up to six, the long ones every sixth hour.
RAIN_WINDOWS = {"qpf_1h": 1, "qpf_3h": 3, "qpf_6h": 6, **LONG_RAIN_WINDOWS}
#: A member's counters are kept at every frame for this long; past it, only at the endpoints of the long windows.
_RAIN_KEEP_US = 6 * _HOUR_US


def _long_window_endpoint(earlier, tick):
    """Is the counter at ``earlier`` still the start of a 24 h or 48 h window made at or after ``tick``?

    One plane every six hours for two days: eight a member (61 MB for 1.9 million cells), not one an output."""
    return earlier % (LONG_WINDOW_EVERY_HOURS * _HOUR_US) == 0 and earlier >= tick - max(
        LONG_RAIN_WINDOWS.values()) * _HOUR_US


def _rain_windows(tick, history):
    """``(field, first tick)`` of each rain window that ends at ``tick`` and whose first counter is held."""
    out = []
    for name, hours in RAIN_WINDOWS.items():
        earlier = tick - hours * _HOUR_US
        if name in LONG_RAIN_WINDOWS and tick % (LONG_WINDOW_EVERY_HOURS * _HOUR_US):
            continue
        if earlier >= 0 and earlier in history:
            out.append((name, earlier))
    return out


def headline_diagnostic_memory_plan(shape, *, refl_levels=0, host_inputs=False):
    """Preallocated ordinary-member diagnostic buffers and host-frame uploads."""
    from woof.ensemble.batch_storage import BatchArraySpec, BatchMemoryPlan
    shape = tuple(shape)
    fields = ("wind10", "cumulative", "rain_total", "dewpoint2", "humidity2",
              "refl", "initial", "earlier", *RAIN_WINDOWS, "visibility", "fog_flag")
    specs = [BatchArraySpec(f"headline:{name}", shape, "shared") for name in fields]
    from woof.ensemble.visibility import INPUT_NAMES
    specs.extend(BatchArraySpec(f"headline:visibility:{name}", (3,) + shape, "shared")
                 for name in INPUT_NAMES)
    if host_inputs:
        specs.extend(BatchArraySpec(f"headline:input:{name}", shape, "shared")
                     for name in ("U10", "V10", "T2", "Q2", "PSFC", "RAINNC", "RAINC", "RAINSH"))
        if refl_levels:
            specs.append(BatchArraySpec("headline:input:REFL_10CM", (refl_levels,) + shape, "shared"))
    return BatchMemoryPlan(tuple(specs), reserved_bytes=0)


class HeadlineDiagnosticCollector:
    """Commit ordinary diagnostics and drain complete hours independently.

    The callback borrows only the real physics/output diagnostics. It never
    reads a stale resident state for a streamed domain or changes stepping.
    All derived member fields and ensemble reductions run on the GPU.
    """

    #: {member id: {field: the times its running maximum was started again at}}, set by a caller whose model does not do
    #: that at the frames it hands over (woof hex: at its diagnostics files; or some hours of many). None: at each frame.
    member_window_times = None

    def __init__(self, root, *, members, renderer, start_time, requests=None,
                 thresholds=None, comparison=None, keep_member_files=False, available_bytes=None,
                 tile_rows=32, render_products=("mean", "spread", "min", "max", "prob", "paintball", "postage", "pmm", "spaghetti"),
                 events=None, array_module=None, member_order=None, member_metadata=(),
                 retain_member_diagnostics=False, defer_replay=False, gpu_replay=False, resume=False,
                 member_pool=None,
                 columns_end_time=None, masked_rain_counters=False, source_label=None, experimental=False,
                 percentile=None, gust=None, severe=None, starts=(), members_planned=None):
        if array_module is None:
            import cupy as array_module
        self.xp, self.root, self.members = array_module, Path(root), index(members)
        self.member_order = _member_order(self.members, member_order)
        self.member_metadata = tuple(member_metadata)
        self.member_weights = roster_weights(self.member_order, self.member_metadata)
        self.member_archive = None
        self.cyclone_request = None
        self.cyclone_captures = {}
        self.cyclone_swaths = {}
        self.renderer, self.start_time = Path(renderer), start_time
        # NumPy is the explicit host-only planning facade. Real collectors
        # require the native CPU contract before a member starts stepping.
        if not gpu_replay and array_module is not np:
            from woof import rustwx
            rustwx.require_ensemble_diagnostic_reducer(self.renderer)
        if retain_member_diagnostics:
            from woof.ensemble.member_diagnostics import MemberDiagnosticArchive
            self.member_archive = MemberDiagnosticArchive(self.root,
                member_order=self.member_order, member_metadata=self.member_metadata, start_time=start_time,
                **({"resume": True} if resume else {}))
        # experimental: accepted for callers that still name the winter fields' old opt-in; they are in every run.
        self.requests = tuple(requests) if requests is not None else default_product_requests(
            PRODUCT_THRESHOLDS, thresholds=thresholds, comparison=comparison)[0]
        # The chance of each reflectivity, rain and updraft-helicity event within 40 km (25 miles) of a point, beside
        # its chance at the point: attached to each domain's own grid (_domain_requests). A caller that hands over its
        # own requests has named what it wants.
        self.neighbourhood = requests is None and array_module is not np
        self.events = {str(name): tuple(conditions) for name, conditions in (events or {}).items()}
        for name, conditions in self.events.items():
            if not conditions or any(not isinstance(c, ThresholdCondition) for c in conditions):
                raise ValueError(f"{name} compound event needs ThresholdCondition terms")
            for condition in conditions:
                if condition.field not in PRODUCT_THRESHOLDS or condition.units != PRODUCT_THRESHOLDS[condition.field][0]:
                    raise ValueError("compound conditions must use declared headline fields and their stored units")
            if name not in {r.field for r in self.requests}:
                self.requests += (FieldProducts(name, "1", (0.5,), paintball=True, postage_stamp=True),)
        self.keep_member_files = bool(keep_member_files)
        self.available_bytes = available_bytes
        self.tile_rows = tile_rows
        self.render_products = tuple(render_products)
        # percentile (experimental, opt-in; the `percentile` products keyword, production.products_percentile, or the
        # `percentile` map kind in render_products): the 10th, 25th, 50th, 75th and 90th percentiles across members of
        # the rain windows, the rain total, 10 m wind and gust (batch_products.PERCENTILE_LEVELS), drawn as
        # ens_pct<NN>_<field>. Made only when this build's rw_ensbatch says it reduces and draws them (the `percentile`
        # token of --ensemble-products-abi); an older one leaves every other product as it was and lists the
        # percentiles unavailable with the reason. `self.percentile` says the switch is on (the in-run gust reads it).
        if percentile is None:
            # Unsaid: the host switch WOOF_ENSEMBLE_PERCENTILES (production.products_percentile), off when unset.
            from woof.ensemble.production import products_percentile
            percentile = products_percentile(self.render_products) if self.render_products else False
        self.percentile = bool(percentile) or "percentile" in self.render_products
        self.percentile_unavailable = None
        if self.percentile:
            if array_module is not np:
                from woof import rustwx
                self.percentile_unavailable = rustwx.ensemble_percentile_unavailable(self.renderer)
            if self.percentile_unavailable is None:
                from woof.ensemble.batch_products import PERCENTILE_LEVELS, with_percentile_products
                from woof.ensemble.production import percentile_levels
                # The host's level list (WOOF_ENSEMBLE_PERCENTILES=10,50,90) when it names one, else every level.
                self.requests = with_percentile_products(self.requests, levels=percentile_levels() or PERCENTILE_LEVELS)
                if self.render_products and "percentile" not in self.render_products:
                    self.render_products += ("percentile",)  # no maps asked (none) stays none
            else:
                self.render_products = tuple(kind for kind in self.render_products if kind != "percentile")
        self.spools, self.workspaces, self.rain_history, self.cohorts = {}, {}, {}, {}
        from woof.ensemble.ice_accretion import SavedFrameIce
        self.ice = SavedFrameIce(self.xp)
        from woof.ensemble.precip_type import SavedFramePrecipType
        self.ptype = SavedFramePrecipType(self.xp)
        self.rain_initial_ticks = {}
        self.rain_relocations = []
        self.masked_rain_counters = bool(masked_rain_counters)
        self.rain_masks = {}
        # The words in the source slot of every ensemble map (for example the init and member count of a hex
        # ensemble); None keeps the renderer stamp.
        self.source_label = source_label
        # The maps' source line when the caller names none: what the members started from.
        self.starts = tuple(starts)
        from woof.start_labels import ensemble_label
        self.map_label = source_label if source_label is not None else ensemble_label(self.starts)
        self.output_ticks = set()
        self.member_files = []
        self._lock = threading.RLock()
        self._kernels = {}
        self._events = {}
        self._resume_output_ticks, self._resume_rain_ticks = set(), {}
        from woof.ensemble.product_consumer import DiagnosticProductConsumer
        from woof.ensemble.history_ledger import EnsembleHistoryLedger
        self.gpu_replay = bool(gpu_replay)
        self.product_consumer = DiagnosticProductConsumer(self.xp, gpu_replay=self.gpu_replay)
        self.history_ledger = EnsembleHistoryLedger(self.root, member_order=self.member_order, resume=resume)
        self.defer_replay = bool(defer_replay)
        self.member_pool = None if member_pool is None else Path(member_pool)
        #: Each member's any-point column store (rw-store v2), written as its frames land
        #: (:class:`woof.live_columns.MemberColumns`); armed on the first member frame, off with WOOF_COLUMNS=off.
        self.member_columns = None
        self._columns_end_time = columns_end_time
        # Each member's 10 m gust, made on the GPU from its own frame (woof.ensemble.gust, the single-run map's
        # formula), so the table's gust rows are drawn. THE BREAKAGE THIS CLOSES (20 Dec 2026 list): it followed the
        # percentile switch, and an ordinary ensemble had no gust map at all. gust=False leaves it out: nothing is then
        # compiled, allocated or run for it, and a member writing no GUST or WIND_GUST lists gust unavailable.
        self.gust = gust is None or bool(gust)
        # Why the members' gust stopped for this run, or None (_contain_gust_failure).
        self.gust_unavailable = None
        # Each member's CAPE, helicity, shear, tornado parameter, sea-level pressure and 500 hPa height, made on the GPU
        # from its own column at whole hours (woof.ensemble.severe). severe=False leaves them out: nothing is then
        # compiled, allocated or run for them, and each hour lists them unavailable.
        self.severe = severe is None or bool(severe)
        self.severe_unavailable = None
        # The size of the set where some of it did not finish before these members came here (woof hex draws its maps once
        # every forecast has ended): the maps say "7 of 8 members".
        self.members_planned = None if members_planned is None or int(members_planned) <= self.members else int(members_planned)

    def _member_column_frame(self, *, state, streamed, fields, metadata, valid_time, domain, member_id, planes=None):
        """Queue this member frame for its column store when it is due. Never raises into the member.

        ``planes``: 2-D planes ``rw_soundings`` stores as they are, by the column frame's name: the winter collectors'
        running totals at this frame (:data:`woof.live_columns.WINTER_TOTALS`) and the composite reflectivity (``REFC``)."""
        if self.xp is np:      # the host-only planning facade carries no model state
            return
        try:
            if self.member_columns is None:
                from woof.live_columns import MemberColumns, columns_enabled
                if not columns_enabled():
                    self.member_columns = False
                    return
                attrs = {"SIMULATION_START_DATE": self.start_time.strftime("%Y-%m-%d_%H:%M:%S")}
                if self.source_label:
                    attrs["GPUWM_INITIAL_CONDITION_SOURCE"] = str(self.source_label)
                self.member_columns = MemberColumns(self.root, end_time=self._columns_end_time, run_attrs=attrs)
            if self.member_columns:
                self.member_columns.submit(member=f"member-{index(member_id):04d}", domain=domain,
                    valid_time=valid_time, state=None if streamed is not None else state,
                    streamed_fields=fields if streamed is not None else None, metadata=metadata,
                    extra=planes or None)
        except Exception as error:  # noqa: BLE001 - a store never stops a member
            print(f"member columns: frame not queued: {type(error).__name__}: {error}", file=sys.stderr, flush=True)

    def stop_member_columns(self):
        columns, self.member_columns = self.member_columns, False
        if columns:
            self._member_columns_summary = columns.stop()
        return getattr(self, "_member_columns_summary", None)

    def save_resume(self, *, timeout=60, defer_manifests=False):
        with self.checkpoint_hold():
            # The hold takes the collector lock and every spool lock, so no
            # member submits and no product-worker commit lands (it takes its
            # spool's lock) while the state is saved: one moment, without
            # waiting for the product consumer. A frame being drawn is saved as
            # a complete roster still pending, its packs sealed with it, and a
            # resumed run schedules it again (collector_resume.restore), as it
            # does any complete roster a stop left undrawn. In-process GPU
            # replay (gpu_replay) updates its frame and retires its packs
            # outside the spool lock, so on that path the hold is the
            # collector lock alone and the save drains first, as before.
            # THE BREAKAGE THIS PREVENTS (10-member 3 -> 1 km 48 h ensemble,
            # 2026-11-17/18, replayed at its full shape): the drain waited
            # inside the hold, all members stopped, for frames that took about
            # 6 s each to draw; once members step faster than one consumer
            # draws, it waits out its bound at every checkpoint and the
            # checkpoint is deferred.
            if self.gpu_replay:
                self.product_consumer.wait_idle(timeout=timeout)
            else:
                self.product_consumer.check()
            # The roster seals each domain manifest as it is at this moment:
            # the file on disk once flushed, or (defer_manifests, for a seal
            # that writes its sealed copy itself after the hold) the newest
            # snapshot's bytes, handed over in sealed_manifests.
            self.sealed_manifests = {}
            for spool in self.spools.values():
                chunks = spool.manifest_snapshot() if defer_manifests else None
                if chunks is None:
                    spool.flush_manifest()
                else:
                    name = spool.manifest_path.resolve().relative_to(self.root.resolve()).as_posix()
                    self.sealed_manifests[name] = chunks
            from woof.ensemble.collector_resume import save
            return save(self)

    def checkpoint_hold(self):
        """Hold member submissions, frame commits and pack retirement while a roster seals.

        Every submit, frame completion and product scheduling takes the
        collector lock, and the product worker's commit takes its spool's
        lock, so checkpointed members can run on several cards: no other card,
        and no frame being drawn, retires a pack between save_resume and the
        roster's copies. With gpu_replay the frame is drawn and committed in
        this process, taking its spool's lock, while the save drains it: the
        hold is the collector lock alone there.
        """
        from contextlib import ExitStack
        hold = ExitStack()
        hold.enter_context(self._lock)
        try:
            for spool in () if self.gpu_replay else tuple(self.spools.values()):
                hold.enter_context(spool._lock)
        except BaseException:
            hold.close()
            raise
        return hold

    def restore_resume(self):
        with self._lock:
            from woof.ensemble.collector_resume import restore
            return restore(self)

    def _schedule_product(self, spool, valid, *, device=0):
        if not self.render_products and self.member_pool is not None:
            # No ensemble map is asked (--products none or WOOF_ENSEMBLE_MAPS=none: production.ensemble_maps_off)
            # and the member pool already holds every member's fields for this hour (written as each member
            # submitted): the hour is settled here, with no product worker, no Rust reduction and no renderer.
            # The pooled collector (woof ensemble-products --members) reduces and draws the ensemble from the
            # pools. THE BREAKAGE THIS PREVENTS (pooled ensemble members, 12 Dec 2026): each `woof run --member-pool
            # --products none` started a product worker every hour and drew 500 or more ensemble maps of its one
            # member (about 1 min 49 s of CPU and an 8 s tail per job), which its runner then deleted.
            spool.settle_without_replay(valid,
                reason="no ensemble map asked; the member pool keeps every member's fields for the pooled collector")
            return
        budget = self._budget() if self.gpu_replay else 0
        self.product_consumer.submit((spool.domain, valid), device=device,
            replay=(lambda: spool.finish(valid, available_bytes=budget,
                array_module=self.xp, render_products=self.render_products)) if self.gpu_replay else
                (lambda: spool.finish_in_subprocess(valid, available_bytes=budget,
                    consumer=self.product_consumer, render_products=self.render_products)))

    def _device_kernels(self, device):
        if device not in self._kernels:
            module = self.xp.RawModule(code=_HEADLINE_SOURCE, options=("--std=c++17",))
            self._kernels[device] = (module.get_function("ensemble_headline_diagnostics"),
                module.get_function("ensemble_headline_rain_difference"),
                module.get_function("ensemble_headline_composite"))
            record_module("woof.ensemble.batch_product_output:headline-diagnostics", source=_HEADLINE_SOURCE,
                          options=("--std=c++17",), module=module)
        return self._kernels[device]

    def _member_gust(self, *, state, fields, streamed, shape, device):
        """This member frame's 10 m gust plane on the device (woof.ensemble.gust), or None without its rows."""
        from woof.ensemble.gust import diagnose, member_inputs, memory_plan as gust_memory_plan
        found = member_inputs(state=state, fields=fields, streamed=streamed)
        if found is None:
            return None
        workspaces = self.__dict__.setdefault("_gust_workspaces", {})
        key = (device, tuple(shape))
        if key not in workspaces:
            from woof.ensemble.batch_storage import BatchStorage
            workspaces[key] = BatchStorage(gust_memory_plan(shape), 1, array_module=self.xp,
                                           available_bytes=self._budget())
        inputs, shift = found
        return diagnose(inputs, workspace=workspaces[key].arrays, array_module=self.xp, shift=shift)

    def _contain_gust_failure(self, error):
        """The members' in-run gust failed (a frame of another shape, no room on the card): it is off for the rest of
        this run, its buffers are freed, and each hour from here lists gust unavailable with the reason.

        The hour in progress drops gust for every member (a spool draws a field only when every member of the hour
        supplied it), so no hour ends with gust from some members only; hours already complete keep theirs. THE
        BREAKAGE THIS PREVENTS (fold check of 13 Dec 2026, L4): the gust ran inside each member's history callback, so
        one raise failed every member and the whole ensemble where only the gust maps should have gone missing.
        """
        self.gust = False
        self.gust_unavailable = f"the members' gust failed: {type(error).__name__}: {error}"
        self.__dict__.pop("_gust_workspaces", None)
        if hasattr(self.xp, "get_default_memory_pool"):
            try:
                self.xp.get_default_memory_pool().free_all_blocks()
            except Exception:  # noqa: BLE001 - freeing cached blocks is best effort
                pass
        for spool in self.spools.values():
            spool.gust_unavailable = self.gust_unavailable
        _note_once(self, "gust", f"ensemble gust: off for the rest of this run: {self.gust_unavailable}")

    def _member_severe(self, *, state, fields, streamed, latitude, longitude, geometry, device):
        """This member frame's severe and pressure planes on the device (woof.ensemble.severe), {} without its rows."""
        from woof.ensemble.severe import diagnose, member_inputs, memory_plan as severe_memory_plan, pressure_grid
        found = member_inputs(state=state, fields=fields, streamed=streamed)
        if found is None:
            return {}
        workspaces = self.__dict__.setdefault("_severe_workspaces", {})
        key = (device, tuple(latitude.shape))
        if key not in workspaces:
            from woof.ensemble.batch_storage import BatchStorage
            workspaces[key] = BatchStorage(severe_memory_plan(latitude.shape), 1, array_module=self.xp,
                                           available_bytes=self._budget())
        rows, shift = found
        # How the single run's map smooths sea-level pressure on this grid, for the last eight grids (a nest that moves
        # makes a new one at every place).
        held = self.__dict__.setdefault("_pressure_grids", {})
        if geometry not in held:
            while len(held) >= 8:
                held.pop(next(iter(held)))
            held[geometry] = pressure_grid(latitude, longitude)
        return diagnose(rows, latitude=latitude, grid=held[geometry], workspace=workspaces[key].arrays,
                        array_module=self.xp, shift=shift)

    def _makes_severe(self):
        """Whether this run asks for a field of woof.ensemble.severe and makes them."""
        from woof.ensemble.severe import FIELDS as SEVERE
        return bool(getattr(self, "severe", False)) and any(request.field in SEVERE for request in self.requests)

    def _contain_severe_failure(self, error):
        """The members' severe diagnostics failed: they are off for the rest of this run, as a failed gust is
        (_contain_gust_failure), and every other product goes on."""
        self.severe = False
        self.severe_unavailable = f"the members' severe-weather fields failed: {type(error).__name__}: {error}"
        self.__dict__.pop("_severe_workspaces", None)
        if hasattr(self.xp, "get_default_memory_pool"):
            try:
                self.xp.get_default_memory_pool().free_all_blocks()
            except Exception:  # noqa: BLE001 - freeing cached blocks is best effort
                pass
        for spool in self.spools.values():
            spool.severe_unavailable = self.severe_unavailable
        _note_once(self, "severe", f"ensemble severe-weather fields: off for the rest of this run: {self.severe_unavailable}")

    def _domain_requests(self, latitude, longitude):
        """This run's requests on one domain's grid: with the chance of each event within 40 km of a point.

        The distance is counted in grid cells, so it needs the domain's spacing. A grid whose cells are not square, or
        with fewer than two cells inside the distance, keeps the chances at the point, and says why once."""
        if not getattr(self, "neighbourhood", False):
            return self.requests
        from woof import rustwx
        from woof.ensemble.batch_products import default_neighbourhood_requests
        reason = (None if self.gpu_replay or rustwx.ensemble_neighbourhood_native(self.renderer) else
                  "this rw_ensbatch does not make them; build it from this source tree")
        requests, reason = default_neighbourhood_requests(self.requests, latitude, longitude, unavailable=reason)
        if reason is not None:
            _note_once(self, "neighbourhood", f"ensemble chances within 40 km of a point: left out: {reason}")
        return requests

    def _budget(self):
        if self.available_bytes is None:
            return int(self.xp.cuda.runtime.memGetInfo()[0])
        return int(self.available_bytes() if callable(self.available_bytes) else self.available_bytes)

    def _workspace(self, shape, device):
        from woof.ensemble.batch_storage import BatchStorage
        key = (device, tuple(shape))
        if key not in self.workspaces:
            plan = headline_diagnostic_memory_plan(shape)
            self.workspaces[key] = BatchStorage(plan, 1, array_module=self.xp, available_bytes=self._budget())
        return self.workspaces[key].arrays

    def _tick(self, valid_time):
        tick = round((valid_time - self.start_time).total_seconds() * 1_000_000)
        if tick < 0:
            raise ValueError("ensemble diagnostic clock precedes the forecast start")
        return tick

    def _recorded_placement(self, base, geometry, tick):
        """The placement on record for a clock a restarted member goes through again, or None.

        One saved state is written at each member's checkpoint while the others run on, so it can be ahead of a
        member, which then repeats its moves. THE BREAKAGE THIS PREVENTS (23 Dec 2026): each repeated move was counted
        as a new one, the frame was not known as taken, and the ensemble ended with "diagnostic member/time was
        already submitted"."""
        found = None
        for key, last in self._resume_rain_ticks.items():
            if key[:4] != (*base, geometry) or tick > last:
                continue
            first = (self.rain_initial_ticks.get(key, 0) if len(key) == 4 else
                     next((row["ticks_us"] for row in self.rain_relocations if row.get("placement_sequence") == key[4]
                           and (row["grid_id"], row["episode"], row["member_id"]) == base), 0))
            if first <= tick:
                found = key
        return found

    def _placement_key(self, grid, episode, member, geometry, *, advance, tick=None):
        """Rain-counter key for one uninterrupted footprint placement of a grid.

        A following nest that returns to an earlier footprint is a new placement:
        its cells were re-initialised on entry, so counters cannot be compared
        with the earlier visit. A grid that never moves keeps its plain key.
        ``tick``: the frame's clock; one a restarted member repeats has its placement on record.
        """
        placements = self.__dict__.setdefault("_placements", {})
        base = (grid, episode, member)
        kept = None if tick is None else self._recorded_placement(base, geometry, tick)
        if kept is not None:
            if advance:
                placements[base] = (geometry, kept[4] if len(kept) > 4 else 0)
            return kept
        last = placements.get(base)
        if last is None:
            sequence = 0
        elif last[0] == geometry:
            sequence = last[1]
        else:
            sequence = last[1] + 1
        if advance:
            placements[base] = (geometry, sequence)
        key = (grid, episode, member, geometry)
        return key if sequence == 0 else key + (sequence,)

    def _hour_hail(self, base, geometry, tick, plane, latitude, longitude):
        """The member's largest hail since the last full hour of the run: on a full hour the plane, between hours None.

        THE BREAKAGE THIS PREVENTS (23 Dec 2026): the model's largest hail starts again at every history frame, and the
        hourly map took the full hour's frame alone, so with 15 min frames it showed the hour's last quarter: half the
        cells with 25 mm or more had their largest stone earlier (42 of 84 in four forecasts)."""
        kept = self.__dict__.setdefault("hail_hours", {})
        held = kept.pop(base, None)
        if tick % _HOUR_US == 0 and held is None:
            return plane
        # On the host, where the earlier frames' plane is kept: a card kernel for one maximum would be compiled at first use.
        largest = np.array(plane.get() if hasattr(plane, "get") else plane, np.float32)
        if held is not None:
            largest = np.maximum(largest, held[1] if held[0] == geometry else self._moved_plane(held, latitude, longitude))
        if tick % _HOUR_US == 0:
            return self.xp.asarray(largest)
        kept[base] = (geometry, largest, latitude, longitude)
        return None

    @staticmethod
    def _moved_plane(held, latitude, longitude):
        """A kept plane on a nest's new place: the cells both places share keep their values, new ground has none."""
        _, plane, lat, lon = held
        out = np.zeros_like(plane)
        if plane.shape != latitude.shape:
            return out
        ny, nx = plane.shape
        near = []
        for j, i in ((0, 0), (0, nx - 1), (ny - 1, 0), (ny - 1, nx - 1)):
            east = ((lon - longitude[j, i] + 180) % 360 - 180) * np.cos(np.radians(latitude[j, i]))
            apart = np.hypot(lat - latitude[j, i], east)
            jj, ii = np.unravel_index(int(np.argmin(apart)), apart.shape)
            near.append((float(apart[jj, ii]), int(jj) - j, int(ii) - i))
        apart, dj, di = min(near)
        if apart > 0.5 * np.hypot(lat[1, 0] - lat[0, 0], lon[1, 0] - lon[0, 0]):
            return out  # no shared ground
        rows, cols = slice(max(0, -dj), min(ny, ny - dj)), slice(max(0, -di), min(nx, nx - di))
        out[rows, cols] = plane[rows.start + dj:rows.stop + dj, cols.start + di:cols.stop + di]
        return out

    def _fresh_rain_moves(self, key, relocations, shape):
        """The parent-side moves on this member grid's state that this collector has not yet applied."""
        if not relocations:
            return []
        seen = {row.get("serial") for row in self.rain_relocations
                if row.get("kind") == TWO_WAY_MOVE and tuple(row.get("member_grid", ())) == tuple(key[:3])}
        fresh = []
        for entry in relocations:
            if entry["serial"] in seen:
                continue
            j, i = np.asarray(entry["j"]), np.asarray(entry["i"])
            if j.shape != i.shape or (j.size and (j.min() < 0 or i.min() < 0
                                                  or j.max() >= shape[0] or i.max() >= shape[1])):
                raise ValueError("a two-way nest move's feedback window lies off this member grid; "
                                 f"member/grid={key[:3]}, move {entry['serial']}")
            fresh.append(entry)
        return fresh

    def _record_rain(self, key, tick, cumulative, relocations=None):
        """Record exact member words; repeated observation of a tick is allowed.

        ``relocations``: the moves of a two-way nest recorded on this grid's
        own state (woof.core.nest_rain_relocation.ledger). At a move's first
        feedback the parent's totals on the cells newly inside the child's
        feedback window are replaced by the nest's (WRF's "avg" rule), so
        they may fall there, by at most the parent-minus-nest amount the
        engine recorded. That amount is carried (``relocation_carry``) and
        added to the counters before they are checked, stored and
        differenced, so the run total and every window across a move are
        the rain that fell. A decrease anywhere else, at any other time, or
        larger than what was replaced is still a reset.
        """
        history = self.rain_history.setdefault(key, {})
        fresh = self._fresh_rain_moves(key, relocations, cumulative.shape)
        carry_before = history.get("relocation_carry")
        carry = carry_before
        if fresh:
            carry = np.zeros(cumulative.shape, np.float32) if carry is None else carry.copy()
            for entry in fresh:
                np.add.at(carry, (np.asarray(entry["j"], np.intp), np.asarray(entry["i"], np.intp)),
                          np.asarray(entry["replaced_mm"], np.float32))
        raw = cumulative
        if carry is not None:
            cumulative = (cumulative + carry).astype(raw.dtype, copy=False)
        if tick <= self._resume_rain_ticks.get(key, -1):
            if tick in history and cumulative.tobytes() != history[tick].tobytes():
                raise ValueError("resumed member precipitation differs at a retained clock")
            return history
        if self.masked_rain_counters:
            # Cells off a limited-area mesh are nonfinite in every frame of the member and stay NaN in every rain
            # product.  THE BREAKAGE THIS STILL PREVENTS: a counter that turns nonfinite during the run (a member
            # blowing up), or an off-domain mask that moves, would put invalid QPF on the maps.
            off = ~np.isfinite(cumulative)
            mask = self.rain_masks.setdefault(key, off)
            if mask.shape != off.shape or not np.array_equal(mask, off):
                raise ValueError("member cumulative precipitation is nonfinite outside its static off-domain mask; "
                                 "QPF would be invalid")
        elif not np.isfinite(cumulative).all():
            raise ValueError("member cumulative precipitation is nonfinite; QPF would be invalid")
        if tick in history:
            if cumulative.tobytes() != history[tick].tobytes():
                raise ValueError("member precipitation changed at the same captured clock; QPF endpoints would disagree")
            return history
        numeric_ticks = [item for item in history if isinstance(item, int)]
        if numeric_ticks:
            latest = max(numeric_ticks)
            if tick < latest:
                raise ValueError("member precipitation counter snapshots must advance in ordinary clock order")
            # A reset is a decrease on the order of the accumulated rain. Float
            # rounding residue (one cell at -2^-32 mm after 0.0 refused a real
            # member on 2026-10-19) sits far below this floor.
            delta = cumulative - history[latest]
            floor = 1e-6 + 4 * np.spacing(np.maximum(np.abs(cumulative), np.abs(history[latest])))
            if np.any(delta < -floor):
                point = np.unravel_index(int(np.argmin(delta)), delta.shape)
                moved = ("" if carry is None else
                    f", after adding back what two-way nest moves replaced ({len(fresh)} new move(s) here; "
                    f"{float(carry[point])} mm at this cell)")
                raise ValueError("member cumulative precipitation reset; QPF would be invalid: "
                    f"member/grid={key[:3]}, ticks={latest}->{tick}, "
                    f"cells={int(np.count_nonzero(delta < -floor))}, min_change_mm={float(delta[point])}, "
                    f"at={point}, previous_mm={float(history[latest][point])}, "
                    f"current_mm={float(cumulative[point])}{moved}")
        if fresh:
            history["relocation_carry"] = carry
            earlier_counter = history[max(numeric_ticks)] if numeric_ticks else None
            for entry in fresh:
                j, i = np.asarray(entry["j"], np.intp), np.asarray(entry["i"], np.intp)
                replaced = np.asarray(entry["replaced_mm"], np.float32)
                row = {"kind": TWO_WAY_MOVE, "serial": entry["serial"], "member_grid": list(key[:3]),
                    "grid_id": key[0], "episode": key[1], "member_id": key[2], "ticks_us": tick,
                    "engine_elapsed_us": entry.get("elapsed_us"), "child_grid_id": entry["child_grid_id"],
                    "child_i_parent_start": entry["i_parent_start"], "child_j_parent_start": entry["j_parent_start"],
                    "feedback_window": list(entry["feedback_window"]),
                    "previous_feedback_window": list(entry["previous_feedback_window"]),
                    "fields": list(entry["fields"]), "cells": int(j.size),
                    "replaced_mm_sum": float(replaced.sum(dtype=np.float64)) if j.size else 0.0,
                    "replaced_mm_max": float(replaced.max()) if j.size else 0.0,
                    "replaced_mm_min": float(replaced.min()) if j.size else 0.0,
                    "reason": "the child's first two-way feedback after a move replaced the parent's own "
                              "precipitation totals inside its new feedback window with the nest's (WRF Registry "
                              "\"avg\"); the counters stay as WRF leaves them",
                    "rain_total": "the replaced amount is added back: totals and windows across the move are the "
                                  "rain that fell",
                    "rolling_qpf": "available across the move"}
                if earlier_counter is not None:
                    raw_change = (raw[j, i] + (0 if carry_before is None else carry_before[j, i])
                                  - earlier_counter[j, i]).astype(np.float64)
                    small = 1e-6 + 4 * np.spacing(np.maximum(np.abs(raw[j, i]), np.abs(earlier_counter[j, i])))
                    row.update(cells_decreased=int(np.count_nonzero(raw_change < -small)),
                               largest_decrease_mm=float(-raw_change.min()) if j.size and raw_change.min() < 0 else 0.0)
                self.rain_relocations.append(row)
        if "initial" not in history:
            history["initial"] = cumulative.copy()
            self.rain_initial_ticks[key] = tick
            if len(key) > 4:
                previous = next((old for old in reversed(self.rain_history)
                    if old != key and old[:3] == key[:3] and self.rain_history[old]), None)
                # The ordinary relocation preparer carries overlap accumulators
                # and seeds strips under its declared accumulation policy.
                # A proven zero forecast origin is coordinate independent. Keep
                # it: subtracting the first moved frame would erase prior rain.
                # Nonzero origins need a remap; never invent their new values.
                origin = next((old for old in self.rain_history
                    if old != key and old[:3] == key[:3]
                    and self.rain_initial_ticks.get(old) == 0
                    and np.all(self.rain_history[old]["initial"] == 0)), None)
                if origin is not None:
                    history["initial"] = np.zeros_like(cumulative)
                    self.rain_initial_ticks[key] = 0
                self.rain_relocations.append({
                    "grid_id": key[0], "episode": key[1], "member_id": key[2],
                    "ticks_us": tick, "placement_sequence": key[4],
                    "previous_geometry": None if previous is None else previous[3],
                    "geometry": key[3],
                    "reason": "grid coordinates changed; reset comparison and rolling-window endpoints to avoid comparing different ground by index",
                    "rain_total": ("preserved forecast-zero origin; engine supplies placement counters under its declared accumulation policy"
                        if origin is not None else "unavailable: nonzero or missing forecast origin needs remapping"),
                    "rolling_qpf": "unavailable across relocation; requires both endpoints in this uninterrupted placement"})
        history[tick] = cumulative
        long_windows = any(request.field in LONG_RAIN_WINDOWS for request in self.requests)
        for earlier in numeric_ticks:
            if earlier < tick - _RAIN_KEEP_US and not (long_windows and _long_window_endpoint(earlier, tick)):
                del history[earlier]
        return history

    def capture_rain_counters(self, fields, *, valid_time, grid_id, episode,
                              member_id, latitude, longitude, absent_zero_fields=(), relocations=None):
        """Capture baseline or exact QPF endpoints without publishing a frame.

        This observer never clips a timestep or interpolates a counter.
        Initial capture occurs before stepping, independently of history_begin.
        ``relocations``: this grid's two-way nest moves (see _record_rain).
        """
        with self._lock:
            xp = self.xp
            fields = {str(name).upper(): value for name, value in fields.items()}
            absent_zero_fields = {str(name).upper() for name in absent_zero_fields}
            if not absent_zero_fields <= {"RAINNC", "RAINC", "RAINSH"}:
                raise ValueError("zero-counter declarations must name original precipitation providers")
            if fields.get("RAINNC") is None and "RAINNC" not in absent_zero_fields:
                return False
            latitude, longitude = np.asarray(latitude, np.float32), np.asarray(longitude, np.float32)
            if latitude.ndim == 3 and latitude.shape[0] == 1:
                latitude, longitude = latitude[0], longitude[0]
            if latitude.ndim != 2 or longitude.shape != latitude.shape:
                raise ValueError("rain counter coordinates need matching two-dimensional grids")
            device = int(xp.cuda.runtime.getDevice())
            diagnose, _, _ = self._device_kernels(device)
            buffers = self._workspace(latitude.shape, device)
            get = lambda name: buffers[f"headline:{name}"]
            zero = get("earlier")
            zero.fill(0)
            resident = {}
            for name in ("RAINNC", "RAINC", "RAINSH"):
                if fields.get(name) is not None:
                    array = xp.asarray(fields[name], dtype=np.float32)
                    if array.shape != latitude.shape:
                        raise ValueError(f"{name} counter grid differs from its coordinates")
                    resident[name] = xp.ascontiguousarray(array)
                elif name in absent_zero_fields:
                    resident[name] = zero
            cells = int(np.prod(latitude.shape))
            diagnose(((cells + 255) // 256,), (256,),
                (zero, zero, zero, zero, zero, resident["RAINNC"], resident.get("RAINC", zero), resident.get("RAINSH", zero),
                 get("initial"), get("wind10"), get("cumulative"), get("rain_total"), get("dewpoint2"), get("humidity2"),
                 np.uint64(cells), np.int32(0), np.int32(0), np.int32("RAINC" in resident),
                 np.int32("RAINSH" in resident), np.int32(0)))
            geometry = hashlib.sha256(latitude.tobytes() + longitude.tobytes()).hexdigest()
            tick = self._tick(valid_time)
            key = self._placement_key(index(grid_id), index(episode), index(member_id), geometry, advance=True, tick=tick)
            self._record_rain(key, tick, xp.asnumpy(get("cumulative")), relocations=relocations)
            return True

    def has_rain_counter(self, valid_time, grid_id, episode, member_id, latitude, longitude):
        """Report an exact cached endpoint without opening a CUDA device."""
        with self._lock:
            latitude, longitude = np.asarray(latitude, np.float32), np.asarray(longitude, np.float32)
            if latitude.ndim == 3 and latitude.shape[0] == 1:
                latitude, longitude = latitude[0], longitude[0]
            if latitude.ndim != 2 or longitude.shape != latitude.shape:
                raise ValueError("rain counter coordinates need matching two-dimensional grids")
            geometry = hashlib.sha256(latitude.tobytes() + longitude.tobytes()).hexdigest()
            tick = self._tick(valid_time)
            key = self._placement_key(index(grid_id), index(episode), index(member_id), geometry, advance=False, tick=tick)
            return tick in self.rain_history.get(key, {})

    @property
    def manifest_paths(self):
        return tuple(spool.manifest_path for spool in self.spools.values())

    def capturework_bytes(self, metadata):
        """Bound the 2-D diagnostic snapshot payload for output progress."""
        latitude = np.asarray(metadata["XLAT"])
        shape = latitude.shape[-2:]
        return int(np.prod(shape)) * 4 * len(self.requests)

    def memory_plan(self, shape, *, refl_levels=0, host_inputs=False):
        """Per-card collector buffers; add replay_memory_plan for its roster."""
        from woof.ensemble.batch_storage import BatchArraySpec, BatchMemoryPlan
        plan = headline_diagnostic_memory_plan(shape, refl_levels=refl_levels, host_inputs=host_inputs)
        specs = list(plan.arrays)
        from woof.ensemble.ice_accretion import memory_plan as ice_memory_plan
        specs.extend(ice_memory_plan(shape).arrays)
        from woof.ensemble.precip_type import FIELDS as PTYPE_FIELDS, memory_plan as ptype_memory_plan
        if any(request.field in PTYPE_FIELDS for request in self.requests):
            # The experimental winter types' buffers, only when one is asked (EXPERIMENTAL_THRESHOLDS).
            specs.extend(ptype_memory_plan(shape).arrays)
        if getattr(self, "gust", False):
            # The opt-in member gust's level planes (woof.ensemble.gust), only when it is on.
            from woof.ensemble.gust import memory_plan as gust_memory_plan
            specs.extend(gust_memory_plan(shape).arrays)
        if self._makes_severe():
            from woof.ensemble.severe import memory_plan as severe_memory_plan
            specs.extend(severe_memory_plan(shape).arrays)
        for name, conditions in self.events.items():
            event_plan = compound_memory_plan(shape, conditions)
            for spec in event_plan.arrays:
                specs.append(BatchArraySpec(name + ":" + spec.name, spec.shape, spec.ownership, spec.dtype))
        return BatchMemoryPlan(tuple(specs), reserved_bytes=0)

    def receipt(self):
        """Domain manifests and explicit product coverage for the run manifest."""
        from woof.ensemble.ice_accretion import CONTRACT as ICE_CONTRACT
        from woof.ensemble.precip_type import CONTRACT as PTYPE_CONTRACT
        with self._lock:
            domains = []
            pending = []
            unavailable = []
            for spool in self.spools.values():
                domains.append({"domain": spool.domain,
                    "manifest": spool.manifest_path.resolve().relative_to(self.root.resolve()).as_posix()})
                for frame in spool.frames.values():
                    row = {"domain": spool.domain, "valid_time": frame["valid_time"],
                        "status": frame["status"], "members_received": frame["members_received"],
                        "members_expected": self.members, "reason": frame.get("reason"),
                        "product_availability": frame.get("product_availability", []),
                        **weight_receipt(self.member_order, self.member_weights, frame["members_received"])}
                    if frame["status"] in ("pending", "incomplete"):
                        pending.append(row)
                    elif frame["status"] == "unavailable":
                        unavailable.append(row)
            return {"schema": NativeDiagnosticSpool.CONTRACT, "members_requested": self.members,
                "member_order": list(self.member_order), "member_metadata": list(self.member_metadata),
                **weight_receipt(self.member_order, self.member_weights),
                "gridded_aggregate_policy": "unavailable when member coordinates differ; member products retain native coordinates",
                "native_product_consumer": self.product_consumer.receipt(),
                "deferred_replay": self.defer_replay,
                "cyclone_swaths": dict(self.cyclone_swaths),
                "history_identity_ledger": (self.history_ledger.path.relative_to(self.root.resolve()).as_posix()
                    if self.history_ledger.records else None),
                "member_diagnostics": (None if self.member_archive is None else self.member_archive.receipt()),
                "member_columns": (self.member_columns.summary() if self.member_columns
                                   else getattr(self, "_member_columns_summary", None)),
                "domain_manifests": domains, "pending_rosters": pending,
                "unavailable_products": unavailable, "member_files": list(self.member_files),
                "events": {name: [{"field": c.field, "units": c.units,
                    "threshold": c.threshold, "comparison": c.comparison} for c in conditions]
                    for name, conditions in self.events.items()},
                "aggregate_only": not self.keep_member_files,
                "rain_history_host_bytes": sum(int(array.nbytes) for history in self.rain_history.values() for array in history.values()),
                "rain_history_device_bytes": 0,
                "rain_relocations": list(self.rain_relocations),
                "ice_accretion_sampling": {**ICE_CONTRACT, "intervals_hours": sorted(self.ice.intervals)},
                "ice_history_host_bytes": sum(int(array.nbytes)
                    for history in self.ice.history.values() for name, array in history.items() if name != "tick"),
                "ice_diagnostic_buffers": [{"device": key[0], "shape": key[1],
                    "required_bytes": storage.plan.required_bytes(1)} for key, storage in self.ice.workspaces.items()],
                "precip_type_sampling": {**PTYPE_CONTRACT, "nbm_ratio_frames": self.ptype.nbm_frames},
                "precip_type_history_host_bytes": sum(int(array.nbytes)
                    for history in self.ptype.history.values() for name, array in history.items() if name != "tick"),
                "rain_initial_ticks": [{"grid_id": key[0], "episode": key[1], "member_id": key[2],
                    "geometry": key[3], "ticks_us": tick} for key, tick in self.rain_initial_ticks.items()],
                "compound_event_buffers": [{"device": key[0], "shape": key[1], "event": key[2],
                    "required_bytes": event.storage.plan.required_bytes(1)} for key, event in self._events.items()],
                "diagnostic_buffers": [{"device": key[0], "shape": key[1],
                    "required_bytes": storage.plan.required_bytes(1)} for key, storage in self.workspaces.items()]}

    def check_products(self):
        self.product_consumer.check()

    def cancel_products(self):
        self.product_consumer.close(cancel=True)
        self.stop_member_columns()

    def require_complete(self):
        """Check aligned output rosters; differing member grids stay explicit.

        A complete roster's hour is replayed by the product consumer after the
        last member commits it, so it stays "pending" until that replay
        lands. Judging completeness before the consumer drains reported a
        whole roster as incomplete ("received [0, 1, 2, 3] of 4") at the end
        of every native pack. Wait for the scheduled hours first; a consumer
        failure raises as itself here.
        """
        self.product_consumer.wait_idle(timeout=None)
        for spool in tuple(self.spools.values()):
            spool.flush_manifest()
        finished = getattr(self, "finished_order", None)
        if self.cyclone_request is not None and set(finished or self.member_order) - set(self.cyclone_captures):
            raise RuntimeError("every-step cyclone swaths are missing member captures")
        missing = self.receipt()["pending_rosters"]
        if self.defer_replay:
            missing = [row for row in missing if row["members_received"] != sorted(self.member_order)]
        if missing:
            first = missing[0]
            raise RuntimeError(f"ensemble output roster incomplete for {first['domain']} at {first['valid_time']}: "
                f"received {first['members_received']} of {self.members}; publishing probability would bias its denominator")
        return self.receipt()

    def observe_initial_state(self, *, model):
        """Capture the restored analysis before the first integration step.

        The counter handoff runs after member perturbations and restoration.
        Without this sample an ordinary ensemble starts at its first step,
        shortening exposure by that step and omitting analysis extrema.
        """
        if self.cyclone_request is None:
            return
        from woof.ensemble.runtime_context import current_capture
        if current_capture().member_id in self.cyclone_captures:
            return
        for node in model.walk_parent_first():
            if getattr(node, '_started', True):
                self.committed_step(node=node, model=model)

    def committed_step(self, *, node, model):
        """Keep each original member's extrema before its nest can move."""
        request = self.cyclone_request
        if request is None or node.cfg.grid_id != request.get('grid_id', 2):
            return
        from woof.ensemble.runtime_context import current_capture
        member = current_capture().member_id
        capture = self.cyclone_captures.get(member)
        if capture is None:
            from woof.tc_accumulator import Capture, utc_datetime
            with self._lock:
                capture = self.cyclone_captures.get(member)
                if capture is None:
                    options = dict(request, grid_id=request.get('grid_id', 2),
                        analysis_time=utc_datetime(self.start_time).isoformat(),
                        products=request.get('products', ['max-wind', 'rain', 'track']),
                        experiment_label=f'original member {member}')
                    capture = Capture(options)
                    capture.root = self.root/'cyclone'/'members'/f'member-{member:04d}'/'swath'
                    self.cyclone_captures[member] = capture
        capture.committed_step(node=node, model=model)

    def go_on_with(self, finished):
        """Draw the hours a failed member did not reach from the members that finished, each hour a set of its own.

        THE BREAKAGE THIS PREVENTS (23 Dec 2026): nine good members of ten left no combined map for any hour the tenth
        did not reach. A chance is divided by the members its file holds, and the map says "9 of 10 members"."""
        self.product_consumer.wait_idle(timeout=None)
        self.finished_order = tuple(finished)
        if self.defer_replay:
            return
        with self._lock:
            ready = [(spool.for_members(self.finished_order), spool.leave_out(self.finished_order))
                     for spool in tuple(self.spools.values())]
        for view, valids in ready:
            for valid in valids:
                self._schedule_product(view, valid)

    def finish_run(self):
        """Retire unpublishable products and release only owned diagnostics."""
        self.stop_member_columns()
        self.product_consumer.close()
        with self._lock:
            finished = getattr(self, "finished_order", None)  # None: every member did
            for member, capture in self.cyclone_captures.items():
                if member not in self.cyclone_swaths and (finished is None or member in finished):
                    with capture.common.maximum.device:
                        capture.finish()
                    self.cyclone_swaths[member] = str((capture.root/'receipt.json').relative_to(self.root))
            if self.member_archive is not None:
                self.member_archive.finish()
            for (_, episode, valid), entries in self.cohorts.items():
                union = set().union(*(entry["members"] for entry in entries.values()))
                geometry_mismatch = len(entries) > 1 and union >= set(finished or self.member_order)
                # A nest born on a storm (episode 1 and on) is each member's own: at an hour some of them have none.
                # THE BREAKAGE THIS PREVENTS (23 Dec 2026): that hour failed the whole finished ensemble.
                born = bool(episode) and not geometry_mismatch and not union >= set(finished or self.member_order)
                for entry in entries.values():
                    spool = entry["spool"]
                    frame = spool.frames[valid]
                    if frame["status"] == "pending":
                        if self.defer_replay and frame["members_received"] == sorted(self.member_order):
                            continue
                        reason = ("member coordinates differ at this valid time; a common-grid aggregate would misplace weather"
                                  if geometry_mismatch else
                                  f"{len(union)} of {self.members} members had this nest at this time" if born else
                                  "requested member output roster is incomplete")
                        spool.retire_pending_frame(valid, reason=reason,
                            status="unavailable" if geometry_mismatch or born else "incomplete")
            for spool in self.spools.values():
                spool.retire_private_coordinates()
                spool.flush_manifest()
            return self.receipt()

    def history_committed(self, proof, *, member_id, grid_id, episode=0, valid_time):
        """Ledger a writer-committed history only when this ensemble retains it.

        The ordinary writer reports every history it commits. Two kinds are
        not this collector's: a history written while the request does not
        retain member files (a member's simulated radar needs its histories
        and deletes them itself), and a history its caller wrote outside this
        output tree. Registering either made the writer fail ("member
        histories require keep_member_files" or "is not in the subpath"),
        and a ledgered radar history would later be demanded back without a
        retirement receipt. Only retained histories inside the tree are
        ledgered, which is every history the production session keeps.
        """
        if not self.keep_member_files:
            return None
        try:
            Path(proof.path).resolve().relative_to(self.root.resolve())
        except ValueError:
            return None
        return self.add_member_file(proof.path, member_id=member_id, grid_id=grid_id,
            episode=episode, valid_time=valid_time, proof=proof)

    def add_member_file(self, path, *, member_id, grid_id, episode=0, proof=None, valid_time=None):
        """Register the opt-in ordinary history without changing its bytes."""
        with self._lock:
            if not self.keep_member_files:
                raise ValueError("member histories require keep_member_files")
            domain = f"d{index(grid_id):02d}" + (f"-episode-{index(episode):03d}" if episode else "")
            path = Path(path)
            if proof is None and not path.is_file():
                raise ValueError("retained member history must exist before registration")
            if proof is not None:
                identity = self.history_ledger.register(proof, member_id=member_id,
                    grid_id=grid_id, episode=episode, valid_time=valid_time)
            else:
                identity = next((row for row in self.history_ledger.inventory()
                                 if row["path"] == path.resolve().relative_to(self.root.resolve()).as_posix()), None)
            record = {"member_id": index(member_id), "domain": domain,
                "path": path.resolve().relative_to(self.root.resolve()).as_posix(),
                "bytes": path.stat().st_size if identity is None else identity["bytes"]}
            previous = next((row for row in self.member_files if row["path"] == record["path"]), None)
            if previous is not None:
                if previous != record:
                    raise ValueError("retained history changed its registered bytes")
                return previous
            self.member_files.append(record)
            self.member_files.sort(key=lambda row: (self.member_order.index(row["member_id"]), row["path"]))
            for spool in self.spools.values():
                if spool.domain == domain or spool.domain.startswith(domain + "-grid-"):
                    spool.add_member_file(path, member_id=member_id, domain=domain, identity=identity)
            return record

    def submit(self, *, state, streamed, metadata, refl_field, valid_time,
               grid_id, episode, member_id, maxima_clock=None):
        """Consume the ordinary writer callback's borrowed fields once."""
        with self._lock:
            self.product_consumer.check()
            return self._submit(state=state, streamed=streamed, metadata=metadata,
                refl_field=refl_field, valid_time=valid_time, grid_id=grid_id,
                episode=episode, member_id=member_id, maxima_clock=maxima_clock)

    def __call__(self, **kwargs):
        return self.submit(**kwargs)

    def _submit(self, *, state, streamed, metadata, refl_field, valid_time,
                grid_id, episode, member_id, maxima_clock=None):
        xp = self.xp
        if streamed is not None:
            fields = streamed.history_fields()
            if getattr(fields, "deferred", False):
                fields = fields.materialize()
            fields = dict(fields)
        else:
            physics = getattr(state, "physics", None)
            fields = dict(physics.output_fields()) if callable(getattr(physics, "output_fields", None)) else {}
            if physics is not None and "psfc" in getattr(physics, "fields", {}):
                from woof.io.wrfout import _driver_refreshes_psfc
                if _driver_refreshes_psfc(state):
                    fields["PSFC"] = physics.fields["psfc"]
        if streamed is None:
            for source, target in (("qr", "QRAIN"), ("qs", "QSNOW"), ("qg", "QGRAUP")):
                value = getattr(state, source, None)
                if value is not None:
                    fields[target] = value
        fields = {str(name).upper(): value for name, value in fields.items()}
        if streamed is None:
            existing_scratch = getattr(state, "existing_scratch", None)
            up_heli_max = existing_scratch("up_heli_max") if callable(existing_scratch) else None
            if up_heli_max is not None:
                fields["UP_HELI_MAX"] = up_heli_max
            for suffix in ("01", "02", "03"):
                band = existing_scratch("up_heli_max" + suffix) if callable(existing_scratch) else None
                if band is not None:
                    fields["UP_HELI_MAX" + suffix] = band
            for plane, row in (("hailcast_diam_max", "HAILCAST_DIAM_MAX"), ("ltg3_max", "LTG3_MAX")):
                held = existing_scratch(plane) if callable(existing_scratch) and row not in fields else None
                if held is not None:
                    fields[row] = held
        # Run totals: what a run with bucket_mm emptied into its counters (a streamed frame carries them, a resident
        # state holds them) is part of the rain every product below sums and differences.
        from woof.core.bucket_totals import MM, size_of, whole, whole_of
        for name, counter in MM.items():
            if fields.get(name) is not None and size_of(state) is not None:
                fields[name] = (whole(fields[name], fields[counter], size_of(state)) if counter in fields
                                else whole_of(state, name, fields[name]) if streamed is None else fields[name])
        if "UP_HELI_MAX" in fields:
            fields["UH"] = fields["UP_HELI_MAX"]
        if refl_field is not None:
            fields["REFL_10CM"] = refl_field
        latitude, longitude = np.asarray(metadata["XLAT"], np.float32), np.asarray(metadata["XLONG"], np.float32)
        if latitude.ndim == 3 and latitude.shape[0] == 1:
            latitude, longitude = latitude[0], longitude[0]
        domain = f"d{index(grid_id):02d}" + (f"-episode-{index(episode):03d}" if episode else "")
        valid = valid_time.strftime("%Y-%m-%d_%H:%M:%S") if hasattr(valid_time, "strftime") else str(valid_time)
        geometry = hashlib.sha256(latitude.tobytes() + longitude.tobytes()).hexdigest()
        key = (domain, geometry)
        if any(old_domain == domain and old_geometry != geometry for old_domain, old_geometry in self.spools):
            # Each moving footprint has its own native coordinate truth. It
            # cannot be painted on the earlier frame's static mesh.
            domain += "-grid-" + geometry[:12]
            key = (domain, geometry)
        tick = self._tick(valid_time)
        rain_key = self._placement_key(index(grid_id), index(episode), index(member_id), geometry, advance=True, tick=tick)
        if (rain_key, tick) in self._resume_output_ticks:
            return None
        if key not in self.spools:
            self.spools[key] = NativeDiagnosticSpool(self.root, members=self.members,
                requests=self._domain_requests(latitude, longitude), latitude=latitude, longitude=longitude,
                renderer=self.renderer, domain=domain, keep_member_files=self.keep_member_files,
                member_order=self.member_order, member_metadata=self.member_metadata,
                export_coordinates=self.defer_replay,
                **({"member_pool": self.member_pool / domain} if getattr(self, "member_pool", None) is not None else {}),
                gpu_replay=self.gpu_replay, source_label=self.map_label, starts=self.starts, totals_since=self.start_time,
                **({"percentile_unavailable": self.percentile_unavailable}
                   if getattr(self, "percentile_unavailable", None) is not None else {}),
                **({"gust_unavailable": self.gust_unavailable}
                   if getattr(self, "gust_unavailable", None) is not None else {}),
                **({"severe_unavailable": self.severe_unavailable}
                   if getattr(self, "severe_unavailable", None) is not None else {}),
                tile_rows=self.tile_rows, events={name: [{"field": c.field, "units": c.units,
                    "threshold": c.threshold, "comparison": c.comparison} for c in conditions]
                    for name, conditions in self.events.items()})
            self.spools[key].members_planned = getattr(self, "members_planned", None)
            for row in self.member_files:
                if row["domain"] == domain or domain.startswith(row["domain"] + "-grid-"):
                    self.spools[key].add_member_file(self.root / row["path"],
                        member_id=row["member_id"], domain=row["domain"], identity=row)
        spool = self.spools[key]
        if spool.terrain is None:
            ground = metadata["HGT"] if "HGT" in metadata else getattr(state, "ht", None)
            if ground is not None and np.size(ground) == latitude.size:
                spool.terrain = np.asarray(ground.get() if hasattr(ground, "get") else ground, np.float32).reshape(latitude.shape)
        device = int(xp.cuda.runtime.getDevice())
        diagnose, difference, composite = self._device_kernels(device)
        buffers = self._workspace(latitude.shape, device)
        cells = int(np.prod(latitude.shape))
        get = lambda name: buffers[f"headline:{name}"]
        zero = get("earlier")
        zero.fill(0)
        resident = {}
        for name in ("U10", "V10", "T2", "Q2", "PSFC", "RAINNC", "RAINC", "RAINSH", "REFD_MAX", "GUST", "WIND_GUST", "UH",
                     "UP_HELI_MAX01", "UP_HELI_MAX02", "UP_HELI_MAX03"):
            if name in fields:
                array = xp.asarray(fields[name], dtype=np.float32)
                if array.shape != latitude.shape:
                    raise ValueError(f"{name} has a different surface grid than ordinary output metadata")
                resident[name] = xp.ascontiguousarray(array)
        history = self.rain_history.setdefault(rain_key, {})
        output_key = (rain_key, tick)
        if output_key in self.output_ticks:
            raise ValueError("ensemble member output clock is duplicated")
        prior_outputs = [old_tick for old_key, old_tick in self.output_ticks if old_key == rain_key]
        if prior_outputs and tick <= max(prior_outputs):
            raise ValueError("ensemble member output times must advance in ordinary clock order")
        if history:
            get("initial").set(history["initial"])
        has_rain = "RAINNC" in resident
        has_wind = "U10" in resident and "V10" in resident
        has_humidity = all(name in resident for name in ("T2", "Q2", "PSFC"))
        diagnose(((cells + 255) // 256,), (256,),
            tuple(resident.get(name, zero) for name in ("U10", "V10", "T2", "Q2", "PSFC", "RAINNC", "RAINC", "RAINSH")) +
            (get("initial"), get("wind10"), get("cumulative"), get("rain_total"), get("dewpoint2"), get("humidity2"),
             np.uint64(cells), np.int32(has_wind), np.int32(has_humidity),
             np.int32("RAINC" in resident), np.int32("RAINSH" in resident), np.int32(bool(history))))
        diagnosed = {}
        if any(request.field == "visibility" for request in self.requests):
            from woof.ensemble.visibility import diagnose as diagnose_visibility
            if diagnose_visibility(state=state, fields=fields, streamed=streamed is not None,
                    visibility=get("visibility"), fog_flag=get("fog_flag"), workspace=buffers,
                    array_module=xp):
                diagnosed["visibility"] = get("visibility")
        if has_wind:
            diagnosed["wind10"] = get("wind10")
        if "T2" in resident:
            diagnosed["temperature2"] = resident["T2"]
            diagnosed["temperature2_below_freezing"] = resident["T2"]
        if has_humidity:
            diagnosed.update(dewpoint2=get("dewpoint2"), humidity2=get("humidity2"))
        if has_rain:
            cumulative = xp.asnumpy(get("cumulative"))
            from woof.core.nest_rain_relocation import ledger as rain_moves
            history = self._record_rain(rain_key, tick, cumulative, relocations=rain_moves(state))
            if "relocation_carry" in history and tick in history:
                # The counters with what two-way nest moves replaced added
                # back: the run total, the windows, ice and types below.
                get("cumulative").set(history[tick])
            get("initial").set(history["initial"])
            difference(((cells + 255) // 256,), (256,),
                       (get("cumulative"), get("initial"), get("rain_total"), np.uint64(cells)))
            if self.rain_initial_ticks[rain_key] == 0:
                diagnosed["rain_total"] = get("rain_total")
            for name, earlier in _rain_windows(tick, history):
                get("earlier").set(history[earlier])
                difference(((cells + 255) // 256,), (256,),
                           (get("cumulative"), get("earlier"), get(name), np.uint64(cells)))
                diagnosed[name] = get(name)
        elif tick in history:
            # The ordinary counter sampler can serve declared off-scheme
            # zeros without manufacturing a surface physics driver.
            get("cumulative").set(history[tick])
            difference(((cells + 255) // 256,), (256,),
                       (get("cumulative"), get("initial"), get("rain_total"), np.uint64(cells)))
            if self.rain_initial_ticks[rain_key] == 0:
                diagnosed["rain_total"] = get("rain_total")
            for name, earlier in _rain_windows(tick, history):
                get("earlier").set(history[earlier])
                difference(((cells + 255) // 256,), (256,),
                           (get("cumulative"), get("earlier"), get(name), np.uint64(cells)))
                diagnosed[name] = get(name)
        mask = self.rain_masks.get(rain_key)
        if mask is not None and mask.any():
            # The difference kernel clamps at zero (fmaxf(0, NaN) is 0): put the off-domain mask back.
            off = xp.asarray(mask)
            for name in ("rain_total", *RAIN_WINDOWS):
                if name in diagnosed:
                    diagnosed[name][off] = np.float32(np.nan)
        if has_rain:
            diagnosed.update(self.ice.submit(rain_key, tick, fields, get("cumulative")))
        else:
            self.ice.invalidate(rain_key)
        from woof.ensemble.precip_type import FIELDS as PTYPE_FIELDS, nbm_ratio_plane
        # Without the snow counter (SNOWNC) nothing is typed: no column volume, NBM plane or kernel is touched, and the
        # fields stay unavailable as before.
        if has_rain and "SNOWNC" in fields and any(request.field in PTYPE_FIELDS for request in self.requests):
            ratio = (nbm_ratio_plane(latitude, longitude, valid_time)
                     if any(request.field == "snow_nbm_total" for request in self.requests) else None)
            ptype_fields = fields
            if streamed is None and "T" not in fields and all(getattr(state, name, None) is not None
                                                              for name in ("total_theta", "p", "php", "phb")):
                # A resident member's column, the frame's T/P/PH/PHB (io/wrfout.py _device_state_frame) from its own
                # state for the sleet test and Kuchera; P is the full pressure, so PB is a zero per level.
                ptype_fields = {**fields, "T": state.total_theta() - np.float32(300.0), "P": state.p,
                                "PB": xp.zeros(state.p.shape[0], dtype=np.float32), "PH": state.php, "PHB": state.phb}
            if "HGT" not in ptype_fields and getattr(state, "ht", None) is not None:
                # The terrain wrf-core's height above ground is taken from, so the sleet test's 3 km is the single run's.
                ptype_fields = {**ptype_fields, "HGT": state.ht}
            if streamed is None:
                # The land model's snowfall and snow depth, as the history frame takes them (io/history_layout.py:
                # physics.fields, RUC's snowfallac and every land model's snowh).
                land = getattr(getattr(state, "physics", None), "fields", {}) or {}
                extra = {name.upper(): land[name] for name in ("snowfallac", "snowh")
                         if name.upper() not in fields and name in land}
                if extra:
                    ptype_fields = {**ptype_fields, **extra}
            diagnosed.update(self.ptype.submit(rain_key, tick, ptype_fields, get("cumulative"), ratio=ratio))
        else:
            self.ptype.invalidate(rain_key)
        if self.member_archive is not None:
            archive_fields = {name: resident[name] for name in ("T2", "U10", "V10") if name in resident}
            if "rain_total" in diagnosed:
                archive_fields["RAIN_TOTAL"] = diagnosed["rain_total"]
            self.member_archive.submit(archive_fields, member_id=member_id, valid_time=valid_time,
                grid_id=grid_id, episode=episode, latitude=latitude, longitude=longitude, array_module=xp)
        # Composite reflectivity at the frame's time: the column maximum of the frame's own volume. REFD_MAX, the lowest
        # level's maximum since the last frame, stands in only for a frame that carries no volume.
        # THE BREAKAGE THIS PREVENTS: REFD_MAX came first. With nwp_diagnostics = 0 it is zero at every frame, so no
        # member's map or pool held an echo at any hour (a 3 km HRRR start of 15 Jul 2024 20Z: 0 cells of 35 dBZ, 1,382
        # in the start). A member stepped in tiles hands it over where the same member on the card does not: no echo at
        # the start, and 682 cells of 35 dBZ after an hour where its composite has 1,513, under the same title.
        if "REFL_10CM" in fields:
            volume = xp.asarray(fields["REFL_10CM"], dtype=np.float32)
            if volume.ndim == 2 and volume.shape == latitude.shape:
                diagnosed["refl"] = volume
            elif volume.ndim == 3 and volume.shape[1:] == latitude.shape:
                if (volume.strides[-2:] != (latitude.shape[1] * 4, 4)
                        or volume.strides[0] < cells * 4 or volume.strides[0] % 4):
                    volume = xp.ascontiguousarray(volume)
                composite(((cells + 255) // 256,), (256,), (volume, get("refl"),
                    np.uint64(cells), np.int32(volume.shape[0]), np.uint64(volume.strides[0] // 4)))
                diagnosed["refl"] = get("refl")
            else:
                raise ValueError("reflectivity has a different grid than ordinary output metadata")
        elif "REFD_MAX" in resident:
            diagnosed["refl"] = resident["REFD_MAX"]
        # The member's column store, with the maps' own amounts by type since the start (MEMBER_COLUMN_TOTALS), so the
        # point text's rain, freezing rain, sleet, snow and Kuchera are this member's maps at the point. Only where the
        # typed split ran (the member writes SNOWNC): the four types are carried together or not at all, and a member
        # without the snow counter writes the column frame it wrote before. The composite echo goes with them, the map's
        # own plane, taken only from the frame's volume: it is what makes an hour a thunderstorm at the point.
        typed = "snow_liquid_total" in diagnosed
        from woof.live_columns import WINTER_TOTALS as MEMBER_COLUMN_TOTALS
        self._member_column_frame(state=state, streamed=streamed, fields=fields, metadata=metadata,
            valid_time=valid_time, domain=domain, member_id=member_id,
            planes={**{MEMBER_COLUMN_TOTALS[name]: diagnosed[name] for name in MEMBER_COLUMN_TOTALS
                       if typed and name in diagnosed},
                    **({"REFC": diagnosed["refl"]} if "REFL_10CM" in fields else {})})
        for name in ("GUST", "WIND_GUST"):
            if name in resident:
                diagnosed["gust"] = resident[name]
                break
        if self.gust and "gust" not in diagnosed and any(request.field == "gust" for request in self.requests):
            try:
                plane = self._member_gust(state=state, fields=fields, streamed=streamed is not None,
                                          shape=latitude.shape, device=device)
            except Exception as error:  # noqa: BLE001 - the member and every other product go on without gust
                self._contain_gust_failure(error)
                plane = None
            if plane is not None:
                diagnosed["gust"] = plane
        if tick % _HOUR_US == 0 and self._makes_severe():
            try:
                diagnosed.update(self._member_severe(state=state, fields=fields, streamed=streamed is not None,
                                                     latitude=latitude, longitude=longitude, geometry=geometry,
                                                     device=device))
            except Exception as error:  # noqa: BLE001 - the member and every other product go on without them
                self._contain_severe_failure(error)
        if tick:
            # Largest values since the last hour: nothing has passed at the start. The lightning is the model's own
            # hourly maximum; the hail starts again at every frame, so its frames between hours are kept to the hour.
            for name, row in (("hail", "HAILCAST_DIAM_MAX"), ("ltg3", "LTG3_MAX")):
                if (name == "ltg3" and tick % _HOUR_US) or row not in fields or not any(
                        request.field == name for request in self.requests):
                    continue
                plane = xp.asarray(fields[row], dtype=np.float32)
                if plane.shape != latitude.shape:
                    raise ValueError(f"{row} has a different surface grid than ordinary output metadata")
                if name == "hail":
                    plane = self._hour_hail(rain_key[:3], geometry, tick, plane, latitude, longitude)
                    if plane is None:
                        continue
                diagnosed[name] = xp.ascontiguousarray(plane)
        # Nor has any helicity at the start. THE BREAKAGE THIS PREVENTS (23 Dec 2026): in a set with a member begun
        # earlier, that member filed its last hour's largest helicity at the product's start beside zeros for the rest.
        if "UH" in resident and tick:
            diagnosed["uh"] = resident["UH"]
        for suffix in ("01", "02", "03"):
            if "UP_HELI_MAX" + suffix in resident and tick:
                diagnosed["uh" + suffix] = resident["UP_HELI_MAX" + suffix]
        for name, conditions in self.events.items():
            required = {condition.field for condition in conditions}
            if required <= set(diagnosed):
                event_key = (device, latitude.shape, name)
                inputs = {field: diagnosed[field][None] for field in required}
                if event_key not in self._events:
                    self._events[event_key] = PreparedCompoundField(inputs, conditions,
                        available_bytes=self._budget(), array_module=xp)
                event = self._events[event_key]
                event.rebind_fields(inputs)
                diagnosed[name] = event()[0]
        requested = {request.field for request in self.requests}
        supplied = {name: array[None] for name, array in diagnosed.items() if name in requested}
        # The member's frame before this one, on any footprint of the grid: the running maxima began there.
        from datetime import timedelta
        from woof.ensemble import maxima_periods
        if self.member_window_times is None:
            earlier = [old_tick for old_key, old_tick in self.output_ticks
                       if old_key[:3] == rain_key[:3] and old_tick < tick]
            last = lambda ticks: self.start_time + timedelta(microseconds=max(ticks)) if ticks else None
            began = maxima_periods.windows(supplied, valid_time, start_time=self.start_time, clock=maxima_clock,
                previous=last(earlier), on_the_hour=last([old for old in earlier if old % _HOUR_US == 0]))
        else:
            began = maxima_periods.closed_before(self.member_window_times.get(member_id), supplied, valid_time)
        maxima = {name: totals_stamp(since) for name, since in began.items()}
        complete = spool.submit(supplied, member_ids=(member_id,), valid_time=valid,
                                unavailable_fields=requested - set(supplied), array_module=xp,
                                **({"maxima_since": maxima} if maxima else {}))
        if any(name in supplied for name in ("ice_accretion", "freezing_rain_total")):
            with spool._lock:
                frame = spool.frames[valid]
                used = set(frame.get("ice_sampling_intervals_hours", []))
                if self.ice.last_interval is not None:
                    used.add(self.ice.last_interval)
                frame["ice_sampling_intervals_hours"] = sorted(used)
                spool._manifest_locked()
        self.output_ticks.add(output_key)
        for event in self._events.values():
            event.fields = {}
        cohort = self.cohorts.setdefault((index(grid_id), index(episode), valid), {})
        entry = cohort.setdefault(geometry, {"members": set(), "spool": spool})
        entry["members"].add(index(member_id))
        if complete and not self.defer_replay:
            self._schedule_product(spool, valid, device=device)
        return None


#: rain_relocations rows for a parent whose totals a two-way nest move replaced (woof.core.nest_rain_relocation).
#: Defined last so the CUDA compile sites above keep the lines the rounding audit names.
TWO_WAY_MOVE = "two-way feedback window after a nest move"

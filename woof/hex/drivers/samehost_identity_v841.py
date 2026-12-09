"""Byte-only owned-region reconstruction for N-rank forecast boundaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import importlib
import json
import math
import operator
import struct
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np

from woof.hex.partition_executor_v841 import (
    ExecutorError, classify_partition_axis, owned_block, scatter_owned_axis,
)
from woof.hex.partition_samehost_tables_v841 import build_all

__all__ = ["collect_owned", "collect_owned_deferred", "reconstruct_boundary", "assemble_owned_arrays", "assemble_owned_field"]

_PLURAL = {"cell": "cells", "edge": "edges", "vertex": "vertices"}
_PADDED_CARRIERS = frozenset(
    f"__backend__/seam/arrays/driver/{name}/ru"
    for name in ("pbl_tendencies", "radiation_tendencies", "cumulus_tendencies")
)
_EXPECTED_METADATA = (
    "identity/constructor_identity_sha256",
    "identity/n_columns",
    "surface_updates/identity/cells",
    "surface_updates/classification/",
    "surface_updates/physics_classification/",
)
#: Backend scalars that count the columns of a rank's own physics state: the gfs_v17 host's checkpoint state
#: (``woof.core.gfs_v17_host`` and ``gfs_v17_pool_f32`` export_state: its ``ncol`` and the pool's CCPP horizontal
#: extents). Each rank holds its local columns, so each rank's value differs by construction; the arrays they count
#: are assembled into the owned union, and the count is assembled with them: the union's column count, which is the
#: value one card records. THE BREAKAGE THIS PREVENTS (gfs_v17 on two cards at 30 km, 1 Dec 2026): every multi-rank
#: gfs_v17 forecast stopped at its end-of-run boundary on "rank 1: backend scalar metadata differs at
#: 'seam/scalars/gfs_v17_host/ncol'" after writing every history file.
_RANK_COLUMN_COUNTS = tuple(f"seam/scalars/gfs_v17_host/{leaf}" for leaf in (
    "ncol",
    "scalars/horizontal_dimension",
    "scalars/horizontal_loop_extent",
    "scalars/number_of_points_in_x_direction_for_this_MPI_rank",
    "scalars/number_of_x_points_for_current_cubed_sphere_tile",
))
_ATMO_FIELDS = (
    ("rho", "state", "cell"),
    ("rho_theta", "state", "cell"),
    ("rho_u", "state", "edge"),
    ("rho_w", "state", "cell"),
    ("scalars", "state", "cell"),
    ("theta_m", "saved", "cell"),
    ("exner", "saved", "cell"),
    ("density_perturbation", "saved", "cell"),
    ("rho_theta_perturbation", "saved", "cell"),
    ("pressure_perturbation", "saved", "cell"),
    ("normal_velocity", "saved", "edge"),
    ("vertical_velocity", "saved", "cell"),
)


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return np.ascontiguousarray(value)
    if type(value).__module__.split(".")[0] == "cupy":
        import cupy
        return cupy.asnumpy(value)
    return np.ascontiguousarray(np.asarray(value))


def _walk_leaves(prefix: str, item: Any, arrays: dict, scalars: dict) -> None:
    if isinstance(item, Mapping):
        for key in sorted(item):
            _walk_leaves(f"{prefix}/{key}" if prefix else str(key), item[key], arrays, scalars)
    elif isinstance(item, np.ndarray) or type(item).__module__.split(".")[0] == "cupy":
        arrays[prefix] = item
    elif isinstance(item, (str, int, float, bool)) or item is None:
        scalars[prefix] = item
    elif isinstance(item, (tuple, list)):
        for index, child in enumerate(item):
            _walk_leaves(f"{prefix}/{index}", child, arrays, scalars)
    else:
        scalars[prefix] = repr(item)


def _proof_module(proof: Any) -> Any:
    if proof is not None:
        return proof
    # The public forecast door loads its forecast module under this name.
    # Reuse that live module's bound proof rather than another import identity.
    for name in ("v841_forecast", "run_cuda_v841_forecast"):
        forecast = sys.modules.get(name)
        if forecast is not None and hasattr(forecast, "proof"):
            return forecast.proof
    return importlib.import_module("woof.hex.drivers.run_cuda_v841_full_physics_x4")


def collect_owned(layouts: Sequence[Any], rank: int, stack: Mapping[str, Any]) -> dict[str, Any]:
    """Keep owned bytes, native garbage, and named staggered artifacts distinct.

    Native regional state has one garbage cell and edge after each local
    entity extent. Physics runs that padded column too, so its backend fields
    include that tail. It must be retained in the global hash and must agree
    on every rank. Only the three unconsumed staggered-u carriers are artifacts.
    """
    header, hosts, derive = _collect(layouts, rank, stack, _to_numpy)
    blobs = [_derive_block(hosts[entry["path"]], *derive[entry["path"]]).tobytes(order="C")
             for entry in header["entries"]]
    return {"entries": header["entries"], "blobs": blobs, "backend_scalars": header["backend_scalars"],
            "time_seconds": header["time_seconds"]}


def collect_owned_deferred(layouts: Sequence[Any], rank: int, stack: Mapping[str, Any], download) -> tuple[dict, dict]:
    """:func:`collect_owned` with every array's host copy queued by ``download`` (a pinned or shared target) and
    nothing cut or copied yet: ``(header, hosts)``, where ``header["derive"][path]`` says how the rank's owned
    block is cut from ``hosts[path]`` (:func:`_derive_block`).  The words and entries are collect_owned's.

    THE COST THIS REMOVES (16 ranks, 15 km L127, 2026-11-26): collect_owned downloaded every array through pageable
    memory one after another, copied each owned block twice more (``owned_block`` and ``tobytes``) and the rank's
    reply carried the bytes in band; 418.69 s of the forecast thread went to two boundaries.
    """
    header, hosts, derive = _collect(layouts, rank, stack, download)
    header["derive"] = derive
    return header, hosts


def _derive_block(host: np.ndarray, kind: str, axis, owned, tail: int, *, contiguous: bool = True) -> np.ndarray:
    """The rank's boundary block of one local array: the owned entities, then the native or artifact tail."""
    if kind == "none":
        return host
    slices = [slice(None)] * host.ndim
    slices[axis] = slice(0, int(owned))
    block = host[tuple(slices)]
    if tail:
        slices[axis] = slice(-int(tail), None)
        return np.ascontiguousarray(np.concatenate((block, host[tuple(slices)]), axis=axis))
    return np.ascontiguousarray(block) if contiguous else block


def _collect(layouts, rank, stack, host_of):
    layout = layouts[rank]
    atmosphere = stack["driver"].atmosphere
    regional = int(atmosphere.state.rho.shape[-1]) == int(layout.n_local_cells) + 1
    entries, hosts, derive = [], {}, {}

    def add(path, host, kind, axis, *, padded=False, native_padding=False):
        tail = (2 if regional else 1) if padded else int(native_padding)
        if kind == "none":
            shape, owned = list(host.shape), None
        else:
            _, owned, local, _ = _entity_info(layout, kind)
            expected = local + tail
            if host.shape[axis] != expected:
                raise ExecutorError(f"{path}: local entity extent {host.shape[axis]} != {expected}")
            shape = list(host.shape)
            shape[axis] = owned + tail
        entries.append({
            "path": path, "dtype": host.dtype.str, "shape": shape,
            "kind": kind, "axis": axis, "padded": bool(padded),
            "native_padding": bool(native_padding),
        })
        hosts[path] = host
        derive[path] = (kind, axis, owned, tail)

    for name, owner, kind in _ATMO_FIELDS:
        source = atmosphere.state if owner == "state" else atmosphere.saved
        array = getattr(source, name)
        add(f"__atmosphere__/{owner}/{name}", host_of(array), kind, array.ndim - 1,
            native_padding=regional)

    arrays, scalars = {}, {}
    # The wave state is the run's one whole-mesh service on rank 0 (waves.attach_arwen), not a partitioned
    # field: it has no owned slice to assemble. THE BREAKAGE THIS PREVENTS: with waves on and more than one
    # rank, rank 0's restart state carried the spectrum and the others only a marker, and the boundary writer
    # stopped the run ("boundary entry paths diverge: only on rank 0 ['__backend__/waves/forcing/psfc', ...]").
    state = dict(stack["backend"].restart_state())
    state.pop("waves", None)
    if isinstance(state.get("surface_updates"), dict):
        su = dict(state["surface_updates"])
        su.pop("coupled_ocean", None)
        if isinstance(su.get("ocean"), dict) and su["ocean"].get("mode") == "coupled":
            su.pop("ocean", None)
        state["surface_updates"] = su
    _walk_leaves("", state, arrays, scalars)
    for path in sorted(arrays):
        host = host_of(arrays[path])
        full_path = f"__backend__/{path}"
        counts = {kind: _entity_info(layout, kind)[2] for kind in _PLURAL}
        if full_path in _PADDED_CARRIERS and host.ndim and host.shape[-1] == counts["cell"] + (2 if regional else 1):
            add(full_path, host, "cell", host.ndim - 1, padded=True)
            continue
        # Prefer native padded extents on regional fields, preserving both the
        # leading column axes and trailing MPAS field axes.
        matches = []
        if regional and host.ndim:
            for axis in dict.fromkeys((host.ndim - 1, 0)):
                matches = [(kind, axis) for kind, count in counts.items() if host.shape[axis] == count + 1]
                if matches:
                    break
            if len(matches) > 1:
                raise ExecutorError(f"{full_path}: native padded entity class is ambiguous")
        if matches:
            kind, axis = matches[0]
            add(full_path, host, kind, axis, native_padding=True)
            continue
        kind, axis = classify_partition_axis(
            host.shape, n_local_cells=counts["cell"],
            n_local_edges=counts["edge"], n_local_vertices=counts["vertex"],
        )
        padded = False
        if kind == "none" and host.ndim:
            for candidate, count in counts.items():
                if host.shape[-1] == count + 1:
                    kind, axis, padded = candidate, host.ndim - 1, True
                    break
        add(full_path, host, kind, axis, padded=padded)
    header = {"entries": entries, "backend_scalars": scalars, "time_seconds": float(atmosphere.state.time_seconds)}
    return header, hosts, derive


def _resolve_collected(item: Any) -> Mapping[str, Any]:
    """A rank's boundary collection as ``_decode_collected`` reads it: a reply mapping as before, or a streamed frame
    (``woof.hex.frame_transport``) whose blocks are views of the rank's own host copy (same host) or the owned blocks
    themselves (another host), waited for here, on the boundary writer's thread."""
    if isinstance(item, Mapping):
        return item
    header = dict(item.header)
    derive = header.pop("derive", None)
    form = header.pop("form", "local")
    blocks = {}
    for entry in header["entries"]:
        path = entry["path"]
        value = item.field(path).result()
        if form == "local":
            kind, axis, owned, tail = derive[path]
            value = _derive_block(value, kind, axis, owned, tail, contiguous=False)
        blocks[path] = value
        if hasattr(item, "release"):
            item.release(path)
    done_fn = getattr(item, "done_future", None)
    if callable(done_fn):
        done_fn().result()
    return {"header": header, "blocks": blocks}


def _entity_info(layout: Any, kind: str) -> tuple[np.ndarray, int, int, int]:
    plural = _PLURAL[kind]
    return (
        getattr(layout, f"{kind}_l2g"),
        int(getattr(layout, f"n_owned_{plural}")),
        int(getattr(layout, f"n_local_{plural}")),
        int(getattr(layout, f"_global_{plural}")),
    )


def _contiguous(block: np.ndarray) -> np.ndarray:
    return block.copy() if block.ndim == 0 else np.ascontiguousarray(block)


def _decode_collected(collected: Mapping[str, Any], rank: int) -> dict[str, Any]:
    decoded = "header" in collected
    header = collected["header"] if decoded else collected
    entries = header["entries"]
    if not decoded and len(entries) != len(collected["blobs"]):
        raise ExecutorError(f"rank {rank}: entry and blob counts differ")
    blocks: dict[str, np.ndarray] = {}
    by_path: dict[str, dict[str, Any]] = {}
    for position, original in enumerate(entries):
        entry = dict(original)
        path = entry["path"]
        if not isinstance(path, str) or not path.startswith(("__atmosphere__/", "__backend__/")):
            raise ExecutorError(f"rank {rank}: unrecognized boundary path {path!r}")
        if path in by_path:
            raise ExecutorError(f"rank {rank}: duplicate boundary path {path!r}")
        try:
            dtype = np.dtype(entry["dtype"])
            shape = tuple(operator.index(extent) for extent in entry["shape"])
        except (TypeError, ValueError) as exc:
            raise ExecutorError(f"rank {rank} {path}: invalid dtype or shape") from exc
        if dtype.hasobject or any(extent < 0 for extent in shape):
            raise ExecutorError(f"rank {rank} {path}: object dtype or negative shape")
        if decoded:
            block = np.asarray(collected["blocks"][path])
            if block.dtype != dtype or block.shape != shape:
                raise ExecutorError(f"rank {rank} {path}: block differs from its dtype/shape header")
        else:
            blob = collected["blobs"][position]
            nbytes = math.prod(shape) * dtype.itemsize
            if len(blob) != nbytes:
                raise ExecutorError(
                    f"rank {rank} {path}: blob has {len(blob)} bytes, header requires {nbytes}"
                )
            block = np.frombuffer(blob, dtype=dtype).reshape(shape)
        kind = entry["kind"]
        if kind not in (*_PLURAL, "none"):
            raise ExecutorError(f"rank {rank} {path}: unknown entity kind {kind!r}")
        axis = entry["axis"]
        if kind == "none":
            if axis is not None or entry.get("padded", False) or entry.get("native_padding", False):
                raise ExecutorError(f"rank {rank} {path}: a constant has an entity axis or pad")
        else:
            try:
                axis = operator.index(axis)
            except TypeError as exc:
                raise ExecutorError(f"rank {rank} {path}: entity axis must be an integer") from exc
            if not 0 <= axis < len(shape):
                raise ExecutorError(f"rank {rank} {path}: entity axis {axis} is outside shape {shape}")
        entry.update(dtype=dtype.str, shape=list(shape), axis=axis)
        if entry.get("padded", False) and entry.get("native_padding", False):
            raise ExecutorError(f"rank {rank} {path}: native garbage cannot also be an artifact")
        by_path[path] = entry
        # A streamed block is a view of the rank's host copy; every reader below takes strided arrays, so it is
        # not copied here (a 15 km L127 boundary is about 123 GB).
        blocks[path] = block if decoded and block.ndim else _contiguous(block)
    if decoded and set(collected["blocks"]) != set(by_path):
        raise ExecutorError(f"rank {rank}: decoded block paths differ from entry paths")
    scalars = header["backend_scalars"]
    if not isinstance(scalars, Mapping):
        raise ExecutorError(f"rank {rank}: backend scalar metadata is not a mapping")
    time_seconds = float(header["time_seconds"])
    if not math.isfinite(time_seconds):
        raise ExecutorError(f"rank {rank}: model time is not finite")
    return {"entries": by_path, "blocks": blocks, "scalars": dict(scalars), "time": time_seconds}


def _validate_pair_schema(path: str, entries: Sequence[Mapping[str, Any]], blocks: Sequence[np.ndarray]) -> tuple[str, int | None, bool, bool]:
    first = entries[0]
    kind, axis, padded = first["kind"], first["axis"], bool(first.get("padded", False))
    native_padding = bool(first.get("native_padding", False))
    shape = blocks[0].shape
    for rank, (entry, block) in enumerate(zip(entries, blocks)):
        if (entry["kind"], entry["axis"], bool(entry.get("padded", False)), bool(entry.get("native_padding", False))) != (kind, axis, padded, native_padding):
            raise ExecutorError(f"rank {rank} {path}: entity kind/axis/pad schema differs")
        if block.dtype != blocks[0].dtype:
            raise ExecutorError(f"rank {rank} {path}: dtype differs between ranks")
        if len(block.shape) != len(shape) or any(
            extent != shape[index]
            for index, extent in enumerate(block.shape)
            if index != axis
        ):
            raise ExecutorError(f"rank {rank} {path}: non-entity shape differs between ranks")
    return kind, axis, padded, native_padding


def _assemble_blocks(layouts: Sequence[Any], blocks: Sequence[np.ndarray], kind: str, axis: int, *, owned_only: bool, native_padding: bool = False,
                     result: np.ndarray | None = None) -> np.ndarray:
    shape = list(blocks[0].shape)
    shape[axis] = _entity_info(layouts[0], kind)[3] + int(native_padding)
    if result is None:
        result = np.empty(tuple(shape), dtype=blocks[0].dtype)
    elif tuple(result.shape) != tuple(shape) or result.dtype != blocks[0].dtype:
        raise ExecutorError(f"{kind}: the assembly target is {result.dtype}{list(result.shape)}, "
                            f"{blocks[0].dtype}{shape} needed")
    if _split_rows(result, axis, blocks):
        _scatter_split(layouts, blocks, kind, axis, result, owned_only=owned_only, native_padding=native_padding)
    for rank, (layout, block) in enumerate(zip(layouts, blocks)):
        l2g, owned, local, _global = _entity_info(layout, kind)
        allowed = (owned + int(native_padding),) if owned_only else (owned + int(native_padding), local + int(native_padding))
        if block.shape[axis] not in allowed:
            raise ExecutorError(
                f"rank {rank} {kind}: entity axis {block.shape[axis]} is not an expected extent {allowed}"
            )
        slices = [slice(None)] * block.ndim
        slices[axis] = slice(0, owned)
        if not _split_rows(result, axis, blocks):
            scatter_owned_axis(result, block[tuple(slices)], np.asarray(l2g), owned, axis)
        if native_padding:
            slices[axis] = slice(-1, None)
            tail = block[tuple(slices)]
            if rank == 0:
                result[tuple(slices)] = tail
            elif tail.tobytes() != result[tuple(slices)].tobytes():
                raise ExecutorError(f"rank {rank} {kind}: native garbage differs bytewise between ranks")
    return result


#: A trailing-axis field at least this large is scattered by row ranges on the gather threads at once.
_SPLIT_BYTES = 64 << 20
_ROW_POOL = None
_ROW_POOL_LOCK = __import__("threading").Lock()


def _split_rows(result, axis, blocks) -> bool:
    return (result.ndim >= 2 and axis == result.ndim - 1 and result.shape[0] >= 2
            and result.nbytes >= _SPLIT_BYTES and _gather_threads() > 1)


def _row_pool():
    """One pool for row-range scatters (shared by every field, so nested field threads do not multiply it)."""
    global _ROW_POOL
    with _ROW_POOL_LOCK:
        if _ROW_POOL is None:
            from concurrent.futures import ThreadPoolExecutor
            _ROW_POOL = ThreadPoolExecutor(max_workers=_gather_threads(), thread_name_prefix="hex-gather-rows")
        return _ROW_POOL


def _scatter_split(layouts, blocks, kind, axis, result, *, owned_only, native_padding):
    """``scatter_owned_axis`` for every rank, split by ranges of the leading axis over the gather threads.

    THE COST THIS REMOVES (15 km L127 replay, the RTX 5090 host, 2026-11-26): one field's scatter ran on one thread (about 1.2
    GB/s), so a history frame could be assembled only as fast as fields were in flight; with another host's slabs
    held to a staging budget that was one or two fields, and 16 ranks took 129 s.  Each row range writes only its own
    rows: the words are the one-thread scatter's.
    """
    targets = []
    for rank, (layout, block) in enumerate(zip(layouts, blocks)):
        l2g, owned, local, _global = _entity_info(layout, kind)
        allowed = (owned + int(native_padding),) if owned_only else (owned + int(native_padding), local + int(native_padding))
        if block.shape[axis] not in allowed:
            raise ExecutorError(
                f"rank {rank} {kind}: entity axis {block.shape[axis]} is not an expected extent {allowed}"
            )
        if block.dtype != result.dtype:
            raise ExecutorError(
                f"shipment scatter never converts dtype ({block.dtype} into {result.dtype})"
            )
        targets.append((block, np.asarray(np.asarray(l2g)[: int(owned)], dtype=np.int64), int(owned)))
    rows = result.shape[0]
    parts = min(rows, 4 * _gather_threads())
    step = -(-rows // parts)

    def scatter(start):
        stop = min(rows, start + step)
        view = result[start:stop]
        for block, index, owned in targets:
            view[..., index] = block[start:stop, ..., :owned]
    list(_row_pool().map(scatter, range(0, rows, step)))


def reconstruct_boundary(layouts: Sequence[Any], collected_sequence: Sequence[Mapping[str, Any]], proof: Any = None) -> dict[str, Any]:
    """Fingerprint the full owned union in the existing single-card schema.

    A collection is a rank's reply mapping, or a streamed frame (``woof.hex.frame_transport``) that is waited for
    here.  By default every entity array with a trailing entity axis is hashed as it is assembled, a few rows at a
    time on many threads, without the whole global array ever existing (:func:`_streamed_digest`); the record is
    byte for byte the one the whole-array path writes (``WOOF_HEX_BOUNDARY_STREAMED=0``, kept as the proof oracle).

    THE COST THIS REMOVES (16 ranks, 15 km L127, 2026-11-26): every boundary assembled about 123 GB of global arrays
    in rank 0 and hashed the 38.6 GB atmosphere on one thread (``fingerprint_atmosphere``); the boundary writer was
    busy 443 s and the end-of-run drain waited 200.86 s for it.
    """

    layouts = tuple(layouts)
    collected_sequence = tuple(collected_sequence)
    if len(layouts) != len(collected_sequence):
        raise ExecutorError("boundary collection count differs from rank count")
    build_all(layouts)
    decoded = [_decode_collected(_resolve_collected(item), rank) for rank, item in enumerate(collected_sequence)]
    collected_sequence = None
    first = decoded[0]
    atmosphere_fields = _ATMO_FIELDS
    expected_atmosphere = {
        f"__atmosphere__/{owner}/{name}": kind
        for name, owner, kind in atmosphere_fields
    }
    actual_atmosphere = {path for path in first["entries"] if path.startswith("__atmosphere__/")}
    if actual_atmosphere != set(expected_atmosphere):
        raise ExecutorError("boundary does not cover the required atmosphere field schema")
    for path, kind in expected_atmosphere.items():
        entry = first["entries"][path]
        if entry["kind"] != kind or entry["axis"] != len(entry["shape"]) - 1 or entry.get("padded", False):
            raise ExecutorError(f"{path}: atmosphere entity schema differs from the collector law")
    _assemble_rank_column_counts(layouts, decoded)
    metadata_diffs = []
    for rank, item in enumerate(decoded[1:], 1):
        if struct.pack("!d", item["time"]) != struct.pack("!d", first["time"]):
            raise ExecutorError(f"rank {rank}: ranks disagree about model time at a boundary")
        if set(item["entries"]) != set(first["entries"]):
            raise ExecutorError(f"rank {rank}: boundary entry paths diverge: only on rank 0 "
                                f"{sorted(set(first['entries']) - set(item['entries']))}, only on this rank "
                                f"{sorted(set(item['entries']) - set(first['entries']))}")
        if set(item["scalars"]) != set(first["scalars"]):
            raise ExecutorError(f"rank {rank}: backend scalar metadata paths diverge")
        for path in sorted(first["scalars"]):
            mine, theirs = first["scalars"][path], item["scalars"][path]
            same = json.dumps(mine, sort_keys=True) == json.dumps(theirs, sort_keys=True)
            if not same:
                if not any(marker in path for marker in _EXPECTED_METADATA):
                    raise ExecutorError(f"rank {rank}: backend scalar metadata differs at {path!r}")
                metadata_diffs.append({"rank": rank, "path": path, "rank0": mine, "value": theirs})

    assembled = {}
    artifacts = {}
    deferred = []
    for path in sorted(first["entries"]):
        entries = [item["entries"][path] for item in decoded]
        blocks = [item["blocks"][path] for item in decoded]
        kind, axis, padded, native_padding = _validate_pair_schema(path, entries, blocks)
        if padded:
            if path not in _PADDED_CARRIERS or kind != "cell" or axis != blocks[0].ndim - 1:
                raise ExecutorError(f"{path}: padded leaf is not a named staggered-u carrier")
            artifact = {"dtype": blocks[0].dtype.str, "kind": kind, "law": "batch-order staggered-u carrier; unconsumed by the seam"}
            for rank, (layout, block) in enumerate(zip(layouts, blocks)):
                owned = _entity_info(layout, kind)[1]
                regional = bool(first["entries"]["__atmosphere__/state/rho"].get("native_padding", False))
                tail = 2 if regional else 1
                if block.shape[axis] != owned + tail:
                    raise ExecutorError(f"rank {rank} {path}: padded carrier is not owned extent plus {tail}")
                artifact[f"rank{rank}_shape"] = list(block.shape)
                artifact[f"rank{rank}_sha256"] = hashlib.sha256(block.tobytes()).hexdigest()
            artifacts[path[len("__backend__/"):]] = artifact
        elif kind == "none":
            if any(block.tobytes() != blocks[0].tobytes() for block in blocks[1:]):
                raise ExecutorError(f"{path}: non-entity constants differ bytewise between ranks")
            assembled[path] = blocks[0]
        else:
            assert axis is not None
            assembled[path] = None  # keeps the sorted insertion order
            deferred.append((path, blocks, kind, axis, native_padding))
    decoded = None
    for name, owner, _kind in atmosphere_fields:
        path = f"__atmosphere__/{owner}/{name}"
        if path not in assembled:
            raise ExecutorError(f"boundary is missing required atmosphere field {path!r}")
    backend_paths = [path for path in assembled if path.startswith("__backend__/")]
    if {path[len("__backend__/"):] for path in backend_paths} & set(first["scalars"]):
        raise ExecutorError("backend array and scalar paths overlap")

    # The record is the bound proof module's law (its array hash and canonical JSON); a module that does not offer
    # those two pieces is fingerprinted from whole arrays, by its own fingerprint_nested_arrays.
    module = _proof_module(proof)
    if _streamed_boundary() and hasattr(module, "array_sha256") and hasattr(module, "canonical_json_sha256"):
        record = _streamed_record(layouts, first, assembled, deferred, proof)
    else:
        gathered = _parallel_fields(
            lambda item: _assemble_blocks(layouts, item[1], item[2], item[3], owned_only=True,
                                          native_padding=item[4]), deferred)
        for (path, *_), value in zip(deferred, gathered):
            assembled[path] = value
        record = _whole_array_record(first, assembled, proof)
    if artifacts:
        record["batch_order_artifacts"] = artifacts
    if metadata_diffs:
        record["rank_metadata_divergences"] = metadata_diffs
    return record


def _assemble_rank_column_counts(layouts, decoded) -> None:
    """Each rank's :data:`_RANK_COLUMN_COUNTS` value, checked to be its local column count, becomes the owned
    union's column count (the sum of the owned counts), in place."""
    regional = bool(decoded[0]["entries"]["__atmosphere__/state/rho"].get("native_padding", False))
    union = _entity_info(layouts[0], "cell")[3] + int(regional)
    for path in _RANK_COLUMN_COUNTS:
        for rank, (layout, item) in enumerate(zip(layouts, decoded)):
            if path not in item["scalars"]:
                continue        # a rank without it is named by the path comparison that follows
            local = _entity_info(layout, "cell")[2] + int(regional)
            value = item["scalars"][path]
            if isinstance(value, bool) or not isinstance(value, int) or value != local:
                raise ExecutorError(f"rank {rank}: {path!r} is {value!r}, not the rank's {local} local columns")
            item["scalars"][path] = union


def _whole_array_record(first, assembled, proof):
    """The record from whole global arrays (the path before streaming; ``WOOF_HEX_BOUNDARY_STREAMED=0``)."""
    from woof.hex.cuda_dualrun import fingerprint_atmosphere
    state = SimpleNamespace(time_seconds=first["time"])
    saved = SimpleNamespace()
    for name, owner, _kind in _ATMO_FIELDS:
        setattr(state if owner == "state" else saved, name, assembled[f"__atmosphere__/{owner}/{name}"])
    backend = {
        path[len("__backend__/"):]: value
        for path, value in assembled.items()
        if path.startswith("__backend__/")
    }
    backend.update(first["scalars"])
    return {
        "atmosphere": fingerprint_atmosphere(SimpleNamespace(state=state, saved=saved)),
        "backend": _proof_module(proof).fingerprint_nested_arrays(backend),
    }


def _streamed_boundary() -> bool:
    import os
    text = os.environ.get("WOOF_HEX_BOUNDARY_STREAMED", "1").strip()
    if text not in ("0", "1"):
        raise ExecutorError("WOOF_HEX_BOUNDARY_STREAMED must be 0 or 1; prevents an unnamed fingerprint path")
    return text == "1"


#: Rows of a streamed boundary array assembled at once (per thread), in bytes of the global rows.
_STREAM_BYTES = 64 << 20


def _fingerprint_workers() -> int:
    import os
    text = os.environ.get("WOOF_HEX_FINGERPRINT_THREADS", "").strip()
    if text:
        try:
            value = int(text)
        except ValueError:
            value = 0
        if value < 1:
            raise ExecutorError("WOOF_HEX_FINGERPRINT_THREADS must be a positive integer")
        return value
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def _streams(blocks, axis) -> bool:
    return blocks[0].ndim >= 2 and axis == blocks[0].ndim - 1


def _streamed_digest(layouts, blocks, kind, native_padding, digest, *, finite_name=None):
    """Assemble one trailing-axis entity array a few global rows at a time and feed each to ``digest``.

    Every row is the whole-array path's row: owned words scattered by ``l2g``, then (native padding) rank 0's
    garbage column, checked against every other rank's.  Returns the global shape.  ``finite_name``: refuse a
    non-finite word as ``fingerprint_array`` does.
    """
    from woof.hex.cuda_dualrun import CudaDualRunError
    axis = blocks[0].ndim - 1
    dtype = blocks[0].dtype
    width = _entity_info(layouts[0], kind)[3] + int(native_padding)
    rows = int(math.prod(blocks[0].shape[:-1]))
    owned_counts, indices, flats = [], [], []
    for rank, (layout, block) in enumerate(zip(layouts, blocks)):
        l2g, owned, _local, _global = _entity_info(layout, kind)
        allowed = (owned + int(native_padding),)
        if block.shape[axis] not in allowed:
            raise ExecutorError(
                f"rank {rank} {kind}: entity axis {block.shape[axis]} is not an expected extent {allowed}"
            )
        owned_counts.append(owned)
        indices.append(np.asarray(np.asarray(l2g)[:owned], dtype=np.int64))
        flats.append(block.reshape(rows, block.shape[-1]))
    step = max(1, _STREAM_BYTES // max(1, width * dtype.itemsize))
    buffer = np.empty((min(step, rows), width), dtype=dtype)
    for start in range(0, rows, step):
        count = min(step, rows - start)
        view = buffer[:count]
        for rank, (flat, index, owned) in enumerate(zip(flats, indices, owned_counts)):
            view[:, index] = flat[start:start + count, :owned]
            if native_padding:
                tail = flat[start:start + count, -1:]
                if rank == 0:
                    view[:, -1:] = tail
                elif tail.tobytes() != view[:, -1:].tobytes():
                    raise ExecutorError(f"rank {rank} {kind}: native garbage differs bytewise between ranks")
        if finite_name is not None and dtype.kind in "fc" and not bool(np.all(np.isfinite(view))):
            raise CudaDualRunError(f"{finite_name} contains non-finite values")
        digest.update(memoryview(view).cast("B"))
    return tuple(blocks[0].shape[:-1]) + (width,)


def _streamed_record(layouts, first, assembled, deferred, proof):
    """The boundary record with every entity array hashed as it is assembled (see :func:`reconstruct_boundary`).

    The record's shape is ``fingerprint_atmosphere`` and ``fingerprint_nested_arrays`` exactly: the same digests of
    the same bytes, put together the same way (tests compare the two paths' records byte for byte).
    """
    from woof.hex import cuda_dualrun
    module = _proof_module(proof)
    entity = {path: (blocks, kind, axis, native_padding) for path, blocks, kind, axis, native_padding in deferred}
    # Transfer sole ownership of per-rank block lists to ``entity`` so ``entity.pop(path)`` drops the last view.
    if isinstance(deferred, list):
        deferred.clear()
    atmosphere_names = {f"__atmosphere__/{owner}/{name}": name for name, owner, _kind in _ATMO_FIELDS}

    def atmosphere_field(path):
        name = atmosphere_names[path]
        if path in entity and _streams(entity[path][0], entity[path][2]):
            blocks, kind, _axis, native_padding = entity[path]
            if blocks[0].dtype.hasobject:
                raise cuda_dualrun.CudaDualRunError(f"{name} has an object dtype")
            digest = hashlib.sha256()
            shape = _streamed_digest(layouts, blocks, kind, native_padding, digest, finite_name=name)
            core = {"name": str(name), "dtype": blocks[0].dtype.str, "shape": [int(v) for v in shape],
                    "bytes": int(math.prod(shape)) * blocks[0].dtype.itemsize, "bytes_sha256": digest.hexdigest()}
            return {**core, "sha256": cuda_dualrun._json_sha256(core)}
        return cuda_dualrun.fingerprint_array(name, _whole(layouts, path, assembled, entity))

    def backend_field(path):
        if path in entity and _streams(entity[path][0], entity[path][2]):
            blocks, kind, _axis, native_padding = entity[path]
            digest = hashlib.sha256()
            shape = tuple(blocks[0].shape[:-1]) + (_entity_info(layouts[0], kind)[3] + int(native_padding),)
            digest.update(blocks[0].dtype.str.encode("ascii"))
            digest.update(b"\0")
            digest.update(json.dumps(list(shape), separators=(",", ":")).encode())
            digest.update(b"\0")
            if math.prod(shape):
                _streamed_digest(layouts, blocks, kind, native_padding, digest)
            return {"dtype": blocks[0].dtype.str, "shape": list(shape), "sha256": digest.hexdigest()}
        value = _whole(layouts, path, assembled, entity)
        return {"dtype": value.dtype.str, "shape": list(value.shape), "sha256": module.array_sha256(value)}

    def size(path):
        if path in entity:
            blocks = entity[path][0]
            return sum(block.nbytes for block in blocks)
        value = assembled[path]
        return 0 if value is None else value.nbytes

    jobs = [path for path in assembled]
    jobs.sort(key=size, reverse=True)   # the largest first, so the last thread does not start the largest array
    workers = min(_fingerprint_workers(), len(jobs)) or 1

    def run(path):
        try:
            return path, (atmosphere_field(path) if path in atmosphere_names else backend_field(path))
        finally:
            # Drop per-rank views as each boundary field finishes hashing so shared-arena leases return promptly.
            entity.pop(path, None)
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hex-boundary-hash") as pool:
            done = dict(pool.map(run, jobs))
    else:
        done = dict(map(run, jobs))
    entity.clear()

    def group(names, metadata):
        fields = {name: done[path] for name in sorted(names)
                  for path in [next(p for p, n in atmosphere_names.items() if n == name)]}
        core = {"metadata": dict(metadata), "fields": fields}
        return {**core, "sha256": cuda_dualrun._json_sha256(core)}
    time_seconds = float(first["time"])
    core = {
        "model_time_seconds": time_seconds,
        "state": group(cuda_dualrun.STATE_FIELDS, {"time_seconds": time_seconds}),
        "saved_diagnostics": group(cuda_dualrun.SIDECAR_FIELDS, {"kind": "DrySavedDiagnostics"}),
    }
    atmosphere = {**core, "sha256": cuda_dualrun._json_sha256(core)}

    # fingerprint_nested_arrays's walk over the backend mapping: sorted keys; an array is a field, a plain value a
    # scalar, a sequence walked by index, anything else its repr.
    backend = {path[len("__backend__/"):]: path for path in assembled if path.startswith("__backend__/")}
    backend.update({key: _SCALAR for key in first["scalars"]})
    fields, scalars = {}, {}

    def walk(path, item):
        if isinstance(item, Mapping):
            for key in sorted(item):
                walk(f"{path}/{key}" if path else str(key), item[key])
        elif isinstance(item, (str, int, float, bool)) or item is None:
            scalars[path] = item
        elif isinstance(item, (tuple, list)):
            for index, child in enumerate(item):
                walk(f"{path}/{index}", child)
        else:
            scalars[path] = repr(item)
    for key in sorted(backend):
        if backend[key] is _SCALAR:
            walk(key, first["scalars"][key])
        else:
            fields[key] = done[backend[key]]
    core = {"arrays": fields, "scalars": scalars}
    return {"atmosphere": atmosphere, "backend": {**core, "sha256": module.canonical_json_sha256(core)}}


_SCALAR = object()


def _whole(layouts, path, assembled, entity):
    """One boundary array assembled whole (a constant, or an entity array whose entity axis is not trailing)."""
    if path not in entity:
        return assembled[path]
    blocks, kind, axis, native_padding = entity[path]
    return _assemble_blocks(layouts, blocks, kind, axis, owned_only=True, native_padding=native_padding)


def assemble_owned_arrays(layouts: Sequence[Any], mappings: Sequence[Mapping[str, Any]], *, kinds: Mapping[str, str] | None = None,
                          native_pads: Sequence[str] = (), consume: bool = False, out=None) -> dict[str, np.ndarray]:
    """Assemble trailing-axis history arrays from local or owned-only blocks.

    ``kinds`` maps field names to cell/edge/vertex, or none for constants.
    Without an override, an entity class is inferred only when every rank's
    trailing extent names one unambiguous class.

    ``out``: None (the arrays are allocated here), or ``out(name, shape, dtype) -> ndarray``, a writable target for
    each field (a frame map); every assembled word goes there and nothing frame-sized is allocated here.  A mapping
    may also be a rank frame (``.result()``) from ``ProcessRankGroup.call("capture", deferred=True)``.
    """

    layouts = tuple(layouts)
    mappings = tuple(mapping.result() if hasattr(mapping, "result") and not isinstance(mapping, Mapping)
                     else mapping for mapping in mappings)
    if len(layouts) != len(mappings):
        raise ExecutorError("history collection count differs from rank count")
    build_all(layouts)
    paths = set(mappings[0])
    if any(set(mapping) != paths for mapping in mappings[1:]):
        raise ExecutorError("history field paths diverge between ranks")
    if kinds is not None and set(kinds) - paths:
        raise ExecutorError("history kind overrides name an absent field")
    if set(native_pads) - paths:
        raise ExecutorError("native padding overrides name an absent field")
    ordered = sorted(paths)
    # Each field is gathered independently; with the GIL disabled the numpy
    # scatters run in parallel.  Results are placed in the same sorted order.
    def assemble(path):
        result = _assemble_one(path, layouts, mappings, kinds, native_pads, out=out)
        if consume:
            # Each rank field dies after its scatter, before the next frame.
            for mapping in mappings:
                mapping.pop(path)
        return result
    results = _parallel_fields(assemble, ordered)
    return dict(zip(ordered, results))


def assemble_owned_field(layouts: Sequence[Any], pending: Sequence[Any], name: str, kind: str | None, out=None, *,
                         native_pad: bool = False, _validated: bool = False) -> np.ndarray:
    """One history field assembled as soon as every rank's slab of it is on this host.

    ``pending`` holds one rank frame per rank (``ProcessRankGroup.call("capture", deferred=True)``: ``.field(name)``
    is a Future) or one plain mapping per rank.  ``kind`` and ``native_pad`` mean what ``kinds[name]`` and
    ``name in native_pads`` mean to :func:`assemble_owned_arrays`, whose words this returns; ``out`` likewise.  After
    the scatter each rank frame lets go of its slab (``.release(name)``), so another host's staging stays bounded.
    """
    layouts = tuple(layouts)
    if len(layouts) != len(pending):
        raise ExecutorError("history collection count differs from rank count")
    if not _validated:
        build_all(layouts)
    blocks = {}
    for frame in pending:
        if isinstance(frame, Mapping):
            blocks.setdefault("mappings", []).append({name: frame[name]})
        elif hasattr(frame, "field"):
            blocks.setdefault("mappings", []).append({name: frame.field(name).result()})
        else:
            blocks.setdefault("mappings", []).append({name: frame.result()[name]})
    mappings = blocks["mappings"]
    result = _assemble_one(name, layouts, mappings, {name: kind} if kind is not None else None,
                           (name,) if native_pad else (), out=out)
    mappings = blocks = None
    for frame in pending:
        if hasattr(frame, "release"):
            frame.release(name)
    return result


def _gather_threads() -> int:
    import os
    text = os.environ.get("WOOF_HEX_GATHER_THREADS", "16")
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise ExecutorError("WOOF_HEX_GATHER_THREADS must be a positive integer")
    return value


def _parallel_fields(function, items):
    """Map ``function`` over ``items`` on WOOF_HEX_GATHER_THREADS threads, in order.

    Breakage it prevents: the coordinator gathered every history field one
    after another (about 27 s per 15 km frame with every rank stalled, 8-card RTX PRO 6000 host
    smoke 2026-10-10).  Each field's gather writes only its own output array.
    """
    items = list(items)
    workers = min(_gather_threads(), len(items))
    if workers <= 1:
        return [function(item) for item in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hex-gather") as pool:
        return list(pool.map(function, items))


def _assemble_one(path, layouts, mappings, kinds, native_pads, *, out=None):
    """One field of :func:`assemble_owned_arrays` (unchanged law, now per field).

    ``out(name, shape, dtype)``: the field's target; the words written there are the words returned without it.
    """
    blocks = [np.asarray(mapping[path]) for mapping in mappings]
    if any(block.dtype.hasobject for block in blocks):
        raise ExecutorError(f"{path}: history arrays cannot have object dtype")
    kind = (kinds or {}).get(path)
    pad = None
    if path in native_pads:
        if kind not in _PLURAL:
            raise ExecutorError(f"{path}: native padding needs an explicit entity kind")
        for rank, (layout, block) in enumerate(zip(layouts, blocks)):
            if not block.ndim or block.shape[-1] != _entity_info(layout, kind)[2] + 1:
                raise ExecutorError(f"rank {rank} {path}: native garbage extent differs")
        pad = _contiguous(blocks[0][..., -1:])
        if any(block.dtype != pad.dtype or block[..., -1:].shape != pad.shape
               or _contiguous(block[..., -1:]).tobytes() != pad.tobytes() for block in blocks[1:]):
            raise ExecutorError(f"{path}: native garbage columns differ bytewise")
        blocks = [block[..., :-1] for block in blocks]
    if kind is None:
        candidates = []
        for candidate in _PLURAL:
            if all(
                block.ndim > 0 and block.shape[-1] in _entity_info(layout, candidate)[1:3]
                for layout, block in zip(layouts, blocks)
            ):
                candidates.append(candidate)
        if len(candidates) > 1:
            raise ExecutorError(f"{path}: history entity class is ambiguous; supply its kind")
        kind = candidates[0] if candidates else "none"
    if kind not in (*_PLURAL, "none"):
        raise ExecutorError(f"{path}: unknown history entity kind {kind!r}")
    axis = None if kind == "none" else blocks[0].ndim - 1
    if axis is not None and axis < 0:
        raise ExecutorError(f"{path}: a scalar has no history entity axis")
    entries = [{"kind": kind, "axis": axis, "padded": False} for _ in layouts]
    _validate_pair_schema(path, entries, blocks)
    if kind == "none":
        if any(block.tobytes() != blocks[0].tobytes() for block in blocks[1:]):
            raise ExecutorError(f"{path}: non-entity history constants differ bytewise")
        if out is None:
            return _contiguous(blocks[0])
        target = out(path, tuple(blocks[0].shape), blocks[0].dtype)
        target[...] = blocks[0]
        return target
    assert axis is not None
    if out is None:
        assembled = _assemble_blocks(layouts, blocks, kind, axis, owned_only=False)
        if pad is not None:
            assembled = np.ascontiguousarray(np.concatenate((assembled, pad), axis=axis))
        return assembled
    shape = list(blocks[0].shape)
    shape[axis] = _entity_info(layouts[0], kind)[3] + (0 if pad is None else pad.shape[axis])
    target = out(path, tuple(shape), blocks[0].dtype)
    if tuple(target.shape) != tuple(shape) or target.dtype != blocks[0].dtype:
        raise ExecutorError(f"{path}: the frame map gave {target.dtype}{list(target.shape)}, "
                            f"{blocks[0].dtype}{shape} needed")
    body = target if pad is None else target[..., :-pad.shape[axis]]
    _assemble_blocks(layouts, blocks, kind, axis, owned_only=False, result=body)
    if pad is not None:
        target[..., -pad.shape[axis]:] = pad
    return target

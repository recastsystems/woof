"""Parallel deflate for history frames: the file HDF5 writes, on every core.

THE SINGLE-THREAD STAGE THIS REMOVES (B4, the 2026-10-16 global operations gap list,
the project rule: no single-CPU path on the critical path): a history
frame is a netCDF-4 file whose variables carry the shuffle and zlib level-1
filters, and HDF5 runs that pipeline chunk by chunk on the one thread that
called it.

WHAT THIS DOES (version 3, 26 Nov 2026).  :func:`frame` opens an encoder
session of the Rust library ``rust/history-deflate`` around one
``write_snapshot_netcdf`` call.  The writer hands each field to the session as
it reads it, worker threads on every core compress that field's chunks in the
order they will be written, and the writer thread puts them in the file
(:mod:`woof.hex.history_encode` says how, and why the file is the same bytes).
Version 2's content-addressed store, which filled with chunks nobody asked for
at 15 km L127 (HDF5 then compressed most chunks itself, on one thread), is gone.

The session reads no field itself: ``frame`` only binds the codec and the chunk
layouts, so a caller may hand ``write_snapshot_netcdf`` a lazy mapping whose
fields arrive one by one.

Only the background history writer processes engage it
(:mod:`woof.hex.history_writer`, the same-host writer child): those processes
do nothing but write frames, so no other HDF5 call can meet the swapped filter
entries.

``WOOF_HEX_HISTORY_DEFLATE=off`` writes every frame the single-thread way.
``WOOF_HEX_HISTORY_CODEC`` (``woof.hex.history_compression.history_codec``)
picks ``deflate-fast`` (the default outside strict numerics: libdeflate level 1,
the same values, other bytes) or ``deflate`` (the same bytes HDF5 writes). A
``deflate-fast`` the user named is refused where the library does not load; the
default is written with zlib there.
``WOOF_HEX_HISTORY_DEFLATE_THREADS`` sets the worker count (default: every
CPU this process may run on), ``WOOF_HEX_HISTORY_DEFLATE_BUDGET_MIB`` the room
for built chunks, and ``WOOF_HEX_HISTORY_ENCODER_MIB`` (default 4096) the cap
on room plus worker scratch (:func:`woof.hex.history_encode.plan`).
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Iterator, Mapping

import numpy as np

from . import history_compression, history_encode
from .netcdf_lock import NETCDF

ENVIRONMENT = "WOOF_HEX_HISTORY_DEFLATE"
LIBRARY_ENVIRONMENT = "WOOF_HEX_HISTORY_DEFLATE_LIB"
THREADS_ENVIRONMENT = "WOOF_HEX_HISTORY_DEFLATE_THREADS"
BUDGET_ENVIRONMENT = "WOOF_HEX_HISTORY_DEFLATE_BUDGET_MIB"
MARKER = b"hex-history-deflate-v3"
LIBRARY_NAME = "libhex_history_deflate.so"
WRITER = "write_snapshot_netcdf"
CODECS = {"deflate": 0, "deflate-fast": 1}


def enabled() -> bool:
    return os.environ.get(ENVIRONMENT, "on").strip().lower() not in ("off", "0", "no", "false")


def library_path() -> Path | None:
    """``$WOOF_HEX_HISTORY_DEFLATE_LIB``, the copy an install ships in
    ``woof/hex/libexec``, or the crate's release build in a source checkout."""

    explicit = os.environ.get(LIBRARY_ENVIRONMENT)
    if explicit:
        return Path(explicit)
    from .helpers import path as helper_path
    shipped = helper_path(LIBRARY_NAME)
    if shipped.is_file():
        return shipped
    built = Path(__file__).resolve().parents[2] / "rust/history-deflate/target/release" / LIBRARY_NAME
    return built if built.is_file() else None


def _loaded_hdf5() -> str | None:
    """The HDF5 shared library netCDF4 loaded into this process (a wheel bundles its own)."""

    import netCDF4  # noqa: F401 - loads the library whose path is wanted

    try:
        with open("/proc/self/maps", encoding="utf-8") as maps:
            paths = {line.split()[-1] for line in maps if "/" in line}
    except OSError:
        return None
    found = sorted(p for p in paths if Path(p).name.startswith("libhdf5")
                   and not any(tag in Path(p).name for tag in ("_hl", "_cpp", "fortran")))
    return found[0] if found else None


class _State:
    library: ctypes.CDLL | None = None
    fault: str | None = None
    #: the fault is "the library is not built": the one fault that can end inside a process
    not_built: bool = False
    hdf5: str | None = None
    layouts: dict[tuple, dict[str, Any]] = {}


def prepare() -> dict[str, Any]:
    """Load and bind the library once per process; say why when it cannot be used."""

    if _State.library is not None:
        return status()
    if _State.fault is not None:
        # A missing library is looked for again: a source checkout builds the crate after an earlier look.
        # THE BREAKAGE THIS PREVENTS: one history write before the build cached "not built" for the whole process,
        # so the 19 tests that build the crate and then ask for the library all stopped on the cached fault.
        path = library_path() if _State.not_built else None
        if path is None or not path.is_file():
            return status()
        _State.fault, _State.not_built = None, False
    if not enabled():
        _State.fault = f"{ENVIRONMENT}=off"
        return status()
    if not sys.platform.startswith("linux"):
        _State.fault = "the HDF5 filter-table hook is built for Linux"
        return status()
    path = library_path()
    if path is None or not path.is_file():
        _State.fault = (f"{LIBRARY_NAME} is not built (cargo build --release --manifest-path "
                        "rust/history-deflate/Cargo.toml, or set " + LIBRARY_ENVIRONMENT + ")")
        _State.not_built = True
        return status()
    try:
        library = ctypes.CDLL(str(path))
        library.hex_hd_version.restype = ctypes.c_char_p
        if library.hex_hd_version() != MARKER:
            raise OSError(f"{path} is not a {MARKER.decode()} library")
        hdf5 = _loaded_hdf5()
        if hdf5 is None:
            raise OSError("no HDF5 library is mapped in this process after importing netCDF4")
        error = ctypes.create_string_buffer(1024)
        library.hex_hd_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        if library.hex_hd_init(hdf5.encode(), error, len(error)) != 0:
            raise OSError(error.value.decode("utf-8", "replace"))
        _bind(library)
    except OSError as error:
        _State.fault = f"{type(error).__name__}: {error}"
        return status()
    _State.library, _State.hdf5 = library, hdf5
    return status()


def _bind(library: ctypes.CDLL) -> None:
    p, u64, i64, c = ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int64, ctypes.c_size_t
    library.hex_he_direct_available.restype = ctypes.c_int
    library.hex_he_begin.argtypes = [ctypes.c_uint, u64, ctypes.c_uint, ctypes.c_int, p, c]
    library.hex_he_push.argtypes = [ctypes.POINTER(history_encode.Job), p, c]
    library.hex_he_push.restype = i64
    library.hex_he_close_input.argtypes = []
    library.hex_he_write_direct.argtypes = [u64, u64, u64, i64, p, c]
    library.hex_he_write_direct_list.argtypes = [u64, ctypes.POINTER(u64), c, i64, p, c]
    library.hex_he_shadow.argtypes = [ctypes.c_int, ctypes.POINTER(u64), c]
    library.hex_he_shadow.restype = i64
    library.hex_he_take_hook.argtypes = [u64, u64, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
                                         ctypes.POINTER(u64), p, c]
    library.hex_he_release.argtypes = [u64, u64, u64]
    library.hex_he_drop.argtypes = [u64]
    library.hex_hd_end.argtypes = [p, c]


def status() -> dict[str, Any]:
    return {"engaged": _State.library is not None, "hdf5": _State.hdf5, "why_not": _State.fault,
            "library": str(library_path()) if library_path() else None}


def _layout(lengths: Mapping[str, int | None], dims_list: list[tuple[str, ...]]) -> dict[tuple[str, ...], dict[str, Any]]:
    """The chunking, filters, fill and chunk cache netCDF-C gives each dimension
    tuple of the frame, read from a throwaway file defined the way the writer
    defines it."""

    from netCDF4 import Dataset, default_fillvals

    key = (tuple(sorted(lengths.items())), tuple(dims_list))
    if key in _State.layouts:
        return _State.layouts[key]
    found: dict[tuple[str, ...], dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="hex-deflate-layout-") as scratch:
        with NETCDF, Dataset(Path(scratch) / "layout.nc", "w", format="NETCDF4_CLASSIC") as probe:
            for name, size in lengths.items():
                probe.createDimension(name, size)
            for index, dims in enumerate(dims_list):
                variable = probe.createVariable(f"v{index}", "f4", dims, zlib=True, complevel=1)
                chunking = variable.chunking()
                filters = variable.filters() or {}
                found[dims] = {"chunks": list(chunking) if chunking != "contiguous" else None,
                               "shuffle": bool(filters.get("shuffle")), "zlib": bool(filters.get("zlib")),
                               "level": int(filters.get("complevel") or 0),
                               "cache": int(variable.get_var_chunk_cache()[0]),
                               "cache_params": tuple(variable.get_var_chunk_cache()),
                               "shape": (int(lengths[dims[2]]) if len(dims) == 3 else 0, int(lengths[dims[1]]))}
    fill = int(np.asarray(default_fillvals["f4"], dtype=np.float32).view(np.uint32))
    for value in found.values():
        value["fill_bits"] = fill
    _State.layouts[key] = found
    return found


def _module_layouts(module: Any) -> dict[tuple[str, ...], dict[str, Any]]:
    cells, levels, edges = int(module.N_CELLS), int(module.N_LEVELS), int(module.N_EDGES)
    interfaces, soil = int(module.N_INTERFACES), int(getattr(module, "N_SOIL_LEVELS", 0) or 0)
    # Time is unlimited in the frame (write_snapshot_netcdf), and netCDF-C chunks such a file's fields differently from
    # one with a fixed Time of 1, so the probe declares it the same way.
    lengths = {"Time": None, "nCells": cells, "nVertLevels": levels, "nEdges": edges, "nVertLevelsP1": interfaces}
    dims_list = [("Time", "nCells", "nVertLevels"), ("Time", "nEdges", "nVertLevels"),
                 ("Time", "nCells", "nVertLevelsP1"), ("Time", "nCells")]
    if soil:
        lengths["nSoilLevels"] = soil
        dims_list.append(("Time", "nCells", "nSoilLevels"))
    return _layout(lengths, sorted(dims_list))


@contextlib.contextmanager
def frame(function: Any, args: tuple) -> Iterator[dict[str, Any]]:
    """Around one ``function(path, snapshot, static)`` call: compress its chunks
    on every core.  Yields the dict the frame's counts land in (filled when the
    frame closes; ``encode_stats`` holds the per-variable seconds and bytes)."""

    codec = history_compression.history_codec()
    why_not = None
    if getattr(function, "__name__", "") != WRITER:
        why_not = f"{getattr(function, '__qualname__', function)!r} is not {WRITER}"
    elif len(args) < 2 or _State.library is None:
        why_not = status()["why_not"] or "the encoder library is not bound (history_deflate.prepare)"
    else:
        module = sys.modules[function.__module__]
        if not all(hasattr(module, name) for name in ("N_CELLS", "N_EDGES", "N_LEVELS", "N_INTERFACES")):
            why_not = "writer has no forecast mesh binding"
    if why_not is not None:
        if codec != "deflate" and history_compression.named_codec() is not None:
            raise RuntimeError(f"history codec {codec!r} needs the parallel encoder, which is not engaged: {why_not}")
        yield {**status(), "engaged": False, "why_not": why_not}
        return
    with encoder(_module_layouts(module), codec) as stats:
        yield stats


@contextlib.contextmanager
def encoder(layouts: Mapping[tuple, Mapping[str, Any]] | None = None, codec: str | None = None) -> Iterator[dict[str, Any]]:
    """Open an encoder session: every ``history_chunks.write_variable`` inside it is compressed on every core.

    ``layouts`` (dimension tuple -> chunking, filters, fill and chunk cache, as :func:`_layout` reads them) lets
    fields be started before their variable is defined; a variable with no layout is started when it is
    written.  Yields the stats dict, filled when the session closes.
    """

    stats: dict[str, Any] = {}
    codec = codec or history_compression.history_codec()
    # A codec the user named is written or refused; the default steps back to HDF5's own zlib.
    refuse = codec != "deflate" and history_compression.named_codec() is not None
    library = _State.library
    if library is None:
        if refuse:
            raise RuntimeError(f"history codec {codec!r} needs the parallel encoder: {status()['why_not']}")
        yield {**status(), "engaged": False}
        return
    started = time.perf_counter()
    layouts = dict(layouts or {})
    largest = max((4 * int(np.prod(row["chunks"])) for row in layouts.values() if row.get("chunks")),
                  default=64 << 20)
    threads = int(os.environ.get(THREADS_ENVIRONMENT, "0") or 0) or None
    budget = int(os.environ.get(BUDGET_ENVIRONMENT, "0") or 0) * 1024 * 1024 or None
    sizing = history_encode.plan(largest, threads, budget)
    error = ctypes.create_string_buffer(1024)
    if library.hex_he_begin(sizing["workers"], sizing["budget"], sizing["window"], CODECS[codec],
                            error, len(error)) != 0:
        reason = error.value.decode("utf-8", "replace")
        if refuse:
            raise RuntimeError(f"history codec {codec!r}: the encoder did not open: {reason}")
        yield {**status(), "engaged": False, "why_not": reason}
        return
    session = history_encode.Session(library, _State.hdf5, layouts, codec, sizing["workers"], sizing["budget"],
                                     sizing["window"])
    history_encode._set_active(session)
    stats["setup_seconds"] = round(time.perf_counter() - started, 3)
    stats["history_codec"] = codec
    try:
        yield stats
    finally:
        history_encode._set_active(None)
        session.close()
        library.hex_he_close_input()
        out = ctypes.create_string_buffer(1 << 20)
        library.hex_hd_end(out, len(out))
        try:
            ended = json.loads(out.value.decode("utf-8"))
        except ValueError:
            ended = {"end": out.value.decode("utf-8", "replace")}
        stats["encode_stats"] = session.summary(ended)
        ended.pop("jobs", None)
        stats.update(ended)
        stats["engaged"] = True

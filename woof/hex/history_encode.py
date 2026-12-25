"""The history frame encoder: chunks compressed on every core, written in order by one thread.

WHAT IT REPLACES (26 Nov 2026).  A 15 km x L127 frame (37.8 GB of words, 13.5 GB on disk) took five minutes to
write: the version-2 parallel deflate store filled with chunks nobody would ask for, and HDF5 compressed 450 to
554 of its 707 chunks itself on one thread (``rust/history-deflate``, PROFILE-code and PROFILE-bench of
HEX-HISTORY-SPEED-2026-11-26).

HOW.  Inside :func:`woof.hex.history_deflate.frame` an encoder session is open
(``rust/history-deflate`` version 3).  ``write_snapshot_netcdf`` hands each field to the session as soon as it
has it (:class:`Fields`, one field at a time, in sorted order, a bounded number ahead of the netCDF writer),
and worker threads on every core build and compress that field's chunks in the order they will be written,
reserving room before they build.  When the writer reaches the variable, :meth:`Session.write` puts its chunks
in the file:

- chunks HDF5 would have written to the file at that same moment go straight in with ``H5Dwrite_chunk`` (the
  writer thread only writes bytes);
- chunks HDF5 would have held in its chunk cache go through ``H5Dwrite`` as before, and HDF5's shuffle and
  deflate filter entries return the precomputed bytes after comparing every byte.

HDF5 places a chunk in the file when it leaves the chunk cache, so which chunks may go straight in follows
from the variable's chunk size against its chunk cache (:func:`direct_chunks`).  With the ``deflate`` codec the
file is therefore the file HDF5 writes on one thread, byte for byte; the 15 km L127 frame of 26 Nov keeps its
SHA-256 (529e1137...).  With ``deflate-fast`` (libdeflate level 1) the chunks, filters, attributes and values
are the same and the compressed bytes differ.

Memory: the session's room (``budget_bytes``, every built and building chunk with its scratch) plus the chunks
waiting in HDF5's chunk cache stays under ``WOOF_HEX_HISTORY_ENCODER_MIB`` (default 4096), whatever the
frame's size; when the room cannot hold a chunk for every worker, fewer build at once.  The frame's arrays are
the caller's and are never copied whole.

Counts and seconds per variable land in the frame's ``deflate`` receipt row as ``encode_stats``: codec seconds
(worker time), write seconds (``H5Dwrite_chunk`` and the cached chunks' ``H5Dwrite``), define seconds (the
variable's netCDF definition and attributes), bytes in and out, chunks written straight and through the cache,
and the frame's hits, misses (chunks HDF5 compressed itself) and orphans (entries never written: always 0
unless a frame failed part way).
"""
from __future__ import annotations

import ctypes
import os
import queue
import sys
import threading
import time
from typing import Any, Callable, Iterable, Iterator, Mapping

import numpy as np
from .netcdf_lock import NETCDF

ENCODER_ENVIRONMENT = "WOOF_HEX_HISTORY_ENCODER_MIB"
#: ``on`` (experimental, off by default): the chunks HDF5 would hold in its chunk cache at a variable's end are
#: written straight at the next definition too. Values, header and properties stay HDF5's, but the file layout can
#: differ from HDF5's own by a few KB: netCDF's flush at each definition (H5Fflush) gives back HDF5's unused
#: allocation blocks before those chunks are placed, where HDF5 places them inside that flush. Seen on 26 Nov 2026
#: (verify 1): a 60 km L127 frame with its xtime clock was 1,536 B larger, every chunk after shifted. Off, those
#: chunks go through HDF5's cache (their compressed bytes still come from the workers) and the file is HDF5's.
FLUSH_POINTS_ENVIRONMENT = "WOOF_HEX_HISTORY_FLUSH_POINTS"


def flush_points_enabled() -> bool:
    text = os.environ.get(FLUSH_POINTS_ENVIRONMENT, "off").strip().lower()
    if text not in ("on", "off", "1", "0"):
        raise ValueError(f"{FLUSH_POINTS_ENVIRONMENT} must be on or off, not {text!r}; prevents an unnamed file layout")
    return text in ("on", "1")
#: H5F_OBJ_ALL as a file id ("every open file") and the dataset type bit (H5Fpublic.h).
_H5F_OBJ_ALL = 0x1F
_H5F_OBJ_DATASET = 0x2
_hid = ctypes.c_int64
#: netCDF-C 4.x's default per-variable chunk cache (CHUNK_CACHE_SIZE), the bound on chunks waiting in HDF5.
CHUNK_CACHE_BYTES = 64 * 1024 * 1024


class Job(ctypes.Structure):
    """rust/history-deflate ``HexJob`` (version 3)."""

    _fields_ = [("src", ctypes.c_void_p), ("levels", ctypes.c_uint64), ("cells", ctypes.c_uint64),
                ("chunk_cells", ctypes.c_uint64), ("chunk_levels", ctypes.c_uint64),
                ("level", ctypes.c_int), ("shuffle", ctypes.c_int), ("fill_bits", ctypes.c_uint32),
                ("transposed", ctypes.c_int), ("hook_from", ctypes.c_uint64), ("hook_also", ctypes.c_uint64)]


def direct_chunks(chunk_bytes: int, cache_bytes: int, chunks: int) -> int:
    """How many leading chunks of a variable written chunk by chunk, in order, HDF5 puts in the file at once.

    HDF5 1.10-2.x (H5Dchunk.c): a chunk larger than the variable's chunk cache is filtered and written inside
    the H5Dwrite that fills it; a chunk that fits waits in the cache until the cache needs its room for the
    next chunk, or until a flush (netCDF flushes at the next variable's definition and at close).  So:

    - chunk > cache: every chunk goes straight in;
    - chunk <= cache < 2 chunks: chunk k leaves when chunk k+1 arrives; every chunk but the last goes straight
      in, at the same place in the file's allocation order, and the last goes through the cache;
    - two or more chunks fit: the cache's eviction order decides (its w0 preemption passes over partly written
      edge chunks), so this rule sends every chunk through the cache, and :func:`cache_order` asks HDF5 itself.

    Proved by SHA-256 against HDF5's own path on the 15 km L127 shapes (26 Nov 2026).
    """
    if chunks <= 0:
        return 0
    if chunk_bytes > cache_bytes:
        return chunks
    if 2 * chunk_bytes > cache_bytes:
        return chunks - 1
    return 0


_ORDERS: dict[tuple, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = {}


def cache_order(library, shape: tuple[int, int], chunks: list[int], cache: tuple) -> tuple[tuple[int, ...], ...]:
    """The order HDF5's chunk cache sends a variable's chunks to the file, learned from HDF5 itself.

    A throwaway in-memory netCDF-4 file gets a variable of the same shape, chunks, filters and chunk cache, written
    chunk by chunk as the writer writes it; each chunk carries its number in its first element, and while the
    session is in shadow mode the deflate filter entry records that number as the chunk leaves the cache and
    stores one byte.  Returns ``(evicted, remaining, flushed)``: the chunks the cache wrote out while the variable
    was being written, in that order; those still in the cache when it ended (in write order); and the order HDF5
    flushes those at the next definition.  Written straight in ``evicted`` order, then ``flushed`` at the next
    definition (or ``remaining`` sent through the cache), the file's allocation order, so its bytes, is the cached
    path's.  Remembered per shape for the process.
    """
    levels, cells = shape
    key = (levels, cells, tuple(int(c) for c in chunks), tuple(cache))
    if key in _ORDERS:
        return _ORDERS[key]
    from netCDF4 import Dataset

    three_d = levels > 0
    cc = int(chunks[1])
    lc = int(chunks[2]) if three_d else 1
    nl = -(-levels // lc) if three_d else 1
    total = -(-cells // cc) * nl
    block = np.zeros((cc, lc) if three_d else (cc,), dtype=np.float32)
    tags = (ctypes.c_uint64 * max(1, total))()
    with NETCDF, Dataset("hex-history-cache-order.nc", "w", format="NETCDF4_CLASSIC", diskless=True, persist=False) as ds:
        ds.createDimension("Time", None)   # as the frame has it: the axis decides where HDF5's cache puts a chunk
        ds.createDimension("cells", cells)
        dims = ("Time", "cells")
        if three_d:
            ds.createDimension("levels", levels)
            dims += ("levels",)
        variable = ds.createVariable("v", "f4", dims, zlib=True, complevel=1,
                                     chunksizes=tuple(int(c) for c in chunks))
        variable.set_var_chunk_cache(size=int(cache[0]), nelems=int(cache[1]), preemption=float(cache[2]))
        library.hex_he_shadow(1, None, 0)
        try:
            for k in range(total):
                ci, li = divmod(k, nl)
                c0, l0 = ci * cc, li * lc
                c1, l1 = min(c0 + cc, cells), min(l0 + lc, levels)
                if three_d:
                    block[0, 0] = k
                    variable[0:1, c0:c1, l0:l1] = np.ascontiguousarray(block[: c1 - c0, : l1 - l0])[None]
                else:
                    block[0] = k
                    variable[0:1, c0:c1] = block[: c1 - c0][None]
            during = int(library.hex_he_shadow(2, None, 0))
            ds.sync()
        finally:
            seen = int(library.hex_he_shadow(0, tags, total))
    order = [int(tags[i]) for i in range(min(seen, total))]
    evicted = tuple(order[:during])
    gone = set(evicted)
    remaining = tuple(k for k in range(total) if k not in gone)
    if sorted(order) != list(range(total)) or len(gone) != len(evicted):
        raise RuntimeError(f"history encoder: the cache-order probe saw {order!r} for {total} chunks")
    _ORDERS[key] = (evicted, remaining, tuple(order[during:]))
    return _ORDERS[key]


def _affinity() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 2


def plan(chunk_bytes: int, threads: int | None = None, budget: int | None = None) -> dict[str, int]:
    """Workers, room and window for a frame whose largest chunk is ``chunk_bytes``.

    Room is chunk bytes (scratch plus codec bound) x workers x 3, capped so that room plus HDF5's cache path
    stays under ``WOOF_HEX_HISTORY_ENCODER_MIB`` (default 4 GiB); workers are every CPU of the process's
    affinity (the old cap of 16 is gone).
    """
    cap = int(os.environ.get(ENCODER_ENVIRONMENT, "4096")) * 1024 * 1024
    chunk = max(1, int(chunk_bytes))
    bound = chunk + chunk // 1000 + 4096
    # Chunks handed to HDF5's cache path wait there for HDF5's flush: at most its chunk cache (netCDF's
    # 64 MiB) plus a variable's last chunk until the next definition, each with its two plain copies.
    cache_path = 3 * (CHUNK_CACHE_BYTES + 2 * bound)
    usable = max(cap - cache_path, 4 * (bound + chunk))
    workers = max(1, threads if threads else _affinity())
    # A chunk being built holds its scratch and its codec output inside the room, so the room alone bounds the
    # encoder; when it cannot hold every worker's chunk at once, the ordered claims simply run fewer at a time.
    room = budget if budget else min((bound + chunk) * workers * 3, usable)
    room = max(int(room), 2 * (bound + chunk))
    return {"workers": workers, "budget": room, "window": max(4, workers * 3), "cap": cap}


class _Hdf5:
    """The few HDF5 entry points the writer thread needs, from the library netCDF4 loaded."""

    def __init__(self, path: str):
        lib = ctypes.CDLL(path)
        lib.H5Fget_obj_ids.restype = ctypes.c_ssize_t
        lib.H5Fget_obj_ids.argtypes = [_hid, ctypes.c_uint, ctypes.c_size_t, ctypes.POINTER(_hid)]
        lib.H5Fget_obj_count.restype = ctypes.c_ssize_t
        lib.H5Fget_obj_count.argtypes = [_hid, ctypes.c_uint]
        lib.H5Iget_name.restype = ctypes.c_ssize_t
        lib.H5Iget_name.argtypes = [_hid, ctypes.c_char_p, ctypes.c_size_t]
        lib.H5Fget_name.restype = ctypes.c_ssize_t
        lib.H5Fget_name.argtypes = [_hid, ctypes.c_char_p, ctypes.c_size_t]
        lib.H5Dget_space.restype = _hid
        lib.H5Dget_space.argtypes = [_hid]
        lib.H5Sget_simple_extent_dims.restype = ctypes.c_int
        lib.H5Sget_simple_extent_dims.argtypes = [_hid, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
        lib.H5Sclose.restype = ctypes.c_int
        lib.H5Sclose.argtypes = [_hid]
        lib.H5Dset_extent.restype = ctypes.c_int
        lib.H5Dset_extent.argtypes = [_hid, ctypes.POINTER(ctypes.c_uint64)]
        self.lib = lib

    def hold_first_record(self, dataset: int, ndim: int, name: str) -> None:
        """Extend a dataset whose leading (unlimited) dimension holds no record yet to one record."""
        lib = self.lib
        space = lib.H5Dget_space(dataset)
        if space < 0:
            raise RuntimeError(f"history encoder, {name}: H5Dget_space failed")
        try:
            dims = (ctypes.c_uint64 * ndim)()
            if lib.H5Sget_simple_extent_dims(space, dims, None) != ndim:
                raise RuntimeError(f"history encoder, {name}: its dataspace is not {ndim}-D")
        finally:
            lib.H5Sclose(space)
        if dims[0] == 0:
            dims[0] = 1
            if lib.H5Dset_extent(dataset, dims) < 0:
                raise RuntimeError(f"history encoder, {name}: H5Dset_extent failed")

    def datasets(self, file_path: str) -> dict[str, int]:
        """Every open dataset of the file at ``file_path``, by its HDF5 name ("/x" -> x)."""
        lib = self.lib
        count = lib.H5Fget_obj_count(_H5F_OBJ_ALL, _H5F_OBJ_DATASET)
        if count <= 0:
            return {}
        ids = (_hid * count)()
        found = lib.H5Fget_obj_ids(_H5F_OBJ_ALL, _H5F_OBJ_DATASET, count, ids)
        wanted = os.path.realpath(file_path)
        out: dict[str, int] = {}
        for i in range(max(0, found)):
            name = ctypes.create_string_buffer(4096)
            file_name = ctypes.create_string_buffer(4096)
            if lib.H5Iget_name(ids[i], name, 4096) <= 0 or lib.H5Fget_name(ids[i], file_name, 4096) <= 0:
                continue
            if os.path.realpath(file_name.value.decode("utf-8", "replace")) != wanted:
                continue
            key = name.value.decode("utf-8", "replace")
            if key.startswith("/") and "/" not in key[1:]:
                out[key[1:]] = ids[i]
        return out


class _Record:
    __slots__ = ("name", "job", "array", "dims", "chunks", "nchunks", "hook_from", "chunk_bytes", "shape", "transposed",
                 "data", "used", "order", "cache", "first_cached")

    def __init__(self, name, job, array, dims, chunks, nchunks, hook_from, chunk_bytes, shape, transposed, data):
        self.name, self.job, self.array, self.dims, self.chunks = name, job, array, dims, chunks
        self.nchunks, self.hook_from, self.chunk_bytes = nchunks, hook_from, chunk_bytes
        self.shape, self.transposed, self.data, self.used = shape, transposed, data, False
        self.order: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None
        self.cache: tuple | None = None
        self.first_cached = False


class _Writeback:
    """Starts the kernel writing the history file while it is being written, and lets go of what is on disk.

    A 13.5 GB frame written into the page cache in one go piles up dirty pages: the writer is then throttled at
    the dirty limit, the closing fsync waits for all of it, and on a host short of memory the page cache pushes
    other work into swap (the RTX 5090 host, 26 Nov: writes at 90 to 100 MB/s). Every half second this asks the kernel to
    start writing what is dirty (sync_file_range WRITE, which does not wait) and drops the clean pages more than
    1 GiB behind the end of the file (posix_fadvise DONTNEED: dirty pages are never dropped, so nothing is lost;
    a reader reads them back from the disk). It changes no byte of the file. WOOF_HEX_HISTORY_WRITEBACK=off
    leaves the page cache alone.
    """

    LAG = 1 << 30

    def __init__(self, path: str):
        self.fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        self.stop = threading.Event()
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.sync_file_range.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint]
        self.thread = threading.Thread(target=self._run, name="hex-history-writeback", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        dropped = 0
        while not self.stop.wait(0.5):
            try:
                size = os.fstat(self.fd).st_size
                self.libc.sync_file_range(self.fd, 0, 0, 2)  # SYNC_FILE_RANGE_WRITE: start, do not wait
                done = size - self.LAG
                if done > dropped:
                    os.posix_fadvise(self.fd, 0, done, os.POSIX_FADV_DONTNEED)
                    dropped = done
            except OSError:
                return

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=5)
        try:
            os.close(self.fd)
        except OSError:
            pass


class Session:
    """One frame's encoder (rust/history-deflate version 3), open between ``begin`` and ``end``."""

    def __init__(self, library: ctypes.CDLL, hdf5: str, layouts: Mapping[tuple, Mapping[str, Any]],
                 codec: str, workers: int, budget: int, window: int):
        self.library, self.codec = library, codec
        self.layouts = dict(layouts)
        self.workers, self.budget, self.window = workers, budget, window
        self.direct = bool(library.hex_he_direct_available())
        self.hdf5 = _Hdf5(hdf5) if self.direct else None
        self._lock = threading.Lock()
        self._records: dict[str, _Record] = {}
        self._jobs: list[_Record] = []
        self._datasets: dict[str, int] = {}
        self._dataset_file: str | None = None
        self.define_seconds: dict[str, float] = {}
        self.fallbacks: dict[str, str] = {}
        self._writer_thread = threading.current_thread()
        self.order_seconds = 0.0
        #: Set by a writer that calls :meth:`flush_point` after every netCDF definition (write_snapshot_netcdf):
        #: then the chunks HDF5 would have kept in its cache are written straight at the next definition too.
        self.flush_points = False
        #: Set once no more jobs may be pushed (the session is ending): a variable written after that takes HDF5's
        #: own path instead of failing the frame.
        self.input_closed = False
        self._deferred: tuple[_Record, tuple[int, ...], int] | None = None
        self._writeback: _Writeback | None = None
        self._writeback_path: str | None = None
        if self.direct:
            # The cache order of every multi-chunk layout known ahead, learned here on the writer thread.
            started = time.perf_counter()
            for dims, row in list(self.layouts.items()):
                shape, chunks, params = row.get("shape"), row.get("chunks"), row.get("cache_params")
                if not shape or not chunks or not params or not row.get("zlib"):
                    continue
                levels, cells = shape
                cc = int(chunks[1])
                lc = int(chunks[2]) if levels else 1
                total = -(-cells // cc) * (-(-levels // lc) if levels else 1)
                if total > 1 and direct_chunks(4 * cc * lc, int(row["cache"]), total) == 0:
                    row = dict(row)
                    row["orders"] = {(levels, cells): cache_order(library, (levels, cells), chunks, params)}
                    self.layouts[dims] = row
            self.order_seconds = time.perf_counter() - started

    # --- jobs -------------------------------------------------------------------------------------------
    def _push(self, name: str, array: np.ndarray, dims: tuple, layout: Mapping[str, Any], transposed: bool) -> _Record | None:
        if not layout.get("zlib") or not layout.get("chunks") or array.dtype != np.float32:
            return None
        if not array.flags.c_contiguous:
            return None
        chunks = list(layout["chunks"])
        three_d = array.ndim == 2
        if three_d:
            levels, cells = (array.shape if transposed else array.shape[::-1])
            if len(chunks) != 3:
                return None
            cc, lc = int(chunks[1]), int(chunks[2])
            nchunks = -(-cells // cc) * -(-levels // lc)
        else:
            levels, cells = 0, array.shape[0]
            if len(chunks) != 2:
                return None
            cc, lc = int(chunks[1]), 1
            nchunks = -(-cells // cc)
        chunk_bytes = 4 * cc * lc
        cache = tuple(layout.get("cache_params") or (int(layout["cache"]),))
        order = self._plan(levels, cells, chunks, chunk_bytes, int(layout["cache"]), cache, nchunks, layout)
        hook_also = NONE
        first_cached = False
        if order is None:
            hook_from = 0
        elif not order[1]:
            hook_from = nchunks
        elif self.flush_points:
            # Everything straight in but one chunk: the first HDF5 flushes from its cache goes through H5Dwrite at
            # write time, as it did on the cached path.  HDF5's first H5Dwrite of a dataset initialises its storage
            # (the layout message), and a dataset never written that way lays out the file differently (seen on
            # 26 Nov: 1,830 bytes); that chunk is also the first the next definition flushes.
            hook_from = nchunks
            hook_also, first_cached = order[2][0], True
        else:
            hook_from = min(order[1])
        job = Job(array.ctypes.data, levels, cells, cc, lc if three_d else 0, int(layout["level"]),
                  int(bool(layout["shuffle"])), int(layout["fill_bits"]), int(bool(transposed)), hook_from,
                  hook_also)
        error = ctypes.create_string_buffer(1024)
        index = self.library.hex_he_push(ctypes.byref(job), error, len(error))
        if index < 0:
            raise RuntimeError(f"history encoder refused {name}: {error.value.decode('utf-8', 'replace')}")
        record = _Record(name, index, array, tuple(dims), chunks, nchunks, hook_from, chunk_bytes,
                         (levels, cells), transposed, array.ctypes.data)
        record.order, record.cache, record.first_cached = order, cache, first_cached
        with self._lock:
            self._jobs.append(record)
            self._records.setdefault(name, record)
        return record

    def _plan(self, levels, cells, chunks, chunk_bytes, cache_bytes, cache, nchunks, layout):
        """``(evicted, remaining, flushed)`` for a variable written chunk by chunk, or None (every chunk through
        HDF5's cache path)."""
        if not self.direct:
            return None
        rule = direct_chunks(chunk_bytes, cache_bytes, nchunks)
        if rule == nchunks:
            return tuple(range(nchunks)), (), ()
        if nchunks == 1 or rule == nchunks - 1:
            last = (nchunks - 1,)
            return tuple(range(nchunks - 1)), last, last
        if len(cache) != 3:
            return None
        order = (layout.get("orders") or {}).get((levels, cells))
        if order is None and threading.current_thread() is self._writer_thread:
            order = cache_order(self.library, (levels, cells), chunks, cache)
        return order

    def flush_point(self) -> None:
        """The writer has just made a netCDF definition (whose end flushes HDF5's chunk caches): write the chunks
        the previous variable left in the cache, straight, in HDF5's flush order."""
        deferred, self._deferred = self._deferred, None
        if deferred is None:
            return
        record, flushed, dataset = deferred
        error = ctypes.create_string_buffer(1024)
        listed = (ctypes.c_uint64 * len(flushed))(*flushed)
        if self.library.hex_he_write_direct_list(record.job, listed, len(flushed), dataset, error, len(error)) != 0:
            raise RuntimeError(f"history encoder, {record.name}: {error.value.decode('utf-8', 'replace')}")

    def settle(self) -> None:
        """Before the file closes: the chunk the last variable left in HDF5's cache is written by HDF5 (``H5Dflush`` of
        that dataset alone), then the rest of its cached chunks straight, in HDF5's flush order: what closing does.

        THE BREAKAGE THIS PREVENTS (verify 1, 26 Nov 2026): this was a whole-file ``sync`` (H5Fflush), which also
        gives back HDF5's unused allocation blocks; a 60 km frame with its xtime clock was then 1,536 B larger than
        HDF5's own file, every chunk after shifted, values equal. A dataset flush writes that dataset's cache and
        nothing else."""
        if self._deferred is None:
            return
        record, _, dataset = self._deferred
        if record.first_cached and self.hdf5 is not None:
            lib = self.hdf5.lib
            lib.H5Dflush.restype = ctypes.c_int
            lib.H5Dflush.argtypes = [_hid]
            if lib.H5Dflush(dataset) < 0:
                raise RuntimeError(f"history encoder, {record.name}: H5Dflush failed")
        self.flush_point()

    def pending(self) -> str | None:
        """The variable whose cached chunks still wait for a flush point, if any."""
        return self._deferred[0].name if self._deferred is not None else None

    def prefetch(self, name: str, array: np.ndarray, dims: tuple, transposed: bool = True) -> None:
        """Start ``name``'s chunks now (from the field thread), when its layout is known ahead."""
        layout = self.layouts.get(tuple(dims))
        if layout is not None:
            self._push(name, array, dims, layout, transposed)

    def close_input(self) -> None:
        self.input_closed = True
        self.library.hex_he_close_input()

    # --- writing ----------------------------------------------------------------------------------------
    def _dataset(self, variable) -> int:
        name = variable.name
        path = variable.group().filepath()
        if self._dataset_file != path or name not in self._datasets:
            self._datasets = self.hdf5.datasets(path)
            self._dataset_file = path
        if self._writeback_path != path and os.environ.get("WOOF_HEX_HISTORY_WRITEBACK", "on").lower() != "off" \
                and sys.platform.startswith("linux"):
            self.close()
            try:
                self._writeback, self._writeback_path = _Writeback(path), path
            except OSError:
                self._writeback_path = path
        if name not in self._datasets:
            # netCDF-4 creates a variable's HDF5 dataset when the file leaves define mode. A writer whose first
            # data in the frame goes straight in (the gfs-sfcf file at 60 km L127: its fields' first chunks leave
            # HDF5's cache at once) reaches here still in define mode: end it, as netCDF's own first write would.
            enddef = getattr(variable.group(), "_enddef", None)
            if callable(enddef):
                enddef()
                self._datasets = self.hdf5.datasets(path)
                self._dataset_file = path
        if name not in self._datasets:
            raise RuntimeError(f"history encoder: HDF5 has no open dataset /{name} in {path}")
        dataset = self._datasets[name]
        dims = variable.dimensions
        if dims and variable.group().dimensions[dims[0]].isunlimited():
            # A field on an unlimited Time holds no record in its own dataspace until something writes one; a
            # straight chunk write past that extent fails. Give it the one record the frame writes, as netCDF's
            # own write of record 0 does.
            self.hdf5.hold_first_record(dataset, len(dims), name)
        return dataset

    @staticmethod
    def _source(payload: np.ndarray) -> tuple[np.ndarray, bool] | None:
        """The C-ordered float32 array behind a writer payload, and whether the file holds it transposed."""
        if payload.dtype != np.float32 or payload.ndim not in (2, 3) or payload.shape[0] != 1:
            return None
        if payload.ndim == 2:
            body = payload[0]
            return (body, True) if body.flags.c_contiguous else None
        body = payload[0]
        if body.T.flags.c_contiguous:
            return body.T, True
        if body.flags.c_contiguous:
            return body, False
        return None

    def write(self, variable, payload: np.ndarray) -> bool:
        """Put one variable's chunks in the file; False when this variable must take the plain path."""
        name = variable.name
        try:
            chunking = variable.chunking()
            filters = variable.filters() or {}
            cache_params = tuple(variable.get_var_chunk_cache())
            cache = int(cache_params[0])
        except Exception:  # noqa: BLE001 - any doubt about the layout takes the plain path
            return False
        if chunking == "contiguous" or not filters.get("zlib"):
            return False
        with self._lock:
            record = self._records.get(name)
            if record is not None and record.used:
                record = None
        source = self._source(payload)
        if source is None:
            if record is not None:
                self._drop(record, "payload is not a float32 view of a C-ordered array")
            return False
        array, transposed = source
        level = int(filters.get("complevel") or 0)
        layout_now = {"chunks": list(chunking), "zlib": True, "shuffle": bool(filters.get("shuffle")),
                      "level": level, "cache": cache, "cache_params": cache_params, "fill_bits": _fill_bits(variable)}
        if record is not None:
            expected = self.layouts.get(record.dims, {})
            same = (record.data == array.ctypes.data and record.transposed == transposed
                    and list(record.chunks) == list(chunking)
                    and bool(expected.get("shuffle")) == layout_now["shuffle"]
                    and int(expected.get("level", -1)) == level
                    and int(expected.get("fill_bits", -1)) == layout_now["fill_bits"]
                    and tuple(record.cache) == tuple(cache_params))
            if not same:
                self._drop(record, "the file variable's layout differs from the prefetched one")
                record = None
        if record is None and self.input_closed:
            self.fallbacks[name] = "written after the encoder's input closed (HDF5's own path)"
            return False
        if record is None:
            record = self._push(name, array, ("",) * (array.ndim + 1), layout_now, transposed)
            if record is None:
                self.fallbacks[name] = "not an encodable float32 deflate variable"
                return False
        record.used = True
        self._write_record(variable, record)
        record.array = None
        return True

    def _drop(self, record: _Record, why: str) -> None:
        self.library.hex_he_drop(record.job)
        record.used = True
        self.fallbacks[record.name] = why

    def _write_record(self, variable, record: _Record) -> None:
        error = ctypes.create_string_buffer(1024)
        if self._deferred is not None:
            raise RuntimeError(f"history encoder: {self._deferred[0].name}'s cached chunks were never flushed "
                               f"(the writer skipped a flush point before {record.name})")
        if record.order is not None:
            evicted, cached, flushed = record.order
            if evicted:
                listed = (ctypes.c_uint64 * len(evicted))(*evicted)
                if self.library.hex_he_write_direct_list(record.job, listed, len(evicted), self._dataset(variable),
                                                         error, len(error)) != 0:
                    raise RuntimeError(f"history encoder, {record.name}: {error.value.decode('utf-8', 'replace')}")
            if cached and record.hook_from >= record.nchunks:
                # These go straight in at the writer's next definition (flush_point), in HDF5's flush order; the
                # first, when nothing else was written yet, through the cache (it creates the chunk index).
                dataset = self._dataset(variable)
                if record.first_cached:
                    self._through_cache(variable, record, [flushed[0]], error)
                    flushed = flushed[1:]
                if flushed:
                    self._deferred = (record, flushed, dataset)
                return
            through_cache = list(cached)
        else:
            if record.hook_from > 0:
                dataset = self._dataset(variable)
                if self.library.hex_he_write_direct(record.job, 0, record.hook_from, dataset, error, len(error)) != 0:
                    raise RuntimeError(f"history encoder, {record.name}: {error.value.decode('utf-8', 'replace')}")
            through_cache = list(range(record.hook_from, record.nchunks))
        if through_cache:
            self._through_cache(variable, record, through_cache, error)

    def _through_cache(self, variable, record: _Record, through_cache: list[int], error) -> None:
        levels, cells = record.shape
        three_d = levels > 0
        cc = int(record.chunks[1])
        lc = int(record.chunks[2]) if three_d else 1
        nl = -(-levels // lc) if three_d else 1
        data, length, handle = ctypes.c_void_p(), ctypes.c_size_t(), ctypes.c_uint64()
        for k in through_cache:
            ci, li = divmod(k, nl)
            c0, l0 = ci * cc, li * lc
            c1, l1 = min(c0 + cc, cells), min(l0 + lc, levels) if three_d else 1
            rc = self.library.hex_he_take_hook(record.job, k, ctypes.byref(data), ctypes.byref(length),
                                               ctypes.byref(handle), error, len(error))
            if rc < 0:
                raise RuntimeError(f"history encoder, {record.name}: {error.value.decode('utf-8', 'replace')}")
            started = time.perf_counter_ns()
            if rc == 1:
                # The codec failed on this chunk: HDF5 compresses the caller's own block.
                block = _block_from_source(record, c0, c1, l0, l1)
                self._put(variable, three_d, c0, c1, l0, l1, block)
                continue
            raw = (ctypes.c_float * (length.value // 4)).from_address(data.value)
            chunk = np.frombuffer(raw, dtype=np.float32)
            chunk = chunk.reshape(cc, lc) if three_d else chunk
            block = chunk[: c1 - c0, : l1 - l0] if three_d else chunk[: c1 - c0]
            try:
                self._put(variable, three_d, c0, c1, l0, l1, block)
            finally:
                del block, chunk, raw
                self.library.hex_he_release(handle.value, time.perf_counter_ns() - started, record.job)

    @staticmethod
    def _put(variable, three_d: bool, c0: int, c1: int, l0: int, l1: int, block: np.ndarray) -> None:
        if three_d:
            variable[0:1, c0:c1, l0:l1] = np.ascontiguousarray(block)[None]
        else:
            variable[0:1, c0:c1] = np.ascontiguousarray(block)[None]

    def close(self) -> None:
        """Stop the write-back helper (the frame is closing)."""
        if self._writeback is not None:
            self._writeback.close()
            self._writeback = None

    def note_define(self, name: str, seconds: float) -> None:
        self.define_seconds[name] = self.define_seconds.get(name, 0.0) + seconds

    def summary(self, stats: Mapping[str, Any]) -> dict[str, Any]:
        """``encode_stats``: the library's per-job rows by variable name, with define seconds and totals."""
        rows = list(stats.get("jobs") or [])
        variables: dict[str, dict[str, Any]] = {}
        for record, row in zip(self._jobs, rows):
            if row.get("dropped"):
                continue
            entry = variables.setdefault(record.name, {})
            for key in ("chunks", "direct", "hooked", "bytes_in", "bytes_out"):
                entry[key] = entry.get(key, 0) + int(row.get(key, 0))
            for key in ("codec_seconds", "write_seconds", "wait_seconds"):
                entry[key] = round(entry.get(key, 0.0) + float(row.get(key, 0.0)), 3)
        for name, seconds in self.define_seconds.items():
            variables.setdefault(name, {})["define_seconds"] = round(seconds, 4)
        totals = {key: round(sum(v.get(key, 0.0) for v in variables.values()), 3)
                  for key in ("codec_seconds", "write_seconds", "wait_seconds", "define_seconds")}
        totals.update({key: int(sum(v.get(key, 0) for v in variables.values()))
                       for key in ("bytes_in", "bytes_out", "direct", "hooked")})
        totals.update(hits=int(stats.get("hits", 0)), misses=int(stats.get("misses", 0)),
                      orphans=int(stats.get("unused", 0)))
        return {"codec": self.codec, "workers": self.workers, "budget_bytes": self.budget, "window": self.window,
                "direct_writes": self.direct, "cache_order_seconds": round(self.order_seconds, 3), "totals": totals, "variables": variables,
                "fallbacks": dict(self.fallbacks)}


def _fill_bits(variable) -> int:
    from netCDF4 import default_fillvals

    try:
        fill = variable.getncattr("_FillValue")
    except AttributeError:
        fill = default_fillvals["f4"]
    return int(np.asarray(fill, dtype=np.float32).view(np.uint32))


def _block_from_source(record: _Record, c0: int, c1: int, l0: int, l1: int) -> np.ndarray:
    array = record.array
    if record.shape[0] == 0:
        return array[c0:c1]
    if record.transposed:
        return array[l0:l1, c0:c1].T
    return array[c0:c1, l0:l1]


NONE = (1 << 64) - 1
_ACTIVE: Session | None = None


def active() -> Session | None:
    """The frame's open encoder session, or None (then every write takes HDF5's own path)."""
    return _ACTIVE


def _set_active(session: Session | None) -> None:
    global _ACTIVE
    _ACTIVE = session


class Fields:
    """The writer's fields, one at a time in the given order, fetched ``ahead`` fields ahead on a thread.

    ``prepare(name)`` reads the field (``arrays[name]`` through ``__getitem__`` only) and returns
    ``(array, dims, payload)`` or None for a field the file does not take.  With an encoder session open each
    field's chunks are started as soon as it arrives, so the next variables are compressed while this one is
    written.  Iterating yields ``(name, array, dims, payload)``; an error reading a field is raised at that
    field, in order.
    """

    _END = object()

    def __init__(self, names: Iterable[str], prepare: Callable[[str], Any], session: Session | None,
                 ahead: int | None = None):
        # Fields are references to the caller's arrays (a copy only when a field is not float32), so reading
        # several ahead costs no memory; it lets the workers start the next variables while this one is written.
        ahead = ahead or int(os.environ.get("WOOF_HEX_HISTORY_FIELDS_AHEAD", "8") or 8)
        self.names = list(names)
        self.prepare = prepare
        self.session = session
        self.queue: queue.Queue = queue.Queue(maxsize=max(1, ahead))
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="hex-history-fields", daemon=True)

    def _run(self) -> None:
        try:
            for name in self.names:
                if self.stop.is_set():
                    break
                try:
                    item = self.prepare(name)
                    if item is not None and self.session is not None:
                        array, dims, payload = item
                        if payload is not None and payload.ndim >= 2:
                            self.session.prefetch(name, array, dims, transposed=payload.ndim == 2 or
                                                  not payload[0].flags.c_contiguous)
                except BaseException as error:  # noqa: BLE001 - re-raised in the writer, in order
                    self._put((name, error))
                    return
                self._put((name, item))
        finally:
            # The session's input stays open after the last field: the writer still pushes the variables it starts
            # itself (no layout known ahead, a prefetch dropped for a changed layout, the wind-farm fields written
            # after this block). THE BREAKAGE THIS PREVENTS (verify 1, 26 Nov 2026): closing it here made every
            # --wind-farms frame fail, "history encoder refused wind_farm_drag: the frame's input is closed".
            # history_deflate.encoder closes the input when the frame ends.
            self._put(self._END)

    def _put(self, item) -> None:
        while not self.stop.is_set():
            try:
                self.queue.put(item, timeout=0.5)
                return
            except queue.Full:
                continue

    def __enter__(self) -> "Fields":
        self.thread.start()
        return self

    def __iter__(self) -> Iterator[tuple[str, np.ndarray, tuple, np.ndarray]]:
        while True:
            item = self.queue.get()
            if item is self._END:
                return
            name, value = item
            if isinstance(value, BaseException):
                raise value
            if value is None:
                continue
            array, dims, payload = value
            yield name, array, dims, payload

    def __exit__(self, *exc) -> None:
        self.stop.set()
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
        self.thread.join(timeout=60)

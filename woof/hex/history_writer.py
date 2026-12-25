"""Write forecast history frames in a background process.

THE COST THIS REMOVES, MEASURED (2026-10-05, start-up lane receipts in
``evidence/hex-startup-20261005/``): the step-0 history frame is one netCDF4
file with zlib level-1 variables, written by ``write_snapshot_netcdf`` at
about 40 MB/s on one core.  It sat between the step-0 capture and the first
forecast step: 1.15 GB and most of the 37.6 s step-0 output phase of the
135 s warm start on the published 30 km mesh, 7.2 s of 12.9 s on conus12km.
Every later frame stalled the step loop the same way.

WHAT THIS DOES.  The forecast still captures each frame on its own thread,
exactly as before (capture allocates device memory, and that order is kept).
The captured host arrays are then handed to ONE writer process, which calls
the SAME function from the SAME module file with the SAME module constants
the forecast process holds at hand-off (the mesh binding rebinds
``N_CELLS`` and friends at run time; the writer receives their values), so
each history file is byte-for-byte the file the forecast would have written
itself.  Frames are written in the order they were handed over.  The
forecast waits for every frame before it writes its receipts, so a finished
run has every file and every file digest it had before.
The pipe carries only control messages. Protocol-5 array buffers are copied
in parallel to one temporary spool per frame and privately mapped by the
child. The spool survives until the reply, then is removed. This uses the
same bounded transport as the same-host writer; WOOF_HEX_HISTORY_SPOOL
selects its directory (default the frame's output directory).

WHY A PROCESS AND NOT A THREAD.  The forecast runs on the free-threaded
interpreter, and the netCDF4/HDF5 extension is not safe for concurrent use
(``drivers/samehost_serial_io_v841.py`` keeps it on one thread for that
reason).  A regional forecast reads its boundary files while it steps; a
writer thread would call into the same library at the same time.  A
separate process has its own copy of the library.

THE GUARDS, AND THE BREAKAGE EACH PREVENTS.
* The child imports the writer's module by name and refuses unless it
  resolved to the same file the forecast imported.  Prevents: a different
  installed copy of hexcore writing the frames.
* At most ``max_pending`` frames are in flight; a capture waits for the
  oldest before handing over another.  Prevents: a run that writes history
  every step holding every captured frame in host memory at once.
* A frame the writer did not complete (the process died, it could not
  start, the hand-off failed) is written again on the forecast thread, the
  way it always was, after any partial file is removed; the receipt says
  so.  An error the writer function itself raised (a refusal such as an
  existing file) is raised in the forecast exactly as a direct call would.
* At interpreter exit, frames already handed over are finished.  Prevents:
  a forecast that raises mid-run losing frames a direct write would have
  left on disk.

THE COMPRESSION ON EVERY CORE (B4, 2026-10-16).  Inside the writer process
each frame of ``write_snapshot_netcdf`` runs with :mod:`woof.hex.history_deflate`
open: the Rust library ``rust/history-deflate`` compresses every chunk on
worker threads ahead of HDF5 and hands HDF5 the stream its own single-thread
deflate would have made, so the file is the same bytes and the 115 s a 15 km
frame spent in zlib on one core is spread over the CPUs.  Each frame's
receipt row carries the counts under ``deflate`` (``hits`` precomputed,
``misses`` left to HDF5).  ``WOOF_HEX_HISTORY_DEFLATE=off`` writes the frames
the single-thread way.

``WOOF_HEX_HISTORY_BACKGROUND=off`` writes every frame on the forecast
thread, as before.
"""

from __future__ import annotations

import atexit
import collections
import concurrent.futures
import importlib
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from typing import Any, Callable, Mapping

import errno as errnos
import numpy as np
from . import history_deflate, history_direct, history_spool, time_ledger

SCHEMA = "gpuwm-hex.history-writer/v1"
ENVIRONMENT = "WOOF_HEX_HISTORY_BACKGROUND"
_SIMPLE = (bool, int, float, str, bytes, tuple, np.generic)


def enabled() -> bool:
    return os.environ.get(ENVIRONMENT, "on").strip().lower() not in ("off", "0", "no", "false")


def _unwrap(function: Callable[..., Any]) -> Callable[..., Any]:
    """A tracer or timer that declares itself transparent is looked through."""

    for _ in range(16):
        if getattr(function, "__prep_cache_transparent__", False) and hasattr(function, "__wrapped__"):
            function = function.__wrapped__
        else:
            break
    return function


#: What each hand-off copied, for the receipt (one row per frame).
handoffs: list[dict[str, Any]] = []


def private_arrays(arrays: Mapping[str, Any]) -> dict[str, Any]:
    """The frame's arrays, safe to hand to the writer while the forecast steps on.

    An array that owns its memory and is referenced only by ``arrays`` (a
    fresh device download, which is what a capture returns) is handed over as
    it is; anything else -- a view, or an array some other object also holds,
    which the next step could write into -- is copied first.  MEASURED
    (2026-10-05, RTX 5090 host): copying a whole conus12km frame (1.1 GB) took 3.8 s
    on the forecast thread, as long as the direct netCDF write it replaces.

    The ownership test is inline, not a helper call: the three references a
    sole-owned array has here are the mapping's entry, the loop variable and
    getrefcount's argument, and a helper (or a tracer wrapped around one)
    would add its own and copy everything.
    """

    started = time.perf_counter()
    handed: dict[str, Any] = {}
    copied: list[str] = []
    copied_bytes = 0
    # dict.items() retains a tuple on CPython 3.12, adding a fourth
    # reference even when the frame alone owns this array.
    for name in arrays:
        value = arrays[name]
        if (
            type(value) is np.ndarray
            and value.base is None
            and value.flags.owndata
            and sys.getrefcount(value) <= 3
        ):
            handed[name] = value
        else:
            handed[name] = np.array(value, copy=True)
            copied.append(name)
            copied_bytes += int(handed[name].nbytes)
    handoffs.append({"arrays": len(handed), "copied": copied, "copied_bytes": copied_bytes,
                     "seconds": round(time.perf_counter() - started, 3)})
    return handed


def _module_constants(function: Callable[..., Any]) -> dict[str, Any]:
    """The module-level constants ``function`` reads, as the forecast holds them now."""

    module = sys.modules[function.__module__]
    names: set[str] = set()
    stack = [function.__code__]
    while stack:
        code = stack.pop()
        names |= set(code.co_names)
        stack.extend(c for c in code.co_consts if hasattr(c, "co_names"))
    namespace = vars(module)
    return {
        name: namespace[name]
        for name in sorted(names)
        if name in namespace and isinstance(namespace[name], _SIMPLE)
    }


_FALLBACK = object()  # the writer did not complete this frame


def durable_marker(path: Path) -> Path:
    return path.with_name(path.name + ".durable.json")


def _sync_directory(path: Path) -> None:
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def mark_closed_frame_durable(path: Path) -> None:
    """Sync a native stream file after its owning library has closed it.

    Native PnetCDF owns the filename and cannot use atomic_write's temporary
    name. The marker is published only after the successful run closes all
    native streams, and after the same file/directory barriers as atomic_write.
    """
    path = Path(path)
    marker = durable_marker(path)
    temporary = marker.with_name(f".{marker.name}.{uuid.uuid4().hex}.tmp")
    # An old marker must not certify a newly written file if the sync fails.
    marker.unlink(missing_ok=True)
    try:
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        _sync_directory(path.parent)
        stat = path.stat()
        receipt = {"schema": "gpuwm.hex-history-durable/v1", "file": path.name,
                   "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(marker)
        _sync_directory(path.parent)
        time_ledger.emit("forecast.output.history.durable", root=path.parent, attrs=receipt)
    finally:
        temporary.unlink(missing_ok=True)
def _sync_file(path: Path) -> None:
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


#: Dirty bytes of a temporary history file flushed while it is still being written, so the fsync after the last
#: byte has little left to do. ``WOOF_HEX_HISTORY_FLUSH_MIB`` (default 1024; 0: off).
FLUSH_ENVIRONMENT = "WOOF_HEX_HISTORY_FLUSH_MIB"


class _RollingFlush:
    """Flush a growing file's written pages to disk in the background while its writer is still writing it.

    THE COST THIS REMOVES: the durable step (fsync, rename, directory fsync, marker) must follow the last byte by
    3 s or less (hex history speed, T-durable), but a 13.5 GB 15 km L127 frame left to the kernel's writeback can
    hold several GB dirty at close; its fsync then took up to 3.6 s on the RTX 5090 host (history replay bench, 26 Nov 2026).
    ``fdatasync`` on a read-only descriptor of the same file pushes the pages already written; it never changes a
    byte, and the final fsync still runs.
    """

    def __init__(self, path: Path, step_bytes: int) -> None:
        self.path, self.step = Path(path), int(step_bytes)
        self.flushes = 0
        self.seconds = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="hex-history-flush", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        flushed = 0
        while not self._stop.wait(0.5):
            try:
                size = self.path.stat().st_size
            except OSError:
                continue
            if size - flushed < self.step:
                continue
            began = time.perf_counter()
            try:
                fd = os.open(self.path, os.O_RDONLY)
            except OSError:
                continue
            try:
                os.fdatasync(fd) if hasattr(os, "fdatasync") else os.fsync(fd)
                self.flushes += 1
                flushed = size
            except OSError:
                pass
            finally:
                os.close(fd)
                self.seconds += time.perf_counter() - began

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()


#: Bytes the disk-full probe asks for after a failed frame write (64 MiB).
_PROBE_BYTES = 64 << 20


def _disk_refuses(folder: Path) -> tuple[int, str] | None:
    """``(errno, why)`` when ``folder``'s disk refuses new bytes now, else None.

    A probe file beside the frame is given room (``posix_fallocate``) and written and synced, then removed: what the
    disk says to that is what it would say to the frame. statvfs alone is not enough (quotas, reserved blocks), and
    HDF5 hides the write's errno behind "NetCDF: HDF error"."""
    import errno as errnos
    probe = folder / f".history-room-probe.{uuid.uuid4().hex}.tmp"
    try:
        fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError as error:
        return (error.errno, os.strerror(error.errno)) if error.errno in (errnos.ENOSPC, errnos.EDQUOT) else None
    try:
        if hasattr(os, "posix_fallocate"):
            os.posix_fallocate(fd, 0, _PROBE_BYTES)
        block = b"\0" * (1 << 20)
        for _ in range(4):
            os.write(fd, block)
        os.fsync(fd)
    except OSError as error:
        if error.errno in (errnos.ENOSPC, errnos.EDQUOT):
            return error.errno, os.strerror(error.errno)
        return None
    finally:
        os.close(fd)
        probe.unlink(missing_ok=True)
    return None


#: Within this of a memory limit, a failure HDF5 does not explain is named as the writer running out of memory.
_SHORT_BYTES = 512 << 20


def _memory_short() -> str | None:
    """Why this process is out of memory now (one phrase), or None: its address-space limit (RLIMIT_AS), its memory
    cgroup's limit, or the host's available memory, whichever it is within ``_SHORT_BYTES`` of.

    THE BREAKAGE THIS PREVENTS (check 2's rerun, 27 Nov 2026): a writer at its RLIMIT_AS failed a frame inside HDF5's
    own allocations and said only "NetCDF: HDF error"."""
    def number(path: str) -> int | None:
        try:
            text = Path(path).read_text().strip()
        except OSError:
            return None
        return int(text) if text.isdigit() else None
    gib = float(1 << 30)
    try:
        import resource
        soft = resource.getrlimit(resource.RLIMIT_AS)[0]
        infinite = resource.RLIM_INFINITY
    except (ImportError, OSError, ValueError, AttributeError):
        soft, infinite = -1, -1
    size = None
    try:
        with open("/proc/self/status", encoding="ascii") as stream:
            for line in stream:
                if line.startswith("VmSize:"):
                    size = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    if soft not in (-1, infinite) and size is not None and size > soft - _SHORT_BYTES:
        return f"its address space is {size / gib:.2f} GiB of its {soft / gib:.2f} GiB limit, RLIMIT_AS"
    try:
        group = Path("/proc/self/cgroup").read_text().strip().split("\n")[-1].split(":", 2)[2]
    except (OSError, IndexError):
        group = None
    while group:
        # The limit can sit on any ancestor (a user's slice), so each is read from the process's own up.
        folder = f"/sys/fs/cgroup{group}"
        limit, used = number(f"{folder}/memory.max"), number(f"{folder}/memory.current")
        if limit is not None and used is not None and used > limit - _SHORT_BYTES:
            return f"its memory cgroup {group} holds {used / gib:.2f} GiB of its {limit / gib:.2f} GiB limit"
        group = group.rsplit("/", 1)[0]
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
                if available < _SHORT_BYTES:
                    return f"the host has {available / gib:.2f} GiB of memory available"
    except (OSError, ValueError, IndexError):
        pass
    return None


def _write_failure(error: BaseException, tmp: Path, path: Path,
                   direct: Mapping[str, Any] | None = None) -> BaseException:
    """The error a failed frame write is raised as, in words: the errno the ``gpuwm_direct`` driver counted for this
    frame (``direct``, :func:`woof.hex.history_direct.vfd_delta`) when it counted one, as a no-space error naming the
    folder, its free bytes and how far the frame got for ENOSPC or EDQUOT, as "no memory for the direct write
    buffers" for ENOMEM, and as "the disk refused a write (<errno>)" otherwise; else a plain no-space error when the
    disk refuses bytes; otherwise the writer's own error, unchanged.

    THE BREAKAGE THIS PREVENTS (verify 1, 26 Nov 2026): a full disk stopped the run cleanly but said only
    "RuntimeError: NetCDF: HDF error", then "PermissionError: [Errno 13] Permission denied: '.cuda-history....tmp'".
    Check 2 (27 Nov 2026): on the direct route an EIO, any write that failed at close and a buffer the memory was not
    there for still said only "NetCDF: HDF error", because the driver's counters were read after this ran."""
    import errno as errnos
    if isinstance(error, FileExistsError) or type(error).__name__ == "FrameFailed":
        return error          # a refusal, not the disk
    seen, chain = set(), error
    code = None
    while chain is not None and id(chain) not in seen:
        seen.add(id(chain))
        if isinstance(chain, OSError) and chain.errno in (errnos.ENOSPC, errnos.EDQUOT):
            code = chain.errno
            break
        chain = chain.__cause__ or chain.__context__
    folder = path.parent
    counted = int(direct.get("last_errno") or 0) if direct and direct.get("errors") else 0
    if code is None and counted:
        code = counted
    try:
        stat = os.statvfs(folder)
        free = stat.f_bavail * stat.f_frsize
    except OSError:
        free = None
    if code is None:
        refused = _disk_refuses(folder)
        if refused is None:
            short = _memory_short()
            if short is None:
                return error
            return OSError(errnos.ENOMEM, f"history frame {path.name}: the writer ran out of memory ({short}); nothing "
                                          f"was published. The writer said: {type(error).__name__}: {error}")
        code = refused[0]
    try:
        stat = tmp.stat()
        # The direct route extends the file ahead of its writes (sparse): the blocks are what was written.
        written = min(stat.st_size, getattr(stat, "st_blocks", stat.st_size // 512 + 1) * 512)
    except OSError:
        written = None
    free_text = "unknown" if free is None else f"{free / (1 << 30):.2f} GiB"
    written_text = "" if written is None else f"; the frame had written {written / (1 << 30):.2f} GiB when it stopped"
    said = f"The writer said: {type(error).__name__}: {error}"
    if code in (errnos.ENOSPC, errnos.EDQUOT):
        return OSError(code, f"history frame {path.name}: no space left on {folder} ({os.strerror(code)}; {free_text} "
                             f"free{written_text}); nothing was published. Free room there or write history "
                             f"elsewhere. {said}")
    if code == errnos.ENOMEM:
        return OSError(code, f"history frame {path.name}: no memory for the gpuwm_direct driver's write buffers "
                             f"(ENOMEM{written_text}); nothing was published. Give the writer more memory or lower "
                             f"WOOF_HEX_HISTORY_DIRECT_QUEUE_MIB. {said}")
    return OSError(code, f"history frame {path.name}: the disk under {folder} refused a write "
                         f"({errnos.errorcode.get(code, code)}, {os.strerror(code)}{written_text}); nothing was "
                         f"published. {said}")


def _flush_step_bytes() -> int:
    text = os.environ.get(FLUSH_ENVIRONMENT, "1024")
    try:
        mib = int(text)
    except ValueError:
        raise ValueError(f"{FLUSH_ENVIRONMENT} must be a whole number of MiB (0: off), not {text!r}") from None
    return max(0, mib) * 1024 * 1024


#: This host, in a temporary file's name (a history folder can be shared by writers on several hosts).
_HOST_TAG = hashlib.sha256(socket.gethostname().encode("utf-8", "replace")).hexdigest()[:8]
_TEMPORARY = re.compile(r"^\..+\.h(?P<host>[0-9a-f]{8})-p(?P<pid>\d+)-[0-9a-f]{32}\.tmp$")
_SWEPT_TEMPORARY_FOLDERS: set[str] = set()


def _temporary(path: Path) -> Path:
    """A hidden name beside ``path`` that names this host and process (``sweep_dead_temporaries``)."""
    return path.with_name(f".{path.name}.h{_HOST_TAG}-p{os.getpid()}-{uuid.uuid4().hex}.tmp")


def sweep_dead_temporaries(folder: Path) -> list[str]:
    """Remove the hidden temporary frame and mark files a writer on this host left when it died (once per folder and
    process).

    THE BREAKAGE THIS PREVENTS (check 2, 27 Nov 2026): a writer killed mid-frame left its ``.<frame>.<id>.tmp`` in
    the history folder for good, up to the frame's 13.5 GB at 15 km L127 (on the direct route its length reads up to
    1 GiB past the data, sparse). Only names made by ``_temporary`` for this host, owned by this user, whose process
    is gone, are removed; a file of a live writer, of another host or of an older name is left alone."""
    key = str(folder)
    if key in _SWEPT_TEMPORARY_FOLDERS:
        return []
    _SWEPT_TEMPORARY_FOLDERS.add(key)
    removed: list[str] = []
    try:
        entries = list(Path(folder).iterdir())
    except OSError:
        return removed
    uid = os.getuid() if hasattr(os, "getuid") else None
    for entry in entries:
        found = _TEMPORARY.match(entry.name)
        if found is None or found["host"] != _HOST_TAG or int(found["pid"]) == os.getpid():
            continue
        try:
            if uid is not None and entry.lstat().st_uid != uid:
                continue
            os.kill(int(found["pid"]), 0)
            continue                      # the writer is alive
        except ProcessLookupError:
            try:
                entry.unlink()
                removed.append(entry.name)
            except OSError:
                pass
        except (PermissionError, OSError):
            continue
    return removed


#: History folders whose disk refused the driver's direct write, said once each in this process.
_REFUSAL_SAID: set[str] = set()


def _drop_cached(path: Path) -> None:
    """Drop a published frame's clean pages from the page cache (a digest that read it some other way)."""
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass
    finally:
        os.close(fd)


def _open_route(chosen: str, tmp: Path, path: Path, timings: dict[str, Any]):
    """``(target, behind, copier, flusher, counts)`` for one frame on ``chosen`` (:mod:`woof.hex.history_direct`)."""
    if chosen == "direct":
        if history_direct.engaged():
            timings["direct_route"] = "direct"
            return tmp, None, None, None, history_direct.vfd_stats()
        # A process whose HDF5 was started without the driver (an in-process fallback write): behind, said in the row.
        timings["direct_refused"] = "this process's HDF5 does not write through gpuwm_direct"
        chosen = "behind"
    if chosen == "image":
        refused = history_direct.image_refusal(path)
        copier = None
        if refused is None:
            image = history_direct.image_path(path)
            try:
                copier = history_direct.ImageCopy(image, tmp)
            except OSError as error:
                refused = f"the history folder refuses O_DIRECT ({os.strerror(error.errno or 0)})"
        if copier is not None:
            timings["direct_route"] = "image"
            return image, None, copier, None, None
        line = f"history writer: {path.name} is written on the behind route, not from a memory image: {refused}"
        history_direct.say(line)
        timings["image_refused"] = refused
        chosen = "behind"
    if chosen == "behind" and not history_direct.behind_available():
        timings["behind_refused"] = "this system has no sync_file_range"
        chosen = "off"
    timings["direct_route"] = chosen
    if chosen == "behind":
        return tmp, history_direct.WriteBehind(tmp), None, None, None
    step = _flush_step_bytes()
    return tmp, None, None, (_RollingFlush(tmp, step) if step else None), None


def atomic_write(function: Callable[..., Any], path: Path, *args: Any, replace: bool = False,
                 before_publish: Callable[[], Any] | None = None,
                 timings: dict[str, Any] | None = None,
                 digest_after: Callable[[Callable[[], str]], Any] | None = None,
                 route: str | None = None) -> Any:
    """Publish only a closed, synced frame, then its matching durability receipt.

    Hidden temporary files never match the site's history glob. A process crash
    before the marker leaves nothing eligible for conversion on the marker route.
    The original writer still performs every byte of the NetCDF serialization.

    The durable step is fsync, rename, directory fsync and ``.durable.json``, and nothing else: the whole-file
    SHA-256 is computed AFTER the mark (it read 13.5 GB on one thread inside the durable path, 14 to 38 s a 15 km
    L127 frame, history replay bench 26 Nov 2026). The returned record still carries ``sha256``; no consumer of the
    mark reads it (the store's ``_source_key`` is name, bytes and mtime; the products path and the receipts read the
    returned record). With ``digest_after`` the digest is handed to that callable (it runs it later, off the
    caller's path) and the record is returned without ``sha256``.

    ``before_publish`` runs after the file is closed and synced and before the rename: an exception there (a
    physical gate that refused the frame) leaves no published file. ``timings`` receives the step seconds.

    ``route`` (default ``WOOF_HEX_HISTORY_DIRECT``, :mod:`woof.hex.history_direct`): how the bytes reach the disk.
    ``direct`` (default): this process's HDF5 writes through the ``gpuwm_direct`` driver (O_DIRECT, no page cache);
    a process whose HDF5 was started without it writes ``behind`` and says so in ``timings``. ``behind``: HDF5
    writes the temporary file and its pages are pushed to the disk behind it; ``image`` (opt-in): HDF5 writes a
    memory image that is copied to the temporary file with O_DIRECT as it grows; ``off``: the rolling ``fdatasync``. A frame whose image runs out of room is written again on ``behind`` (here when no encoder
    session is open; otherwise :class:`woof.hex.history_direct.ImageNoRoom` is raised for the caller to do it).
    """
    path = Path(path)
    timings = {} if timings is None else timings
    if not replace and (path.exists() or durable_marker(path).exists()):
        raise FileExistsError(path)
    protocol = path.parent / ".history-durable-v1"
    try:
        stream = protocol.open("x", encoding="utf-8")
    except FileExistsError:
        pass  # Another frame writer has already installed the shared marker.
    else:
        with stream:
            stream.write("gpuwm.hex-history-durable/v1\n")
            stream.flush()
            os.fsync(stream.fileno())
        _sync_directory(path.parent)
    swept = sweep_dead_temporaries(path.parent)
    if swept:
        timings["dead_temporaries_removed"] = swept
    tmp = _temporary(path)
    marker = durable_marker(path)
    marker_tmp = _temporary(marker)
    copier = None
    try:
        digest = getattr(function, "__history_digest__", None)
        target, behind, copier, flusher, counts = _open_route(history_direct.route() if route is None else route,
                                                      tmp, path, timings)
        began = time.perf_counter()
        try:
            value = function(target, *args) if digest is None else function(target, *args, _hash_file=False)
        except (OSError, RuntimeError) as error:
            # The driver's counters first: they hold the errno HDF5 hides behind "NetCDF: HDF error".
            if counts is not None:
                timings["direct"] = history_direct.vfd_delta(counts)
                counts = None
            if copier is not None:
                full = history_direct.image_out_of_room(error)
                written = target.stat().st_size if target.exists() else 0
                copier.close()                  # the image goes at once: its pages are RAM
                copier = None
                if full:
                    no_room = history_direct.ImageNoRoom(
                        errnos.ENOSPC, f"history frame {path.name}: its memory image in {history_direct.image_dir()} "
                                       f"ran out of room after {written / (1 << 30):.2f} GiB; nothing was published")
                    from woof.hex import history_encode
                    if history_encode.active() is None:
                        history_direct.say(f"history writer: {no_room.strerror}; writing it again on the behind route")
                        timings["image_no_room"] = no_room.strerror
                        tmp.unlink(missing_ok=True)
                        return atomic_write(function, path, *args, replace=replace, before_publish=before_publish,
                                            timings=timings, digest_after=digest_after, route="behind")
                    raise no_room from error
            failure = _write_failure(error, tmp, path, direct=timings.get("direct"))
            if failure is error:
                raise
            raise failure from error
        finally:
            if flusher is not None:
                flusher.stop()
                timings["rolling_flushes"] = flusher.flushes
                timings["rolling_flush_seconds"] = round(flusher.seconds, 3)
            if behind is not None:
                timings["behind"] = behind.stop()
            if counts is not None:
                timings["direct"] = history_direct.vfd_delta(counts)
        refused = history_direct.refused_line(timings.get("direct"))
        if refused is not None:
            timings["direct_refused"] = refused
            if str(path.parent) not in _REFUSAL_SAID:
                _REFUSAL_SAID.add(str(path.parent))
                history_direct.say(f"history writer: {path.name}: {refused}")
        short = history_direct.nomem_line(timings.get("direct"))
        if short is not None:
            timings["direct_nomem"] = short
            history_direct.say(f"history writer: {path.name}: {short}")
        last_byte = time.perf_counter()
        timings["write_seconds"] = round(last_byte - began, 3)
        if copier is not None:
            try:
                timings["image"] = copier.finish()
            except OSError as error:
                failure = _write_failure(error, tmp, path)
                if failure is error:
                    raise
                raise failure from error
            finally:
                copier.close()
                copier = None
        mark = time.perf_counter()
        try:
            _sync_file(tmp)
        except OSError as error:
            failure = _write_failure(error, tmp, path)
            if failure is error:
                raise
            raise failure from error
        timings["fsync_seconds"] = round(time.perf_counter() - mark, 3)
        if before_publish is not None:
            mark = time.perf_counter()
            before_publish()
            timings["publish_wait_seconds"] = round(time.perf_counter() - mark, 3)
        mark = time.perf_counter()
        tmp.replace(path)
        _sync_directory(path.parent)
        timings["rename_seconds"] = round(time.perf_counter() - mark, 3)
        mark = time.perf_counter()
        stat = path.stat()
        receipt = {"schema": "gpuwm.hex-history-durable/v1", "file": path.name,
                   "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        with marker_tmp.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        marker_tmp.replace(marker)
        _sync_directory(path.parent)
        timings["marker_seconds"] = round(time.perf_counter() - mark, 3)
        # Last byte to the mark, less any wait for the caller's gate (that wait is the gate's, not the disk's).
        timings["durable_after_last_byte_seconds"] = round(
            time.perf_counter() - last_byte - timings.get("publish_wait_seconds", 0.0), 3)
        time_ledger.emit("forecast.output.history.durable", root=path.parent,
                         attrs=receipt)
        if isinstance(value, dict) and "path" in value:
            value = {**value, "path": str(path)}
        if digest is not None and isinstance(value, dict):
            def file_digest() -> str:
                from woof.hex.file_digest import dropping_pages
                mark = time.perf_counter()
                try:
                    # The writer leaves none of the file in the page cache: the read-back drops what it hashed.
                    with dropping_pages():
                        return digest(path)
                finally:
                    _drop_cached(path)
                    timings["sha256_seconds"] = round(time.perf_counter() - mark, 3)
            if digest_after is not None:
                digest_after(file_digest)
            else:
                value["sha256"] = file_digest()
        return value
    finally:
        if copier is not None:
            copier.close()
        tmp.unlink(missing_ok=True)
        marker_tmp.unlink(missing_ok=True)


class _Frame:
    __slots__ = ("future", "args", "path", "submitted")

    def __init__(self, path: Path, args: tuple) -> None:
        self.future: concurrent.futures.Future = concurrent.futures.Future()
        self.args = args
        self.path = path
        self.submitted = time.perf_counter()


class BackgroundWriter:
    """One writer process; ``submit`` returns a future of the function's result."""

    def __init__(self, function: Callable[..., Any], *, max_pending: int = 2,
                 species: tuple[str, ...] | None = None, registry: Any = None) -> None:
        function = _unwrap(function)
        self.function = function
        self.module = function.__module__
        self.qualname = function.__qualname__
        # The run's species row, bound for the writer process only (the forecast's own module keeps its constants):
        # the 16-card tempo_edmf frame of 26 Nov 2026 had seven species' units empty because the writer took the
        # module's six-species default. ``None``: as before.
        self.species = tuple(species) if species is not None else None
        self.registry = registry
        self.module_file = str(Path(sys.modules[self.module].__file__).resolve())
        self.max_pending = min(2, max(1, int(max_pending)))
        self._pending: collections.deque[_Frame] = collections.deque()
        self._outbox: collections.deque[_Frame | None] = collections.deque()
        self._cv = threading.Condition()
        self._broken: str | None = None
        self.receipt_rows: list[dict[str, Any]] = []
        handoffs.clear()
        self.wait_seconds = 0.0
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(
            [p for p in sys.path if p] + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else [])
        )
        # HDF5 in the writer writes through gpuwm_direct (WOOF_HEX_HISTORY_DIRECT, default direct) once its probe
        # passed; otherwise the behind route, said in one line.
        environment = history_direct.writer_environment(environment)
        self.direct_route = environment.get(history_direct.DIRECT_ENVIRONMENT, history_direct.route())
        try:
            self._child = subprocess.Popen(
                [sys.executable, "-m", "woof.hex.history_writer"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                # A session of its own: Ctrl-C goes to every process of the terminal, and the forecast stops at its step
                # boundary with this frame finished. The writer ends with the pipe it reads.
                env=environment, close_fds=True, start_new_session=True,
            )
        except OSError as error:
            self._child = None
            self._broken = f"writer process did not start: {error}"
        self._stderr: collections.deque[str] = collections.deque(maxlen=40)
        self.ready: dict[str, Any] = {}
        if self._child is not None:
            threading.Thread(target=self._drain_stderr, name="hex-history-writer-stderr", daemon=True).start()
            try:
                # Finish interpreter and writer-module startup before capture(0).
                pickle.dump({"module": self.module, "qualname": self.qualname,
                             "module_file": self.module_file, "constants": {},
                             "prepare": True}, self._child.stdin, protocol=5)
                self._child.stdin.flush()
                self.ready = pickle.load(self._child.stdout)
                if "fault" in self.ready:
                    self._broken = self.ready["fault"]
            except Exception as error:
                self._broken = f"writer readiness failed: {type(error).__name__}: {error}"
        self._closed = False
        self._pump = threading.Thread(target=self._run, name="hex-history-writer", daemon=True)
        self._pump.start()
        atexit.register(self.close)

    # -- forecast side ----------------------------------------------------
    def submit(self, path: Path, *args: Any, defer_fallback: bool = False) -> concurrent.futures.Future:
        """Hand over owned arrays; optionally defer broken-writer recovery to result().

        A capture worker must defer recovery: NetCDF fallback belongs on the
        forecast thread, after integration stops reading regional boundaries.
        """

        mark = time.perf_counter()
        write_here = False
        with self._cv:
            if self._closed:
                raise RuntimeError("history writer is closed; submitting would leave a frame unwritten")
            while len(self._pending) >= self.max_pending:
                self._cv.wait()
            frame = _Frame(Path(path), args)
            if self._broken is None:
                self._pending.append(frame)
                self._outbox.append(frame)
                self._cv.notify_all()
            else:
                frame.future.frame = frame  # type: ignore[attr-defined]
                frame.future.set_result(_FALLBACK)
                write_here = not defer_fallback
        self.wait_seconds += time.perf_counter() - mark
        if write_here:  # the writer was broken before this submission
            frame.future = self._fallback(frame)
        return frame.future

    def result(self, future: concurrent.futures.Future) -> Any:
        """The frame's result; a frame the writer could not complete is written here."""

        mark = time.perf_counter()
        try:
            value = future.result()
            if value is _FALLBACK:
                if not hasattr(future, "recovered"):
                    future.recovered = self._fallback(future.frame)  # type: ignore[attr-defined]
                value = future.recovered.result()  # type: ignore[attr-defined]
            return value
        finally:
            self.wait_seconds += time.perf_counter() - mark

    def recover_if_needed(self, future: concurrent.futures.Future) -> Any:
        """Recover a failed hand-off on the forecast thread without waiting for healthy I/O."""
        if future.done() and future.result() is _FALLBACK:
            return self.result(future)
        return None

    def _fallback(self, frame: _Frame) -> concurrent.futures.Future:
        """Write ``frame`` on the calling (forecast) thread, as a direct call would."""

        started = time.perf_counter()
        done: concurrent.futures.Future = concurrent.futures.Future()
        time_ledger.emit("forecast.output.history", "begin", root=frame.path.parent,
                         attrs={"file": frame.path.name, "writer": "fallback", "span_id": frame.path.name})
        try:
            # A lost reply after publication is safe to recover. A pre-existing
            # destination is still a refusal from atomic_write, never deleted.
            if durable_marker(frame.path).is_file():
                receipt = json.loads(durable_marker(frame.path).read_text())
                stat = frame.path.stat()
                if (receipt.get("file"), receipt.get("bytes"), receipt.get("mtime_ns")) != (
                    frame.path.name, stat.st_size, stat.st_mtime_ns
                ):
                    raise RuntimeError(f"durable history changed after publication: {frame.path}")
                with frame.path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                done.set_result({"path": str(frame.path), "bytes": stat.st_size, "sha256": digest})
            else:
                done.set_result(atomic_write(self.function, frame.path, *frame.args))
        except BaseException as error:  # noqa: BLE001 - raised where the caller waits
            done.set_exception(error)
        finally:
            time_ledger.emit("forecast.output.history", "end", root=frame.path.parent,
                             attrs={"file": frame.path.name, "writer": "fallback", "span_id": frame.path.name})
        frame.args = ()
        self.receipt_rows.append({"path": str(frame.path), "how": "in-process fallback",
                                  "seconds": round(time.perf_counter() - started, 3)})
        return done

    def close(self) -> None:
        with self._cv:
            if self._closed:
                return
            self._closed = True
            self._outbox.append(None)
            self._cv.notify_all()
        self._pump.join()

    def receipt(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "mode": "background-process" if self._broken is None else "background-process, broken",
            "writer": f"{self.module}.{self.qualname}",
            "module_file": self.module_file,
            "ready": self.ready,
            "max_pending": self.max_pending,
            "frames": list(self.receipt_rows),
            "handoffs": list(handoffs),
            "forecast_wait_seconds": round(self.wait_seconds, 3),
            "broken": self._broken,
            "stderr_tail": list(self._stderr) if self._broken else [],
        }

    # -- pump thread ------------------------------------------------------
    def _drain_stderr(self) -> None:
        assert self._child is not None and self._child.stderr is not None
        for line in iter(self._child.stderr.readline, b""):
            text = line.decode("utf-8", "replace").rstrip()
            self._stderr.append(text)
            if text.startswith("history writer: "):
                print(text, file=sys.stderr, flush=True)   # the writer's own plain lines reach the forecast's log

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._outbox:
                    self._cv.wait()
                frame = self._outbox.popleft()
            if frame is None:
                break
            self._write(frame)
            with self._cv:
                self._pending.remove(frame)
                self._cv.notify_all()
        if self._child is not None:
            try:
                self._child.stdin.close()  # type: ignore[union-attr]
                self._child.wait(timeout=60)
            except Exception:  # noqa: BLE001 - a child that will not exit is killed
                self._child.kill()

    def _write(self, frame: _Frame) -> None:
        """Runs on the pump thread: never calls the writer function itself."""

        started = time.perf_counter()
        reply: dict[str, Any] | None = None
        transport: dict[str, Any] = {}
        if self._broken is None:
            try:
                request = {
                    "module": self.module, "qualname": self.qualname,
                    "module_file": self.module_file,
                    "constants": _module_constants(self.function),
                    "species": self.species, "registry": self.registry,
                    "args": (frame.path, *frame.args),
                }
                # Keep large array buffers out of the serial control pipe.
                # The child privately maps them; the originals stay available
                # until its reply, including when transport recovery is needed.
                spool = Path(os.environ.get("WOOF_HEX_HISTORY_SPOOL", frame.path.parent))
                spool.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix="hex-history-", dir=spool) as work:
                    payload = Path(work) / "frame.pkl"
                    spooled = time.perf_counter()
                    transport = history_spool.dump_payload(request, payload)
                    transport["spool_seconds"] = time.perf_counter() - spooled
                    pickle.dump({"payload": str(payload)}, self._child.stdin, protocol=5)  # type: ignore[union-attr,arg-type]
                    self._child.stdin.flush()  # type: ignore[union-attr]
                    reply = pickle.load(self._child.stdout)  # type: ignore[union-attr,arg-type]
            except Exception as error:  # noqa: BLE001 - the frame is written in process below
                self._broken = f"{type(error).__name__}: {error}"
                if self._child is not None and self._child.poll() is None:
                    self._child.kill()
                    self._child.wait()
                if self._child is not None:
                    history_direct.sweep_images(pid=self._child.pid)   # a dead writer's memory image is RAM
                reply = None
            if reply is not None and "fault" in reply:
                self._broken = reply["fault"]
                reply = None
        if reply is None:
            # Written on the forecast thread when the caller asks for it.
            frame.future.frame = frame  # type: ignore[attr-defined]
            frame.future.set_result(_FALLBACK)
            return
        frame.args = ()
        row = {"path": str(frame.path), "how": "background",
               "seconds": round(time.perf_counter() - started, 3),
               "transport": transport}
        if "error" in reply:
            row["error"] = repr(reply["error"])
            self.receipt_rows.append(row)
            frame.future.set_exception(reply["error"])
            return
        if reply.get("deflate") is not None:
            row["deflate"] = reply["deflate"]
        self.receipt_rows.append(row)
        frame.future.set_result(reply["value"])


def open_writer(function: Callable[..., Any], *, max_pending: int = 2, species: tuple[str, ...] | None = None,
                registry: Any = None) -> BackgroundWriter | None:
    """A background writer for ``function``, or None when disabled (write in process).

    ``species``: the run's scalar names (``host["scalar_names"]``), bound as the writer module's ``SCALAR_NAMES`` in
    the writer process so every species gets its declared units; ``registry``: the species rows the run registered
    (``run_time_registry.snapshot()``), registered there first."""

    if not enabled():
        return None
    return BackgroundWriter(function, max_pending=max_pending, species=species, registry=registry)


_SPECIES_REGISTRIES = ("species_rows", "extended_rows")


def bind_species(module: Any, species: Any, registry: Any = None) -> dict[str, Any] | None:
    """In a writer process: register the run's species rows, then bind ``module.SCALAR_NAMES`` to the run's row.

    A row this process cannot resolve keeps the module's row and says why in the returned record (never silent);
    values are never touched, only the units and provenance text the writer derives from the row."""
    if species is None:
        return None
    if registry:
        from . import run_time_registry
        run_time_registry.replay({key: registry.get(key, ()) for key in _SPECIES_REGISTRIES})
    default = getattr(module, "SCALAR_NAMES", None)
    try:
        from .species_row import species_row_for_names
        row = species_row_for_names(tuple(species))
    except Exception as error:  # noqa: BLE001 - reported by the caller
        return {"scalar_names": list(species), "bound": False, "refused": f"{type(error).__name__}: {error}",
                "kept": list(default) if default is not None else None}
    module.SCALAR_NAMES = tuple(species)
    return {"scalar_names": list(species), "scheme": getattr(row, "scheme_name", None), "bound": True}


def write_frame(target: Callable[..., Any], args: tuple, **options: Any) -> tuple[Any, dict[str, Any]]:
    """One frame in a writer process: ``atomic_write`` inside the encoder (``history_deflate.frame``).

    A frame whose memory image ran out of room (``WOOF_HEX_HISTORY_DIRECT=image``) is written once more on the
    behind route, inside a new encoder session, with one plain line; both writer routes call this."""
    timings = options.setdefault("timings", {})
    try:
        with history_deflate.frame(target, args) as deflate:
            if "deflate_setup" in options:
                options.pop("deflate_setup")()
            value = atomic_write(target, *args, **options)
        return value, deflate
    except history_direct.ImageNoRoom as no_room:
        history_direct.say(f"history writer: {no_room.strerror}; writing it again on the behind route")
        timings["image_no_room"] = no_room.strerror
        options.pop("deflate_setup", None)
        with history_deflate.frame(target, args) as deflate:
            value = atomic_write(target, *args, **{**options, "route": "behind"})
        return value, deflate


# ---------------------------------------------------------------------------
# the writer process
# ---------------------------------------------------------------------------
#: CPU niceness of the writer process (Linux): ``WOOF_HEX_HISTORY_WRITER_NICE``. Experimental, off by default:
#: unset, 0 or not a number leaves the writer at the forecast's own priority, as in 0.7.1; 1 to 19 sets batch
#: scheduling and that niceness.
WRITER_NICE_ENVIRONMENT = "WOOF_HEX_HISTORY_WRITER_NICE"


def lower_writer_cpu_priority() -> dict[str, Any]:
    """Experimental, off by default: run the writer process behind the forecast for CPU time (Linux).

    With ``WOOF_HEX_HISTORY_WRITER_NICE=N`` (N from 1 to 19) the writer process takes batch scheduling and niceness
    N. The writer compresses a frame's chunks on worker threads across the CPUs of its affinity
    (woof.hex.history_deflate) while the forecast's next step runs its own host threads; at a lower priority those
    worker threads yield a busy CPU to the forecast's and still use an idle one. Called first in the writer process,
    before any worker thread exists, so every encoder thread inherits it (the GFS-format writer process,
    woof.hex.gfs_history, calls it the same way). The bytes written do not change. Its effect on the forecast's step
    time has not been measured, so it is not the default; unset, it changes nothing.
    """
    applied: dict[str, Any] = {"policy": None, "nice": None}
    if not sys.platform.startswith("linux"):
        return applied
    raw = (os.environ.get(WRITER_NICE_ENVIRONMENT, "0") or "0").strip()
    try:
        target = max(0, min(19, int(raw)))
    except ValueError:
        target = 0
    if target == 0:
        return applied
    try:
        os.sched_setscheduler(0, os.SCHED_BATCH, os.sched_param(0))
        applied["policy"] = "batch"
    except (AttributeError, OSError):
        pass
    try:
        current = os.getpriority(os.PRIO_PROCESS, 0)
        if current < target:
            os.setpriority(os.PRIO_PROCESS, 0, target)
        applied["nice"] = os.getpriority(os.PRIO_PROCESS, 0)
    except (AttributeError, OSError):
        pass
    return applied


def _serve() -> int:
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # a print in the writer must not corrupt the reply stream
    lower_writer_cpu_priority()     # before any encoder thread exists, so every one inherits it
    history_direct.sweep_images()   # images of writers that died mid-frame
    priority = None
    if sys.platform.startswith("linux"):
        try:
            priority = subprocess.run(["ionice", "-c", "3", "-p", str(os.getpid())],
                                      capture_output=True, text=True)
        except OSError:
            pass
    while True:
        try:
            request = pickle.load(stdin)
        except EOFError:
            return 0
        try:
            if "payload" in request:
                request = history_spool.load_payload(Path(request["payload"]))
            module = importlib.import_module(request["module"])
            found = str(Path(module.__file__).resolve())
            if found != request["module_file"]:
                raise ImportError(f"{request['module']} resolved to {found}, not {request['module_file']}")
            target: Any = module
            for part in request["qualname"].split("."):
                target = getattr(target, part)
            for name, value in request["constants"].items():
                setattr(module, name, value)
            bind_species(module, request.get("species"), request.get("registry"))
        except Exception:  # noqa: BLE001 - reported; the forecast writes the frame itself
            pickle.dump({"fault": traceback.format_exc()}, stdout, protocol=5)
            stdout.flush()
            continue
        if request.get("prepare"):
            deflate = (history_deflate.prepare() if request["qualname"] == history_deflate.WRITER
                       else {"engaged": False, "why_not": f"{request['qualname']} is not {history_deflate.WRITER}"})
            pickle.dump({"pid": os.getpid(), "prepared": True,
                         "io_priority": "idle" if priority is not None and priority.returncode == 0 else "unavailable",
                         "deflate": deflate},
                        stdout, protocol=5)
            stdout.flush()
            continue
        try:
            time_ledger.emit("forecast.output.history", "begin", root=Path(request["args"][0]).parent,
                             attrs={"file": Path(request["args"][0]).name, "writer": "background",
                                    "span_id": Path(request["args"][0]).name})
            value, deflate = write_frame(target, tuple(request["args"]))
            reply = {"value": value, "deflate": deflate}
        except Exception as error:  # noqa: BLE001 - re-raised in the forecast
            reply = {"error": error}
        finally:
            time_ledger.emit("forecast.output.history", "end", root=Path(request["args"][0]).parent,
                             attrs={"file": Path(request["args"][0]).name, "writer": "background",
                                    "span_id": Path(request["args"][0]).name})
        del request
        try:
            pickle.dump(reply, stdout, protocol=5)
        except Exception:  # noqa: BLE001 - an unpicklable error is sent as text
            pickle.dump({"error": RuntimeError(repr(reply.get("error")))}, stdout, protocol=5)
        stdout.flush()


if __name__ == "__main__":
    raise SystemExit(_serve())

"""Bounded history IPC without copying every array again in the child.

The caller owns the temporary directory until its writer child exits. Protocol
5 keeps NumPy's dtype, shape, order and alias encoding; its contiguous buffers
live in one spool file mapped privately by the child. No NetCDF call is made
on these threads. A writer that modifies a buffer gets private copy-on-write
pages, as it did with an ordinary unpickled array.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import mmap
import os
from pathlib import Path
import pickle

from .host_parallel import threads


def dump_payload(payload, path: Path) -> dict:
    buffers = []
    encoded = pickle.dumps(payload, protocol=5, buffer_callback=buffers.append)
    spans, work = [], []
    total = 0
    for buffer in buffers:
        view = buffer.raw()
        total = (total + 63) // 64 * 64
        spans.append((total, len(view)))
        for start in range(0, len(view), 16 * 1024 * 1024):
            work.append((total + start, view[start:start + 16 * 1024 * 1024]))
        total += len(view)
    workers = min(4, threads(), max(1, len(work)))
    positioned_write = getattr(os, "pwrite", None)
    if positioned_write is None:
        workers = 1
    with path.with_suffix(".buffers").open("w+b", buffering=0) as stream:
        stream.truncate(total)

        def write(item):
            offset, view = item
            while view:
                if positioned_write is None:
                    stream.seek(offset)
                    count = stream.write(view)
                else:
                    count = positioned_write(stream.fileno(), view, offset)
                if count <= 0:
                    raise OSError("history spool write made no progress")
                offset += count
                view = view[count:]

        if workers == 1:
            for item in work:
                write(item)
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hex-history-spool") as pool:
                for _ in pool.map(write, work):
                    pass
    with path.open("wb") as stream:
        pickle.dump((encoded, spans), stream, protocol=5)
    return {"mode": "mapped-protocol5", "buffer_bytes": total,
            "buffers": len(buffers), "metadata_bytes": path.stat().st_size,
            "write_threads": workers}


def load_payload(path: Path):
    with path.open("rb") as stream:
        encoded, spans = pickle.load(stream)
    if not any(length for _, length in spans):
        return pickle.loads(encoded, buffers=[bytearray() for _ in spans])
    with path.with_suffix(".buffers").open("rb") as stream:
        mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY)
    # NumPy's reconstructed arrays retain their buffer views and the mapping.
    # It is released when those arrays die, including at writer-child exit.
    return pickle.loads(encoded, buffers=(memoryview(mapping)[offset:offset + length]
                                         for offset, length in spans))


# ---------------------------------------------------------------------------------------------------- frame maps
#: Frame-map folders carry their owner's PID, so a later run can tell a dead run's leftovers from a live one's.
FRAME_PREFIX = ".hex-frame-p"
_SWEPT_FRAME_ROOTS: set = set()


class NoRoom(OSError):
    """The frame map's file system has no room for the next field (tmpfs full)."""


def _map_file(path: Path, nbytes: int, *, create: bool) -> mmap.mmap | None:
    """A shared writable (``create``) or private copy-on-write map of ``path`` that keeps no file descriptor.

    THE BREAKAGE THIS PREVENTS (3828bf241, 24 km globe on 8 cards, 26 Nov 2026): ``mmap.mmap`` keeps a duplicate
    descriptor per map, and a frame of 60 fields with several frames in flight passed the soft limit of 1024
    ("Too many open files"). ``trackfd=False`` (Python 3.13+) drops it; older interpreters keep the descriptor.
    """
    if nbytes == 0:
        return None
    flags = (os.O_RDWR | os.O_CREAT | os.O_EXCL) if create else os.O_RDONLY
    fd = os.open(path, flags, 0o600)
    try:
        if create:
            # Reserve the pages now: a full tmpfs fails HERE with ENOSPC, never later as SIGBUS on a store into
            # a sparse page halfway through assembly.
            if hasattr(os, "posix_fallocate"):
                try:
                    os.posix_fallocate(fd, 0, nbytes)
                except OSError as error:
                    if error.errno in (28, 122):   # ENOSPC, EDQUOT
                        raise NoRoom(error.errno, f"no room for {nbytes} bytes in {path.parent}") from error
                    if error.errno not in (95,):    # EOPNOTSUPP: fall back to a plain size
                        raise
                    os.ftruncate(fd, nbytes)
            else:
                os.ftruncate(fd, nbytes)
        access = mmap.ACCESS_WRITE if create else mmap.ACCESS_COPY
        try:
            return mmap.mmap(fd, nbytes, access=access, trackfd=False)
        except TypeError:   # Python before 3.13: no trackfd
            return mmap.mmap(fd, nbytes, access=access)
    finally:
        os.close(fd)


class FrameMap:
    """One history frame's assembled arrays, allocated straight in a file-backed shared map (tmpfs by default).

    ``array(name, shape, dtype)`` returns a writable C-ordered ndarray backed by ``<folder>/<name>.raw``. The
    assembly writes each field into it once; the writer process maps the same file privately (``open_fields``)
    and reads it in place, so the frame is never copied to a spool and never pickled.

    * No file descriptor is kept per field (``_map_file``).
    * The folder is named ``.hex-frame-p<PID>-<step>-<id>``; ``sweep_dead_frames`` removes the folders of runs
      whose process is gone (tmpfs pages are RAM).
    * ``room`` is called with the bytes a field needs when the file system has no room for it; it must wait
      (and say so) until there is room, then return, or raise. Without it a full file system raises ``NoRoom``:
      nothing falls back to anonymous memory without saying so.
    """

    def __init__(self, root: Path, step: int, *, room=None) -> None:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        sweep_dead_frames(root)
        import uuid
        self.folder = root / f"{FRAME_PREFIX}{os.getpid()}-{int(step)}-{uuid.uuid4().hex[:8]}"
        self.folder.mkdir(mode=0o700)
        self.step = int(step)
        self._room = room
        self._fields: dict[str, tuple[str, tuple, str]] = {}
        self._arrays: dict[str, object] = {}
        self.bytes = 0
        self.released = False

    def array(self, name: str, shape, dtype):
        import numpy as np
        if self.released:
            raise RuntimeError(f"frame map {self.folder.name} is released")
        if name in self._fields:
            raise ValueError(f"frame map already holds {name!r}")
        if "/" in name or name.startswith("."):
            raise ValueError(f"field name {name!r} cannot name a frame-map file")
        dtype = np.dtype(dtype)
        shape = tuple(int(n) for n in (shape if isinstance(shape, (tuple, list)) else (shape,)))
        nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        path = self.folder / f"{name}.raw"
        while True:
            try:
                mapping = _map_file(path, nbytes, create=True)
                break
            except NoRoom:
                path.unlink(missing_ok=True)
                if self._room is None:
                    raise
                self._room(nbytes)
        if mapping is None:
            path.touch()
            array = np.empty(shape, dtype=dtype)
        else:
            array = np.ndarray(shape, dtype=dtype, buffer=mapping, order="C")
        self._fields[name] = (str(path), shape, dtype.str)
        self._arrays[name] = array
        self.bytes += nbytes
        return array

    def holds(self, name: str, value) -> bool:
        """Whether ``value`` is this map's own array for ``name`` (assembled in place), or the same words viewed
        through another ndarray object of the same shape and type."""
        held = self._arrays.get(name)
        if held is None:
            return False
        if held is value:
            return True
        import numpy as np
        return (isinstance(value, np.ndarray) and value.shape == held.shape and value.dtype == held.dtype
                and value.flags.c_contiguous
                and value.__array_interface__["data"][0] == held.__array_interface__["data"][0])

    def adopt(self, name: str, value):
        """``value`` copied into the map (a field assembled elsewhere, or replaced by the f000 overlay)."""
        import numpy as np
        source = np.asarray(value)
        held = self._arrays.get(name)
        if held is not None:
            # A field assembled into the map and then replaced (the f000 overlay puts sealed init words in place
            # of the placeholders): the new words go into the same file.
            if held.shape != source.shape or held.dtype != source.dtype:
                raise ValueError(f"frame map {name!r} is {held.dtype}{held.shape}; the replacement is "
                                 f"{source.dtype}{source.shape}")
            np.copyto(held, source, casting="no")
            return held
        target = self.array(name, source.shape, source.dtype)
        np.copyto(target, source, casting="no")
        return target

    def paths(self) -> dict[str, tuple[str, tuple, str]]:
        """``{name: (file, shape, dtype.str)}`` of every field, for the writer process."""
        return dict(self._fields)

    def close(self) -> None:
        """Drop this process's maps (the files stay for the writer until ``release``)."""
        self._arrays.clear()

    def release(self) -> None:
        """Remove the files: the tmpfs pages go back once no process maps them."""
        self.close()
        self.released = True
        import shutil
        shutil.rmtree(self.folder, ignore_errors=True)


def open_fields(fields: dict) -> dict:
    """The writer side of a frame map: each field mapped privately (copy-on-write), no descriptor kept."""
    import numpy as np
    out = {}
    for name, (path, shape, dtype) in fields.items():
        dtype = np.dtype(dtype)
        nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        mapping = _map_file(Path(path), nbytes, create=False)
        out[name] = (np.empty(tuple(shape), dtype=dtype) if mapping is None
                     else np.ndarray(tuple(shape), dtype=dtype, buffer=mapping, order="C"))
    return out


def sweep_dead_frames(root: Path) -> None:
    """Remove frame-map folders whose owning process is gone (once per process and root).

    THE BREAKAGE THIS PREVENTS (as ``restart_v842._sweep_dead_handoffs``, 2026-11-06): a run killed mid-frame leaves
    its frame map on the tmpfs, 37.8 GB a 15 km L127 frame, and tmpfs pages are RAM. Only folders named with a PID
    by this writer, owned by this user, whose process no longer exists, are removed.
    """
    key = str(root)
    if key in _SWEPT_FRAME_ROOTS:
        return
    _SWEPT_FRAME_ROOTS.add(key)
    try:
        entries = list(Path(root).glob(FRAME_PREFIX + "*-*"))
    except OSError:
        return
    import shutil
    uid = os.getuid() if hasattr(os, "getuid") else None
    for entry in entries:
        pid_text = entry.name[len(FRAME_PREFIX):].split("-", 1)[0]
        if not pid_text.isdigit() or int(pid_text) == os.getpid():
            continue
        try:
            if uid is not None and entry.stat().st_uid != uid:
                continue
            os.kill(int(pid_text), 0)
            continue                      # the owner is alive
        except ProcessLookupError:
            shutil.rmtree(entry, ignore_errors=True)
        except (PermissionError, OSError):
            continue

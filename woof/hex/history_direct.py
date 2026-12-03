"""How a history file's bytes reach the disk: through our HDF5 file driver with ``O_DIRECT`` by default.

THE COST THIS REMOVES (hex history speed, second pass, 27 Nov 2026). After the first pass the 15 km L127 frame
(13.5 GB file) spent most of its 88 s on the RTX 5090 host in HDF5's buffered ``pwrite``: the user's memory
cgroup was near its limit, so every page-cache page of the history file was reclaimed from somewhere first, and the
dirty pages then waited on writeback. The same 13.5 GB on that host's data NVMe, one writer each, the same hour (the
second pass's probe rows): buffered ``pwrite`` plus one ``fdatasync`` 44 to 75 s; buffered with ``sync_file_range``
behind the writer 38 to 40 s; ``O_DIRECT`` from aligned buffers, 8 writes of 16 MiB in flight, 21 to 36 s.

The routes (``WOOF_HEX_HISTORY_DIRECT``):

``direct`` (default)
    The writer processes start with ``HDF5_DRIVER=gpuwm_direct`` and the driver of ``rust/history-deflate``
    (``src/vfd.rs``) on ``HDF5_PLUGIN_PATH``. It keeps every rule of HDF5's ``sec2`` driver that decides a byte or an
    address, so the file is HDF5's own file (the real 15 km frame: SHA-256 ``5565713c...``, the candidate's). Large
    writes (compressed chunks) go to the disk with ``O_DIRECT`` from reused aligned buffers on 8 threads; small
    writes and the unaligned ends of large ones are held as whole pages in memory (at most 128 MiB) and written
    with ``O_DIRECT`` at close. No write of the file goes through the page cache, so nothing is reclaimed for it
    while the frame is written, no page of it is dirty, and no buffered write waits for the inode's lock behind the
    direct writes. The whole-file SHA-256 after the mark reads the file back and drops each block's pages from the
    page cache behind it (``woof.hex.file_digest.dropping_pages``), so the writer leaves none of the file there
    either. A probe in a fresh process writes and reads one small file through the driver before the first frame;
    if it cannot, the frame is written on ``behind`` with one plain line saying why. Each history file itself first
    rewrites its own first page with one ``O_DIRECT`` write (no byte changes): a history disk that refuses it gets
    ``sec2``'s buffered writes for that file, counted and said in one line. Memory: one pool of at most 1 GiB of
    aligned buffers, counted at their allocated size (``WOOF_HEX_HISTORY_DIRECT_QUEUE_MIB``), plus 128 MiB of held
    pages (``WOOF_HEX_HISTORY_DIRECT_SMALL_MIB``) and one small write; ``direct_memory_bytes`` is that bound. A
    write whose buffer the memory is not there for goes through the page cache as sec2 writes it, counted and said
    in one line; the frame is the same bytes and the writer process stays up.

``behind``
    HDF5 writes the file through the page cache with ``sec2``, into the same temporary file. A thread of the writer
    process follows the file as it grows: every ``window`` bytes (64 MiB, ``WOOF_HEX_HISTORY_BEHIND_MIB``) it starts
    that range's writeback (``SYNC_FILE_RANGE_WRITE``), and once a range two windows behind is on the disk it drops it
    from the page cache (``POSIX_FADV_DONTNEED``, which never drops a dirty page). Every byte is HDF5's own write.
    The MPAS route's stream bridge, which does not write through HDF5's file driver, uses this route.

``image`` (opt-in, experimental)
    HDF5 writes the file into a memory image (a file in ``WOOF_HEX_HISTORY_IMAGE_DIR``, default ``/dev/shm``), and
    this module copies the image's bytes to the temporary file on the disk with ``O_DIRECT`` (8 writes of 16 MiB in
    flight from page-aligned buffers), starting on each range as soon as the image has grown past it. Each copied
    MiB's SHA-256 is kept; when HDF5 has closed the image, every copied MiB is hashed again and copied again if it
    changed (HDF5 rewrites its superblock and object headers at close), the rest is copied, the file is cut to the
    image's length and ``fdatasync`` ends the copy. Cost: the whole file in memory while it is written (13.5 GB at
    15 km L127), on top of the frame map. A frame whose image finds no room is written again on the ``behind``
    route, with one plain line.

``off``
    The writer of 6ef265d6c: buffered, with ``fdatasync`` of the whole file every 1 GiB (``_RollingFlush``).

Nothing here chooses a byte of the file: HDF5 (or the stream bridge on the MPAS route) does.
"""
from __future__ import annotations

import concurrent.futures
import ctypes
import hashlib
import mmap
import os
from pathlib import Path
import sys
import threading
import time
import uuid
from typing import Any

DIRECT_ENVIRONMENT = "WOOF_HEX_HISTORY_DIRECT"
ROUTES = ("direct", "behind", "image", "off")
DEFAULT_ROUTE = "direct"
#: The HDF5 file driver of rust/history-deflate (src/vfd.rs), loaded by HDF5 as a plugin in the writer processes.
VFD_NAME = "gpuwm_direct"
VFD_FILE = "libgpuwm_hex_vfd.so"
BEHIND_ENVIRONMENT = "WOOF_HEX_HISTORY_BEHIND_MIB"
IMAGE_DIR_ENVIRONMENT = "WOOF_HEX_HISTORY_IMAGE_DIR"
IMAGE_PREFIX = ".hex-history-image-p"
MIB = 1 << 20
GIB = float(1 << 30)

_SYNC_WAIT_BEFORE, _SYNC_WRITE, _SYNC_WAIT_AFTER = 1, 2, 4
_libc: Any = None


def route() -> str:
    """The route this process writes history files by (``direct`` unless ``WOOF_HEX_HISTORY_DIRECT`` says)."""
    text = os.environ.get(DIRECT_ENVIRONMENT, DEFAULT_ROUTE).strip().lower()
    if text not in ROUTES:
        raise ValueError(f"{DIRECT_ENVIRONMENT} must be one of {', '.join(ROUTES)}, not {text!r}; prevents a history "
                         f"file written by a route its receipt does not name")
    return text


def _sync_file_range():
    """libc ``sync_file_range`` (Linux), or None."""
    global _libc
    if _libc is None:
        _libc = False
        if sys.platform.startswith("linux"):
            try:
                lib = ctypes.CDLL(None, use_errno=True)
                function = lib.sync_file_range
                function.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint]
                function.restype = ctypes.c_int
                _libc = function
            except (OSError, AttributeError):
                _libc = False
    return _libc or None


def behind_available() -> bool:
    return _sync_file_range() is not None and hasattr(os, "posix_fadvise")


def _window_bytes() -> int:
    text = os.environ.get(BEHIND_ENVIRONMENT, "64")
    try:
        mib = int(text)
    except ValueError:
        raise ValueError(f"{BEHIND_ENVIRONMENT} must be a whole number of MiB, not {text!r}") from None
    if mib < 1:
        raise ValueError(f"{BEHIND_ENVIRONMENT} must be at least 1 MiB, not {mib}")
    return mib * MIB


class WriteBehind:
    """Start the writeback of a growing file's pages behind its writer, and drop them from the page cache once on disk.

    ``path`` need not exist yet (HDF5 creates it); the thread opens it read-only when it appears. ``stop()`` starts
    the writeback of the rest and returns; the caller's ``fsync`` is the barrier."""

    def __init__(self, path: Path, window: int | None = None, poll: float = 0.05) -> None:
        self.path = Path(path)
        self.window = int(window or _window_bytes())
        self.poll = float(poll)
        self.started = 0          # every byte below this has had its writeback started
        self.dropped = 0          # every byte below this was on the disk and dropped from the page cache
        self.calls = 0
        self.seconds = 0.0
        self.errors: list[str] = []
        self._fd: int | None = None
        self._ino: int | None = None
        self._function = _sync_file_range()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="hex-history-behind", daemon=True)
        self._thread.start()

    def _open(self) -> bool:
        if self._fd is not None:
            return True
        try:
            self._fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        except OSError:
            return False
        self._ino = os.fstat(self._fd).st_ino
        return True

    def _range(self, offset: int, length: int, flags: int) -> None:
        if self._function(self._fd, offset, length, flags) != 0:
            code = ctypes.get_errno()
            if len(self.errors) < 4:
                self.errors.append(f"sync_file_range({offset}, {length}): {os.strerror(code)}")
        self.calls += 1

    def _advance(self, size: int, final: bool) -> None:
        began = time.perf_counter()
        while size - self.started >= self.window or (final and size > self.started):
            length = min(self.window, size - self.started)
            self._range(self.started, length, _SYNC_WRITE)
            self.started += length
            # Two windows behind: wait for that range to reach the disk, then give its clean pages back.
            while not final and self.started - self.dropped > 2 * self.window:
                self._range(self.dropped, self.window, _SYNC_WAIT_BEFORE | _SYNC_WRITE | _SYNC_WAIT_AFTER)
                try:
                    os.posix_fadvise(self._fd, self.dropped, self.window, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
                self.dropped += self.window
        self.seconds += time.perf_counter() - began

    def _run(self) -> None:
        while not self._stop.wait(self.poll):
            if not self._open():
                continue
            try:
                self._advance(os.fstat(self._fd).st_size, final=False)
            except OSError as error:
                if len(self.errors) < 4:
                    self.errors.append(f"{type(error).__name__}: {error}")

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join()
        if self._open():
            try:
                # A file replaced under the same name (a writer that renames into place) is followed no further.
                if os.stat(self.path).st_ino == self._ino:
                    self._advance(os.fstat(self._fd).st_size, final=True)
            except OSError as error:
                self.errors.append(f"{type(error).__name__}: {error}")
            finally:
                os.close(self._fd)
                self._fd = None
        return {"route": "behind", "window_mib": self.window // MIB, "started_bytes": self.started,
                "dropped_bytes": self.dropped, "calls": self.calls, "seconds": round(self.seconds, 3),
                "errors": list(self.errors)}


# --------------------------------------------------------------------------------------------------- the image route
class ImageNoRoom(OSError):
    """The memory image ran out of room part way; nothing was published. The frame can be written again."""


#: The last image's bytes in this process (the next frame of a run is about the same size).
_last_image_bytes = 0


def image_dir() -> Path:
    return Path(os.environ.get(IMAGE_DIR_ENVIRONMENT, "/dev/shm"))


def _free_bytes(folder: Path) -> int | None:
    try:
        stat = os.statvfs(folder)
    except (OSError, AttributeError):
        return None
    return int(stat.f_bavail * stat.f_frsize)


def image_refusal(destination: Path) -> str | None:
    """Why this frame cannot be written from a memory image (one plain line), or None."""
    folder = image_dir()
    if not sys.platform.startswith("linux") or not hasattr(os, "O_DIRECT"):
        return "the memory image needs Linux O_DIRECT"
    if not folder.is_dir():
        return f"the image folder {folder} does not exist ({IMAGE_DIR_ENVIRONMENT})"
    try:
        if os.stat(folder).st_dev == os.stat(Path(destination).parent).st_dev:
            return f"the history folder is on the image folder's own file system ({folder})"
    except OSError as error:
        return f"cannot read the image folder {folder}: {error}"
    free = _free_bytes(folder)
    needs = int(_last_image_bytes * 1.25) + (1 << 30)
    if free is not None and free < needs:
        return (f"{folder} has {free / GIB:.2f} GiB free and the image needs about {needs / GIB:.2f} GiB "
                f"(the last frame was {_last_image_bytes / GIB:.2f} GiB)")
    return None


def image_path(destination: Path) -> Path:
    return image_dir() / f"{IMAGE_PREFIX}{os.getpid()}-{uuid.uuid4().hex[:12]}-{Path(destination).name}"


def sweep_images(folder: Path | None = None, pid: int | None = None) -> list[str]:
    """Remove memory images left by a writer that is gone (``pid``: that writer's, whether or not it is gone).

    THE BREAKAGE THIS PREVENTS: a writer killed mid-frame leaves its image in tmpfs, up to 13.5 GB at 15 km L127, and
    tmpfs pages are RAM. Only files named by this module, owned by this user, whose process no longer exists (or is
    the one named), are removed."""
    folder = Path(folder or image_dir())
    removed: list[str] = []
    try:
        entries = list(folder.glob(IMAGE_PREFIX + "*-*"))
    except OSError:
        return removed
    uid = os.getuid() if hasattr(os, "getuid") else None
    for entry in entries:
        text = entry.name[len(IMAGE_PREFIX):].split("-", 1)[0]
        if not text.isdigit():
            continue
        owner = int(text)
        try:
            if uid is not None and entry.stat().st_uid != uid:
                continue
            if pid is not None:
                if owner != pid:
                    continue
            else:
                if owner == os.getpid():
                    continue
                try:
                    os.kill(owner, 0)
                    continue        # the owner is alive
                except ProcessLookupError:
                    pass
            entry.unlink()
            removed.append(entry.name)
        except (PermissionError, OSError):
            continue
    return removed


class ImageCopy:
    """Copy a memory image that is still being written to ``destination`` with O_DIRECT; ``finish()`` makes it exact.

    The destination is created here (it must not exist). The image is opened read-only once it appears."""

    BLOCK = 16 * MIB
    SUB = MIB
    LAG = 32 * MIB
    ALIGN = 4096

    def __init__(self, image: Path, destination: Path, threads: int = 8, poll: float = 0.05) -> None:
        self.image, self.destination = Path(image), Path(destination)
        self.threads = int(threads)
        self.poll = float(poll)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_DIRECT | getattr(os, "O_CLOEXEC", 0)
        # 0666 less the umask, as sec2 creates the file (check 2, 27 Nov 2026: 0600 published unreadable frames).
        self.fd = os.open(self.destination, flags, 0o666)
        self._src: int | None = None
        self._ino: int | None = None
        self.copied = 0                       # every byte below this was copied once (a whole number of BLOCKs)
        self.digests: dict[int, bytes] = {}   # SUB index -> SHA-256 of the bytes written to the disk there
        self.error: BaseException | None = None
        self.stats = {"route": "image", "image": str(self.image), "copied_while_writing_bytes": 0,
                      "recopied_bytes": 0, "tail_bytes": 0}
        self._local = threading.local()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.threads,
                                                           thread_name_prefix="hex-history-image")
        self._futures: list[concurrent.futures.Future] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._follow, name="hex-history-image-follow", daemon=True)
        self._thread.start()

    # -- copying -----------------------------------------------------------------------------------------------------
    def _buffer(self) -> memoryview:
        held = getattr(self._local, "view", None)
        if held is None:
            self._local.map = mmap.mmap(-1, self.BLOCK)          # page aligned, as O_DIRECT needs
            held = self._local.view = memoryview(self._local.map)
        return held

    def _read(self, view: memoryview, offset: int, length: int) -> int:
        got = 0
        while got < length:
            n = os.preadv(self._src, [view[got:length]], offset + got)
            if n <= 0:
                break
            got += n
        return got

    def _write(self, view: memoryview, offset: int, length: int) -> None:
        padded = -(-length // self.ALIGN) * self.ALIGN
        if padded > length:
            view[length:padded] = bytes(padded - length)
        done = 0
        while done < padded:
            done += os.pwrite(self.fd, view[done:padded], offset + done)

    def _copy(self, offset: int, length: int) -> int:
        """Copy ``length`` image bytes at ``offset`` (SUB aligned) to the disk; keep each SUB's digest."""
        view = self._buffer()
        got = self._read(view, offset, length)
        if got < length:
            view[got:length] = bytes(length - got)    # the image shrank under us: finish() recopies it
        digests = {}
        for start in range(0, length, self.SUB):
            digests[(offset + start) // self.SUB] = hashlib.sha256(view[start:min(length, start + self.SUB)]).digest()
        self._write(view, offset, length)
        with self._lock:
            self.digests.update(digests)
        return length

    def _changed(self, first: int, count: int) -> list[int]:
        """The SUB indexes in [first, first + count) whose image bytes differ from what was copied."""
        view = self._buffer()
        got = self._read(view, first * self.SUB, count * self.SUB)
        changed = []
        for k in range(count):
            start = k * self.SUB
            if start >= got or hashlib.sha256(view[start:min(got, start + self.SUB)]).digest() != self.digests.get(first + k):
                changed.append(first + k)
        return changed

    def _follow(self) -> None:
        while not self._stop.wait(self.poll):
            if self.error is not None:
                return
            if self._src is None:
                try:
                    self._src = os.open(self.image, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
                    self._ino = os.fstat(self._src).st_ino
                except OSError:
                    continue
            try:
                size = os.fstat(self._src).st_size
            except OSError:
                continue
            while self.copied + self.BLOCK <= size - self.LAG and self.error is None:
                # A bounded queue: at most two blocks per thread wait; a finished copy's error stops the follower.
                waiting = []
                for future in self._futures:
                    if not future.done():
                        waiting.append(future)
                    elif future.exception() is not None and self.error is None:
                        self.error = future.exception()
                self._futures = waiting
                if len(self._futures) >= 2 * self.threads or self.error is not None:
                    break
                self._futures.append(self._pool.submit(self._copy, self.copied, self.BLOCK))
                self.copied += self.BLOCK
                self.stats["copied_while_writing_bytes"] += self.BLOCK

    def _drain(self) -> None:
        for future in self._futures:
            error = future.exception()
            if error is not None and self.error is None:
                self.error = error
        self._futures = []
        if self.error is not None:
            raise self.error

    # -- the end -----------------------------------------------------------------------------------------------------
    def finish(self) -> dict[str, Any]:
        """The image is closed: make the disk file its exact bytes and length, then ``fdatasync``."""
        global _last_image_bytes
        began = time.perf_counter()
        self._stop.set()
        self._thread.join()
        self._drain()
        if self._src is not None and os.stat(self.image).st_ino != self._ino:
            # The writer replaced the image under its name: what was copied is of another file. Copy it all again.
            os.close(self._src)
            self._src = None
            self.copied = 0
            self.digests.clear()
        if self._src is None:
            self._src = os.open(self.image, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        size = os.fstat(self._src).st_size
        checked_end = min(self.copied, size) // self.SUB * self.SUB
        per_task = self.BLOCK // self.SUB
        mark = time.perf_counter()
        tasks = [self._pool.submit(self._changed, first, min(per_task, checked_end // self.SUB - first))
                 for first in range(0, checked_end // self.SUB, per_task)]
        changed = sorted(index for task in tasks for index in task.result())
        self.stats["check_seconds"] = round(time.perf_counter() - mark, 3)
        mark = time.perf_counter()
        work = [self._pool.submit(self._copy, index * self.SUB, min(self.SUB, size - index * self.SUB))
                for index in changed]
        self.stats["recopied_bytes"] = self.SUB * len(changed)
        self.stats["recopied_subblocks"] = len(changed)
        offset = checked_end
        while offset < size:
            length = min(self.BLOCK, size - offset)
            work.append(self._pool.submit(self._copy, offset, length))
            offset += length
        self.stats["tail_bytes"] = size - checked_end
        for task in work:
            task.result()
        self.stats["final_copy_seconds"] = round(time.perf_counter() - mark, 3)
        mark = time.perf_counter()
        os.ftruncate(self.fd, size)
        os.fdatasync(self.fd)
        self.stats["fdatasync_seconds"] = round(time.perf_counter() - mark, 3)
        self.stats["bytes"] = size
        self.stats["finish_seconds"] = round(time.perf_counter() - began, 3)
        _last_image_bytes = size
        self.close()
        return dict(self.stats)

    def close(self) -> None:
        """Stop and let everything go: threads, descriptors, the image (the destination is the caller's)."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        self._pool.shutdown(wait=True, cancel_futures=True)
        for fd in (self._src, self.fd):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._src = None
        self.fd = None  # type: ignore[assignment]
        try:
            self.image.unlink()
        except FileNotFoundError:
            pass
        self._local = threading.local()


def image_out_of_room(error: BaseException) -> bool:
    """Whether a failed write into the image failed because the image folder is full (HDF5 hides the errno)."""
    import errno as errnos
    seen, chain = set(), error
    while chain is not None and id(chain) not in seen:
        seen.add(id(chain))
        if isinstance(chain, OSError) and chain.errno in (errnos.ENOSPC, errnos.EDQUOT):
            return True
        chain = chain.__cause__ or chain.__context__
    # Below one large chunk's room: the folder is full (a 15 km L127 chunk is about 19 MB compressed).
    free = _free_bytes(image_dir())
    return free is not None and free < 256 * MIB


def _print(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


_say = _print


def set_say(function) -> None:
    """Where this process's plain lines go (the writer process sends them to the forecast's log)."""
    global _say
    _say = function or _print


def say(line: str) -> None:
    try:
        _say(line)
    except Exception:  # noqa: BLE001 - a line never fails a frame
        _print(line)


# --------------------------------------------------------------------------------------------- the direct route
def vfd_library() -> Path | None:
    """The library holding the ``gpuwm_direct`` driver (the history encoder's own, rust/history-deflate)."""
    from woof.hex import history_deflate
    path = history_deflate.library_path()
    return Path(path).resolve() if path is not None else None


def vfd_refusal() -> str | None:
    """Why this build cannot write history through ``gpuwm_direct`` (one plain line), or None."""
    if not sys.platform.startswith("linux") or not hasattr(os, "O_DIRECT"):
        return "the gpuwm_direct driver needs Linux O_DIRECT"
    library = vfd_library()
    if library is None or not library.is_file():
        return "the history encoder library is not found (WOOF_HEX_HISTORY_DEFLATE_LIB)"
    try:
        handle = ctypes.CDLL(str(library))
    except OSError as error:
        return f"the history encoder library does not load ({error})"
    if not hasattr(handle, "H5PLget_plugin_info") or not hasattr(handle, "hex_vfd_stats"):
        return f"{library.name} predates the gpuwm_direct driver (rebuild rust/history-deflate)"
    return None


def _private_folder(folder: Path) -> str | None:
    """Why ``folder`` is not a folder only this user can write (one plain phrase), or None."""
    import stat as stats
    try:
        st = os.lstat(folder)
    except OSError as error:
        return f"cannot be read ({error})"
    if not stats.S_ISDIR(st.st_mode):
        return "is not a folder"
    uid = os.getuid() if hasattr(os, "getuid") else None
    if uid is not None and st.st_uid != uid:
        return f"belongs to uid {st.st_uid}"
    if st.st_mode & 0o077:
        return f"has mode {stats.S_IMODE(st.st_mode):04o}"
    return None


_fresh_folders: list[Path] = []
#: The fresh folder made for each library in this process (the probe and the writer share it; said once).
_fresh_by_library: dict[str, Path] = {}


def _remove_fresh_folders() -> None:
    import shutil
    for folder in _fresh_folders:
        shutil.rmtree(folder, ignore_errors=True)


def plugin_folder(library: Path) -> Path:
    """A folder holding only the driver (HDF5 opens every library in its plugin path), writable by this user alone.

    THE BREAKAGE THIS PREVENTS (check 2, 27 Nov 2026): the folder in the shared temporary folder was used as found;
    one made beforehand by another user, or left world-writable, would let anyone swap the library HDF5 loads into
    the writer. A folder that is not a real folder owned by this user with no group or other permission is not used:
    a fresh one (``mkdtemp``, removed at exit) is, and one plain line says why."""
    import atexit
    import tempfile
    uid = os.getuid() if hasattr(os, "getuid") else 0
    tag = hashlib.sha256(str(library).encode()).hexdigest()[:12]
    folder = Path(tempfile.gettempdir()) / f"gpuwm-hex-vfd-{uid}-{tag}"
    try:
        folder.mkdir(mode=0o700)
    except FileExistsError:
        pass
    why = _private_folder(folder)
    if why is not None:
        fresh = _fresh_by_library.get(str(library))
        if fresh is None or _private_folder(fresh) is not None:
            fresh = Path(tempfile.mkdtemp(prefix=f"gpuwm-hex-vfd-{uid}-{tag}-"))
            if not _fresh_folders:
                atexit.register(_remove_fresh_folders)
            _fresh_folders.append(fresh)
            _fresh_by_library[str(library)] = fresh
            say(f"history writer: the driver's plugin folder {folder} {why}, so it is not used; the driver is loaded "
                f"from {fresh}")
        folder = fresh
    link = folder / VFD_FILE
    try:
        current = os.readlink(link)
    except OSError:
        current = None
    if current != str(library):
        staged = folder / f".{VFD_FILE}.{uuid.uuid4().hex[:8]}"
        os.symlink(library, staged)
        os.replace(staged, link)
    return folder


def driver_environment(environment) -> dict:
    """``environment`` with HDF5 told to write through ``gpuwm_direct``."""
    env = dict(environment)
    folder = plugin_folder(vfd_library())
    env["HDF5_DRIVER"] = VFD_NAME
    env.pop("HDF5_DRIVER_CONFIG", None)
    before = environment.get("HDF5_PLUGIN_PATH")
    env["HDF5_PLUGIN_PATH"] = str(folder) + (os.pathsep + before if before else "")
    return env


_PROBE = r"""
import ctypes, os, sys, tempfile
import numpy as np
from netCDF4 import Dataset
folder = tempfile.mkdtemp(prefix="gpuwm-hex-vfd-probe-")
path = os.path.join(folder, "probe.nc")
try:
    with Dataset(path, "w", format="NETCDF4_CLASSIC") as data:
        data.createDimension("n", 4096)
        variable = data.createVariable("v", "f4", ("n",), zlib=True, complevel=1)
        variable[:] = np.arange(4096, dtype=np.float32)
    with Dataset(path) as data:
        assert float(data.variables["v"][4095]) == 4095.0
    counts = (ctypes.c_uint64 * 10)()
    ctypes.CDLL(sys.argv[1]).hex_vfd_stats(counts)
    print("opens", counts[0])
finally:
    for name in os.listdir(folder):
        os.unlink(os.path.join(folder, name))
    os.rmdir(folder)
"""
_probed: dict[str, str | None] = {}


def _probe(environment) -> str | None:
    """Write and read one small file through ``gpuwm_direct`` in a fresh process (HDF5 picks its driver at start)."""
    refused = vfd_refusal()
    if refused is not None:
        return refused
    library = str(vfd_library())
    if library in _probed:
        return _probed[library]
    import subprocess
    try:
        done = subprocess.run([sys.executable, "-c", _PROBE, library], env=driver_environment(environment),
                              capture_output=True, text=True, timeout=120)
        words = done.stdout.split()
        if done.returncode != 0 or len(words) < 2 or int(words[1]) < 2:
            tail = (done.stderr.strip().splitlines() or ["no output"])[-1]
            refused = f"HDF5 did not write through it (rc {done.returncode}: {tail})"
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        refused = f"its probe did not run ({type(error).__name__}: {error})"
    _probed[library] = refused
    return refused


def writer_environment(environment) -> dict:
    """The environment a history writer process starts with.

    On the ``direct`` route HDF5 there writes through ``gpuwm_direct``, once a probe in a fresh process wrote and read
    a file with it (cached per library). If it cannot, the writer goes by the ``behind`` route and one plain line says
    why. Other routes: ``environment`` unchanged."""
    if route() != "direct":
        return dict(environment)
    refused = _probe(environment)
    if refused is None:
        return driver_environment(environment)
    say(f"history writer: the gpuwm_direct driver is not used: {refused}; file bytes go to the disk by the behind "
        f"route")
    env = dict(environment)
    env[DIRECT_ENVIRONMENT] = "behind"
    return env


#: The largest small write the held pages take past their cap before they are written: a write below the direct
#: threshold (1 MiB by default) and its two partial pages.
_SMALL_OVER = 2 * MIB


def direct_memory_bytes() -> int:
    """The most host memory the driver holds in one writer process: its one pool of aligned buffers (queued, being
    written, free for reuse and the one being filled, each counted at its allocated size;
    ``WOOF_HEX_HISTORY_DIRECT_QUEUE_MIB``, default 1024), the held small pages
    (``WOOF_HEX_HISTORY_DIRECT_SMALL_MIB``, default 128) and one small write over them. The writer process writes
    one frame at a time, so a second frame in flight does not add to it. A single chunk larger than the whole pool
    would be let through alone (never at 1 GiB: a 15 km L127 chunk is about 19 MB)."""
    def mib(name: str, default: int) -> int:
        try:
            return max(1, int(os.environ.get(name, default)))
        except ValueError:
            return default
    return (mib("WOOF_HEX_HISTORY_DIRECT_QUEUE_MIB", 1024) + mib("WOOF_HEX_HISTORY_DIRECT_SMALL_MIB", 128)) * MIB \
        + _SMALL_OVER


def engaged() -> bool:
    """Whether this process's HDF5 writes through ``gpuwm_direct`` (set before HDF5 started here)."""
    return os.environ.get("HDF5_DRIVER") == VFD_NAME


_STAT_NAMES = ("opens", "direct_opens", "direct_bytes", "direct_writes", "buffered_bytes", "buffered_writes",
               "wait_ns", "disk_ns", "errors", "last_errno")


_TIME_NAMES = ("copy_ns", "extend_ns", "small_ns", "buffer_allocs", "small_page_loads", "small_pages_written",
               "small_flush_ns", "reads", "read_bytes", "read_ns", "write_call_ns", "truncate_ns")


#: hex_vfd_more: counts and the last refusal's errno; ``pool_peak_bytes`` is a high-water mark, not a count.
_MORE_NAMES = ("refused_opens", "refused_errno", "pool_peak_bytes", "nomem", "nomem_buffered_writes")
_NOT_COUNTS = ("last_errno", "refused_errno", "pool_peak_bytes")


def vfd_stats() -> dict[str, int] | None:
    library = vfd_library()
    if library is None:
        return None
    try:
        handle = ctypes.CDLL(str(library))
        counts = (ctypes.c_uint64 * 10)()
        handle.hex_vfd_stats(counts)
        times = (ctypes.c_uint64 * len(_TIME_NAMES))()
        if hasattr(handle, "hex_vfd_times"):
            handle.hex_vfd_times(times)
        more = (ctypes.c_uint64 * len(_MORE_NAMES))()
        if hasattr(handle, "hex_vfd_more"):
            handle.hex_vfd_more(more)
    except (OSError, AttributeError):
        return None
    return {**dict(zip(_STAT_NAMES, (int(c) for c in counts))), **dict(zip(_TIME_NAMES, (int(c) for c in times))),
            **dict(zip(_MORE_NAMES, (int(c) for c in more)))}


def vfd_delta(before: dict[str, int] | None) -> dict[str, Any] | None:
    after = vfd_stats()
    if after is None or before is None:
        return None
    delta: dict[str, Any] = {k: after[k] - before[k] for k in _STAT_NAMES + _TIME_NAMES + _MORE_NAMES
                             if k not in _NOT_COUNTS}
    delta["wait_seconds"] = round(delta.pop("wait_ns") / 1e9, 3)
    delta["disk_thread_seconds"] = round(delta.pop("disk_ns") / 1e9, 3)
    for name in ("copy", "extend", "small", "small_flush", "read", "write_call", "truncate"):
        delta[f"{name}_seconds"] = round(delta.pop(f"{name}_ns") / 1e9, 3)
    if delta["errors"]:
        delta["last_errno"] = after["last_errno"]
    if delta["refused_opens"]:
        delta["refused_errno"] = after["refused_errno"]
    delta["pool_peak_bytes"] = after["pool_peak_bytes"]
    return {"route": "direct", **delta}


def refused_line(delta: dict[str, Any] | None) -> str | None:
    """Why this frame's file was written through the page cache although the direct route was asked, or None."""
    if not delta or not delta.get("refused_opens"):
        return None
    code = int(delta.get("refused_errno") or 0)
    return (f"the history folder's disk refused the gpuwm_direct driver's O_DIRECT write ({os.strerror(code)}); this "
            f"frame's bytes went through the page cache as sec2 writes them")


def nomem_line(delta: dict[str, Any] | None) -> str | None:
    """How many of this frame's writes went through the page cache for want of memory for a direct buffer, or None."""
    if not delta or not delta.get("nomem_buffered_writes"):
        return None
    return (f"no memory for {delta['nomem_buffered_writes']} of the gpuwm_direct driver's aligned buffers (ENOMEM); "
            f"those writes went through the page cache as sec2 writes them, the same bytes. Give the writer more "
            f"memory or lower WOOF_HEX_HISTORY_DIRECT_QUEUE_MIB")

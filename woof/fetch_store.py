"""One copy of each fetched object per box, shared by every fetch on it.

A table route's object (one published file, narrowed to the records its
row selects) is the same bytes for every run that asks for it: the same
cycle's GFS lead under sixteen ensemble members, the same HRRR analysis
under every row of a roster, a lagged member's cycle that an earlier run
fetched.  Each fetch folder used to download its own copy.  The concrete
breakage it prevents (a 16-member storm-scale WOOF-ArWen run on one box, 10 Dec
2026, the box's own fetch logs): GFS 00Z
(17 files, 3,544 MB) was downloaded into 18 run folders, 63.79 GB and
21,361 file-seconds through one box's 30 fetch connection slots, and HRRR
06Z 17 and 19 times; members queued for slots behind copies of files that
were already on the box, and one member's GFS came one file at a time
(371.6 s for what took 50.4 s alone).

Here each object lives once in a store keyed by its source, its remote key
and the record selection the route asked for.  The first fetch of an object
on the box downloads it into the store under an exclusive lock on that one
object; every other fetch, in this process or another, waits on the lock
(holding no connection slot), then hard-links the stored copy into its own
folder (a copy where the folder is on another file system).  A fetch folder
therefore holds exactly the bytes it held before, with the same manifest
entry: the stored receipt is the first download's entry.

HRRR's native objects (the ``wrfnat`` atmosphere and the soil records of
``wrfprs``, :func:`woof.fetch.fetch_hrrr`) share the same store, keyed by
cycle, product, forecast hour and the exact record selection.  That route
takes every object's lock before its transfer pool starts (in one order, so
two fetches cannot hold each other's locks), links what is stored, keeps the
locks of what it downloads, and stores and releases each hour as it verifies.
The breakage it prevents (1 km domains prepared on one machine from one
HRRR cycle, 14 Dec 2026): every ``woof go`` prepare downloaded its own
3.5 GiB of the cycle, 302.6 s on its own and 359-1,496 s when prepares
shared the link.

Where the store is: ``WOOF_FETCH_STORE`` (a folder, or ``off``); else the
top of the fetch folder's own file system that this account can write, as
``.gpuwm-fetch-store`` there, so links never cross devices (on a box,
``/work/.gpuwm-fetch-store``).  Entries no fetch folder links to any more
are removed once they are older than ``WOOF_FETCH_STORE_KEEP_HOURS``
(default 24): the store holds no second copy of a live run's files, and it
does not keep data after the runs that used it are gone.  That clearing runs
beside the download (:func:`prune_behind`), never in front of it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import shutil
import sys
import threading
import time

STORE_ENV = "WOOF_FETCH_STORE"
KEEP_ENV = "WOOF_FETCH_STORE_KEEP_HOURS"
DEFAULT_KEEP_HOURS = 24.0
STORE_NAME = ".gpuwm-fetch-store"
SCHEMA = "gpuwm-fetch-store-object-v1"
_OFF = {"", "0", "off", "false", "no", "none"}
#: Entry fields that belong to one fetch folder, not to the object.
_FOLDER_FIELDS = frozenset({"relpath", "role", "lead", "reused", "adopted", "downloaded",
                            "box_store", "companion_cache"})
#: Seconds a fetch waits on another fetch's download of the same object before it says so.
WAIT_NOTICE_AFTER_S = 5.0

#: A store cleared this recently by any process on the machine is not walked again.
PRUNE_EVERY_S = 3600.0
PRUNE_STAMP = ".pruned"

_pruned: set[str] = set()
_pruned_lock = threading.Lock()


def _say(text: str) -> None:
    print(f"woof fetch: {text}", file=sys.stderr, flush=True)


def _nearest_existing(path: Path) -> Path:
    path = Path(os.path.abspath(path))
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def store_root(out) -> Path | None:
    """The box store this fetch folder shares objects through, or None when it is off."""

    raw = os.environ.get(STORE_ENV)
    if raw is not None:
        if raw.strip().lower() in _OFF:
            return None
        return Path(raw).expanduser()
    try:
        anchor = _nearest_existing(Path(out)).resolve()
        device = anchor.stat().st_dev
    except OSError:
        return None
    top = anchor
    for parent in anchor.parents:
        try:
            if parent.stat().st_dev != device or not os.access(parent, os.W_OK | os.X_OK):
                break
        except OSError:
            break
        top = parent
    if os.name == "nt" and top == Path(top.anchor):
        # A drive root is not a place to write a hidden folder on Windows.
        local = os.environ.get("LOCALAPPDATA")
        if not local:
            return None
        candidate = Path(local) / "woof" / "fetch-store"
        try:
            if _nearest_existing(candidate).stat().st_dev != device:
                return None
        except OSError:
            return None
        return candidate
    return top / STORE_NAME


def object_slot(root: Path, *, source: str, key: str, selection) -> Path:
    """``ROOT/<source>/<remote folder>/sel-<digest>/<name>`` for one object and record selection.

    The digest names the selection (the record declaration, an archive
    member and its ordinal), so a fetch that takes other records of the same
    object never shares a file with this one.
    """

    digest = hashlib.sha256(json.dumps({"key": key, "selection": selection}, sort_keys=True,
                                       default=str).encode()).hexdigest()[:16]
    remote = PurePosixPath(str(key))
    folder = remote.parts[-4:-1] if len(remote.parts) >= 2 else ()
    safe = [part for part in folder if part not in ("", ".", "..") and ":" not in part]
    return Path(root, source, *safe, f"sel-{digest}", remote.name)


class Held:
    """One object's exclusive lock, held until :meth:`release` (idempotent).

    For a fetch that takes the locks of several objects before its pool
    starts and lets each go as that object lands in the store, so a second
    fetch of the same objects waits on the lock holding no connection slot
    and links each object the moment it is stored.
    """

    def __init__(self, handle):
        self._handle = handle
        self._guard = threading.Lock()

    def release(self) -> None:
        with self._guard:
            handle, self._handle = self._handle, None
        if handle is not None:
            _unlock(handle)
            handle.close()

    @property
    def held(self) -> bool:
        return self._handle is not None


def hold(path: Path, *, name: str, stopped=None) -> Held:
    """Take the exclusive lock on ``path`` (polling, so a stopped fetch is not held here)."""

    handle = _open_lock(path)
    began = time.monotonic()
    said = False
    try:
        while True:
            if _try_lock(handle):
                if _lock_removed(handle):
                    # The clearing took this unused lock away between the open and the lock: a newcomer would lock
                    # another file, so take the one that is there now.
                    handle.close()
                    handle = _open_lock(path)
                    continue
                break
            if stopped is not None:
                stopped()
            if not said and time.monotonic() - began >= WAIT_NOTICE_AFTER_S:
                _say(f"{name}: another fetch on this box is downloading it; using its copy when it lands")
                said = True
            time.sleep(0.05)
    except BaseException:
        handle.close()
        raise
    if said:
        _say(f"{name}: waited {time.monotonic() - began:.0f} s for the box's copy")
    return Held(handle)


@contextlib.contextmanager
def locked(path: Path, *, name: str, stopped=None):
    """Hold an exclusive lock on ``path``; waits poll so a stopped fetch is not held here."""

    held = hold(path, name=name, stopped=stopped)
    try:
        yield
    finally:
        held.release()


def _open_lock(path: Path):
    """The lock file at ``path``, open; its folder is made again when a clearing removed it just now."""

    for _attempt in range(100):
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            return open(path, "a+b")
        except FileNotFoundError:
            continue
    return open(path, "a+b")


def _lock_removed(handle) -> bool:
    return os.name != "nt" and os.fstat(handle.fileno()).st_nlink == 0


def _try_lock(handle) -> bool:
    if os.name == "nt":
        import msvcrt
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    import fcntl
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _unlock(handle) -> None:
    with contextlib.suppress(OSError):
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_UN)


def _identity(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "inode": stat.st_ino, "mtime_ns": stat.st_mtime_ns}


def _receipt_path(slot: Path) -> Path:
    return slot.with_name(slot.name + ".entry.json")


def _lock_path(slot: Path) -> Path:
    return slot.with_name(slot.name + ".lock")


def stored_entry(slot: Path) -> dict | None:
    """The stored object's manifest entry when the stored copy is whole and unchanged since it was stored."""

    receipt = _receipt_path(slot)
    try:
        payload = json.loads(receipt.read_text(encoding="utf-8"))
        current = _identity(slot)
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        return None
    entry, identity = payload.get("entry"), payload.get("identity")
    if not isinstance(entry, dict) or identity != current or entry.get("bytes") != current["size"]:
        return None
    return dict(entry)


def _place(slot: Path, dest: Path) -> str:
    """Hard-link ``slot`` at ``dest`` (a copy across file systems); returns how."""

    dest.parent.mkdir(parents=True, exist_ok=True)
    # A folder that already holds this very object (the same inode) keeps it: unlinking and linking it again only
    # moves the inode's ctime under any reader of it (a member's re-read beside its forecast).
    try:
        if not dest.is_symlink() and os.path.samefile(slot, dest):
            return "linked"
    except OSError:
        pass
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    try:
        os.link(slot, dest)
        return "linked"
    except OSError:
        part = dest.with_name(dest.name + ".store-copy")
        shutil.copyfile(slot, part)
        os.replace(part, dest)
        return "copied"


def through(slot: Path, dest: Path, download, *, name: str, publish=None, stopped=None,
            progress=None) -> dict:
    """``dest`` from the box's stored copy, or ``download()`` into ``dest`` and store it.

    ``download()`` writes ``dest`` and returns its manifest entry; ``publish(entry)``
    says whether that entry is the object as the store keys it (a whole object
    moved where the record selection could not be served is not stored).  The
    returned entry carries ``reused``/``downloaded`` and ``box_store``.
    """

    with locked(_lock_path(slot), name=name, stopped=stopped):
        found = stored_entry(slot)
        if found is not None:
            how = _place(slot, dest)
            with contextlib.suppress(OSError):
                os.utime(_receipt_path(slot))  # in use: kept from pruning
            if progress is not None:
                progress(f"{name}: {how} from the box store ({found.get('bytes', 0):,} B not downloaded)")
            return {**found, "reused": True, "adopted": False, "downloaded": False,
                    "box_store": str(slot)}
        entry = download()
        if publish is not None and not publish(entry):
            return {**entry, "reused": False, "adopted": False, "downloaded": True}
        slot.parent.mkdir(parents=True, exist_ok=True)
        part = slot.with_name(slot.name + ".part")
        part.unlink(missing_ok=True)
        try:
            os.link(dest, part)
        except OSError:
            shutil.copyfile(dest, part)
        os.replace(part, slot)
        receipt = _receipt_path(slot)
        tmp = receipt.with_name(receipt.name + ".part")
        tmp.write_text(json.dumps({
            "schema": SCHEMA, "identity": _identity(slot),
            "entry": {key: value for key, value in entry.items() if key not in _FOLDER_FIELDS},
        }, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
        os.replace(tmp, receipt)
        return {**entry, "reused": False, "adopted": False, "downloaded": True, "box_store": str(slot)}


def lock_path(slot: Path) -> Path:
    """The file whose lock (:func:`hold`) guards ``slot``'s object."""

    return _lock_path(slot)


def companion(slot: Path, suffix: str) -> Path:
    """Where a small file kept beside ``slot``'s object lives (an HRRR ``.idx``)."""

    return slot.with_name(slot.name + suffix)


def adopt(slot: Path, dest: Path, *, companions: dict | None = None) -> dict | None:
    """Place the stored object at ``dest``, and each stored companion at its path; its entry, or None.

    The caller holds the object's lock.  ``None`` when no whole, unchanged
    object is stored.  The returned entry carries ``box_store`` and
    ``placed`` (``linked`` or ``copied``).
    """

    found = stored_entry(slot)
    if found is None:
        return None
    how = _place(slot, dest)
    for suffix, path in (companions or {}).items():
        stored = companion(slot, suffix)
        if stored.is_file():
            _place(stored, Path(path))
    with contextlib.suppress(OSError):
        os.utime(_receipt_path(slot))  # in use: kept from pruning
    return {**found, "box_store": str(slot), "placed": how}


def store(slot: Path, src: Path, entry: dict, *, companions: dict | None = None) -> None:
    """Keep the finished, verified file ``src`` as ``slot``'s object, with ``entry`` as its receipt.

    The caller holds the object's lock.  The old receipt goes first, then the
    companions, then the object (a hard link, a copy across file systems,
    each published by rename), then the new receipt by rename: a reader never
    finds a receipt beside bytes it does not describe.  ``companions`` maps a
    suffix to a small file kept beside the object; a companion is not part of
    the receipt's identity, and one that is absent is simply not kept.
    """

    slot.parent.mkdir(parents=True, exist_ok=True)
    receipt = _receipt_path(slot)
    receipt.unlink(missing_ok=True)
    for suffix, path in (companions or {}).items():
        if Path(path).is_file():
            _publish_file(Path(path), companion(slot, suffix))
    _publish_file(Path(src), slot)
    tmp = receipt.with_name(receipt.name + ".part")
    tmp.write_text(json.dumps({
        "schema": SCHEMA, "identity": _identity(slot),
        "entry": {key: value for key, value in entry.items() if key not in _FOLDER_FIELDS},
    }, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, receipt)


def forget(slot: Path) -> None:
    """Stop serving ``slot``'s object (its receipt goes); the caller holds its lock.

    For a stored object whose placed copy failed the fetch's own bars: the
    next fetch downloads it again and stores the new bytes.
    """

    _receipt_path(slot).unlink(missing_ok=True)


def _publish_file(src: Path, dest: Path) -> None:
    with contextlib.suppress(OSError):
        if dest.exists() and os.path.samefile(src, dest):
            return
    part = dest.with_name(dest.name + ".part")
    part.unlink(missing_ok=True)
    try:
        os.link(src, part)
    except OSError:
        shutil.copyfile(src, part)
    os.replace(part, dest)


def keep_hours() -> float:
    raw = os.environ.get(KEEP_ENV)
    if raw is None:
        return DEFAULT_KEEP_HOURS
    try:
        value = float(raw)
    except ValueError:
        value = -1.0
    if not value >= 0:
        raise ValueError(f"{KEEP_ENV}={raw!r} must be a number of hours (0 or more); an invalid age "
                         "cannot say which unused stored objects to remove")
    return value


def prune_behind(root: Path) -> threading.Thread | None:
    """Clear the store beside the fetch that asked for it; the thread, or None when the store was cleared lately.

    THE BREAKAGE THIS PREVENTS (21 Dec 2026, a regional HRRR start on a shared machine, the store's own file times):
    the first fetch of a process walked the whole store before it asked for a byte.  That store held 79,965 folders,
    and 105 s passed with nothing printed before the first lock was taken; the second hour, in the same process,
    started at once.  A process that ends first leaves the rest to the next one, which starts elsewhere in the store.
    """

    root = Path(root)
    keep_hours()  # an age that cannot be read is said here, to the caller, not in a thread
    with _pruned_lock:
        if str(root) in _pruned:
            return None
    try:
        if time.time() - (root / PRUNE_STAMP).stat().st_mtime < PRUNE_EVERY_S:
            return None
    except OSError:
        pass

    def clear() -> None:
        with contextlib.suppress(OSError):
            root.mkdir(parents=True, exist_ok=True)
            with open(root / (PRUNE_STAMP + ".lock"), "a+b") as handle:
                if not _try_lock(handle):
                    return  # another process is clearing it now
                try:
                    prune(root)
                    (root / PRUNE_STAMP).touch()
                finally:
                    _unlock(handle)

    thread = threading.Thread(target=clear, name="fetch-store-prune", daemon=True)
    thread.start()
    return thread


def _drop_unused_lock(lock: Path, *, now: float, limit: float) -> None:
    """Remove the lock of an object the store no longer holds, and its folder when that leaves it empty.

    A folder and a lock for every object ever fetched stayed for good (79,569 locks for 3,559 objects on one machine),
    and each later clearing read them all.  :func:`hold` takes a new lock when the one it opened was removed here.
    """

    with contextlib.suppress(OSError):
        if now - lock.stat().st_mtime < limit:
            return
        with open(lock, "a+b") as handle:
            if not _try_lock(handle):
                return
            try:
                slot = lock.with_name(lock.name[:-len(".lock")])
                if not slot.exists() and not _receipt_path(slot).exists():
                    lock.unlink(missing_ok=True)
            finally:
                _unlock(handle)
        lock.parent.rmdir()


def prune(root: Path, *, now: float | None = None, hours: float | None = None) -> int:
    """Remove stored objects no fetch folder links to that were last used over ``hours`` ago.

    Once per store and process.  An object another fetch holds the lock of is
    left alone.  Returns how many objects were removed.  The locks of objects
    that are gone go too once they are as old.
    """

    root = Path(root)
    with _pruned_lock:
        if str(root) in _pruned:
            return 0
        _pruned.add(str(root))
    if not root.is_dir():
        return 0
    limit = (keep_hours() if hours is None else hours) * 3600.0
    now = time.time() if now is None else now
    removed = 0
    for directory, folders, files in os.walk(root):
        random.shuffle(folders)  # a clearing that a short process cuts off does not always reach the same part
        if os.name != "nt" and Path(directory) != root:
            for name in files:
                if name.endswith(".lock") and name[:-len(".lock")] not in files:
                    _drop_unused_lock(Path(directory, name), now=now, limit=limit)
        for name in files:
            if not name.endswith(".entry.json"):
                continue
            receipt = Path(directory, name)
            slot = receipt.with_name(name[:-len(".entry.json")])
            try:
                links = slot.stat().st_nlink if slot.exists() else 0
                age = now - receipt.stat().st_mtime
            except OSError:
                continue
            if links > 1 or age < limit:
                continue
            lock = _lock_path(slot)
            try:
                handle = open(lock, "a+b")
            except OSError:
                continue
            try:
                if not _try_lock(handle):
                    continue
                try:
                    slot.unlink(missing_ok=True)
                    receipt.unlink(missing_ok=True)
                    # Its companions (an HRRR .idx) go with it; the lock file stays (below).
                    for other in files:
                        if (other.startswith(slot.name + ".") and other != name
                                and not other.endswith(".lock")):
                            Path(directory, other).unlink(missing_ok=True)
                    removed += 1
                finally:
                    _unlock(handle)
            finally:
                # The lock file stays until a later clearing finds it old (_drop_unused_lock).
                handle.close()
    return removed


__all__ = ["DEFAULT_KEEP_HOURS", "KEEP_ENV", "SCHEMA", "STORE_ENV", "STORE_NAME", "Held", "adopt", "companion",
           "forget", "hold", "keep_hours", "lock_path", "locked", "object_slot", "prune", "prune_behind", "store",
           "store_root", "stored_entry", "through"]

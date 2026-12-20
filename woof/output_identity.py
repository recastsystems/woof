"""Bind an output receipt to one stable file and its literal address."""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
from contextlib import nullcontext


@dataclass(frozen=True)
class FileRevision:
    """A descriptor's file identity and observed content-change metadata.

    ``file_id`` names one file only at one moment. NTFS, ReFS and ext4 keep
    it for the file's whole life, but exFAT derives it from the file's
    directory entry, and a rename can move that entry: the same open
    handle read 1271434313728 before a rename on an exFAT drive and
    1271434313888 after it. Compare ids between two observations taken
    together, never across a rename.
    """

    device: int
    inode: int
    size: int
    modified_ns: int
    changed_ns: int
    stat_ctime_ns: int
    reusable: bool

    @property
    def file_id(self):
        return self.device, self.inode


@dataclass(frozen=True)
class CompletedFileRecord:
    """Process-local proof from a completed write, never loaded from JSON."""

    path: str
    size: int
    sha256: str
    revision: FileRevision
    address: str

    def record(self):
        return {"path": self.path, "bytes": self.size, "sha256": self.sha256}


class OutputChangedError(RuntimeError):
    """An output is no longer the file its writer completed.

    Finalizing again cannot help: the proof that bound the receipt to the
    written bytes belonged to the run that wrote them. The remedy is to
    stop whatever else touched the file and write it again.
    """

    remedy = ("Another program wrote to, moved or replaced this output "
              "while the forecast was writing or recording it. Keep file "
              "sync, backup and other forecasts out of this forecasts "
              "folder, then start the forecast again.")


@lru_cache(maxsize=1)
def _windows_basic_info():
    import ctypes
    from ctypes import wintypes

    class BasicInfo(ctypes.Structure):
        _fields_ = [("creation", ctypes.c_longlong),
                    ("access", ctypes.c_longlong),
                    ("written", ctypes.c_longlong),
                    ("changed", ctypes.c_longlong),
                    ("attributes", wintypes.DWORD)]

    function = ctypes.WinDLL("kernel32", use_last_error=True).GetFileInformationByHandleEx
    function.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                         wintypes.DWORD)
    function.restype = wintypes.BOOL
    return function, BasicInfo


def _revision(handle) -> FileRevision:
    info = os.fstat(handle.fileno())
    changed = info.st_ctime_ns
    reusable = bool(info.st_ino)
    if os.name == "nt":
        # st_ctime is creation time on Windows. FILE_BASIC_INFO.ChangeTime
        # observes metadata changes, including restoration of LastWriteTime.
        # Its clock can give a rapid content edit the same token as completion,
        # even after both write handles close. It still detects many changes,
        # but cannot authorize reusing a digest without reading current bytes.
        reusable = False
        import ctypes
        import msvcrt
        try:
            function, record_type = _windows_basic_info()
        except (OSError, AttributeError):
            reusable = False
        else:
            record = record_type()
            if function(msvcrt.get_osfhandle(handle.fileno()), 0,
                        ctypes.byref(record), ctypes.sizeof(record)):
                changed = int(record.changed) * 100
                reusable = reusable and changed > 0
            else:
                reusable = False
    return FileRevision(info.st_dev, info.st_ino, info.st_size,
                        info.st_mtime_ns, changed, info.st_ctime_ns, reusable)


def _same_content(first, second):
    """Whether two observations name the same file with the same content stamp.

    The file id, the length and the last content-write time are what a
    content change moves: a rewrite, truncation or append changes the length
    or the write time, and a replacement changes the file id. The change
    time (st_ctime, Windows ChangeTime) is left out here, because it also
    moves on changes that leave every byte alone: another program's hard
    link to the file (a runner publishing histories by os.link, cp -l,
    rsync --link-dest, a backup or archive job), chmod, chown, an extended
    attribute, or a touch that puts the times back. Counting it failed
    members at their next history write (OutputChangedError, 5 of 101 runs
    on one machine, 12 Dec 2026). The one change this does not see, an
    in-place rewrite of the same length that also restores the write time,
    is caught where bytes are read: a change-time move during a hash makes
    the bytes be read again and compared (:func:`_hash_open_file`), and a
    reused writer proof is re-read against its digest (:func:`file_record`).
    """
    return ((first.device, first.inode, first.size, first.modified_ns)
            == (second.device, second.inode, second.size, second.modified_ns))


def _address_matches(path, revision):
    try:
        if os.name == "nt":
            # Python's path stat may report creation time as st_ctime while
            # descriptor stat reports change time. Compare two descriptors
            # through the same owner instead of mixing those clocks.
            with path.open("rb") as addressed:
                return _same_content(_revision(addressed), revision)
        info = path.stat()
    except OSError as exc:
        raise OutputChangedError(
            f"Output {path} disappeared while its receipt was hashed.") from exc
    return ((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            == (revision.device, revision.inode, revision.size,
                revision.modified_ns))


def _changed(path, detail=None):
    observed = f" ({detail})" if detail else ""
    return OutputChangedError(
        f"Output {path} changed while its receipt was hashed or after "
        f"writer completion{observed}.")


def open_publication_file(path):
    """Retain the written file across rename, including Windows sharing."""
    if os.name != "nt":
        return Path(path).open("rb")
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                       wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL
    # GENERIC_READ; share read/write/delete; OPEN_EXISTING; normal file.
    # Python's ordinary rb handle does not promise FILE_SHARE_DELETE.
    raw = create(str(Path(path).absolute()), 0x80000000, 7, None, 3, 0x80, None)
    if raw == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(raw, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        close(raw)
        raise
    try:
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


class PublicationFile:
    """Own the validated file until its publication and digest complete."""

    def __init__(self, path):
        self.path = Path(path)
        self.handle = open_publication_file(path)
        #: The receipt's digest of this file, once taken (bind_digest).
        self.proof = None
        try:
            self.written = _revision(self.handle)
            self.check_validated()
        except BaseException:
            self.close()
            raise

    def bind_digest(self, proof):
        """From here on, a change-time move is accepted only when the bytes still match ``proof``."""
        self.proof = proof

    def _bytes_still_hashed(self, path):
        # Something moved the change time after the receipt's digest was
        # taken: another program's hard link or chmod (accepted), or an
        # in-place rewrite of the same length with its write time put back
        # (refused). Only the bytes tell them apart.
        self.handle.seek(0)
        count, sha256 = _read_digest(self.handle, None)
        if count != self.proof.size or sha256 != self.proof.sha256:
            raise _changed(path, "its bytes no longer match the SHA-256 "
                                 "taken for its receipt")

    def check_validated(self):
        current = _revision(self.handle)
        if (not _same_content(current, self.written)
                or not _address_matches(self.path, self.written)):
            raise _changed(self.path)
        if self.proof is not None and current != self.proof.revision:
            self._bytes_still_hashed(self.path)

    def published(self, path, *, allow_missing=False):
        """The revision at ``path``, proved to be the file this handle validated.

        A rename moves a name, not a file. The retained handle keeps naming
        the validated file on every filesystem, and no filesystem's rename
        changes that file's length or last content-write time, so those are
        compared across the rename. A rename may change ctime/ChangeTime,
        and on exFAT it can change the file id (see FileRevision),
        so neither is compared across it. Which file the published address
        names is instead settled by comparing the address with the retained
        handle at one moment, before and after the address is opened.
        """
        current = _revision(self.handle)
        for label, written, now in (
                ("length", self.written.size, current.size),
                ("last write time", self.written.modified_ns,
                 current.modified_ns)):
            if written != now:
                raise _changed(path, f"its {label} went from {written} to "
                                     f"{now} after it was validated")
        try:
            revision = publication_revision(path, expected=current)
        except (FileNotFoundError, OutputChangedError):
            if not allow_missing or os.path.lexists(path):
                raise
            # A history consumer may unlink the name as soon as the rename
            # returns. The retained descriptor still owns the validated,
            # already hashed file. No replacement at this address is accepted.
            return _revision(self.handle)
        # Where the id follows the directory entry, a replacement could take
        # the entry the retained file just left. The retained file cannot
        # then also report that entry, so observe it once more.
        latest = _revision(self.handle)
        if not _same_content(latest, revision):
            if allow_missing and not os.path.lexists(path):
                return _revision(self.handle)
            raise _changed(path, "the address stopped naming the validated file")
        if self.proof is not None and latest != current:
            # The change time moved after this rename (another program's
            # link to the published name, the record's case): accept it
            # only with the bytes the receipt hashed.
            self._bytes_still_hashed(path)
        return revision

    def close(self):
        self.handle.close()


def publication_revision(path, *, expected=None) -> FileRevision:
    """Capture the published writer revision without reading its payload."""
    path = Path(path).resolve(strict=True)
    with path.open("rb") as handle:
        revision = _revision(handle)
        if expected is not None and not _same_content(revision, expected):
            raise _changed(path, "the address names a file other than the "
                                 "one the writer validated")
        if (not _address_matches(path, revision)
                or not _same_content(_revision(handle), revision)):
            raise _changed(path)
    return revision


def completed_file_record(path, *, published=None, cancel_event=None,
                          handle=None) -> CompletedFileRecord:
    """Hash a closed output on its completion thread, bound to its writer."""
    address = os.path.abspath(path)
    path = Path(path).resolve(strict=True)
    with (path.open("rb") if handle is None else nullcontext(handle)) as stream:
        before = _revision(stream)
        if published is not None and not _same_content(before, published):
            raise _changed(path)
        return _hash_open_file(path, stream, before, address=address,
                               cancel_event=cancel_event)


def _check_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Output identity capture was cancelled before completion.")


def _read_digest(handle, cancel_event):
    digest = hashlib.sha256()
    count = 0
    _check_cancel(cancel_event)
    for block in iter(lambda: handle.read(1 << 20), b""):
        _check_cancel(cancel_event)
        count += len(block)
        digest.update(block)
    _check_cancel(cancel_event)
    return count, digest.hexdigest()


def _hash_open_file(path, handle, before, *, address=None, cancel_event=None):
    count, sha256 = _read_digest(handle, cancel_event)
    after = _revision(handle)
    if (not _same_content(before, after) or not _address_matches(path, after)
            or count != after.size):
        raise _changed(path)
    if after != before:
        # Only the change time moved while the bytes were read: a hard link,
        # chmod, chown, an attribute, or a touch that restores the times. An
        # in-place rewrite of the same length with its write time put back
        # moves it too, so read the same file again: equal bytes are the
        # same content, and anything else is still refused.
        handle.seek(0)
        again_count, again_sha256 = _read_digest(handle, cancel_event)
        again = _revision(handle)
        if (again_count != count or again_sha256 != sha256
                or not _same_content(after, again)
                or not _address_matches(path, again)):
            raise _changed(path, "its bytes differed between two reads "
                                 "while its change time moved")
        after = again
    return CompletedFileRecord(str(path), count, sha256, after,
                               str(path) if address is None else address)


def file_record(path, *, completed=None) -> dict[str, object]:
    """Verify a fresh writer record, or hash a stable legacy output.

    Reuse observes the full file revision again, not size/mtime alone. A
    changed revision requires reading and comparing the exact SHA-256; an
    address replacement cannot inherit the original writer's record. The
    observation ends at the descriptor/address checks in this call, not at
    an arbitrary later external mutation.
    """
    path = Path(path).resolve(strict=True)
    with path.open("rb") as handle:
        before = _revision(handle)
        if completed is None:
            return _hash_open_file(path, handle, before).record()
        if not isinstance(completed, CompletedFileRecord):
            raise TypeError("completed output proof must come from the writer")
        if completed.path != str(path) or completed.revision.file_id != before.file_id:
            raise _changed(path)
        if (before.reusable and before == completed.revision
                and _address_matches(path, before) and _revision(handle) == before):
            return completed.record()
        # Attribute-only changes need not invalidate unchanged bytes. Read
        # the same descriptor and require the original digest to survive.
        observed = _hash_open_file(path, handle, before)
        if observed.size != completed.size or observed.sha256 != completed.sha256:
            raise _changed(path)
        return observed.record()


def file_records(paths, *, completed=(), before_record=None, allow_missing=False):
    """Record outputs, retaining writer evidence for consumed history frames.

    A completed forecast may have handed its history to a consumer that
    removes files to bound disk use. Its writer proof describes the bytes
    written even when that address is now absent. Other callers require
    current files, and retained files still receive the revision checks.
    """
    by_path = {}
    for proof in completed:
        if not isinstance(proof, CompletedFileRecord):
            raise TypeError("completed output proof must come from the writer")
        for address in (proof.path, proof.address):
            if address in by_path and proof != by_path[address]:
                raise RuntimeError(f"Two writer revisions claim output {address}")
            by_path[address] = proof
    records = []
    for index, path in enumerate(paths, start=1):
        if before_record is not None:
            before_record(index, path)
        key = os.path.abspath(path)
        proof = by_path.get(key)
        try:
            record = file_record(path, completed=proof)
        except (FileNotFoundError, OutputChangedError):
            # Include deletion between opening the file and the final
            # address check. A replaced or modified retained file continues
            # to fail; only an absent address can use completion evidence.
            if not allow_missing or os.path.lexists(key):
                raise
            record = (proof.record() if proof is not None else
                      {"path": key, "bytes": None, "sha256": None})
            record.update(available=False, identity_source=(
                "writer-completion" if proof is not None else "unavailable"))
            logging.getLogger(__name__).warning(
                "History file missing at finalization: %s; %s", key,
                "retaining its writer-completion SHA-256"
                if proof is not None else "no writer-completion SHA-256 is available")
        records.append(record)
    return records

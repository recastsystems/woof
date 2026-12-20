"""Which folder a run's download goes in, and who else is reading that folder.

THE BREAKAGE THIS PREVENTS (``woof go CONFIG --data-dir D``, HRRR 19 May 2025
20Z, 15 Dec 2026): D held files its ``fetch-manifest.json`` did not list (a
shorter fetch had replaced the manifest) beside the lead markers of the fetch
that brought them.  The preparation started on those markers while the fetch
beside it moved the unlisted files aside to download them again, and the run
ended with "No such file or directory".

Three rules, for every source a run fetches:

*A run never moves a file it finds.*  Before anything is scheduled the fetch
looks at each file it would write (:func:`settle`).  Files that match the
request by content are used as they are.  If any other file has a name the
request needs, or the folder belongs to another request or to another run
working now, every file there stays in place and is named, and this request's
files go in a folder of its own inside it, ``request-<key>``, which takes the
matching files as links.

*Whoever reads a fetch folder says so* (:class:`Use`): an operating-system lock
for as long as the process reads, gone when it ends, however it ends.

*A plain* ``woof fetch`` *still replaces what its own checks reject* (it says
so, and deletes nothing), and ``--force-refetch`` still moves everything
aside, but neither does while another run reads the folder
(:func:`refuse_move`, asked by every rename in :mod:`woof.fetch_guard`).

A run learns the folder from a note its fetch writes before the posting
schedule (:data:`NOTE_ENV`, or ``folder_note`` on the parsed arguments when the
fetch runs in this process).  A fetch no run asked for a note keeps the folder
it was given.
"""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import sys
import threading
import time
from typing import Callable, Mapping

from woof import fetch_guard

NOTE_SCHEMA = "gpuwm-fetch-folder-v1"
#: Where a fetch run as a stage writes the folder it chose.
NOTE_ENV = "WOOF_FETCH_FOLDER_NOTE"
#: Set for a chain's stages: the chain itself says who reads the folder.
HELD_ENV = "WOOF_FETCH_FOLDER_HELD"
REQUEST_PREFIX = "request-"
#: How many files a message names before it counts the rest.
NAMED_FILES = 8


class FolderInUse(RuntimeError):
    """A file another run may be reading was asked to move."""


# ---------------------------------------------------------------------------
# who reads a folder
# ---------------------------------------------------------------------------

def _uses_root(folder) -> Path:
    path = fetch_guard.lock_path("fetch-use", folder)
    return path.with_name(path.name + ".d")


#: The lock files this process holds.
_OWN: set[str] = set()


class Use:
    """This process uses ``folder`` for the request ``key`` until :meth:`release`.

    ``key`` is ``None`` for a reader that does not know the request (a
    preparation started by hand on a fetched folder).  ``reads`` is false for
    a fetch, which writes the folder under its own lock and reads nothing a
    later fetch could take away.
    """

    def __init__(self, folder, key: str | None, what: str, *, reads: bool = True):
        self.folder, self.key, self.what = Path(folder), key, what
        root = _uses_root(folder)
        fetch_guard.ensure_lock_root(root.parent)
        root.mkdir(exist_ok=True)
        self._path = root / f"{os.getpid()}-{secrets.token_hex(6)}.lock"
        _OWN.add(str(self._path))
        self._stream = self._path.open("x+b")
        while not fetch_guard._try_lock(self._stream):
            time.sleep(0.01)  # somebody is looking whether it is live
        self._stream.seek(0)
        self._stream.write(b"\0" + json.dumps(
            {"pid": os.getpid(), "key": key, "what": what, "reads": reads,
             "since": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
            sort_keys=True).encode("utf-8"))
        self._stream.flush()

    def release(self) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        with contextlib.suppress(OSError):
            fetch_guard._unlock(stream)
        stream.close()
        with contextlib.suppress(OSError):
            self._path.unlink()
        _OWN.discard(str(self._path))

    def __enter__(self) -> "Use":
        return self

    def __exit__(self, *_exc) -> None:
        self.release()


def use(folder, key: str | None, what: str, *, reads: bool = True) -> Use | None:
    """:class:`Use`, or ``None`` where this machine's lock folder cannot be written."""

    try:
        return Use(folder, key, what, reads=reads)
    except (OSError, fetch_guard.FetchLockRootRefused):
        return None


def _ended(stream) -> bool:
    """Whether the process that locked ``stream`` has gone.

    Asking takes the lock for an instant, so another asker at that instant
    meets a lock nobody lives behind: asked a few times before it is believed.
    """

    for wait in (0.0, 0.01, 0.02, 0.04):
        time.sleep(wait)
        with _ASKING:
            if fetch_guard._try_lock(stream):
                fetch_guard._unlock(stream)
                return True
    return False


_ASKING = threading.Lock()


def users(folder) -> list[dict]:
    """Every live :class:`Use` of ``folder``: ``pid``, ``key``, ``what``, ``reads``, ``since``.

    This process's own included: one process can host two runs.
    """

    found = []
    try:
        paths = sorted(_uses_root(folder).glob("*.lock"))
    except OSError:
        return found
    for path in paths:
        try:
            with path.open("r+b") as stream:
                ended = _ended(stream)
                if not ended:
                    stream.seek(1)
                    try:
                        record = json.loads(stream.read().decode("utf-8"))
                    except (OSError, ValueError):
                        record = {}
        except OSError:
            continue
        if ended:
            with contextlib.suppress(OSError):
                if time.time() - path.stat().st_mtime > 10.0:
                    path.unlink()
            continue
        found.append({"pid": record.get("pid"), "key": record.get("key"),
                      "what": record.get("what") or "a woof run",
                      "reads": record.get("reads") is not False,
                      "since": record.get("since")})
    return found


def readers(folder) -> list[dict]:
    """The live uses of ``folder`` that read it."""

    return [one for one in users(folder) if one["reads"]]


def _reader_words(reader: Mapping) -> str:
    pid = f" (pid {reader['pid']})" if reader.get("pid") else ""
    return f"{reader.get('what') or 'a woof run'}{pid}"


#: ``{folder: {fetch: (names, stay)}}``: what each fetch of this process found
#: in its folder (paths inside it), and whether those files stay whatever
#: happens (a run's).
_FOUND: dict[str, dict[int, tuple[frozenset[str], bool]]] = {}
_FOUND_LOCK = threading.Lock()


def _folder_key(folder) -> str:
    return os.path.normcase(os.path.realpath(str(folder)))


def read_by_hand(folder) -> Use | None:
    """A preparation's own :class:`Use` of the folder it reads.

    ``None`` when the run that started it already says so, for this process
    or (:data:`HELD_ENV`) from the process above it.
    """

    root = str(_uses_root(folder))
    if os.environ.get(HELD_ENV) or any(
            os.path.dirname(path) == root for path in _OWN):
        return None
    return use(folder, None, "a woof preparation")


#: The preparation options that name a fetched folder, or a file in one.
PREP_FOLDERS = (("--source-root", False), ("--source-manifest", True),
                ("--input-manifest", True), ("--input-list", True),
                ("--as-posted", True))


def prep_folders(tokens) -> list[Path]:
    """The fetched folders a ``woof prep`` command line reads."""

    found = []
    for option, inside in PREP_FOLDERS:
        for at, token in enumerate(tokens):
            value = (tokens[at + 1] if token == option and at + 1 < len(tokens)
                     else token.split("=", 1)[1] if str(token).startswith(option + "=")
                     else None)
            if value:
                found.append(Path(value).parent if inside else Path(value))
    return found


@contextlib.contextmanager
def reading(folders):
    """A preparation reads ``folders``: no fetch moves a file in them meanwhile."""

    held = [read_by_hand(folder) for folder in dict.fromkeys(folders)
            if folder is not None and Path(folder).is_dir()]
    try:
        yield
    finally:
        for one in held:
            if one is not None:
                one.release()


def refuse_move(path) -> None:
    """Raise :class:`FolderInUse` when ``path`` may not be renamed now.

    Asked before every rename of a fetched file.  A file a run found in its
    folder is never renamed by that run's fetch; a file any other fetch found
    is not renamed while somebody reads the folder.  A file the fetch itself
    just brought may be: no receipt and no marker names it yet.
    """

    path = Path(path)
    folder, found = path.parent, []
    real = Path(_folder_key(path.parent)) / path.name
    with _FOUND_LOCK:
        for above in real.parents:
            # A table route files some objects in folders of their own.
            if str(above) in _FOUND:
                folder, found = above, list(_FOUND[str(above)].values())
                break
    name = os.path.normcase(real.relative_to(folder)) if found else path.name
    if found and not any(name in names for names, _stay in found):
        return
    if any(stay and name in names for names, stay in found):
        raise FolderInUse(
            f"{path} was here before this run and is left as it is; the fetch "
            "asked to move it, which a preparation beside it could be reading. "
            "Run again with another --data-dir")
    others = readers(folder)
    if others:
        raise FolderInUse(
            f"{path} is left as it is, because {_reader_words(others[0])} is "
            "reading this folder. Fetch into another --out, or run this again "
            "when that has ended")


# ---------------------------------------------------------------------------
# what a folder holds for a request
# ---------------------------------------------------------------------------

@dataclass
class Found:
    """What one folder holds for a request.

    ``usable``: ``{name: receipt entry}`` of the files that match it.
    ``refused``: ``{name: why}`` of those that have a name it needs and do not
    match.  ``other``: why the folder as a whole is not this request's.
    """

    usable: dict = field(default_factory=dict)
    refused: dict = field(default_factory=dict)
    other: str | None = None

    @property
    def ours(self) -> bool:
        return self.other is None and not self.refused


@dataclass
class Settled:
    """The folder chosen for a request, and what it starts with."""

    folder: Path
    key: str
    #: ``{name: (path, entry)}``: files that already match, in this folder or
    #: in the one the run was given.
    known: dict = field(default_factory=dict)
    held: Use | None = None
    asked: Path | None = None
    refused: dict = field(default_factory=dict)
    why: str | None = None
    #: Whether the folder was looked at: a run asked, not a plain fetch.
    examined: bool = False
    #: Asked again by :meth:`refresh` when another fetch of the same request
    #: was still writing this folder.
    examine: Callable | None = None

    def verified(self) -> dict | None:
        """``{name: sha256}`` of the files here now that match, for the lead markers.

        ``None`` for a plain fetch, which examined nothing.
        """

        if not self.examined:
            return None
        return {name: entry.get("sha256") for name, (path, entry) in self.known.items()
                if path == self.folder / name}

    def refresh(self) -> None:
        """Look at the folder once its writer has ended (the caller holds its lock)."""

        if self.examine is None:
            return
        found, self.examine = self.examine(self.folder), None
        if not found.ours:
            said = [f"{name}: {why}" for name, why in list(found.refused.items())[:NAMED_FILES]]
            raise FolderInUse(
                f"another run of this request stopped part way in {self.folder} ("
                + "; ".join(said or [str(found.other)])
                + "). Its files are left in place. Run this again: it goes on in a folder of "
                "its own, from every file here that matches")
        self.known = {name: (self.folder / name, entry)
                      for name, entry in found.usable.items()}
        self.note_files()

    def place(self, name: str) -> dict | None:
        """``name`` in this folder from a matching file; its entry, or ``None``."""

        found = self.known.get(name)
        if found is None:
            return None
        path, entry = found
        dest = self.folder / name
        if not dest.exists():
            link(path, dest)
        return dict(entry)

    def note_files(self) -> None:
        """Remember what is in the folder now, for :func:`refuse_move`."""

        names = set()
        for where, folders, files in os.walk(self.folder):
            if Path(where) == self.folder:
                folders[:] = [name for name in folders if name != "posting"
                              and not name.startswith((REQUEST_PREFIX, "quarantine-"))]
            names.update(os.path.normcase((Path(where) / name).relative_to(self.folder))
                         for name in files)
        with _FOUND_LOCK:
            _FOUND.setdefault(_folder_key(self.folder), {})[id(self)] = (
                frozenset(names), self.examined)

    def release(self) -> None:
        with _FOUND_LOCK:
            here = _FOUND.get(_folder_key(self.folder), {})
            here.pop(id(self), None)
            if not here:
                _FOUND.pop(_folder_key(self.folder), None)
        if self.held is not None:
            self.held.release()


def link(source: Path, dest: Path) -> None:
    """``dest`` as a hard link to ``source``, a copy where the disk has no links."""

    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
        return
    except FileExistsError:
        return
    except OSError:
        pass
    part = dest.with_name(dest.name + ".part")
    shutil.copyfile(source, part)
    os.replace(part, dest)


def request_key(request: Mapping) -> str:
    """The name of one request's own folder, from everything that selects its bytes."""

    return hashlib.sha256(json.dumps(
        dict(request), sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")).hexdigest()[:12]


def settle(out, *, request: Mapping, examine: Callable[[Path], Found],
           note=None, what: str = "a woof fetch", progress=print) -> Settled:
    """The folder this request's files go in, chosen before anything is scheduled.

    ``examine(folder)`` says what a folder holds for the request and writes
    nothing.  Without ``note`` (a plain ``woof fetch``) the folder is the one
    given and nothing is examined: the fetch's own checks decide.
    """

    out = Path(out)
    key = request_key(request)
    if note is None:
        settled = Settled(folder=out, key=key, held=use(out, key, what, reads=False))
        settled.note_files()
        return settled
    asked: Found | None = None
    #: Every matching file of the folders looked at, the given one first.
    matching: dict[str, tuple[Path, dict]] = {}
    why = None
    attempt = 0
    while True:
        folder = out if attempt == 0 else out / (
            f"{REQUEST_PREFIX}{key}" + ("" if attempt == 1 else f"-{attempt - 1}"))
        with fetch_guard.hold("fetch-folder", folder, progress=progress):
            others = users(folder)
            strangers = [one for one in others if one.get("key") != key]
            shared = bool(others) and not strangers
            if shared:
                # The same request, being fetched or prepared now: this fetch
                # waits for the other's and then uses the same files.
                found = Found()
            else:
                found = examine(folder)
                if strangers and not (found.other or found.refused):
                    found.other = (f"{_reader_words(strangers[0])} is using it "
                                   "for another request")
            if attempt == 0:
                asked, why = found, found.other
            if found.ours:
                known = {name: (folder / name, entry)
                         for name, entry in found.usable.items()}
                for name, source in matching.items():
                    if name not in known and not (folder / name).exists():
                        known[name] = source
                settled = Settled(
                    folder=folder, key=key, known=known,
                    held=use(folder, key, what, reads=False),
                    asked=out, refused=dict(asked.refused), why=why,
                    examined=True, examine=examine if shared else None)
                settled.note_files()
                break
            for name, entry in found.usable.items():
                matching.setdefault(name, (folder / name, entry))
        attempt += 1
    write_note(note, settled)
    for line in note_lines(read_note(note)):
        progress(f"fetch: {line}")
    return settled


# ---------------------------------------------------------------------------
# the note a run reads
# ---------------------------------------------------------------------------

def write_note(path, settled: Settled) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    used = sorted(name for name, (source, _entry) in settled.known.items())
    fetch_guard.atomic_write_text(path, json.dumps({
        "schema": NOTE_SCHEMA, "folder": str(settled.folder),
        "asked": str(settled.asked), "request": settled.key,
        "used": used, "left": dict(sorted(settled.refused.items())),
        "why": settled.why}, indent=2, sort_keys=True) + "\n")


def read_note(path) -> dict | None:
    """The note a fetch wrote, or ``None`` while there is none."""

    try:
        note = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(note, dict) or note.get("schema") != NOTE_SCHEMA:
        return None
    return note


def say_note(line: str) -> None:
    """One line on stderr as a note, the form a launch relays to the terminal."""

    print(f"note: {line}", file=sys.stderr, flush=True)


def say_go(line: str) -> None:
    print(f"go: {line}", flush=True)


def note_lines(note: Mapping | None) -> list[str]:
    """What a reader is told when the files went in a folder of their own."""

    if not note or note["folder"] == note["asked"]:
        return []
    lines = []
    left = note.get("left") or {}
    if note.get("why"):
        lines.append(f"{note['asked']} is left as it is: {note['why']}")
    if left:
        lines.append(f"{len(left)} file{'s' if len(left) != 1 else ''} in "
                     f"{note['asked']} {'do' if len(left) != 1 else 'does'} not match "
                     f"this request and {'are' if len(left) != 1 else 'is'} left in place:")
        for name in list(left)[:NAMED_FILES]:
            lines.append(f"  {name}: {left[name]}")
        if len(left) > NAMED_FILES:
            lines.append(f"  and {len(left) - NAMED_FILES} more")
    used = len(note.get("used") or ())
    lines.append(f"this run's files go in {note['folder']}"
                 + (f"; {used} matching file{'s' if used != 1 else ''} found here "
                    f"{'are' if used != 1 else 'is'} used, not downloaded again"
                    if used else ""))
    return lines


class RunFolder:
    """A run's side: where its fetch says which folder it chose, and the run's lock on it.

    ``folder`` is the folder the run was given until :meth:`settled` has read
    the note, and the chosen one after.  ``say`` prints what a reader is told.
    """

    def __init__(self, run_dir, folder, *, what: str, say=None):
        self.note = Path(run_dir) / "fetch-folder.json"
        self.note.unlink(missing_ok=True)
        self.folder = Path(folder)
        self._what, self._say = what, say
        self._held: Use | None = None
        self._read = False
        self._lock = threading.Lock()

    def env(self) -> dict:
        return {NOTE_ENV: str(self.note)}

    def settled(self) -> bool:
        """Whether the fetch has chosen, reading its note the first time it is there."""

        with self._lock:
            if self._read:
                return True
            note = read_note(self.note)
            if note is None:
                return False
            # Taken while the fetch still holds its own: no moment without one.
            self._held = use(note["folder"], note["request"], self._what)
            self.folder = Path(note["folder"])
            self._read = True
        if note["folder"] == note["asked"]:
            # Nothing to tell: the run folder keeps no note of it.
            self.note.unlink(missing_ok=True)
        for line in note_lines(note) if self._say is not None else ():
            self._say(line)
        return True

    def supplements(self, asked, bindings) -> list[str]:
        """``ROLE=PATH`` donors, followed into the chosen folder.

        The native preparation binds a donor by its path inside the source
        folder, so one the user put in the folder the run was given is linked
        into the folder the run's files went in.
        """

        asked, found = Path(asked).resolve(), []
        for binding in bindings:
            role, _, value = str(binding).partition("=")
            path = Path(value).resolve()
            if self.folder.resolve() != asked and path.is_file() and path.is_relative_to(asked) \
                    and not path.is_relative_to(self.folder.resolve()):
                dest = self.folder / path.relative_to(asked)
                link(path, dest)
                binding = f"{role}={dest.resolve()}"
            found.append(binding)
        return found

    def release(self) -> None:
        """The preparation has read its last file."""

        with self._lock:
            held, self._held = self._held, None
        if held is not None:
            held.release()

    def __del__(self):
        with contextlib.suppress(Exception):
            self.release()


#: The run whose fetch runs in this process (:func:`chosen_by`).
CHOSEN: contextvars.ContextVar = contextvars.ContextVar("gpuwm_run_folder", default=None)


@contextlib.contextmanager
def chosen_by(run_folder: RunFolder):
    """A fetch started inside tells ``run_folder`` which folder it chose."""

    token = CHOSEN.set(run_folder)
    try:
        yield run_folder
    finally:
        CHOSEN.reset(token)


def note_path(args) -> Path | None:
    """Where this fetch writes its folder, when a run asked for it.

    Taken once: a fetch started from inside this one is not the run's.
    """

    asked = getattr(args, "folder_note", None)
    raw = os.environ.pop(NOTE_ENV, None)
    if asked is None:
        asked = raw
    if not asked or getattr(args, "force_refetch", False):
        return None
    return Path(asked)


__all__ = ["CHOSEN", "Found", "FolderInUse", "HELD_ENV", "NOTE_ENV", "RunFolder",
           "Settled", "Use", "chosen_by", "link", "note_lines", "note_path", "prep_folders",
           "read_by_hand", "read_note", "reading", "readers", "refuse_move",
           "request_key", "say_go", "say_note", "settle", "use", "users"]

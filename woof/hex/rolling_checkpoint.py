"""The restart files a forecast keeps without being asked, and the folder rules that let it continue from them.

THE BREAKAGE THIS PREVENTS: a hex run wrote a checkpoint only where ``--checkpoint-hours`` named one, so a run that a
lost card, a full disk, a host restart or an unstable step ended had to be integrated again from its first hour, and
the region doors emptied (country) or refused (regional) the folder that held the hours it had finished.

**When.** At whole forecast hours, spaced so at least ``STEPS_BETWEEN`` steps lie between two (3 km: every hour;
15 km: every 6 h; 60 km: once a day), a rule of the step alone: every rank of a multi-card run takes the same instants
and a rerun writes the same files. Never at the last step: a run that ends needs none. An explicit
``--checkpoint-hours`` is the caller's own schedule and is kept as written; nothing rolls beside it.

**How many.** The newest whole one, and the one being written. Only files this module recorded in
``rolling-checkpoints.json`` are ever removed; a checkpoint the caller asked for never is.

**Never the forecast's problem.** A rolling checkpoint that does not fit (host memory for its copy, disk for its file)
or cannot be written is skipped with one line, and the forecast goes on. The words it holds are copied at a step
boundary and nothing is written back, so a run's history is the same with it and without it.

``WOOF_HEX_ROLLING_CHECKPOINTS=off`` writes none.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path

ENV = "WOOF_HEX_ROLLING_CHECKPOINTS"
RECORD = "rolling-checkpoints.json"
SCHEMA = "gpuwm-hex.rolling-checkpoints/v1"
#: Fewest steps between two rolling checkpoints: the copy of the state off the card stays near 1 % of the steps.
STEPS_BETWEEN = 180
#: The spacings tried, hours: whole parts of a day, so the files land on the hours a day's products use.
HOURS = (1, 2, 3, 6, 12, 24)
#: Where the frames and receipts of the part of a forecast a resume replaces are kept.
EARLIER = "earlier-attempt"


def enabled(environ=None) -> bool:
    value = (os.environ if environ is None else environ).get(ENV, "on")
    return str(value).strip().lower() not in ("0", "off", "no", "false")


def instants(start_seconds, end_seconds, dt_seconds) -> tuple[Fraction, ...]:
    """The model times (seconds since the forecast's start) of the rolling checkpoints of a run from
    ``start_seconds`` to ``end_seconds`` at step ``dt_seconds``: whole hours that are whole steps."""

    dt = Fraction(str(dt_seconds))
    start, end = Fraction(str(start_seconds)), Fraction(str(end_seconds))
    if dt <= 0 or end <= start:
        return ()
    hours = next((h for h in HOURS if h * 3600 / dt >= STEPS_BETWEEN), HOURS[-1])
    spacing = Fraction(hours * 3600)
    first = (start // spacing + 1) * spacing
    out = []
    while first < end:
        if not first % dt:
            out.append(first)
        first += spacing
    return tuple(out)


def _bytes_of(path: Path) -> int:
    total = 0
    for item in family(path):
        if item.is_dir():
            total += sum(part.stat().st_size for part in item.rglob("*") if part.is_file())
        elif item.is_file():
            total += item.stat().st_size
    return total


def family(path: Path) -> list[Path]:
    """A checkpoint's own files: itself, its receipt, its rank shards and its local-timestep class states."""

    path = Path(path)
    return [item for item in (path, *(path.with_name(path.name + end) for end in (".json", ".shards", ".lts")))
            if item.exists()]


def device_bytes() -> int:
    """What this process holds on its card, an upper bound of the host copy a checkpoint takes; 0 when unknown."""

    cp = sys.modules.get("cupy")
    if cp is None:
        return 0
    try:
        return int(cp.get_default_memory_pool().used_bytes())
    except Exception:  # noqa: BLE001 - an estimate only
        return 0


def _say(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


class Rolling:
    """One forecast's rolling checkpoints: which it may write, and which it removes.

    It pickles (a module-level printer, no lambda): the route that holds it is pickled into a multi-card checkpoint's
    manifest, and a 2-card region stopped at its first rolling checkpoint on "Can't get local object
    'Rolling.__init__.<locals>.<lambda>'" (card, 21 Dec 2026)."""

    def __init__(self, folder: Path | str, *, note=None):
        self.folder = Path(folder)
        self._note = note or _say
        self._said = False
        self.largest = 0
        self.files: list[str] = []
        try:
            record = json.loads((self.folder / RECORD).read_text(encoding="utf-8"))
            self.files = [str(name) for name in record.get("files", ()) if (self.folder / str(name)).is_file()]
        except (OSError, ValueError, AttributeError):
            pass

    # THE BREAKAGE THIS PREVENTS: a run on several cards pickles its route, which holds this object, into each
    # checkpoint's manifest. A lambda here stopped every rank-process forecast at its first rolling checkpoint
    # ("Can't get local object 'Rolling.__init__.<locals>.<lambda>'"). The note is the caller's, so it is not kept.
    def __getstate__(self):
        state = dict(self.__dict__)
        state["_note"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._note = self._note or _say

    def _skip(self, why: str) -> bool:
        if not self._said:
            self._said = True
            self._note(f"woof hex: no rolling checkpoint this hour: {why}. The forecast goes on; "
                       "a stop now restarts from the last one written, or from the start.")
        return False

    def admit(self, *, ranks: int = 1, available=None, free=None, held=None) -> bool:
        """Whether the host has the memory for the copy and the disk has the room for the file."""

        held = device_bytes() if held is None else int(held)
        if available is None:
            from .first_look import available_memory_bytes
            available = available_memory_bytes()
        if available is not None and held and held * max(1, ranks) + 2 * 1024**3 > available:
            return self._skip(f"its host copy may need {held * max(1, ranks) / 2**30:.0f} GiB and "
                              f"{available / 2**30:.0f} GiB is free")
        need = self.largest or held
        if free is None:
            try:
                free = shutil.disk_usage(self.folder).free
            except OSError:
                return True
        if need and need * 1.25 > free:
            return self._skip(f"it needs about {need / 2**30:.0f} GiB in {self.folder} and {free / 2**30:.0f} GiB is free")
        return True

    def failed(self, error: BaseException) -> None:
        self._skip(f"it could not be written ({type(error).__name__}: {error})")

    def begin(self, path: Path | str) -> None:
        """A new one is about to be written: keep the newest whole one, remove the older ones, name the new one."""

        path = Path(path)
        whole = [name for name in self.files if name != path.name and (self.folder / name).is_file()]
        if whole:
            self.largest = max(self.largest, _bytes_of(self.folder / whole[-1]))
        for name in whole[:-1]:
            remove(self.folder / name)
        self.files = [*whole[-1:], path.name]
        self._write()

    def _write(self) -> None:
        target = self.folder / RECORD
        pending = target.with_name(target.name + ".partial")
        try:
            pending.write_text(json.dumps({"schema": SCHEMA, "files": self.files}, indent=2) + "\n", encoding="utf-8")
            os.replace(pending, target)
        except OSError:
            pass  # the record only names what may be removed


def remove(path: Path) -> None:
    for item in family(path):
        try:
            shutil.rmtree(item) if item.is_dir() else item.unlink()
        except OSError:
            pass


# ------------------------------------------------------------------------------------------- continuing a folder

_STAMP = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2})[.:](\d{2})[.:](\d{2})")


def _stamp_of(name: str) -> datetime | None:
    """The valid time a history or checkpoint name carries (``history.2025-05-16_18.00.00.nc``), or None."""

    found = _STAMP.search(name)
    return None if found is None else datetime.strptime(".".join(found.groups()), "%Y-%m-%d_%H.%M.%S")


def valid_at(checkpoint: Path | str, start: datetime | None = None) -> datetime | None:
    """The time a checkpoint holds: its name's, its receipt's, or its name's forecast hour (``checkpoint.f002.pkl``)
    after ``start``. The routes name theirs in both ways."""

    path = Path(checkpoint)
    named = _stamp_of(path.name)
    if named is not None:
        return named
    try:
        sealed = json.loads(path.with_name(path.name + ".json").read_text(encoding="utf-8"))
        return datetime.strptime(str(sealed["valid_time"]), "%Y-%m-%d_%H:%M:%S")
    except (OSError, ValueError, KeyError, TypeError):
        pass
    hour = re.fullmatch(r"checkpoint\.f(\d+)\.pkl", path.name)
    return None if hour is None or start is None else start + timedelta(hours=int(hour.group(1)))


def whole(path: Path) -> bool:
    """Whether a checkpoint can be read: its bytes are those its receipt names, every shard present; a file with no
    receipt is one the single-writer route published by rename after its fsync."""

    receipt = path.with_name(path.name + ".json")
    if not receipt.is_file():
        return path.is_file() and path.stat().st_size > 0
    try:
        sealed = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    size = sealed.get("bytes")
    return path.is_file() and (size is None or int(size) == path.stat().st_size)


def checkpoints(folder: Path | str) -> list[Path]:
    """The whole checkpoints of a forecast folder, oldest first by the time they were written."""

    folder = Path(folder)
    if not folder.is_dir():
        return []
    found = [path for path in folder.glob("checkpoint.*.pkl") if whole(path)]
    return sorted(found, key=lambda path: (path.stat().st_mtime_ns, path.name))


def newest(folder: Path | str) -> Path | None:
    found = checkpoints(folder)
    return found[-1] if found else None


def frames(folder: Path | str) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(path for path in folder.glob("*.nc") if _stamp_of(path.name) is not None)


def _reads(path: Path) -> bool:
    """Whether a frame is whole: its ``.durable.json`` says its bytes reached the disk, or it opens. A power cut can leave
    a file under its name with its bytes not all there."""

    if path.with_name(path.name + ".durable.json").is_file():
        return True
    from netCDF4 import Dataset

    from .netcdf_lock import NETCDF

    try:
        with NETCDF, Dataset(str(path)):
            return True
    except (OSError, RuntimeError):
        return False


def unwritten_output(folder: Path | str, at: datetime, every_seconds: float | None = None) -> datetime | None:
    """The first output time up to ``at`` whose files the forecast in ``folder`` never finished, or None.

    THE BREAKAGE THIS PREVENTS (25 Dec 2026, a 3 km region): a stop on the step of a full hour ended the writer of that
    hour's files while the checkpoint of the same step was sealed; the forecast went on from that checkpoint and ended
    with 6 hours of output in place of 7, without a word. A power cut between a checkpoint and its files does the same.

    Each kind of file (``history``, ``diag``) is held to its own spacing, ``every_seconds`` where one time of it is all
    there is. A frame the forecast listed as closed (:data:`READY`) and that is gone was moved by its owner: it counts
    as made, and so does what was written with it."""

    folder, kinds, closed = Path(folder), {}, set()
    for path in frames(folder):
        kind = path.name[:_STAMP.search(path.name).start()].rstrip("._")
        if kind.rpartition("-")[2] in ("history", "diag"):
            kinds.setdefault(kind, {})[_stamp_of(path.name)] = path
    try:
        for row in (folder / READY).read_text(encoding="utf-8").splitlines():
            name = Path(json.loads(row)["path"]).name
            if not (folder / name).is_file():
                closed.add(_stamp_of(name))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    late = []
    for held in kinds.values():
        times = sorted({*held, *(time for time in closed if time is not None)})
        apart = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
        spacing = min(apart) if apart else every_seconds
        if not spacing:
            continue
        made = next((time for time in reversed(times) if time <= at and (time not in held or _reads(held[time]))), None)
        due = times[0] if made is None else made + timedelta(seconds=spacing)
        if due <= at:
            late.append(due)
    return min(late) if late else None


def newest_with_output(folder: Path | str, start: datetime | None = None,
                       every_seconds: float | None = None) -> tuple[Path | None, datetime | None]:
    """The newest whole checkpoint with every output time up to it on disk, and the first output time that kept a newer
    one from being it (None when the newest is it)."""

    lost = None
    for path in reversed(checkpoints(folder)):
        at = valid_at(path, start)
        due = None if at is None else unwritten_output(folder, at, every_seconds)
        if due is None:
            return path, lost
        lost = due
    return None, lost


def _next_earlier(folder: Path) -> Path:
    number = 1
    while (folder / f"{EARLIER}-{number}").exists():
        number += 1
    return folder / f"{EARLIER}-{number}"


#: The forecast's list of closed frames, which every live reader follows (woof.hex.first_look.READY).
READY = "history-ready.jsonl"
#: What a continued forecast keeps where it is, beside its frames up to the checkpoint and its checkpoints.
_STAYS = ("products", RECORD, ".history-durable-v1", ".multihost")


def _keep_ready_rows(folder: Path, valid_time: datetime) -> None:
    """The list of closed frames, without the frames the rest of the forecast writes again."""

    ready = folder / READY
    try:
        rows = ready.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    kept = []
    for row in rows:
        try:
            stamp = _stamp_of(Path(json.loads(row)["path"]).name)
        except (ValueError, KeyError, TypeError):
            continue
        if stamp is not None and stamp <= valid_time:
            kept.append(row)
    pending = ready.with_name(ready.name + ".partial")
    pending.write_text("".join(row + "\n" for row in kept), encoding="utf-8")
    os.replace(pending, ready)


def make_ready(folder: Path | str, checkpoint: Path | str, valid_time: datetime) -> Path | None:
    """Ready a forecast folder for the rest of the same forecast, from ``checkpoint`` (valid ``valid_time``).

    Every frame up to that time, every checkpoint and the drawn maps stay where they are. Frames after it, which the
    rest of the forecast writes again, and the first part's receipts move into ``earlier-attempt-N`` inside the folder:
    nothing is deleted. Returns that folder, or None when nothing had to move."""

    folder, checkpoint = Path(folder), Path(checkpoint)
    keep = {item.name for path in checkpoints(folder) for item in family(path)}
    keep |= {item.name for item in family(checkpoint)}
    aside = _next_earlier(folder)
    moved = False
    # The physics initialization lies beside the folder; the rest of the forecast makes its own again.
    for item in [*sorted(folder.iterdir()), *sorted(folder.parent.glob(folder.name + ".physics-init.nc*"))]:
        if item.parent == folder:
            if item.name in keep or item.name in _STAYS or item.name == READY or item.name.startswith(EARLIER):
                continue
            stamp = _stamp_of(item.name)
            if stamp is not None and stamp <= valid_time and not item.name.endswith((".part", ".partial")):
                continue
        aside.mkdir(exist_ok=True)
        item.rename(aside / item.name)
        moved = True
    _keep_ready_rows(folder, valid_time)
    return aside if moved else None


def set_aside(folder: Path | str) -> Path:
    """Move a whole earlier forecast beside its place, so a new one can start there; returns where it went."""

    folder = Path(folder)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    aside = folder.with_name(f"{folder.name}.{EARLIER}-{stamp}")
    folder.rename(aside)
    for item in sorted(folder.parent.glob(folder.name + ".physics-init.nc*")):
        item.rename(item.with_name(aside.name + item.name[len(folder.name):]))
    return aside


__all__ = ["EARLIER", "ENV", "RECORD", "Rolling", "checkpoints", "enabled", "family", "frames", "instants",
           "make_ready", "newest", "newest_with_output", "remove", "set_aside", "unwritten_output", "valid_at", "whole"]

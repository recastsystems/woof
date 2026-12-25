"""An ensemble member goes on from its last checkpoint instead of hour 0.

THE BREAKAGE THIS PREVENTS: a member that stopped at hour 44 of 48 was run again from hour 0 by its retry, and an
ensemble whose machine went away started every member over when its command was repeated. Only ``woof hex s2s`` used the
members' checkpoints.

Three parts, used by the group queue every ensemble door shares (:func:`woof.hex.global_ensemble.run_forecasts`):

* checkpoints: a member of a run longer than :data:`FIRST_CHECKPOINT_HOURS` writes one every quarter of its run
  (:func:`checkpoint_hours`), the newest is kept while it runs, and a member that ends well keeps none. A
  ``--checkpoint-hours`` handed to the forecast (``--forecast-arg``) is the caller's: its times are used and its files
  are kept.
* attempts: each group's ``ensemble/<group>.attempt.json`` names its members, what each one ran
  (:func:`signature`: start, length, physics arguments, random stream, package version and engine switches) and how the
  forecast ended.
* resume: a member whose earlier attempt with the same signature ended well is not run again; one that was stopped starts
  from that attempt's newest checkpoint, and the frames before it are linked into the new folder, so its maps show the
  whole run. A checkpoint that did not carry a member further is not used twice: the member then starts from hour 0.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

from .checkpoint_io import remove as remove_checkpoint
from .rolling_checkpoint import unwritten_output

SCHEMA = "gpuwm-hex.member-attempt/v1"
STAMP = "%Y-%m-%d_%H:%M:%S"
#: Set to 0, a member writes no checkpoint of its own accord.
SWITCH = "GPUWM_HEX_MEMBER_CHECKPOINTS"
#: No checkpoint in a run this long or shorter, and never more often: running such a stretch again costs little more
#: than the checkpoint's bookkeeping.
FIRST_CHECKPOINT_HOURS = 12
#: A checkpoint file's size per mesh cell at :data:`BYTES_LEVELS` levels: 50 GB for 1,379,066 cells x 59 levels
#: (mpasphys.checkpoint_v842.release_seal_device_blocks).
BYTES_PER_CELL = 36_300
BYTES_LEVELS = 59
_FRAME_TIME = re.compile(r"(\d{4}-\d{2}-\d{2})[_T](\d{2})[.:](\d{2})[.:](\d{2})")
#: Flags of the forecast command whose value is a place or a device, not a property of the run.
_PLACES = ("--out", "--scratch", "--init", "--lbc-dir", "--samehost-devices", "--icechunk-store", "--members",
           "--case-label", "--init-source")


def checkpoint_hours(hours: float) -> str | None:
    """The hours a member checkpoints at: every quarter of its run in whole 12 hour steps, the end left out; None for a
    run of 12 hours or less."""
    step = FIRST_CHECKPOINT_HOURS * max(1, math.ceil(hours / (4 * FIRST_CHECKPOINT_HOURS)))
    return ",".join(str(hour) for hour in range(step, math.ceil(hours), step)) or None


def checkpoint_time(path: Path, start_time: str | None) -> datetime | None:
    """The valid time a checkpoint file's name states, or None: ``checkpoint.<valid time>.pkl``, or by lead from the
    member's start (``checkpoint.f024.pkl``, ``checkpoint.t00005400.pkl`` off the hour; mpasphys.checkpoint_v842)."""
    try:
        return datetime.strptime(path.name, "checkpoint.%Y-%m-%d_%H.%M.%S.pkl")
    except ValueError:
        lead = path.name[len("checkpoint."):-len(".pkl")]
        if start_time is None or not lead[1:].isdigit() or lead[:1] not in ("f", "t"):
            return None
        return datetime.strptime(start_time, STAMP) + timedelta(seconds=int(lead[1:]) * (3600 if lead[0] == "f" else 1))


def latest_checkpoint(member: Mapping[str, Any], attempts: Sequence[Mapping[str, Any]]) -> Path | None:
    """The newest finished checkpoint of ``member`` in the forecast folders of ``attempts`` (each its ``out``), before
    the member's end, with every output time up to it on disk (woof.hex.rolling_checkpoint.unwritten_output)."""
    candidates = []
    end = (datetime.strptime(member["start_time"], STAMP) + timedelta(hours=member["hours"])
           if "start_time" in member and "hours" in member else None)
    for attempt in attempts:
        for path in (Path(attempt["out"]) / member["run_id"]).glob("checkpoint.*.pkl"):
            stamp = checkpoint_time(path, member.get("start_time"))
            # A killed atomic write leaves .part, never a completed checkpoint. A kill after the final checkpoint but
            # before the completion receipt still needs a restartable, strictly earlier checkpoint.
            if (stamp is not None and path.stat().st_size and (end is None or stamp < end)
                    and unwritten_output(path.parent, stamp) is None):
                candidates.append((stamp, path))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def _names_places(value: Any) -> bool:
    """Whether an engine switch's value names places only: a folder, a file or a store, or a list of them (``os.pathsep``
    between), never how the forecast runs."""
    text = str(value).strip()
    if not text:
        return False
    if "://" in text:
        return True
    parts = [part for part in text.split(os.pathsep) if part.strip()]
    return bool(parts) and all(part.startswith(("/", "~")) or re.match(r"^[A-Za-z]:[\\/]", part) for part in parts)


def signature(argv: Sequence[str], record: Mapping[str, Any], environment: Mapping[str, str]) -> str:
    """What decides a member's forecast, as one digest: the forecast command without its folders and cards, the member's
    own record, its start file's path and size, the package version and the engine switches (``GPUWM_*``) of the run
    whose values are not places (:func:`_names_places`).

    The same on another machine that made the same start again: neither the start file's modification time nor a switch
    naming a folder or a store is part of it. THE BREAKAGE THIS PREVENTS: a run whose machine went away goes on on
    another one, which prepares each member's start again (a new modification time) and may name other stores
    (``WOOF_HEX_PREP_STORE`` lists the stores that machine holds); every member then matched no earlier attempt and
    started from hour 0, though its checkpoint and frames had been put back in its folder."""
    from . import __version__

    settings, skip = [], False
    for word in argv:
        if skip:
            skip = False
            continue
        name, equals, _value = str(word).partition("=")
        if name in _PLACES:
            skip = not equals
            continue
        settings.append(str(word))
    init = Path(record["init"])
    try:
        found = init.stat()
        start = [str(init), found.st_size]
    except OSError:
        start = [str(init)]
    engine = {key: value for key, value in environment.items()
              if key.startswith(("WOOF_", "GPUWM_")) and not key.endswith(("_GATE", "_TICKET", "_FAULT", "_FAULTS"))
              and not _names_places(value)}
    kept = {key: value for key, value in record.items() if key not in ("restart_from", "checkpoint_hours")}
    text = json.dumps([settings, kept, start, __version__, engine], sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def attempts(folder: Path) -> list[dict[str, Any]]:
    """The attempts recorded in an ensemble's ``ensemble`` folder, oldest first."""
    found = []
    for path in folder.glob("*.attempt.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("schema") == SCHEMA and isinstance(row.get("members"), dict):
                found.append((path.stat().st_mtime_ns, {**row, "path": str(path)}))
        except (OSError, ValueError):
            continue
    return [row for _, row in sorted(found, key=lambda item: item[0])]


def record_attempt(folder: Path, name: str, out: Path, members: Sequence[Mapping[str, Any]], *, card: str, log: Path,
                   returncode: int | None = None) -> None:
    """``ensemble/<name>.attempt.json``: written before the group's forecast starts and again when it ends."""
    path = folder / f"{name}.attempt.json"
    pending = path.with_name(path.name + ".part")
    pending.write_text(json.dumps({
        "schema": SCHEMA, "group": name, "out": str(out), "card": card, "log": str(log), "returncode": returncode,
        "members": {m["run_id"]: m["signature"] for m in members},
        "resumed": {m["run_id"]: m.get("restart_from") for m in members}}, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def _matching(member: Mapping[str, Any], known: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in known if row["members"].get(member["run_id"]) == member["signature"]]


def finished_before(member: Mapping[str, Any], known: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The newest attempt that already made this member's whole forecast, its frames still in their folder."""
    for row in reversed(_matching(member, known)):
        folder = Path(row["out"]) / member["run_id"]
        if row.get("returncode") == 0 and any(folder.rglob("*history*.nc")):
            return row
    return None


def resume_point(member: Mapping[str, Any], known: Sequence[Mapping[str, Any]]) -> Path | None:
    """The checkpoint this member goes on from: its newest one, unless an attempt already started from it and ended
    without a newer one (that member starts from hour 0). An attempt that never recorded its end (its machine went away)
    did not show the checkpoint to be unusable: the member goes on from it again. THE BREAKAGE THIS PREVENTS: a member
    whose machine went away twice before its next checkpoint ran again from hour 0."""
    rows = _matching(member, known)
    newest = latest_checkpoint(member, rows)
    if newest is None or any(row.get("resumed", {}).get(member["run_id"]) == str(newest)
                             and row.get("returncode") is not None for row in rows):
        return None
    return newest


def carry_frames(member: Mapping[str, Any], checkpoint: str | Path, into: Path,
                 known: Sequence[Mapping[str, Any]]) -> int:
    """Link (or copy) into ``into`` the frames the member made up to ``checkpoint``, with the files beside them, back
    through every attempt it was resumed from. A file the resumed forecast wrote itself is left alone."""
    carried = 0
    seen: set[str] = set()
    source: str | None = str(checkpoint)
    while source and source not in seen:
        seen.add(source)
        folder = Path(source).parent
        until = checkpoint_time(Path(source), member.get("start_time"))
        if until is None or not folder.is_dir() or not into.is_dir():
            break
        for path in sorted(folder.iterdir()):
            stamp = _FRAME_TIME.search(path.name)
            target = into / path.name
            if (stamp is None or not path.is_file() or path.name.startswith("checkpoint.") or target.exists()
                    or path.name.endswith((".part", ".partial", ".pre-restart"))
                    or datetime.strptime("{}_{}:{}:{}".format(*stamp.groups()), STAMP) > until):
                continue
            try:
                os.link(path, target)
            except OSError:
                shutil.copy2(path, target)
            carried += 1
        source = next((row["resumed"].get(member["run_id"]) for row in known
                       if Path(row["out"]) / member["run_id"] == folder and row.get("resumed")), None)
    return carried


def drop_checkpoints(member: Mapping[str, Any], known: Sequence[Mapping[str, Any]]) -> None:
    """Remove the checkpoints of a member whose forecast has ended well."""
    for row in _matching(member, known):
        for path in (Path(row["out"]) / member["run_id"]).glob("checkpoint.*.pkl"):
            remove_checkpoint(path)


class NewestOnly:
    """While a group runs, each member's older checkpoints are removed once a newer one is finished, so a member holds one
    at a time on disk, two while one is being written.

    A checkpoint named by its lead (``f024``) is finished when its ``.json`` receipt is there; one named by its valid time
    takes that name only when it is whole (checkpoint_io.write_checkpoint) and has no receipt. THE BREAKAGE THIS PREVENTS:
    waiting for that receipt, members on the default global physics kept every checkpoint they wrote."""

    def __init__(self, folders: Mapping[str, Path], start_times: Mapping[str, str], seconds: float = 20.0):
        self.folders, self.start_times, self.seconds = dict(folders), dict(start_times), seconds
        self.over = threading.Event()
        self.thread = threading.Thread(target=self._watch, name="hex-member-checkpoints", daemon=True)

    def __enter__(self) -> "NewestOnly":
        if self.folders:
            self.thread.start()
        return self

    def __exit__(self, *_error) -> None:
        self.over.set()
        if self.thread.is_alive():
            self.thread.join()

    def _watch(self) -> None:
        while not self.over.wait(self.seconds):
            self.sweep()

    def sweep(self) -> None:
        for run_id, folder in self.folders.items():
            done = [(checkpoint_time(path, self.start_times.get(run_id)), path) for path in folder.glob("checkpoint.*.pkl")
                    if path.name[len("checkpoint.")] not in "ft" or path.with_name(path.name + ".json").is_file()]
            done = sorted((item for item in done if item[0] is not None), key=lambda item: item[0])
            for _, path in done[:-1]:
                remove_checkpoint(path)


def own_checkpoints(argv: Sequence[str], hours: float, *, cells: int | None, levels: int | None, members: int,
                    folder: Path, environment: Mapping[str, str]) -> tuple[str | None, str | None]:
    """(the hours a group's members checkpoint at by themselves, a note when they do not and a reader should know).

    None without a note: the run is short, the caller set ``--checkpoint-hours``, or :data:`SWITCH` is 0. A disk without
    room for two checkpoints of every member of the group gets none, and says so: a full disk would stop the forecast."""
    if str(environment.get(SWITCH, "1")).strip() == "0" or any(
            str(word).partition("=")[0] == "--checkpoint-hours" for word in argv):
        return None, None
    due = checkpoint_hours(hours)
    if due is None or not cells:
        return due, None
    need = 2 * members * int(cells) * BYTES_PER_CELL * (int(levels or BYTES_LEVELS) / BYTES_LEVELS)
    try:
        free = shutil.disk_usage(folder).free
    except OSError:
        return due, None
    if free < need:
        return None, (f"no checkpoints: two for each of {members} members need {need / 1e9:.0f} GB and {folder} has "
                      f"{free / 1e9:.0f} GB free; a member that stops starts again from hour 0")
    return due, None

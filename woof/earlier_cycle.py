"""A late lead's hour from the cycle before: finishing a forecast a late source would stop.

``woof go CONFIG --when-late previous-cycle`` (``[fetch] when_late``, and
the same flag of ``woof fetch``).  A lead later than its budget is taken
from the newest earlier cycle that holds the same valid time (12Z f006 is
06Z f012) and stands in the run's folder under the lead's own name, with
its GRIB2 reference time and forecast time written for the run's cycle, so
the preparation reads one cycle.  Values are unchanged.  A lead that posts
in time is always the run's own.

The start is never taken from an earlier cycle: that is another run.

``<out>/posting/earlier-cycle.json`` names every such file with the cycle,
lead and URL it came from and its digest before and after the dates were
written; the fetch manifest and the lead's posted marker carry the same.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
from typing import Callable, Mapping

from woof.source_posting import POSTING_DIRNAME

STOP = "stop"
PREVIOUS_CYCLE = "previous-cycle"
WHEN_LATE = (STOP, PREVIOUS_CYCLE)

RECORD_NAME = "earlier-cycle.json"
RECORD_SCHEMA = "gpuwm.earlier-cycle-leads.v1"
#: The entry key that says a file came from another cycle.
ENTRY_KEY = "earlier_cycle"
#: Where a legacy transport puts an earlier cycle's lead before it is taken.
WORK_DIRNAME = "earlier-cycle"
#: How far back an earlier cycle is looked for.
SEARCH = timedelta(hours=24)

#: Hours in one GRIB2 forecast-time unit (code table 4.4), as (unit, per hour).
_UNIT_PER_HOUR = {0: 60, 1: 1, 13: 3600}
_HOURS_PER_UNIT = {2: 24, 10: 3, 11: 6, 12: 12}
#: Octet of the time-range unit in each product definition template (section
#: 4), counted from 1; the four octets after it are the forecast time.
_UNIT_OCTET = {**dict.fromkeys((*range(0, 16), 32, 33, 34, 51, 60, 61, 91), 18),
               **dict.fromkeys((40, 41, 42, 43), 20)}


class CannotStandIn(RuntimeError):
    """An earlier cycle's file could not be used for this run's hour."""


@dataclass(frozen=True)
class Earlier:
    """The earlier cycle's lead that holds a late lead's valid time."""

    cycle: datetime
    lead: int
    endpoint: str | None
    window: object

    def named(self) -> dict:
        return {"cycle": f"{self.cycle:%Y-%m-%dT%H}Z", "lead": self.lead}


def candidates(source: str, cycle: datetime, lead: int):
    """``(earlier cycle, its lead)`` of the same valid time, newest first."""

    from woof.source_cycles import cycle_grid_for

    grid = cycle_grid_for(source)
    if grid is None:
        return
    moment = grid.snap(cycle - timedelta(hours=1))
    while cycle - moment <= SEARCH:
        through = grid.horizon(moment)
        its_lead = int(lead) + int((cycle - moment) / timedelta(hours=1))
        if through is None or its_lead <= through:
            yield moment, its_lead
        moment = grid.snap(moment - timedelta(hours=1))


def find(window, lead: int, *, plan: Callable | None = None, probe=None,
         now=None, refused=()) -> Earlier | None:
    """The newest earlier cycle that holds ``lead``'s valid time whole, or ``None``.

    ``plan(cycle, lead)`` is the table route's plan of that one lead;
    ``refused`` the ``(cycle, lead)`` pairs whose transfer failed.
    """

    from woof import source_readiness as readiness

    for cycle, its_lead in candidates(window.source, window.cycle, lead):
        if (cycle, its_lead) in refused:
            continue
        try:
            its_window = readiness.Window(
                source=window.source, cycle=cycle, leads=(its_lead,),
                cadence=window.cadence, member=window.member,
                transport=window.transport, provider=window.provider,
                plan=None if window.plan is None else plan(cycle, its_lead),
                hours=0)
            answer = readiness.lead_answer(its_window, its_lead, probe=probe, now=now)
        except (KeyError, ValueError):
            # This cycle does not publish that lead.
            continue
        if answer["answer"] == readiness.POSTED:
            return Earlier(cycle, its_lead, answer.get("endpoint"), its_window)
    return None


# ---------------------------------------------------------------------------
# the dates in the file
# ---------------------------------------------------------------------------

def redate_grib2(path, reference: datetime) -> int:
    """Date every message of ``path`` from ``reference``; the valid times stay.

    Section 1 takes the new reference time and every section 4 a forecast
    time shorter by the difference.  Nothing else in the file is touched.
    Returns the number of messages.
    """

    path, count = Path(path), 0
    with path.open("r+b") as stream:
        size = os.fstat(stream.fileno()).st_size
        offset = 0
        while offset < size:
            stream.seek(offset)
            head = stream.read(16)
            if len(head) != 16 or head[:4] != b"GRIB" or head[7] != 2:
                raise CannotStandIn(f"{path.name} is not a GRIB2 file, so its dates cannot be written "
                                    "for another cycle")
            end = offset + int.from_bytes(head[8:16], "big")
            at, shift = offset + 16, None
            while at < end - 4:
                stream.seek(at)
                length, number = struct.unpack(">IB", stream.read(5))
                if length < 5 or at + length > end:
                    raise CannotStandIn(f"{path.name}: message {count} has a broken section {number}")
                if number == 1:
                    stream.seek(at + 12)
                    year, *rest = struct.unpack(">H5B", stream.read(7))
                    shift = reference - datetime(year, *rest)
                    stream.seek(at + 12)
                    stream.write(struct.pack(">H5B", reference.year, reference.month, reference.day,
                                             reference.hour, reference.minute, reference.second))
                elif number == 4:
                    _shorten(stream, at, shift, path.name)
                at += length
            count += 1
            offset = end
    return count


def _shorten(stream, at: int, shift: timedelta, name: str) -> None:
    stream.seek(at + 7)
    template = struct.unpack(">H", stream.read(2))[0]
    octet = _UNIT_OCTET.get(template)
    if octet is None:
        raise CannotStandIn(f"{name} has a record of GRIB2 product template 4.{template}, whose forecast time "
                            "this WOOF-ArWen does not write")
    stream.seek(at + octet - 1)
    unit, raw = struct.unpack(">BI", stream.read(5))
    hours = shift / timedelta(hours=1)
    if unit in _UNIT_PER_HOUR:
        off = hours * _UNIT_PER_HOUR[unit]
    elif unit in _HOURS_PER_UNIT:
        off = hours / _HOURS_PER_UNIT[unit]
    else:
        off = 0.5
    if off != int(off):
        raise CannotStandIn(f"{name} counts forecast time in a unit (code {unit}) that does not divide "
                            f"{hours:g} h")
    # GRIB2 integers are sign and magnitude; an interval may begin before
    # the cycle it is dated from.
    value = -(raw & 0x7FFFFFFF) if raw & 0x80000000 else raw
    value -= int(off)
    stream.seek(at + octet)
    stream.write(struct.pack(">I", (-value) | 0x80000000 if value < 0 else value))


def lead_name(name: str, *, cycle: datetime, lead: int, its_lead: int) -> str:
    """The earlier cycle's file name as the run's cycle and lead name it."""

    dated = re.sub(r"\.t\d\dz\.", f".t{cycle:%H}z.", name, count=1)
    parts = [match for match in re.finditer(r"f(\d{2,3})(?=\.|$)", dated)
             if int(match[1]) == int(its_lead)]
    if not parts:
        raise CannotStandIn(f"{name} does not name its forecast hour {its_lead}")
    spot = parts[-1]
    return f"{dated[:spot.start(1)]}{int(lead):0{len(spot[1])}d}{dated[spot.end(1):]}"


# ---------------------------------------------------------------------------
# what a folder holds
# ---------------------------------------------------------------------------

def _record_path(out) -> Path:
    return Path(out) / POSTING_DIRNAME / RECORD_NAME


def record(out) -> dict:
    """``{file name: entry}`` of the files here that came from an earlier cycle."""

    try:
        held = json.loads(_record_path(out).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    files = held.get("files") if isinstance(held, dict) else None
    return dict(files) if isinstance(files, dict) and held.get("schema") == RECORD_SCHEMA else {}


def origin(out, lead: int) -> dict | None:
    """``{"cycle", "lead"}`` a lead of this folder came from, or ``None`` for its own cycle's."""

    for entry in record(out).values():
        if entry.get("forecast_hour") == int(lead) and entry.get(ENTRY_KEY):
            return {key: entry[ENTRY_KEY][key] for key in ("cycle", "lead")}
    return None


def note(out, *, source: str, cycle: datetime, entries: Mapping[str, Mapping]) -> None:
    from woof.fetch_guard import atomic_write_text

    path = _record_path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps({
        "schema": RECORD_SCHEMA, "source": source, "cycle": f"{cycle:%Y-%m-%dT%H}Z",
        "files": {**record(out), **{name: dict(entry) for name, entry in entries.items()}},
    }, indent=2, sort_keys=True) + "\n")


def _digest(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def standing(out, name: str) -> dict | None:
    """The entry of a file here that came from an earlier cycle and is whole."""

    from woof.fetch import existing_file_digest

    entry, path = record(out).get(name), Path(out) / name
    if entry is None or not path.is_file() or existing_file_digest(path) != entry.get("sha256"):
        return None
    return {**entry, "downloaded": False}


def take_file(source_path, dest, entry: Mapping, *, earlier: Earlier, cycle: datetime) -> dict:
    """``source_path`` dated for ``cycle`` at ``dest``, and its receipt entry.

    Always a copy: a downloaded file may be a hard link to the copy every
    fetch on this computer shares.
    """

    source_path, dest = Path(source_path), Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        shutil.copyfile(source_path, part)
        redate_grib2(part, cycle)
        digest, size = _digest(part), part.stat().st_size
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)
    return {**{key: value for key, value in dict(entry).items() if key != "box_store"},
            "bytes": size, "sha256": digest,
            ENTRY_KEY: {**earlier.named(), "sha256": entry.get("sha256")}}


def take_lead(out, *, source: str, cycle: datetime, lead: int, earlier: Earlier,
              transfer: Callable[[Path], Path]) -> list[str]:
    """One lead of a legacy transport from ``earlier``, under the run's names.

    ``transfer(folder)`` fetches the earlier cycle's lead into ``folder`` and
    returns its manifest.  A lead already taken and whole is left as it is.
    """

    out = Path(out)
    held = [name for name, entry in record(out).items()
            if entry.get("forecast_hour") == int(lead) and standing(out, name) is not None]
    if held:
        return held
    work = out / POSTING_DIRNAME / WORK_DIRNAME / f"{earlier.cycle:%Y%m%d%H}f{earlier.lead:03d}"
    shutil.rmtree(work, ignore_errors=True)
    try:
        manifest = json.loads(Path(transfer(work)).read_text(encoding="utf-8"))
        entries = {}
        for entry in manifest.get("files") or ():
            if entry.get("forecast_hour") != earlier.lead:
                continue
            name = lead_name(entry["name"], cycle=cycle, lead=lead, its_lead=earlier.lead)
            if (out / name).exists():
                from woof.fetch_guard import quarantine
                quarantine(out / name)
            entries[name] = {**take_file(work / entry["name"], out / name, entry,
                                         earlier=earlier, cycle=cycle),
                             "name": name, "forecast_hour": int(lead)}
        if not entries:
            raise CannotStandIn(f"the {earlier.cycle:%Y-%m-%dT%H}Z fetch left no file of f{earlier.lead:03d}")
        note(out, source=source, cycle=cycle, entries=entries)
        return list(entries)
    finally:
        shutil.rmtree(work.parent, ignore_errors=True)


def set_aside(out, *, progress=print) -> None:
    """Move every such file out of a folder whose fetch reads its own cycle."""

    from woof.fetch_guard import quarantine

    out, moved = Path(out), []
    for name, entry in record(out).items():
        if (out / name).is_file():
            quarantine(out / name, tag="earlier-cycle")
            moved.append(name)
        lead = entry.get("forecast_hour")
        if lead is not None:
            (out / POSTING_DIRNAME / f"f{int(lead):03d}.json").unlink(missing_ok=True)
    _record_path(out).unlink(missing_ok=True)
    if moved:
        progress(f"fetch: {len(moved)} file{'s' if len(moved) != 1 else ''} in {out} came from an earlier cycle "
                 "for a late hour and moved aside; this fetch reads the run's own cycle")


def screen(examine: Callable, *, keep=None) -> Callable:
    """``examine`` without files from an earlier cycle, except in folder ``keep``."""

    def look(folder):
        found = examine(folder)
        if keep is None or Path(folder) != Path(keep):
            for name in [name for name, entry in found.usable.items() if (entry or {}).get(ENTRY_KEY)]:
                its = found.usable.pop(name)[ENTRY_KEY]
                found.refused[name] = (f"it is {its.get('cycle')} f{int(its.get('lead') or 0):03d}, taken for a "
                                       "late hour")
        return found

    return look


__all__ = ["CannotStandIn", "ENTRY_KEY", "Earlier", "PREVIOUS_CYCLE", "RECORD_NAME", "STOP", "WHEN_LATE",
           "candidates", "find", "lead_name", "note", "origin", "record", "redate_grib2", "screen", "set_aside",
           "standing", "take_file", "take_lead"]

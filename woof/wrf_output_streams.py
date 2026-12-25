"""A WRF namelist's field lists and extra output streams, in WOOF-ArWen's terms.

WRF chooses output variables with a text file named by
``&time_control iofields_filename``, one line per choice::

    -:h:0:QGRAUP,QSNOW          take these out of the history files (stream 0)
    +:h:7:T2,U10,V10,REFL_10CM  put these into auxiliary history stream 7

and writes stream 7 every ``auxhist7_interval``.  WOOF-ArWen has both: the
``output`` table of a domain says which variables its history files leave
out, and its ``quicklook`` table writes a short list of variables between
the full frames.  Named breakage: the importer noted these keys as ignored,
one line each in the middle of its report, and the forecast finished without
the files its author had asked for.

What has no counterpart comes back as a warning, which the import prints
last and the run doors print before the run starts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from math import gcd
from pathlib import Path
import re

from woof.io.history_selection import (
    HISTORY_VOCABULARY, PROJECTED_WIND_FIELDS, SCHEME_INTERNAL_FIELDS,
    STRUCTURAL_FIELDS, WIND_ROTATION_FIELDS)

#: WRF's Registry default of ``iofields_filename``.
NO_FIELD_FILE = "NONE_SPECIFIED"

#: Every spelling that belongs to an auxiliary HISTORY stream.
STREAM_KEY = re.compile(
    r"^(?:auxhist(?P<a>\d+)_|(?:io_form|frames_per)_auxhist(?P<b>\d+)$)")

_LINE = re.compile(r"^\s*([+-])\s*:\s*([hi])\s*:\s*(\d+)\s*:\s*(.*)$", re.I)

#: A stream whose interval neither divides the history interval nor is a
#: whole number of them is written in the quick-look stream at the largest
#: step that reaches both its times and the full frames, gcd(history,
#: stream).  Its times are all there; the frames between are extra.  These
#: bound the extra: the step stays at least five minutes (longer than a
#: model step at any WRF spacing below 60 km, so the alarm lands on a step)
#: and writes at most six frames for each one asked for.
SUPERSET_MIN_STEP_S = 300
SUPERSET_MAX_FRAMES_PER_ASKED = 6


@dataclass
class OutputStreams:
    """What each domain's TOML table gains, and what the user must hear."""

    #: ``output = {...}`` / ``quicklook = {...}`` lines, one list per domain.
    lines: list[list[str]]
    #: key -> what it became, for the import report.
    became: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    #: A field file was found and read.
    fields_read: bool = False


def stream_of(key: str) -> int | None:
    match = STREAM_KEY.match(key)
    return None if match is None else int(match["a"] or match["b"])


def read_field_file(path: Path) -> dict[int, tuple[list[str], list[str]]]:
    """``{history stream: (added names, removed names)}`` of one file."""
    streams: dict[int, tuple[list[str], list[str]]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _LINE.match(line)
        if match is None or match[2].lower() != "h":
            continue
        added, removed = streams.setdefault(int(match[3]), ([], []))
        target = added if match[1] == "+" else removed
        target += [name for name in
                   (part.strip().strip("'\"").upper() for part in match[4].split(","))
                   if name and name not in target]
    return streams


#: WRF writes these names in mixed case; the vocabulary keeps WRF's spelling.
_SPELLING = {name.upper(): name for name in HISTORY_VOCABULARY}


def _column(values, n: int, default):
    """Registry column: entries the namelist does not give keep the default."""
    values = list(values or [])[:n]
    return values + [default] * (n - len(values))


def _seconds(entries, stem: str, n: int) -> list[int]:
    """One stream alarm per domain, WRF's sum (set_timekeeping_alarms.m4)."""
    part = {unit: _column(entries.get(f"{stem}_{unit}"), n, 0) for unit in "dhms"}
    bare = _column(entries.get(stem), n, 0)
    out = []
    for i in range(n):
        values = [part[u][i] for u in "dhms"] + [bare[i]]
        if any(type(value) is not int or value < 0 for value in values):
            out.append(0)
            continue
        day, hour, minute, second, plain = values
        out.append(day * 86400 + hour * 3600 + (minute or plain) * 60 + second)
    return out


def _names(names) -> str:
    return ", ".join(names)


def _toml_list(names) -> str:
    return "[" + ", ".join(f'"{name}"' for name in names) + "]"


def _domains(ids) -> str:
    return ", ".join(f"d{i + 1:02d}" for i in ids)


def _window_notes(warn, stem, ids, opens, asked, stream) -> None:
    """What the user must hear about one stream's begin / end window.

    The window itself is written into the domain's ``quicklook`` table
    (``begin_s`` / ``end_s``).  What still differs from WRF is said: a
    begin that is not a whole number of the stream's intervals.  WRF's
    times are then begin + k * interval; WOOF-ArWen's quick-look times stay on
    the history lattice, so its first frame is the first lattice time at or
    after the begin.
    """
    for n in ids:
        start, seconds = opens[n], asked[n][stream]
        if start and start % seconds:
            warn(f"{stem}_begin of {start} s on d{n + 1:02d} is not a whole number of "
                 f"its {seconds} s interval: WRF writes it at begin + k * interval, "
                 "WOOF-ArWen at the stream's times on the history lattice from the "
                 "first one at or after the begin.")


def translate_streams(entries: dict[str, list], *, max_dom: int,
                      history_interval_s, directory: Path,
                      changing_cadence=()) -> OutputStreams:
    """Read the stream keys of ``&time_control`` (raw, one list per key).

    ``changing_cadence`` holds the domains (0-based) whose history interval
    changes during the run; the quick-look stream needs one interval.
    """
    result = OutputStreams([[] for _ in range(max_dom)])
    warn = result.warnings.append

    frames = _column(entries.get("frames_per_outfile"), max_dom, 1)
    several = [n for n, value in enumerate(frames) if type(value) is int and value > 1]
    if several:
        warn(f"frames_per_outfile = {max(frames[n] for n in several)}: WOOF-ArWen writes "
             "every output time as its own wrfout file.  To get WRF's one file: "
             "ncrcat wrfout_d01_* wrfout_d01_all.nc")

    # ---- the field files ------------------------------------------------
    fields: list[dict[int, tuple[list[str], list[str]]]] = [{} for _ in range(max_dom)]
    missing: dict[str, list[int]] = {}
    read: dict[str, dict] = {}
    for n, name in enumerate(_column(entries.get("iofields_filename"), max_dom,
                                     NO_FIELD_FILE)):
        name = str(name).strip()
        if not name or name.upper() == NO_FIELD_FILE:
            continue
        if name not in read:
            try:
                read[name] = read_field_file(Path(directory) / name)
            except OSError:
                read[name] = {}
                missing.setdefault(name, [])
        if name in missing:
            missing[name].append(n)
        else:
            result.fields_read = True
        fields[n] = read[name]
    for name, ids in missing.items():
        warn(f"iofields_filename = '{name}' is not beside the namelist, so "
             f"{_domains(ids)} write every variable.  Put the file there and "
             "import again, or list what to leave out under [output] history_drop.")

    # ---- stream 0: what the history files leave out -----------------------
    kept: dict[str, list[int]] = {}
    unknown: dict[str, list[int]] = {}
    # Fields the default history leaves out (they live inside a scheme) and this run's author asked for.
    internal: list[set[str]] = [set() for _ in range(max_dom)]
    drops: list[list[str]] = [[] for _ in range(max_dom)]
    for n in range(max_dom):
        added, removed = fields[n].get(0, ([], []))
        for name in added:
            if name not in _SPELLING:
                unknown.setdefault(name, []).append(n)
            elif _SPELLING[name] in SCHEME_INTERNAL_FIELDS:
                internal[n].add(_SPELLING[name])
        drop = [_SPELLING[name] for name in removed if name in _SPELLING]
        needed = set(STRUCTURAL_FIELDS)
        if PROJECTED_WIND_FIELDS - set(drop):
            needed |= WIND_ROTATION_FIELDS
        for name in drop:
            if name in needed:
                kept.setdefault(name, []).append(n)
        drops[n] = [name for name in drop if name not in needed]
    if kept:
        warn(f"the field file takes {_names(sorted(kept))} out of the history; "
             "WOOF-ArWen keeps them, because no program can place the other fields "
             "without them.")

    # ---- the other streams ------------------------------------------------
    numbers = sorted({stream_of(key) for key in entries} - {None})
    asked: list[dict[int, int]] = [{} for _ in range(max_dom)]
    for stream in numbers:
        stem = f"auxhist{stream}"
        form = _column(entries.get(f"io_form_{stem}"), 1, 0)[0]
        every = _seconds(entries, f"{stem}_interval", max_dom)
        for n, seconds in enumerate(every):
            if seconds and form:
                asked[n][stream] = seconds
        if any(every) and not form:
            result.became[stem] = ""
    silent: dict[tuple[int, str], list[int]] = {}
    # Each stream's window on each domain (WRF's auxhistN_begin / _end,
    # seconds from the domain's start; 0 means none).
    opens = {stream: _seconds(entries, f"auxhist{stream}_begin", max_dom)
             for stream in numbers}
    closes = {stream: _seconds(entries, f"auxhist{stream}_end", max_dom)
              for stream in numbers}
    for n in range(max_dom):
        full = int(history_interval_s[n]) if float(history_interval_s[n]).is_integer() else None
        between: list[int] = []
        names: list[str] = []
        windows: list[tuple[int, int | None]] = []
        for stream, seconds in asked[n].items():
            wanted = fields[n].get(stream, ([], []))[0]
            for name in wanted:
                if name not in _SPELLING:
                    unknown.setdefault(name, []).append(n)
            wanted = [_SPELLING[name] for name in wanted if name in _SPELLING]
            if not wanted:
                silent.setdefault((stream, "nothing"), []).append(n)
            elif full and seconds % full == 0:
                # Every stream time is a history time, and a history file
                # holds every variable the field file has not taken out.
                internal[n] |= SCHEME_INTERNAL_FIELDS & set(wanted)
                silent.setdefault((stream, "history"), []).append(n)
            elif full and full % seconds == 0 and n not in changing_cadence:
                between.append(seconds)
                names += [name for name in wanted if name not in names]
                windows.append((opens[stream][n], closes[stream][n] or None))
                silent.setdefault((stream, "quicklook"), []).append(n)
            elif (full and n not in changing_cadence
                  and gcd(full, seconds) >= SUPERSET_MIN_STEP_S
                  and seconds // gcd(full, seconds) <= SUPERSET_MAX_FRAMES_PER_ASKED):
                between.append(gcd(full, seconds))
                names += [name for name in wanted if name not in names]
                windows.append((opens[stream][n], closes[stream][n] or None))
                silent.setdefault((stream, "superset"), []).append(n)
            else:
                silent.setdefault((stream, "cadence"), []).append(n)
        drop = drops[n]
        wanted = internal[n] - set(drop)
        if wanted:
            # The whole inventory, less what was taken out and the fields of this kind nobody asked for.
            drop = drop + sorted(SCHEME_INTERNAL_FIELDS - wanted - set(drop))
        if drop or wanted:
            result.lines[n].append("output = { " + ('preset = "full", ' if wanted else "")
                                   + f"history_drop = {_toml_list(drop)} }}")
        if between:
            every = between[0]
            for seconds in between[1:]:
                every = gcd(every, seconds)
            # One quick-look stream holds every stream of this domain, so its
            # window is the span of theirs: from the earliest begin to the
            # latest end (no end if any stream has none).
            begin = min(start for start, _ in windows)
            ends = [stop for _, stop in windows]
            end = None if None in ends else max(ends)
            window = ((f", begin_s = {float(begin)}" if begin else "")
                      + ("" if end is None else f", end_s = {float(end)}"))
            result.lines[n].append(
                f"quicklook = {{ every_s = {float(every)}, "
                f"history_vars = {_toml_list(names)}{window} }}")
    for (stream, kind), ids in silent.items():
        stem = f"auxhist{stream}"
        where = _domains(ids)
        if kind == "quicklook":
            result.became[stem] = (
                f"the quick-look stream of {where}: quicklook/wrfout_dNN_<time>")
            _window_notes(warn, stem, ids, opens[stream], asked, stream)
        elif kind == "superset":
            seconds = asked[ids[0]][stream]
            step = gcd(int(history_interval_s[ids[0]]), seconds)
            result.became[stem] = (
                f"the quick-look stream of {where}: quicklook/wrfout_dNN_<time>, "
                f"every {step} s, which holds its {seconds} s times")
            warn(f"{stem} every {seconds} s does not divide the history interval "
                 f"of {Fraction(str(history_interval_s[ids[0]]))} s on {where}: its "
                 f"fields are written every {step} s, at each of its times and "
                 "between them.")
            _window_notes(warn, stem, ids, opens[stream], asked, stream)
        elif kind == "history":
            result.became[stem] = (
                f"the wrfout files of {where}, which hold its fields at the same times")
        elif kind == "nothing":
            warn(f"{stem} is not written on {where}: no field file "
                 "(iofields_filename) gives it a variable WOOF-ArWen writes.  To add "
                 "a short list between the full frames, put quicklook = "
                 "{ every_s = 300, history_vars = [\"T2\", \"U10\", \"V10\"] } "
                 "in the [[domain]] table.")
        else:
            seconds = asked[ids[0]][stream]
            warn(f"{stem} is not written on {where}: its interval of {seconds} s "
                 "does not divide the history interval of "
                 f"{Fraction(str(history_interval_s[ids[0]]))} s, or that interval "
                 "changes during the run.  Its fields are in the wrfout files at "
                 "the history times.")
    if unknown:
        warn(f"the field file asks for {_names(sorted(unknown))}, which WOOF-ArWen "
             "does not write.  docs/public/OUTPUT-VARIABLES.md lists what it does.")
    result.became = {stem: said for stem, said in result.became.items() if said}
    return result

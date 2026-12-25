"""The repairs of the start and edge programs' own text that a plain start asks for, by name.

``rw_mpas_init_v831``, ``rw_mpas_init`` and ``rw_mpas_lbc`` are word-for-word ports of NOAA's and NCAR's
``init_atmosphere``. Where that text is wrong for the forecast, the program holds the repair under a name
(``rw_mpas::corrections``) and runs it only for a job that names it. hex names every one of them; strict numerics and a
run in exact mode name none, so the proof modes keep the original's bytes. ``WOOF_HEX_START_REPAIRS`` is ``all``,
``none`` or the names to take, with commas. Edge files take the repairs of the air column and of cloud ice that the start
beside them took: an edge that is right and a start that is not would meet with a step in pressure.

A program from before a repair is asked only for what it has, and the start says on stderr what stays wrong.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable, NamedTuple


class Correction(NamedTuple):
    """One repair: what a start without it has wrong, and whether the edge files take it too."""
    without: str
    edges: bool = False


#: In the order the program runs them. ``docs/start-corrections.md`` has the measurements behind each.
CORRECTIONS: dict[str, Correction] = {
    "ground_pressure": Correction("the pressure over hills is up to 0.7 hPa too low when the source has few levels near "
                                  "the ground (AIFS, IFS, ICON)", edges=True),
    "level_humidity": Correction("the air between such a source's levels is too moist", edges=True),
    "ground_air": Correction("such a source's own 2 m temperature and dew point and 10 m wind are not used, so valleys "
                             "start too warm at dawn and the lowest layers too dry or too moist", edges=True),
    "level_updraught": Correction("the starting updraught over hills has the wrong sign"),
    "lake_ice_share": Correction("a lake that starts frozen has an ice share of 0, keeps its skin temperature all run "
                                 "and loses its snow"),
    "tempo_graupel": Correction("graupel starts without a number and a volume, and the first step makes all of it "
                                "5 mm across"),
    "ice_number": Correction("cloud ice from a source that gives its mass alone (GFS, HRRR over Alaska) gets crystals three "
                             "times too wide and turns into snow within the hour", edges=True),
}
#: ``rw_mpas_init`` and ``rw_mpas_lbc`` take the names in one word after this flag.
FLAG = "--corrections"
#: The only one that is the RRFS producer's alone: MPAS-A's own start holds no graupel number.
PRODUCER_ONLY = ("tempo_graupel",)
#: The line of a start's receipt that says what it took.
RECEIPT = "start_corrections"
ENV = "WOOF_HEX_START_REPAIRS"


def environment(mode: str | None) -> dict[str, str]:
    """What a command that makes the start and the forecast sets for its stages: exact mode takes the original program's
    text, unless the caller has named a choice."""
    return {ENV: "none"} if mode == "exact" and not os.environ.get(ENV, "").strip() else {}


def wanted(*, producer: bool = False) -> list[str]:
    """What a start made now asks for: every repair of its route, or what ``WOOF_HEX_START_REPAIRS`` says; none under
    strict numerics."""
    from . import numerics
    said = os.environ.get(ENV, "").strip().lower()
    names = {"": set(CORRECTIONS), "all": set(CORRECTIONS), "none": set()}.get(said)
    if names is None:
        names = {word.strip() for word in said.split(",") if word.strip()}
        if unknown := sorted(names - set(CORRECTIONS)):
            raise ValueError(f"{ENV} names {', '.join(unknown)}; it is all, none or some of {', '.join(CORRECTIONS)}")
    if numerics.is_strict():
        return []
    return [name for name in CORRECTIONS if name in names and (producer or name not in PRODUCER_ONLY)]


def wanted_at_the_edges(start: str | Path) -> list[str]:
    """What the edge files beside ``start`` ask for: what its receipt says it took, else what a start made now would."""
    try:
        record = json.loads(Path(f"{start}.provenance.json").read_text(encoding="utf-8"))
        took = (record.get(RECEIPT) or {}).get("applied", ()) if isinstance(record, dict) else None
    except (OSError, ValueError, AttributeError):
        took = None
    names = wanted()
    return [name for name in names if CORRECTIONS[name].edges and (took is None or name in took)]


def taken(program: str | Path, names: Iterable[str], known: Iterable[str]) -> list[str]:
    """``names`` that ``program`` has among its ``known`` ones; the others are named on stderr with what stays wrong."""
    names, known = list(names), set(known)
    missing = [name for name in names if name not in known]
    if missing:
        print(f"WARNING {program} is from before {len(missing)} repair{'s' if len(missing) > 1 else ''} of the start: "
              + "; ".join(f"{name} ({CORRECTIONS[name].without})" for name in missing)
              + ". Fetch this release's programs (woof fetch-bridges)", file=sys.stderr, flush=True)
    return [name for name in names if name in known]


def record(asked: Iterable[str], applied: Iterable[str]) -> dict[str, Any]:
    """The receipt's line."""
    asked, applied = list(asked), list(applied)
    line: dict[str, Any] = {"applied": applied}
    if missing := [name for name in asked if name not in applied]:
        line["missing"] = {name: CORRECTIONS[name].without for name in missing}
    if not asked:
        line["reason"] = f"strict numerics, exact mode or {ENV}: the original program's text"
    return line


def for_program(program: str | Path, names: Iterable[str], usage: str | None = None) -> tuple[list[str], list[str]]:
    """``(argv, applied)`` for ``rw_mpas_init`` or ``rw_mpas_lbc``, by what its usage names.

    THE BREAKAGE THE QUESTION PREVENTS: both programs pass over a word they do not know, so an older one would leave the
    repair out without a sign."""
    names = list(names)
    if not names:
        return [], []
    if usage is None:
        probe = subprocess.run([str(program), "--help"], capture_output=True, text=True, timeout=60)
        usage = (probe.stdout or "") + (probe.stderr or "")
    applied = taken(program, names, [name for name in names if FLAG in usage and name in usage])
    return ([FLAG, ",".join(applied)] if applied else []), applied

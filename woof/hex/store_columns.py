"""Native model-level columns for a hex run's level planes: the column companion that cross sections and native
soundings read (``columns/``, schema ``woof-wxcolumns/1``), written beside the run's ``levels/`` in its tile folder.

    python -m woof.hex.store_columns TILE_FOLDER [--zgrid FILE] [--mesh FILE] [--follow] [--until-hour 24]
    woof hex levels RUN --tiles-root DIR --columns          (the integration's switch, beside --levels)

Off by default: only a run asked for columns gets them; a plain ``globe``, ``tiles`` or ``levels`` writes no
``columns/``. Everything is done in Rust by ``rw_mpas_columns`` (heights, write, presets, style, index); this module
only finds the hours whose level planes are whole and runs it, in the level writer's order:

1. ``heights`` once a run (the run's zgrid as ``columns/static/zgrid.wcx``);
2. for each whole level hour (``levels/hours/HHH.json``) with no ``columns/hours/HHH.json``: ``write`` (which writes
   the index again), then ``presets`` when the mesh's grid file is at hand;
3. then ``style`` (the section and sounding styles, from every whole hour of the level planes) and ``index``.

A run whose level planes lack a field the sections only draw (reflectivity, the water fields, relative humidity: the
MPAS-physics route's history holds no 3-D reflectivity) gets its columns without it, named in the answer; a run
whose planes lack a field a sounding or a section is made from (:data:`CORE_FIELDS`) is refused by name.

With ``follow`` it does this as the level planes' hours land, until ``until_hour`` is whole or none has come for
``idle_minutes``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

COLUMNS_DIR = "columns"
INDEX_FILE = "columns/index.json"
EXE = "rw_mpas_columns"
#: rw-columns' ``COLUMN_FIELDS``, in its order: what ``write`` writes when it is not given ``--fields``
#: (docs/s2s/engine-patches/0017-renderer-globe-line.patch; a test holds the two the same).
COLUMN_FIELDS = ("temperature", "theta", "u", "v", "w", "rh", "qv", "pressure", "qc", "qi", "qs", "qr", "qg",
                 "reflectivity")
#: The fields no column set goes without: a sounding's inputs (rw-columns ``cell_inputs``: pressure, temperature, qv,
#: u, v, w) and the fields whose section styles are made from the level stats (theta, u, v, w, qv, pressure,
#: temperature), without which ``style`` refuses.
CORE_FIELDS = ("temperature", "theta", "u", "v", "w", "qv", "pressure")


class ColumnsError(RuntimeError):
    pass


def find_exe(explicit: str | None = None, *beside: Path | str | None) -> Path:
    """``rw_mpas_columns``: as given, ``RW_MPAS_COLUMNS``, the ladder's other names, this distribution's
    ``woof/hex/libexec`` and woof's bridges (woof.hex.engines), beside another engine program, or on PATH.

    THE BREAKAGE THIS PREVENTS (hex 0.7.0 candidate): the columns door was called with no program beside it and
    looked only at the environment and PATH, so a wheel carrying rw_mpas_columns in woof/hex/libexec refused every
    ``--columns`` run it was not handed one."""

    if explicit:
        return Path(explicit)
    env = os.environ.get("RW_MPAS_COLUMNS")
    if env:
        return Path(env)
    from . import engines
    found, _where = engines.locate(engines.COLUMNS)
    if found is not None:
        return Path(found)
    for other in beside:
        if other and Path(other).with_name(EXE).is_file():
            return Path(other).with_name(EXE)
    for name in ("RW_MPAS_LEVELS", "RW_WXTILES"):
        other = os.environ.get(name)
        if other and Path(other).with_name(EXE).is_file():
            return Path(other).with_name(EXE)
    on_path = shutil.which(EXE)
    if on_path:
        return Path(on_path)
    raise ColumnsError(f"no {EXE}: name it with --columns-exe or RW_MPAS_COLUMNS, or put it on PATH")


def whole_level_hours(out: Path) -> list[int]:
    """The hours whose level planes are whole (their marker parses and names its hour); never a dot file."""

    hours = []
    folder = out / "levels" / "hours"
    if not folder.is_dir():
        return hours
    for p in folder.glob("*.json"):
        if p.name.startswith("."):
            continue
        try:
            hour = int(p.stem)
            if json.loads(p.read_text(encoding="utf-8")).get("hour") != hour:
                continue
        except (OSError, ValueError):
            continue
        hours.append(hour)
    return sorted(hours)


def offered_fields(out: Path) -> tuple[list[str], list[str]]:
    """``(fields, absent)``: the :data:`COLUMN_FIELDS` the level planes offer (``levels/index.json``), in order, and
    the ones they do not. A field of :data:`CORE_FIELDS` that is absent is refused by name.

    THE BREAKAGE THIS PREVENTS (hex 0.7.0 candidate, the 60 km run of the default MPAS-physics route): that history
    holds no 3-D reflectivity, so its level planes have none, and ``write`` (every column field unless told) refused
    the whole hour; the sections and soundings of the route most runs take were never written."""

    try:
        index = json.loads((out / "levels" / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ColumnsError(f"{out / 'levels' / 'index.json'} is unreadable: {e}") from e
    have = {f.get("id") for f in index.get("fields") or [] if isinstance(f, dict)}
    absent = [f for f in COLUMN_FIELDS if f not in have]
    missing = [f for f in CORE_FIELDS if f in absent]
    if missing:
        raise ColumnsError(f"the level planes offer no {', '.join(missing)}: a sounding or section is made from "
                           f"{'it' if len(missing) == 1 else 'them'}, so no columns are written")
    return [f for f in COLUMN_FIELDS if f in have], absent


def columned_hours(out: Path) -> set[int]:
    folder = out / COLUMNS_DIR / "hours"
    found = set()
    if folder.is_dir():
        for p in folder.glob("*.json"):
            if not p.name.startswith(".") and p.stem.isdigit():
                found.add(int(p.stem))
    return found


def _run(command: list, log) -> tuple[int, str]:
    print("COLUMNS " + " ".join(str(c) for c in command[:2]) + " ...", flush=True)
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True)  # noqa: S603 -- the engine's own
    text = (done.stdout or "") + (done.stderr or "")
    if log is not None:
        log.write(text + "\n")
        log.flush()
    for line in (done.stderr or "").splitlines():
        if line.startswith("rw_mpas_columns:"):
            print(line, flush=True)
    return done.returncode, text


def write_columns(out: Path, *, zgrid: str | None = None, mesh: str | None = None, hours: set[int] | None = None,
                  threads: int | None = None, exe: str | None = None, wasm: str | None = None, again: bool = False,
                  follow: bool = False, until_hour: int | None = None, idle_minutes: float = 360.0,
                  poll_seconds: float = 30.0) -> dict:
    """Columns for the tile folder ``out``'s whole level hours. Returns what was done: ``failed`` by hour,
    ``steps_failed`` by step (``style``, ``index``), ``absent`` the column fields the level planes do not offer."""

    out = Path(out)
    if not (out / "levels" / "index.json").is_file():
        raise ColumnsError(f"{out} has no level planes (levels/index.json): columns are made from them")
    cexe = find_exe(exe)
    fields, absent = offered_fields(out)
    # Every field offered: the command the writer always took. Otherwise the ones there are, by name.
    only = ["--fields", ",".join(fields)] if absent else []
    if absent:
        print(f"COLUMNS without {', '.join(absent)}: the level planes offer none (the history holds no such field)",
              flush=True)
    (out / COLUMNS_DIR).mkdir(parents=True, exist_ok=True)
    log = open(out / COLUMNS_DIR / "columns.log", "a", encoding="utf-8")
    started = time.monotonic()
    done: list[int] = []
    failed: dict[int, str] = {}
    steps_failed: dict[str, str] = {}
    presets: list[int] = []
    tail = ["--threads", str(threads)] if threads else []
    try:
        if not (out / COLUMNS_DIR / "static" / "zgrid.wcx").is_file():
            if not zgrid:
                raise ColumnsError("the run's interface heights are not written yet: name its zgrid with --zgrid")
            code, text = _run([cexe, "heights", "--root", out, "--zgrid", zgrid] + tail, log)
            if code != 0:
                raise ColumnsError(f"rw_mpas_columns heights failed: {text.strip()[-400:]}")
        last_new = time.monotonic()
        while True:
            have = columned_hours(out)
            todo = [h for h in whole_level_hours(out)
                    if (hours is None or h in hours) and h not in failed and h not in done and (again or h not in have)]
            for hour in todo:
                code, text = _run([cexe, "write", "--root", out, "--hour", hour] + only + (["--force"] if again else [])
                                  + tail, log)
                if code != 0:
                    failed[hour] = text.strip()[-400:]
                    continue
                done.append(hour)
                if mesh:
                    code, text = _run([cexe, "presets", "--root", out, "--hour", hour, "--mesh", mesh] + tail, log)
                    if code == 0:
                        presets.append(hour)
                    else:
                        failed[hour] = "presets: " + text.strip()[-400:]
                last_new = time.monotonic()
            if todo:
                code, text = _run([cexe, "style", "--root", out] + tail, log)
                if code != 0:
                    steps_failed["style"] = text.strip()[-400:]
                code, text = _run([cexe, "index", "--root", out] + (["--wasm", wasm] if wasm else []), log)
                if code != 0:
                    steps_failed["index"] = text.strip()[-400:]
            if not follow:
                break
            if until_hour is not None and until_hour in columned_hours(out):
                break
            if time.monotonic() - last_new > idle_minutes * 60.0:
                break
            time.sleep(poll_seconds)
    finally:
        log.close()
    index = {}
    try:
        index = json.loads((out / INDEX_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return {"out": str(out), "hours_done": sorted(done), "presets": sorted(presets), "failed": failed,
            "steps_failed": steps_failed, "absent": absent,
            "hours_whole": index.get("hoursWhole", []), "bytes": index.get("bytes"),
            "fields": len(index.get("fields") or []), "seconds": round(time.monotonic() - started, 1)}


def summary_line(s: dict) -> str:
    """The one line a columns pass ends with: failed hours by number and failed steps by name (never as hours)."""

    tail = ""
    if s["failed"]:
        tail += f"; failed hours {sorted(s['failed'])}"
    if s.get("steps_failed"):
        tail += f"; failed {', '.join(sorted(s['steps_failed']))}"
    if s.get("absent"):
        tail += f"; without {', '.join(s['absent'])}"
    return (f"COLUMNS {s['out']}: {len(s['hours_whole'])} hours whole, {s['fields']} fields, {s['bytes']} bytes, "
            f"{s['seconds']} s" + tail)


def add_columns_arguments(parser) -> None:
    """``--columns`` beside ``--levels`` (placed by the integration): off unless given."""

    parser.add_argument("--columns", action="store_true",
                        help="also write the level planes' column companion (cross sections and native soundings "
                             "read it): about 0.8 GB an hour at 20 km, 127 levels, so off by default")
    parser.add_argument("--columns-exe", default=None, metavar="FILE", help="rw_mpas_columns (default: beside the "
                        "level writer)")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m woof.hex.store_columns", description=__doc__.split("\n\n")[0])
    p.add_argument("out", metavar="TILE_FOLDER", help="the run's tile folder (holding levels/)")
    p.add_argument("--zgrid", default=None, help="the run's zgrid file (once, for the interface heights)")
    p.add_argument("--mesh", default=None, help="the mesh's grid file (for the jet and front paths)")
    p.add_argument("--hours", default=None, help="only these hours: 0,6,12 or 0-24")
    p.add_argument("--cpu-threads", type=int, default=None)
    p.add_argument("--columns-exe", default=None)
    p.add_argument("--wasm", default=None, help="the sounding module to carry with the run")
    p.add_argument("--again", action="store_true", help="write again hours already whole")
    p.add_argument("--follow", action="store_true", help="write each hour as its level planes land")
    p.add_argument("--until-hour", type=int, default=None)
    p.add_argument("--idle-minutes", type=float, default=360.0)
    p.add_argument("--poll-seconds", type=float, default=30.0, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    hours = None
    if a.hours:
        hours = set()
        for part in a.hours.split(","):
            lo, _, hi = part.partition("-")
            hours.update(range(int(lo), int(hi or lo) + 1))
    try:
        s = write_columns(Path(a.out), zgrid=a.zgrid, mesh=a.mesh, hours=hours, threads=a.cpu_threads,
                          exe=a.columns_exe, wasm=a.wasm, again=a.again, follow=a.follow, until_hour=a.until_hour,
                          idle_minutes=a.idle_minutes, poll_seconds=a.poll_seconds)
    except ColumnsError as e:
        print(f"columns: {e}", file=sys.stderr)
        return 1
    print(summary_line(s), flush=True)
    return 0 if not (s["failed"] or s["steps_failed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

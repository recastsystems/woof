"""``woof bench report``: seconds per forecast hour from a finished run's own files.

It runs nothing and changes no forecast; no forecast path imports this module.  It reads the files a
``woof go`` run leaves in its output folder and prints the statistics the published benchmark rows are
measured by, with the inputs it read:

* ``second-half`` (the default): wall time from the middle step record of the run's ``progress.jsonl`` to the
  last, divided by the forecast hours between them (3600/dt steps an hour).  On a 2 h run this is the wall of
  forecast hour 2, start-up and the first hour's warm-up left out: the statistic of the one-card and multi-card
  rows of the benchmark recipe, ``docs/benchmarks.md``.
* ``--hours A-B``: wall from the last step of forecast hour A-1 to the last step of hour B, divided by
  B-A+1, and the wall of each hour in the window: the statistic of the 48 h row (hours 2-48).

Beside the statistic it prints what the run itself recorded: the wall over every step after the first,
forecast plus io (``report.json``), launch to done (the closing line ``woof go`` appends to the run's
``launch.log``, or a captured go output named with ``--log``), cards, grid, time step, numerics mode and the
installed version that ran.  Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA = "gpuwm.bench-report/v1"
_LAUNCH_TO_DONE = re.compile(r"^go: launch to done (\d+)m (\d+)s", re.M)
_LOG_NAMES = ("launch.log", "run.log")
_SMALL_JSON_BYTES = 64 << 20


class BenchRefusal(Exception):
    """The run lacks what the statistic needs; the message names what is missing."""


# ----------------------------------------------------------------------------------------- the run's files


def _skip(path: Path, run: Path) -> bool:
    # A prepared bundle inside the run folder carries the preparation's own receipts.
    return "prepared" in path.relative_to(run).parts


def _find(run: Path, name: str) -> Path | None:
    """``name`` in the run: the forecast's own folder first (``chain/run``), then the run folder, then anywhere
    below it outside a prepared bundle, first in sorted order."""

    for candidate in (run / "chain" / "run" / name, run / name):
        if candidate.is_file():
            return candidate
    found = sorted(p for p in run.rglob(name) if p.is_file() and not _skip(p, run))
    return found[0] if found else None


def _load_json(path: Path | None) -> Any:
    if path is None or path.stat().st_size > _SMALL_JSON_BYTES:
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue  # a line cut by a killed writer
        if isinstance(record, dict):
            records.append(record)
    return records


def _dig(obj: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(obj, dict) or key not in obj:
            return None
        obj = obj[key]
    return obj


def step_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The step records of the root domain, ordered by step (records without a domain count as the root)."""

    steps = [r for r in records if "step" in r and "emitted_unix_ms" in r
             and r.get("domain", 1) in (1, "1", "d01")]
    return sorted(steps, key=lambda r: r["step"])


def _dt_from_steps(steps: list[dict[str, Any]]) -> float | None:
    for r in steps:
        if r.get("model_seconds") and r.get("step"):
            return float(r["model_seconds"]) / float(r["step"])
    return None


# ----------------------------------------------------------------------------------------- the statistics


def _model_seconds(steps: list[dict[str, Any]]) -> bool:
    """True when every root step record carries its model time (gpuwm.step-log/v4): the hours a stretch of steps
    covers are then read from the records, not counted as steps x dt. On a fixed clock the two are the same number;
    on the adaptive clock the step changes all run and only the records say how much model time passed.

    THE BREAKAGE THIS PREVENTS (11 Dec 2026, a 3 -> 1 km HRRR-suite area on the adaptive clock, RTX 5090): the root's
    first step is 15 s and its mean step 23.5 s, so counting steps at 3600/15 an hour told 52.9 s per forecast hour
    where hour 2 took 33.6 s of wall, and --hours 2-2 refused ("the run's step records end at forecast hour 1")."""

    return bool(steps) and all(isinstance(r.get("model_seconds"), (int, float)) for r in steps)


def _per_hour(a: dict[str, Any], z: dict[str, Any], spf: float, *, model_time: bool = False) -> float:
    if model_time:
        return (z["emitted_unix_ms"] - a["emitted_unix_ms"]) / 1000 / (
            (float(z["model_seconds"]) - float(a["model_seconds"])) / 3600.0)
    return (z["emitted_unix_ms"] - a["emitted_unix_ms"]) / 1000 / ((z["step"] - a["step"]) / spf)


def second_half(steps: list[dict[str, Any]], dt: float) -> dict[str, Any]:
    """Wall from the middle step record to the last, per forecast hour."""

    if len(steps) < 4:
        raise BenchRefusal(f"second-half needs at least 4 step records in progress.jsonl; the run has {len(steps)}")
    spf = 3600.0 / dt
    a, z = steps[len(steps) // 2], steps[-1]
    b = steps[1]
    timed = _model_seconds(steps)
    s = _per_hour(a, z, spf, model_time=timed)
    return {"statistic": "second-half", "s_per_fh": round(s, 3),
            "s_per_fh_after_first_step": round(_per_hour(b, z, spf, model_time=timed), 3),
            "x_real_time": round(3600 / round(s, 3), 2),
            "step_range": [a["step"], z["step"]],
            "model_hours": round(((float(z["model_seconds"]) - float(a["model_seconds"])) / 3600.0) if timed
                                 else (z["step"] - a["step"]) / spf, 4),
            "timed": f"wall from the middle step record (step {a['step']}) to the last (step {z['step']}), "
                     "per forecast hour"}


def hour_window(steps: list[dict[str, Any]], dt: float, first: int, last: int) -> dict[str, Any]:
    """Wall from the last step of hour first-1 to the last step of hour last, / (last - first + 1)."""

    if first < 1 or last < first:
        raise BenchRefusal(f"--hours {first}-{last}: give A-B with 1 <= A <= B")
    if _model_seconds(steps):
        return _hour_window_by_model_time(steps, first, last)
    spf = round(3600 / dt)
    if abs(spf * dt - 3600) > 1e-6:
        raise BenchRefusal(f"--hours needs a time step that divides the hour; dt {dt:g} s does not")
    at = {r["step"]: r["emitted_unix_ms"] for r in steps}
    run_hours = max(at) // spf
    if last > run_hours:
        raise BenchRefusal(f"--hours {first}-{last}: the run's step records end at forecast hour {run_hours} "
                           f"(step {max(at)} at dt {dt:g} s)")
    walls = []
    for hour in range(first, last + 1):
        a, z = (hour - 1) * spf, hour * spf
        if z not in at or (a not in at and hour > 1):
            raise BenchRefusal(f"--hours {first}-{last}: progress.jsonl has no record of step {a if z in at else z}")
        t0 = at[a] if a in at else at[min(at)]
        walls.append({"hour": hour, "wall_s": round((at[z] - t0) / 1000, 3)})
    # Telescoped, not averaged: the same number as the mean of the hourly walls, without their rounding.
    start = (first - 1) * spf
    t0 = at[start] if start in at else at[min(at)]
    s = (at[last * spf] - t0) / 1000 / (last - first + 1)
    return {"statistic": "hours", "s_per_fh": round(s, 3), "x_real_time": round(3600 / round(s, 3), 2),
            "step_range": [start if start in at else min(at), last * spf], "hours": [first, last],
            "per_hour": walls,
            "timed": f"wall from the last step of hour {first - 1} to the last step of hour {last}, "
                     "per forecast hour"}


def _hour_window_by_model_time(steps: list[dict[str, Any]], first: int, last: int) -> dict[str, Any]:
    """hour_window read from the records' model time: each hour ends at the root's first record at or past it (the
    adaptive clock lands on every hour, so that record is the hour). Equal to the step count on a fixed clock."""

    ends: dict[int, dict[str, Any]] = {}
    for r in steps:
        hour = int(float(r["model_seconds"]) // 3600 + 1e-9)
        ends.setdefault(hour, r)
    run_hours = max(ends)
    if last > run_hours:
        z = steps[-1]
        raise BenchRefusal(f"--hours {first}-{last}: the run's step records end at forecast hour {run_hours} "
                           f"(step {z['step']} at model second {float(z['model_seconds']):g})")
    walls = []
    for hour in range(first, last + 1):
        if hour not in ends:
            raise BenchRefusal(f"--hours {first}-{last}: progress.jsonl has no record at forecast hour {hour}")
        t0 = ends[hour - 1] if hour - 1 in ends else steps[0]
        walls.append({"hour": hour, "wall_s": round((ends[hour]["emitted_unix_ms"] - t0["emitted_unix_ms"]) / 1000, 3)})
    start = ends[first - 1] if first - 1 in ends else steps[0]
    s = (ends[last]["emitted_unix_ms"] - start["emitted_unix_ms"]) / 1000 / (last - first + 1)
    return {"statistic": "hours", "s_per_fh": round(s, 3), "x_real_time": round(3600 / round(s, 3), 2),
            "step_range": [start["step"], ends[last]["step"]], "hours": [first, last],
            "per_hour": walls,
            "timed": f"wall from the last step of hour {first - 1} to the last step of hour {last}, "
                     "per forecast hour (hours read from the step records' model time)"}


# ----------------------------------------------------------------------------------------- what the run recorded


def _launch_to_done(run: Path, log: Path | None) -> dict[str, Any] | None:
    paths = [log] if log is not None else [run / name for name in _LOG_NAMES]
    for path in paths:
        if path is None or not path.is_file():
            continue
        m = None
        for m in _LAUNCH_TO_DONE.finditer(path.read_text(errors="replace")):
            pass
        if m is not None:
            return {"seconds": int(m.group(1)) * 60 + int(m.group(2)), "file": str(path),
                    "line": m.group(0)}
    return None


def _cards(report: dict[str, Any] | None) -> dict[str, Any]:
    devices = _dig(report, "devices", "options")
    if isinstance(devices, dict) and devices.get("count"):
        return {"cards": int(devices["count"]), "card_ids": devices.get("ids"),
                "card_grid": devices.get("grid")}
    if isinstance(report, dict):
        return {"cards": 1, "card_ids": None, "card_grid": None}
    return {"cards": None, "card_ids": None, "card_grid": None}


def run_facts(run: Path, report: dict[str, Any] | None) -> dict[str, Any]:
    domain = _dig(report, "domain") or {}
    timing = _dig(report, "timing_seconds") or {}
    facts: dict[str, Any] = {
        "grid": ({k: domain.get(k) for k in ("nx", "ny", "nz")} if domain.get("nx") else None),
        "dx_m": domain.get("dx_m"),
        "dt_s": domain.get("dt_seconds"),
        "run_seconds": _dig(report, "run_seconds"),
        "status": _dig(report, "status"),
        "numerics": _dig(report, "numerics", "mode"),
        "free_threaded": _dig(report, "host_threads", "free_threaded_build"),
        "forecast_and_io_s": (round(float(timing["forecast_and_io_inclusive"]), 3)
                              if timing.get("forecast_and_io_inclusive") is not None else None),
        "forecast_wall_s": (round(float(report["wall_seconds"]), 3)
                            if isinstance(report, dict) and report.get("wall_seconds") is not None else None),
        "version": (_dig(report, "provenance", "executing_version") or _dig(report, "gpuwm_version")),
        "version_source": _dig(report, "provenance", "install_kind"),
        "versions_agree": _dig(report, "provenance", "versions_agree"),
    }
    facts.update(_cards(report))
    return facts


def report(run: Path, *, hours: tuple[int, int] | None = None, dt: float | None = None,
           log: Path | None = None) -> dict[str, Any]:
    """The statistic for the finished run in ``run`` (a ``woof go --outdir``); raises BenchRefusal."""

    run = Path(run)
    if not run.is_dir():
        raise BenchRefusal(f"{run} is not a directory")
    progress = _find(run, "progress.jsonl")
    if progress is None:
        raise BenchRefusal(f"{run} holds no progress.jsonl (looked in chain/run/, the folder, and below it "
                           "outside a prepared bundle): give the --outdir of a finished `woof go`")
    report_path = _find(run, "report.json")
    report_doc = _load_json(report_path)
    facts = run_facts(run, report_doc)
    steps = step_records(_jsonl(progress))
    if not steps:
        raise BenchRefusal(f"{progress} has no step records")
    dt = float(dt or facts["dt_s"] or _dt_from_steps(steps) or 0) or None
    if dt is None:
        raise BenchRefusal("the run's time step is recorded neither in report.json nor in its step records: "
                           "give it with --dt SECONDS")
    result = (hour_window(steps, dt, *hours) if hours is not None else second_half(steps, dt))
    facts["dt_s"] = dt
    facts["steps"] = steps[-1]["step"]
    facts["launch_to_done"] = _launch_to_done(run, log)
    inputs = {"run_dir": str(run), "progress": str(progress),
              "report": str(report_path) if report_path is not None else None}
    return {"schema": SCHEMA, **result, "run": facts, "inputs": inputs}


# ----------------------------------------------------------------------------------------- the door

HELP = "seconds per forecast hour and the run's own timings, read from a finished run's files"
DESCRIPTION = (
    "Read a finished `woof go` run's own files and print the statistics the published benchmark rows use.  "
    "It runs nothing and changes no forecast.  Default (second-half): wall from the middle step record of "
    "progress.jsonl to the last, per forecast hour; on a 2 h run that is forecast hour 2.  --hours A-B: wall from "
    "the end of hour A-1 to the end of hour B, per forecast hour, with each hour's wall.  Beside it: forecast "
    "plus io from report.json, launch to done from the run's launch.log (or --log FILE), cards, grid, time "
    "step, numerics and the installed version.  The recipe for each benchmark row is docs/benchmarks.md in the "
    "source distribution."
)


def _hours_argument(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", str(text))
    if m is None:
        raise argparse.ArgumentTypeError(f"--hours takes A-B in whole forecast hours (e.g. 2-48), got {text!r}")
    first, last = int(m.group(1)), int(m.group(2))
    if first < 1 or last < first:
        raise argparse.ArgumentTypeError(f"--hours {text}: give A-B with 1 <= A <= B")
    return first, last


def _positive_seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--dt takes seconds, got {text!r}") from None
    if not value > 0 or value != value or value == float("inf"):
        raise argparse.ArgumentTypeError(f"--dt takes a finite positive number of seconds, got {text!r}")
    return value


def register_cli(subparsers) -> argparse.ArgumentParser:
    bench = subparsers.add_parser("bench", help=HELP, description=DESCRIPTION)
    actions = bench.add_subparsers(dest="bench_command", metavar="ACTION", required=True)
    rep = actions.add_parser("report", help="print the statistics for one finished run", description=DESCRIPTION)
    rep.add_argument("run_dir", metavar="RUN_DIR", type=Path, help="the run's --outdir")
    rep.add_argument("--hours", type=_hours_argument, default=None, metavar="A-B",
                     help="time forecast hours A to B (e.g. 2-48) instead of the middle-to-last statistic")
    rep.add_argument("--dt", type=_positive_seconds, default=None, metavar="SECONDS",
                     help="model time step, when the run records none")
    rep.add_argument("--log", type=Path, default=None, metavar="FILE",
                     help="the `woof go` output captured to a file, for launch to done "
                          "(default: the run's own launch.log)")
    rep.add_argument("--json", action="store_true", help="print the result and its inputs as JSON")
    rep.set_defaults(func=run_bench_report)
    return bench


def _or_not(value: Any, unit: str = "") -> str:
    return "not recorded in the run" if value is None else f"{value}{unit}"


def text(result: dict[str, Any]) -> str:
    run = result["run"]
    lines = [f"{result['s_per_fh']:.3f} s per forecast hour ({result['statistic']}: {result['timed']})"]
    if "s_per_fh_after_first_step" in result:
        lines.append(f"  every step after the first: {result['s_per_fh_after_first_step']:.3f} s per forecast hour")
    for row in result.get("per_hour", ()):
        lines.append(f"  hour {row['hour']}: {row['wall_s']:.3f} s")
    grid = run["grid"]
    lines.append("  grid: " + ("not recorded in the run" if not grid
                               else f"{grid['nx']} x {grid['ny']} x {grid['nz']}"
                               + (f" at {run['dx_m'] / 1000:g} km" if run.get("dx_m") else "")))
    lines.append(f"  time step: {run['dt_s']:g} s; steps: {run['steps']}")
    cards = run["cards"]
    lines.append("  cards: " + _or_not(cards) + (f" (ids {run['card_ids']}, grid {run['card_grid']})"
                                                if cards and cards > 1 else ""))
    lines.append(f"  forecast plus io: {_or_not(run['forecast_and_io_s'], ' s')}")
    ltd = run["launch_to_done"]
    lines.append("  launch to done: " + ("not recorded in the run (a run of an earlier release: name its "
                                         "captured go output with --log)" if ltd is None
                                         else f"{ltd['seconds']} s ({ltd['file']})"))
    lines.append(f"  numerics: {_or_not(run['numerics'])}; status: {_or_not(run['status'])}")
    version = run["version"]
    lines.append("  woof: " + _or_not(version)
                 + (f" ({run['version_source']})" if version and run.get("version_source") else ""))
    lines.append(f"  read: {result['inputs']['progress']}")
    return "\n".join(lines)


def run_bench_report(arguments: argparse.Namespace) -> int:
    try:
        result = report(arguments.run_dir, hours=arguments.hours, dt=arguments.dt, log=arguments.log)
    except BenchRefusal as refusal:
        print(f"woof bench report: {refusal}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True) if arguments.json else text(result))
    return 0

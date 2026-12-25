"""``woof hex bench report``: seconds per forecast hour from a finished run's own files.

It runs nothing and changes no forecast; no forecast path imports this module.  It reads the files a
``woof hex regional`` or ``woof hex global`` run leaves in its work directory and prints one of the three
statistics the paper's speed rows are measured by, with the inputs it read.  The arithmetic of each statistic is
that of the benchmark record's own script, unchanged in result:

* ``single-card``: the warm mean of the ``dycore-and-post-transport`` plus ``outer-physics`` stage walls over
  steps 6..N from ``native-runtime-timings.json`` (steps 2..N when a run has ten steps or fewer), times 3600/dt.
* ``regional``: wall time from the start of the first step of forecast hour 2 to the end of the last
  ``publish-and-streams`` stage, divided by (whole hours run - 1): hour 1 to the end, history writes included,
  from ``native-runtime-timings.json``.  It needs at least two whole forecast hours of steps.
* ``global``: (rank-0 ``forecast.integrate`` mark at step HOURS*n minus the mark at step n) / (HOURS - 1), with
  n = 3600/dt steps an hour, from ``timeline.jsonl``: hours 2 to HOURS, history writes inside the span included.

A run with local time stepping (``--fullstep-local-timestep``) times its ``lts-macro`` records instead: a macro is the
one interval in which every rate class has stepped the same model time (``base_steps`` x dt).  ``single-card`` is the
warm mean macro wall over macros 6..N times 3600 / (base_steps x dt); ``regional`` runs from the start of the first
macro of forecast hour 2.  Its class-step records are not dt steps (a rate-4 class steps 4 dt at once), so the
fixed-step arithmetic on them is not a time per forecast hour.

Standard library only.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

STATISTICS = ("single-card", "regional", "global")
SCHEMA = "gpuwm-hex.bench-report/v1"
_SMALL_JSON_BYTES = 4 << 20


class BenchRefusal(Exception):
    """The run lacks what the named statistic needs; the message names what is missing."""


# --------------------------------------------------------------------------------------------------- the statistics


def _stamp(text: str) -> float:
    return datetime.datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def _stages(timings: dict[str, Any], name: str) -> list[dict[str, Any]]:
    return [s for s in timings.get("stages", []) if s.get("stage") == name]


def _macros(timings: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(_stages(timings, "lts-macro"), key=lambda m: int(m.get("macro", 0)))


def _macro_seconds(macros: list[dict[str, Any]], dt: float) -> tuple[int, float]:
    counts = {int(m.get("base_steps") or 0) for m in macros}
    if len(counts) != 1 or 0 in counts:
        raise BenchRefusal("a local time stepping run's lts-macro records must all name one base_steps count; "
                           f"these name {sorted(counts)}")
    base = counts.pop()
    return base, base * dt


def _lts_facts(timings: dict[str, Any], base: int, dt: float) -> dict[str, Any]:
    facts: dict[str, Any] = {"base_steps": base, "macro_model_seconds": base * dt}
    stepping = _stages(timings, "lts-stepping")
    row = stepping[-1] if stepping else {}
    if row.get("top_rate") is not None:
        facts["top_rate"] = int(row["top_rate"])
    for key in ("seconds_per_forecast_hour", "warm_seconds_per_forecast_hour"):
        if row.get(key) is not None:
            facts[f"engine_{key}"] = round(float(row[key]), 3)
    return facts


def _single_card_lts(macros: list[dict[str, Any]], timings: dict[str, Any], dt: float) -> dict[str, Any]:
    """Warm mean macro wall (macros 6..N) x 3600 / (base_steps x dt).

    THE BREAKAGE THIS FIXES: on a run with local time stepping the fixed-step arithmetic read class steps as dt
    steps and printed 21.28 s per forecast hour for the 96 -> 3 km zoom globe's LTS arm (149,322 cells, dt 18 s,
    top rate 4, one card, 9 Dec 2026), 2.6 times under its own fixed-step arm (55.81), whose forecast stage wall was
    only 1.26 times longer (399.7 s against 316.7 s)."""

    base, seconds = _macro_seconds(macros, dt)
    walls = [float(m["wall_seconds"]) for m in macros]
    warm = walls[5:] if len(walls) > 10 else walls[1:]
    if not warm:
        raise BenchRefusal(f"single-card needs at least 2 LTS macros after the first; the run timed {len(walls)}")
    first = 6 if len(walls) > 10 else 2
    return {"statistic": "single-card", "s_per_fh": round(statistics.mean(warm) * 3600 / seconds, 3),
            "warm_mean_macro_ms": round(statistics.mean(warm) * 1e3, 3),
            "s_per_fh_median": round(statistics.median(warm) * 3600 / seconds, 3),
            "macros": len(walls), "step_range": [first, len(walls)], "unit": "macros",
            "local_time_stepping": _lts_facts(timings, base, dt),
            "timed": (f"local time stepping: warm mean of lts-macro walls (every class step, the interface work and "
                      f"the macro-boundary publishes), macros {first} to {len(walls)}, x 3600/({base} x dt)")}


def single_card(timings: dict[str, Any], dt: float) -> dict[str, Any]:
    """Warm mean step (dycore-and-post-transport + outer-physics, steps 6..N) x 3600/dt; on a run with local time
    stepping, the warm mean macro wall (:func:`_single_card_lts`)."""

    macros = _macros(timings)
    if macros:
        return _single_card_lts(macros, timings, dt)
    dy = [s["wall_seconds"] for s in _stages(timings, "dycore-and-post-transport")]
    op = [s["wall_seconds"] for s in _stages(timings, "outer-physics")]
    if not dy or not op:
        raise BenchRefusal("single-card needs 'dycore-and-post-transport' and 'outer-physics' stages in "
                           "native-runtime-timings.json; the file has none")
    sc = [a + b for a, b in zip(dy, op)]
    warm = sc[5:] if len(sc) > 10 else sc[1:]
    if not warm:
        raise BenchRefusal(f"single-card needs at least 2 steps after the first; the run timed {len(sc)}")
    first = 6 if len(sc) > 10 else 2
    return {"statistic": "single-card", "s_per_fh": round(statistics.mean(warm) * 3600 / dt, 3),
            "warm_mean_step_ms": round(statistics.mean(warm) * 1e3, 3),
            "s_per_fh_median": round(statistics.median(warm) * 3600 / dt, 3),
            "steps": len(dy), "step_range": [first, len(sc)],
            "timed": f"warm mean of dycore-and-post-transport + outer-physics, steps {first} to {len(sc)}, x 3600/dt"}


def _regional_lts(macros: list[dict[str, Any]], timings: dict[str, Any], dt: float) -> dict[str, Any]:
    """Wall from the start of the first macro of hour 2 to the end of the last publish, / (hours - 1)."""

    base, seconds = _macro_seconds(macros, dt)
    per_hour = round(3600 / seconds)
    n = len(macros)
    if n < 2 * per_hour:
        raise BenchRefusal(f"regional needs at least two whole forecast hours of macros ({2 * per_hour} of "
                           f"{base} x {dt:g} s); the run timed {n}, so it has no second hour to time")
    ends = [s["ended_utc"] for s in timings.get("stages", [])
            if s.get("stage") == "publish-and-streams" and s.get("ended_utc")]
    if not ends:
        raise BenchRefusal("regional needs a history hour: native-runtime-timings.json has no "
                           "'publish-and-streams' stage (run with --history-every-minutes 60)")
    a = _stamp(macros[per_hour]["started_utc"])
    z = max(_stamp(end) for end in ends)
    hrs = n // per_hour
    sfh = (z - a) / (hrs - 1)
    return {"statistic": "regional", "s_per_fh": round(sfh, 2), "x_real": round(3600 / sfh, 1),
            "macros": n, "step_range": [per_hour + 1, n], "unit": "macros",
            "local_time_stepping": _lts_facts(timings, base, dt),
            "timed": f"local time stepping: wall, hour 1 to {hrs} incl. history write, from lts-macro {per_hour + 1}",
            "timed_utc": macros[per_hour]["started_utc"][11:19] + "-" + max(ends, key=_stamp)[11:19]}


def regional(timings: dict[str, Any], dt: float) -> dict[str, Any]:
    """Wall from the start of the first step of hour 2 to the end of the last publish, / (hours - 1); on a run with
    local time stepping, from the first macro of hour 2 (:func:`_regional_lts`)."""

    macros = _macros(timings)
    if macros:
        return _regional_lts(macros, timings, dt)
    dy = _stages(timings, "dycore-and-post-transport")
    op = [s["wall_seconds"] for s in _stages(timings, "outer-physics")]
    pb = _stages(timings, "publish-and-streams")
    nph = round(3600 / dt)
    n = len(dy)
    if n < 2 * nph:
        raise BenchRefusal(f"regional needs at least two whole forecast hours of steps ({2 * nph} at dt {dt:g} s); "
                           f"the run timed {n}, so it has no second hour to time")
    if not pb:
        raise BenchRefusal("regional needs a history hour: native-runtime-timings.json has no "
                           "'publish-and-streams' stage (run with --history-every-minutes 60)")
    a = _stamp(dy[nph]["started_utc"])
    z = _stamp(pb[-1]["ended_utc"])
    hrs = n // nph
    sfh = (z - a) / (hrs - 1)
    out: dict[str, Any] = {"statistic": "regional", "s_per_fh": round(sfh, 2), "x_real": round(3600 / sfh, 1),
                           "steps": n, "step_range": [nph + 1, n],
                           "timed": f"wall, hour 1 to {hrs} incl. history write",
                           "timed_utc": dy[nph]["started_utc"][11:19] + "-" + pb[-1]["ended_utc"][11:19]}
    comp = [d["wall_seconds"] + o for d, o in zip(dy, op)][10:]
    if comp:
        out["step_compute_s_per_fh"] = round(sum(comp) / len(comp) * nph, 2)
    return out


def rank0_marks(lines: Any) -> dict[int, float]:
    marks: dict[int, float] = {}
    for line in lines:
        if not line.strip():
            continue
        d = json.loads(line)
        rank = d.get("attrs", {}).get("rank", d.get("card"))
        if d.get("stage") == "forecast.integrate" and d.get("phase") == "mark" and rank == 0:
            s = d.get("attrs", {}).get("step")
            if s is not None:
                marks[s] = _stamp(d["t_utc"])
    return marks


def global_(marks: dict[int, float], dt: float, hours: int) -> dict[str, Any]:
    """(rank-0 integrate mark at step hours*n - mark at step n) / (hours - 1), n = 3600/dt."""

    n = round(3600 / dt)
    if hours < 2:
        raise BenchRefusal(f"global needs a run of at least 2 forecast hours; this one is {hours}")
    if not marks:
        raise BenchRefusal("global needs rank-0 'forecast.integrate' step marks in timeline.jsonl; there are none")
    for step in (n, hours * n):
        if step not in marks:
            raise BenchRefusal(f"global needs the rank-0 mark of step {step} (hours 2 to {hours} at dt {dt:g} s); "
                               f"timeline.jsonl marks steps up to {max(marks)}")
    a, z = marks[n], marks[hours * n]
    sfh = (z - a) / (hours - 1)
    utc = datetime.timezone.utc
    return {"statistic": "global", "s_per_fh": round(sfh, 2), "x_real": round(3600 / sfh, 1),
            "sypd": round((3600 / sfh) / 365.0, 3), "steps_marked": max(marks), "step_range": [n, hours * n],
            "timed": f"rank-0 integrate marks, steps {n} to {hours * n} (hours 2-{hours})",
            "timed_utc": [datetime.datetime.fromtimestamp(a, utc).strftime("%H:%M:%S"),
                          datetime.datetime.fromtimestamp(z, utc).strftime("%H:%M:%S")]}


# --------------------------------------------------------------------------------------------------- the run's files


def _first(run: Path, *names: str) -> Path | None:
    for name in names:
        for path in (run / "forecast" / name, run / name):
            if path.is_file():
                return path
    return None


def _load(path: Path | None) -> Any:
    if path is None or not path.is_file() or path.stat().st_size > _SMALL_JSON_BYTES:
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _dig(obj: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(obj, dict) or key not in obj:
            return None
        obj = obj[key]
    return obj


def _namelist_dt(run: Path) -> float | None:
    path = _first(run, "namelist.atmosphere")
    if path is None:
        return None
    m = re.search(r"config_dt\s*=\s*([\d.]+)", path.read_text(errors="replace"))
    return float(m.group(1)) if m else None


def _versions(run: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    for path in sorted(list(run.glob("*.json")) + list((run / "forecast").glob("*.json"))):
        doc = _load(path)
        if not isinstance(doc, dict):
            continue
        for scope in (doc, doc.get("versions"), doc.get("packages"), doc.get("provenance")):
            if isinstance(scope, dict):
                for key, value in scope.items():
                    if isinstance(value, str) and ("version" in key.lower() or key in ("woof", "woof hex")):
                        found.setdefault(key, value)
    for name in ("meta.txt", "b8t.status"):
        path = run / name
        if path.is_file():
            text = path.read_text(errors="replace")
            for m in re.finditer(r"(woof hex) (\d[\w.+-]*)|^Version: (\d[\w.+-]*)", text, re.M):
                if m.group(1):
                    found.setdefault("woof hex", m.group(2))
                else:
                    found.setdefault("woof", m.group(3))
    return found


def _run_facts(run: Path) -> dict[str, Any]:
    plan = _load(run / "global-plan.json") or _load(run / "regional-plan.json")
    facts: dict[str, Any] = {"kind": "global" if (run / "global-plan.json").is_file()
                             else "regional" if (run / "regional-plan.json").is_file()
                             or (run / "regional-receipt.json").is_file() else None}
    facts["dt_s"] = _dig(plan, "step", "dt_seconds") or _namelist_dt(run)
    facts["hours"] = _dig(plan, "hours")
    facts["cells"] = _dig(plan, "mesh", "cells")
    facts["levels"] = _dig(plan, "vertical", "n_vert_levels")
    facts["suite"] = _dig(plan, "physics", "suite")
    log = run / "run.log"
    if log.is_file() and (facts["cells"] is None or facts["levels"] is None):
        text = log.read_text(errors="replace")
        m = re.search(r"of (\d+) cells read", text)
        facts["cells"] = facts["cells"] or (int(m.group(1)) if m else None)
        m = re.search(r'"levels": (\d+)', text)
        facts["levels"] = facts["levels"] or (int(m.group(1)) if m else None)
        if facts["suite"] is None:
            m = re.search(r"--physics-suite[= ](\w+)", text)
            facts["suite"] = m.group(1) if m else None
    status = run / "b8t.status"
    if status.is_file():
        m = re.search(r" dev=(\S+)", status.read_text(errors="replace"))
        if m:
            facts["cards"] = len(m.group(1).split(","))
    facts["versions"] = _versions(run)
    return facts


def report(run: Path, statistic: str | None = None, *, dt: float | None = None,
           hours: int | None = None) -> dict[str, Any]:
    """The named statistic (or the run kind's) for the finished run in ``run``; raises BenchRefusal."""

    run = Path(run)
    if not run.is_dir():
        raise BenchRefusal(f"{run} is not a directory")
    facts = _run_facts(run)
    dt = float(dt or facts["dt_s"] or 0) or None
    timings_path = _first(run, "native-runtime-timings.json")
    timeline_path = _first(run, "timeline.jsonl")
    timings = json.loads(timings_path.read_text()) if timings_path else None
    marks = rank0_marks(timeline_path.open()) if timeline_path else {}
    ranks = None
    if timeline_path:
        seen = set()
        for line in timeline_path.open():
            if '"forecast.integrate"' in line:
                d = json.loads(line)
                rank = d.get("attrs", {}).get("rank")
                if rank is not None:
                    seen.add(rank)
        ranks = len(seen) or None
    cards = facts.get("cards") or ranks
    if cards is None and timings:
        native = _stages(timings, "native-runtime")
        cards = _dig(native[0], "parallelism", "cards") if native else None
    if statistic is None:
        if cards == 1:
            statistic = "single-card"
        elif facts["kind"] in ("global", "regional"):
            statistic = facts["kind"]
        else:
            raise BenchRefusal(f"{run} carries no global-plan.json or regional-plan.json and no card count, so "
                               "its kind is unknown: name the statistic with --statistic")
    if statistic not in STATISTICS:
        raise BenchRefusal(f"unknown statistic {statistic!r}; one of {', '.join(STATISTICS)}")
    if dt is None:
        raise BenchRefusal("the run's time step is not recorded (no global-plan.json step, no namelist.atmosphere "
                           "config_dt): give it with --dt SECONDS")
    inputs: dict[str, Any] = {"run_dir": str(run), "dt_s": dt}
    if statistic in ("single-card", "regional"):
        if timings is None:
            raise BenchRefusal(f"{statistic} reads native-runtime-timings.json and {run} has none "
                               "(looked in forecast/ and the run directory)")
        inputs["file"] = str(timings_path)
        result = single_card(timings, dt) if statistic == "single-card" else regional(timings, dt)
    else:
        if timeline_path is None:
            raise BenchRefusal(f"global reads timeline.jsonl and {run} has none "
                               "(looked in forecast/ and the run directory)")
        span = int(hours or facts["hours"] or 0)
        if not span:
            raise BenchRefusal("the run's length is not recorded (no global-plan.json hours): give it with --hours")
        inputs["file"] = str(timeline_path)
        inputs["hours"] = span
        result = global_(marks, dt, span)
    inputs.update(cards=cards, cells=facts["cells"], levels=facts["levels"], suite=facts["suite"],
                  versions=facts["versions"])
    return {"schema": SCHEMA, **result, "inputs": inputs}


# --------------------------------------------------------------------------------------------------- the door

HELP = "seconds per forecast hour from a finished run's own files, by the paper's statistics"
DESCRIPTION = (
    "Read a finished woof hex run's own files and print seconds per forecast hour by one of the three statistics "
    "the published speed rows use.  It runs nothing and changes no forecast.  single-card: warm mean of "
    "dycore-and-post-transport + outer-physics over steps 6..N from native-runtime-timings.json, x 3600/dt.  "
    "regional: wall from the start of forecast hour 2 to the end of the last publish (hour 1 to the end, history "
    "writes included), from native-runtime-timings.json.  global: rank-0 forecast.integrate marks, hours 2 to the "
    "run's last hour, from timeline.jsonl.  A run with local time stepping is timed by its lts-macro records (every "
    "class at the same model time): single-card is the warm mean macro wall over macros 6..N x 3600/(base steps x "
    "dt), regional starts at the first macro of hour 2.  Without --statistic: single-card for a one-card run, else the run's "
    "kind (global-plan.json or regional-plan.json).  The recipe for each row is docs/benchmarks.md in the source "
    "distribution."
)


def add_bench_parser(commands: argparse._SubParsersAction) -> None:
    bench = commands.add_parser("bench", help=HELP, description=DESCRIPTION)
    actions = bench.add_subparsers(dest="bench_command", required=True)
    rep = actions.add_parser("report", help="print the statistic for one finished run", description=DESCRIPTION)
    rep.add_argument("run_dir", metavar="RUN_DIR", type=Path,
                     help="the run's --work-dir (or its forecast/ directory)")
    rep.add_argument("--statistic", choices=STATISTICS,
                     help="the statistic; default from the run's kind and card count")
    rep.add_argument("--dt", type=float, help="model time step in seconds, when the run does not record it")
    rep.add_argument("--hours", type=int, help="global: the run's last forecast hour, when the run does not record it")
    rep.add_argument("--json", action="store_true", help="print the result and its inputs as JSON")
    rep.set_defaults(handler=run_bench_report)


def _text(result: dict[str, Any]) -> str:
    i = result["inputs"]
    lines = [f"{result['s_per_fh']} s per forecast hour ({result['statistic']}: {result['timed']})"]
    for label, key in (("file", "file"), ("dt", "dt_s"), ("cards", "cards"), ("mesh cells", "cells"),
                       ("levels", "levels"), ("suite", "suite")):
        lines.append(f"  {label}: {i.get(key) if i.get(key) is not None else 'not recorded in the run'}")
    lines.append(f"  {result.get('unit', 'steps')}: {result['step_range'][0]} to {result['step_range'][1]}")
    lts = result.get("local_time_stepping")
    if lts:
        engine = lts.get("engine_seconds_per_forecast_hour")
        lines.append(f"  local time stepping: {lts['base_steps']} x dt a macro"
                     + (f", top rate {lts['top_rate']}" if lts.get("top_rate") else "")
                     + (f"; the run's own whole-loop figure {engine} s per forecast hour" if engine else ""))
    if "hours" in i:
        lines.append(f"  hours: 2 to {i['hours']}")
    versions = ", ".join(f"{k} {v}" for k, v in sorted(i["versions"].items())) or "not recorded in the run"
    lines.append(f"  versions: {versions}")
    return "\n".join(lines)


def run_bench_report(arguments: argparse.Namespace) -> int:
    try:
        result = report(arguments.run_dir, arguments.statistic, dt=arguments.dt, hours=arguments.hours)
    except BenchRefusal as refusal:
        print(f"woof hex bench report: {refusal}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True) if arguments.json else _text(result))
    return 0

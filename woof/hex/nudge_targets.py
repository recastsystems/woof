"""The driving model on a globe's own mesh, for ``woof hex global --nudge`` (docs/nudging.md).

A region's boundary files hold the driving model over its whole mesh, so ``--nudge`` has its target at once. A globe has no
boundary: this makes the same files for it, from the source and the cycle its start came from, by the two commands a region
uses (``init-source --stop-after decode`` for each time, then ``lbc``)."""

from __future__ import annotations

import datetime as _dt
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .nudging import NudgeRefusal

EVERY_HOURS = 6     # the large scales that nudging holds change little in it; a source that posts less often sets its own
RECORD = "nudge-targets.json"


def last_value(words: Sequence[str] | None, flag: str) -> str | None:
    """The last value ``flag`` has in a forecast command's words, spelled ``--flag=VALUE`` or as two words."""
    words = [str(word) for word in words or ()]
    found = None
    for index, word in enumerate(words):
        if word.startswith(flag + "="):
            found = word[len(flag) + 1:]
        elif word == flag and index + 1 < len(words):
            found = words[index + 1]
    return found


def plan(forecast_args: Sequence[str] | None, *, row: Mapping[str, Any], cycle: _dt.datetime, lead: int, hours: float,
         work: Path, ensemble: bool, member: int | None = None, earth2_input: Path | None = None) -> dict[str, Any] | None:
    """The target files a globe's ``--nudge`` needs, or None (no nudging, or a folder of the user's own)."""
    if last_value(forecast_args, "--nudge") in (None, "off") or last_value(forecast_args, "--nudge-dir"):
        return None
    if ensemble:
        raise NudgeRefusal("--nudge holds a forecast to the source it started from, and an ensemble's members would all be "
                           "held to one of them: run it on a single forecast, or name the files with --nudge-dir")
    from .init_sources import boundary_leads, boundary_step
    from .source_horizon import last_posted_lead

    forecast = row.get("forecast")
    span = float(hours) if not forecast else min(float(hours), last_posted_lead(row, cycle) - lead)
    step = EVERY_HOURS if not forecast else span > 0 and (
        boundary_step(forecast, cycle, lead, span, requested=EVERY_HOURS) or boundary_step(forecast, cycle, lead, span))
    if not step:
        raise NudgeRefusal(f"--nudge: {row['id']} has no forecast hours after {lead} h to hold this run to; --nudge-dir "
                           "names files of another model")
    leads = boundary_leads(lead, span, step)
    return {"dir": str(Path(work) / "nudge"), "source": row["id"], "cycle": cycle.strftime("%Y-%m-%dT%H"),
            "lead_hours": int(lead), "every_hours": int(step), "hours": int(leads[-1] - lead),
            **({"member": int(member)} if member is not None else {}),
            **({"earth2_input": str(Path(earth2_input).expanduser().absolute())} if earth2_input is not None else {})}


def _files(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.glob("lbc.*.nc"))


def make(value: Mapping[str, Any], status) -> dict[str, Any]:
    """Write the files of ``value["nudge"]`` (:func:`plan`) on the mesh and levels of the run's start; kept ones of the
    same start are used again."""
    from . import regional_door
    from .init_sources import load_table

    asked = dict(value["nudge"])
    folder, init = Path(asked["dir"]), Path(value["paths"]["init"])
    held = init.stat()
    identity = {**asked, "init": str(init), "init_bytes": held.st_size, "init_mtime_ns": held.st_mtime_ns}
    record = folder / RECORD
    if record.is_file():
        kept = json.loads(record.read_text(encoding="utf-8"))
        if kept.get("made_for") == identity and kept.get("files") == _files(folder):
            status.note(f"--nudge: the driving model's files in {folder} are kept")
            return {"dir": str(folder), "files": len(kept["files"]), "reused": True}
    shutil.rmtree(folder, ignore_errors=True)
    met = folder / "met"
    met.mkdir(parents=True)
    table = load_table()
    _, row = regional_door.resolve_regional_source(asked["source"], table)
    words = value["commands"]["forecast"]
    region = {"source": row, "cycle": asked["cycle"], "lead_hours": asked["lead_hours"], "hours": asked["hours"],
              "boundary_interval_hours": asked["every_hours"], "boundary_series": True, "forecast_args": list(words),
              "member_rows": [row["id"]] if row.get("members") else (), "member": asked.get("member"),
              "earth2_input": asked.get("earth2_input"),
              "paths": {"met": str(met), "vertical_spec": value["paths"]["vertical_spec"], "init": str(init)}}
    status.note(f"--nudge: {row['id']} {asked['cycle']} every {asked['every_hours']} h on this mesh, in {folder}")
    regional_door._stage_intermediate_from_table(SimpleNamespace(workers=4), region, status)
    guess = regional_door._first_guess(region)
    switches = table["run_switches"]
    begin = _dt.datetime.strptime(value["start_time"], "%Y-%m-%d_%H:%M:%S")
    argv = ["lbc", "--grid", str(init), "--met-dir", str(met), "--out-dir", str(folder),
            "--start-time", value["start_time"],
            "--stop-time", (begin + _dt.timedelta(hours=asked["hours"])).strftime("%Y-%m-%d_%H:%M:%S"),
            "--nfglevels", str(guess["nfglevels"]), "--extrap-airtemp", switches["extrap_airtemp"],
            "--use-spechumd", guess["use_spechumd"], "--theta-adv-order", str(switches["theta_adv_order"]),
            "--coef-3rd-order", repr(float(switches["coef_3rd_order"])), "--oned-underflow", switches["oned_underflow"]]
    if regional_door._producer_suite(region):
        argv += regional_door._init_suite_argv(region)
    code = regional_door._cli(argv, status)
    if code:
        raise NudgeRefusal(f"--nudge: the driving model could not be put on this mesh (woof hex lbc exited {code}); the "
                           f"forecast runs without --nudge")
    regional_door.finish_boundary_series(folder, status)
    shutil.rmtree(met, ignore_errors=True)      # read once; the files on the mesh are what the run needs
    files = _files(folder)
    record.write_text(json.dumps({"schema": "gpuwm-hex.nudge-targets/v1", "made_for": identity, "files": files}, indent=2)
                      + "\n", encoding="utf-8")
    return {"dir": str(folder), "files": len(files), "every_hours": asked["every_hours"]}

"""A forecast continues where it stopped: the same command again, ``woof hex resume FOLDER``, or by itself after an
unstable step.

THE BREAKAGE THIS PREVENTS: a hex run that a lost card, a full disk, a host restart or an unstable step ended had no way
on. The forecast door refused its own folder, the country door removed it, and a step that lost stability ended the run
with the hours after it never made.

* Every forecast writes what it was asked for into its folder (``forecast-request.json``: the command, where it ran, its
  switches, and a digest of its start). The same command in the same folder then continues from the newest rolling
  checkpoint (:mod:`woof.hex.rolling_checkpoint`) and says so in one line; a finished one says it is finished.
* ``woof hex resume FOLDER`` finds the command by itself, in a forecast's folder or in the work folder of ``global``,
  ``regional``, ``country``, ``ensemble`` and ``mesh-plan``. ``--hours N`` runs a forecast on to N hours.
* A step that loses stability sends the forecast back to its newest checkpoint (or its start), on half the step; past
  the trouble it goes back to its own step. At most twice for one place; then it stops, with the finished hours drawn.
  ``GPUWM_HEX_RECOVERY=off`` stops at the first one. Strict numerics is the reference's own step and always stops.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

from .rolling_checkpoint import (_stamp_of, checkpoints, frames, instants, make_ready, newest, newest_with_output,
                                 set_aside, valid_at)

REQUEST = "forecast-request.json"
SCHEMA = "gpuwm-hex.forecast-request/v1"
DOOR = "door-command.json"
#: The request on its way to the folder: the driver that makes the folder writes it there (:func:`write_request`).
ENV = "WOOF_HEX_FORECAST_REQUEST"
RECOVERY = "GPUWM_HEX_RECOVERY"
#: This process's place in a recovery: the step divisor and what it goes back from.
LEG = "GPUWM_HEX_RECOVERY_LEG"
#: Steps on half the step past the place that failed before the forecast goes back to its own step, seconds of model time.
PAST_THE_TROUBLE = 1800.0
#: Halvings for one place.
MOST_HALVINGS = 2

#: Arguments that change neither the forecast's numbers nor its frames: a rerun may differ in them and still be the same
#: forecast. The checkpoint itself is checked against the mesh, the physics, the numerics and the species it resumes.
_NOT_THE_FORECAST = frozenset("""
command handler out scratch hours receipt restart_from checkpoint_hours keep_checkpoints preflight no_card no_products products_detached
store record_all view_label brand model_label case_label init_source repo backend headroom_mib memory_margin
device_bytes_per_cell device_fixed_mib samehost_column_costs samehost_column_cost_model samehost_layouts samehost_part
samehost_partition samehost_ranks samehost_reference samehost_transport samehost_fingerprint_every fingerprint_every
boundary_fingerprint_every analysis_receipt analysis_work output_config icechunk_store member_buffers hosts
orographic_statistics init samehost_devices numerics
""".split())
_SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSW|CREDENTIAL", re.I)
_NOT_THE_RUNS = re.compile(r"^((?:GPUWM|WOOF)_CARD_QUEUE|WOOF_HEX_(REFUSAL_FILE|MOVING_|FORECAST_REQUEST|RECOVERY_LEG|LEDGER|"
                           r"OBSERVATION_CONFIG|SAMEHOST_RANK|RANK_))")


def say(line: str) -> None:
    print(f"woof hex: {line}", file=sys.stderr, flush=True)


def _read(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _write(path: Path, value: Mapping[str, Any]) -> None:
    pending = path.with_name(path.name + ".partial")
    pending.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(pending, path)


def digest(path: Path | str | None) -> str | None:
    """A start file's identity: its size and 64 blocks spread over it. A 20 GB start is not read whole to be known."""

    if path is None or not Path(path).is_file():
        return None
    size, block = Path(path).stat().st_size, 1 << 18
    found = hashlib.sha256(str(size).encode())
    with Path(path).open("rb") as stream:
        for index in range(64):
            stream.seek(max(0, (size - block)) * index // 63)
            found.update(stream.read(block))
    return found.hexdigest()


def _words(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_words(item) for item in value]
    if isinstance(value, Path):
        return str(value.expanduser().absolute())
    return value if isinstance(value, (bool, int, float)) or value is None else str(value)


def request_of(arguments: argparse.Namespace) -> dict[str, Any]:
    """What a forecast was asked for: enough to run it again, and to tell it from another forecast."""

    argv = getattr(arguments, "_argv", None)
    forecast = identity(argv) if argv else _identity(arguments)
    return {"schema": SCHEMA, "command": list(getattr(arguments, "_argv", ()) or ()), "folder": os.getcwd(),
            "environment": {key: value for key, value in sorted(os.environ.items())
                            if key.startswith(("WOOF_", "GPUWM_", "MPAS_PORT_")) and not _SECRET.search(key)
                            and not _NOT_THE_RUNS.match(key)},
            "hours": _words(getattr(arguments, "hours", None)), "forecast": forecast,
            "start": digest(getattr(arguments, "init", None))}


def write_request(out: Path | str) -> None:
    """Put the request into a forecast folder its driver has just made; a rank or a member that has none writes none."""

    text = os.environ.get(ENV)
    if not text:
        return
    try:
        value = json.loads(text)
        earlier = _read(Path(out) / REQUEST) or {}
        if earlier.get("recoveries"):
            value["recoveries"] = earlier["recoveries"]
        _write(Path(out) / REQUEST, value)
    except (OSError, ValueError) as error:
        say(f"{Path(out) / REQUEST} was not written ({error}); this folder cannot be continued by its command alone")


def _identity(arguments: argparse.Namespace) -> dict[str, Any]:
    return {key: _words(value) for key, value in sorted(vars(arguments).items())
            if not key.startswith("_") and key not in _NOT_THE_FORECAST and value is not None}


def identity(command: Sequence[str]) -> dict[str, Any]:
    """The forecast a command names, read from the command alone; empty for one this release cannot read.

    THE BREAKAGE THIS PREVENTS: the forecast's own process had filled in some of its options by the time it recorded
    them, and the door that asked before starting it had not, so the same command run again took its own forecast for
    another one, moved it aside and ran it from the start."""

    from . import cli, physics_default
    try:
        arguments = cli.build_parser("forecast").parse_args([str(item) for item in command])
        physics_default.apply(arguments)
    except (SystemExit, Exception):  # noqa: BLE001 - it is then not this forecast's command
        return {}
    return _identity(arguments)


def _same(earlier: Mapping[str, Any], request: Mapping[str, Any]) -> bool:
    if earlier.get("start") != request["start"]:
        return False
    # Both commands are read by this release, so an option it added or renamed makes no other forecast of an earlier one.
    held = identity(earlier["command"]) if earlier.get("command") else earlier.get("forecast")
    return bool(held) and held == request["forecast"]


def _hours(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clock(seconds: float) -> str:
    minutes = int(round(seconds / 60.0))
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes % 60 else f"{minutes // 60} h"


def _goes_on_from(out: Path, request: Mapping[str, Any]) -> tuple[Path | None, datetime | None]:
    """The checkpoint a stopped forecast goes on from, every output time up to it on disk, and the output time that kept
    a newer checkpoint from being it (woof.hex.rolling_checkpoint.unwritten_output)."""

    asked, held = request.get("forecast") or {}, frames(out)
    minutes = None if asked.get("output_config") else _hours(asked.get("history_every_minutes"))
    try:
        start = datetime.strptime(str(asked.get("start_time")), "%Y-%m-%d_%H:%M:%S")
    except ValueError:
        start = _stamp_of(held[0].name) if held else None
    return newest_with_output(out, start, None if minutes is None else minutes * 60.0)


def standing(out: Path | str, request: Mapping[str, Any]) -> tuple[str, Path | None]:
    """What a forecast folder is to a request: ``empty``, ``finished``, ``continue`` (and from which checkpoint),
    ``unstarted``, ``other`` (another forecast), or ``stopped`` (this one, with nothing to continue from: no checkpoint,
    or none whose hours of output are all there)."""

    out = Path(out)
    if not out.is_dir() or not any(out.iterdir()):
        return "empty", None
    held, found = frames(out), newest(out)
    if not held and found is None:
        return "unstarted", None
    earlier = _read(out / REQUEST)
    if earlier is None or not _same(earlier, request):
        return "other", None
    ended, wanted = _hours((earlier.get("finished") or {}).get("hours")), _hours(request.get("hours"))
    if ended is not None and (wanted is None or wanted <= ended):
        return "finished", None
    found, _lost = _goes_on_from(out, request)
    return ("continue", found) if found is not None else ("stopped", None)


def continues(out: Path | str | None, checkpoint: Path | str | None) -> bool:
    """Whether a run that resumes ``checkpoint`` goes on in the folder that holds it."""

    if out is None or not checkpoint:
        return False
    folder = Path(out).expanduser().absolute()
    return folder.is_dir() and Path(checkpoint).expanduser().absolute().parent == folder


def _apart(arguments: argparse.Namespace) -> bool:
    """A run whose folder is not one forecast's own: a check, a roster of members, a segment of a moving region."""

    from .fullstep_lts_admission import moving_region_requested
    return (getattr(arguments, "out", None) is None or bool(getattr(arguments, "preflight", False))
            or getattr(arguments, "members", None) is not None or bool(moving_region_requested()))


def enter(arguments: argparse.Namespace) -> int | None:
    """At the forecast door, before anything is priced or read: continue, or say it is finished (then its exit code)."""

    os.environ.pop(ENV, None)
    if _apart(arguments):
        return None
    out = Path(arguments.out).expanduser().absolute()
    request = request_of(arguments)
    checkpoint = getattr(arguments, "restart_from", None)
    if checkpoint is None and out.is_dir():
        what, found = standing(out, request)
        if what == "finished":
            say(f"this forecast is finished: {out} holds its {len(frames(out))} hours of output. "
                f"`woof hex resume {out} --hours N` runs it on to a later hour")
            return 0
        _found, lost = _goes_on_from(out, request) if what in ("continue", "stopped") else (None, None)
        if what == "continue":
            arguments.restart_from = checkpoint = found
            if lost is not None:
                say(f"the output of {lost:%Y-%m-%d %H:%M}Z was not finished when this forecast stopped: it goes on from the "
                    "checkpoint before it and makes that output again")
        elif lost is not None:
            aside = set_aside(out)
            say(f"the output of {lost:%Y-%m-%d %H:%M}Z was not finished when this forecast stopped, and no checkpoint lies "
                f"before it: it runs again from its start (what it had made is in {aside})")
    if continues(out, checkpoint):
        checkpoint = Path(checkpoint).expanduser().absolute()
        at = valid_at(checkpoint, _start_of(arguments, out))
        if at is not None and checkpoint.is_file():
            aside = make_ready(out, checkpoint, at)
            say(f"continuing this forecast from its checkpoint of {at:%Y-%m-%d %H:%M}Z in {out}"
                + ("" if aside is None else f"; output after that time is written again (the earlier files are in {aside.name}/)"))
    os.environ[ENV] = json.dumps(request)
    return None


def finished(arguments: argparse.Namespace) -> None:
    """The forecast door returned 0: record that the folder holds the whole forecast, if it does."""

    if _apart(arguments):
        return
    out = Path(arguments.out).expanduser().absolute()
    earlier = _read(out / REQUEST)
    held, hours = frames(out), _hours(getattr(arguments, "hours", None))
    if earlier is None or not held:
        return
    first, last = _stamp_of(held[0].name), _stamp_of(held[-1].name)
    start = getattr(arguments, "start_time", None)
    try:
        first = datetime.strptime(str(start), "%Y-%m-%d_%H:%M:%S") if start else first
    except ValueError:
        pass
    reached = (last - first).total_seconds() / 3600.0
    if hours is not None and reached + 1e-6 < hours:
        return
    earlier["finished"] = {"hours": reached if hours is None else hours, "frames": len(held)}
    try:
        _write(out / REQUEST, earlier)
    except OSError:
        pass


def settle(command: Sequence[str], note) -> bool:
    """For the doors that run a forecast stage: ready its folder. False when the folder already holds the forecast.

    Nothing is deleted: a folder that holds another forecast's hours, or this one's with nothing to continue from,
    moves beside its place whole; a stopped one is continued by the forecast door itself."""

    command = [str(item) for item in command]
    from . import cli, physics_default
    arguments = cli.build_parser("forecast").parse_args(command)
    arguments._argv = command
    out, named = Path(arguments.out).expanduser().absolute(), getattr(arguments, "restart_from", None)
    if not out.is_dir() or continues(out, named):
        return True
    physics_default.apply(arguments)
    what, found = standing(out, request_of(arguments))
    if named and what not in ("empty", "unstarted"):
        what = "other"      # a checkpoint of another folder starts another forecast here
    if what == "finished":
        note(f"the forecast in {out} is finished; it is kept and not run again")
        return False
    if what == "continue":
        note(f"the forecast in {out} goes on from its checkpoint {found.name}")
        return True
    if what != "empty":
        aside = set_aside(out)
        note({"unstarted": f"an earlier attempt that wrote no hour moved to {aside}",
              "stopped": f"the forecast in {out} stopped before it had a checkpoint with all its hours of output: it runs "
                         f"again from its start; the hours it had made are in {aside}"}.get(
            what, f"the output of another forecast moved to {aside}; this one runs in {out}"))
    else:
        out.rmdir()
    return True


# ------------------------------------------------------------------------------------------ an unstable step

#: The words of a step that lost stability, on every route: the dycore's own validation, the step's health check, the
#: physics seam's check of its columns and winds.
_UNSTABLE = re.compile(r"non-?finite|not finite|\bNaN\b|divergence refusal|not strictly positive|before publish|"
                       r"negative hydrometeor|validation flag refused|became unstable|lost stability", re.I)
_next: list[str] | None = None


def _chain(error: BaseException | None):
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        yield error
        error = error.__cause__ or error.__context__


def unstable(error: BaseException | None) -> bool:
    return any(isinstance(item, FloatingPointError) or _UNSTABLE.search(str(item)) for item in _chain(error))


def _reported(error: BaseException | None) -> Mapping[str, Any]:
    """The record of the step that went unstable (``woof.hex.forecast_stop``), from the error or its causes; {} if none."""
    for item in _chain(error):
        report = getattr(item, "report", None)
        if isinstance(report, Mapping) and report.get("model_seconds") is not None:
            return report
    return {}


def leg() -> dict[str, Any]:
    """This process's place in a recovery ({} for a forecast on its own step)."""

    try:
        value = json.loads(os.environ.get(LEG) or "{}")
    except ValueError:
        value = {}
    return value if isinstance(value, dict) else {}


_step_seconds: float | None = None
_last_seconds: float | None = None
#: This forecast's steps run as ranks over several cards (mpasphys.runtime_v842), whose step loop has no leg end: a
#: recovery there keeps the shorter step to the forecast's end, and its line says so. THE BREAKAGE THIS PREVENTS (card,
#: 21 Dec 2026): a 2-card region said "going back to its start and on, with steps of 30 s instead of 60 s" and then
#: ran all six hours on 30 s, where one card goes back to 60 s past the trouble.
_on_ranks = False


def on_ranks() -> None:
    """This process's step loop runs as one of several cards' ranks."""

    global _on_ranks
    _on_ranks = True


def divisor() -> int:
    """What the forecast's own step is divided by in this process: 1, or more while it recovers."""
    return int(leg().get("divisor", 1))


def step_of(dt_seconds: float) -> float:
    """The step this forecast takes: its own, or its own divided while it recovers. Every route's one place to ask."""

    global _step_seconds
    _step_seconds = float(dt_seconds)
    parts = divisor()
    return float(dt_seconds) if parts == 1 else float(dt_seconds) / parts


def reached(model_seconds: float) -> bool:
    """At a step boundary: remember how far the forecast is, and whether a recovering leg may go back to its own step
    (its checkpoint at that time is written)."""

    global _last_seconds
    _last_seconds = float(model_seconds)
    until = leg().get("until")
    return until is not None and _last_seconds >= float(until) - 1e-6


def _recovers(arguments: argparse.Namespace) -> bool:
    if str(os.environ.get(RECOVERY, "on")).strip().lower() in ("0", "off", "no", "false") or _apart(arguments):
        return False
    if getattr(arguments, "stop_on_refusal", False) or getattr(arguments, "_argv", None) is None:
        return False
    from . import numerics
    return numerics.mode() != "strict"


def _start_of(arguments: argparse.Namespace, out: Path) -> datetime | None:
    try:
        return datetime.strptime(str(getattr(arguments, "start_time", None)), "%Y-%m-%d_%H:%M:%S")
    except ValueError:
        held = frames(out)
        return _stamp_of(held[0].name) if held else None


def _without(argv: Sequence[str], *flags: str) -> list[str]:
    out, skip = [], False
    for item in argv:
        if skip:
            skip = False
        elif item in flags:
            skip = True
        elif not any(item.startswith(flag + "=") for flag in flags):
            out.append(item)
    return out


def _note_recovery(out: Path, row: Mapping[str, Any]) -> None:
    value = _read(out / REQUEST)
    if value is not None:
        value.setdefault("recoveries", []).append(dict(row))
        try:
            _write(out / REQUEST, value)
        except OSError:
            pass


def after_failure(arguments: argparse.Namespace, error: BaseException) -> bool:
    """A forecast ended with ``error``: when a step lost stability, set the command that goes back and on.

    True when the forecast goes on; :func:`next_command` then names the command, which replaces this process
    (``cli.entry``), so the card is free of the failed run and stays this run's."""

    global _next
    if not _recovers(arguments) or not unstable(error):
        return False
    out = Path(arguments.out).expanduser().absolute()
    now, start = leg(), _start_of(arguments, out)
    # A run resumed from a checkpoint steps on the cycling route, which keeps no step boundary here: its failed step
    # names its own time. THE BREAKAGE THIS PREVENTS (card, 21 Dec 2026): a recovered region went back to its own
    # step from its checkpoint, lost stability again and ended there.
    report = _reported(error)
    failed = _last_seconds if _last_seconds is not None else report.get("model_seconds")
    if failed is None or start is None or not frames(out):
        return False        # nothing had run: a start that is not a state, never a step that is too long
    failed = float(failed)
    base = float(now.get("step", _step_seconds or report.get("dt_seconds") or 0.0)) or None
    if base is None:
        return False
    # The same place again (within the hour past it) halves again, from one checkpoint further back. A forecast that
    # was past its trouble and loses stability again on its own step keeps the shorter step to its end.
    returned = bool(now.get("returned"))
    to_end = returned or _on_ranks
    again = not returned and now and failed <= float(now.get("failed", -1.0)) + 3600.0
    halvings = int(now.get("halvings", 0)) + (0 if returned else 1) if (again or returned) else 1
    if halvings > MOST_HALVINGS:
        say(f"the forecast lost stability again at {_clock(failed)}, on {base / 2 ** (halvings - 1):g} s steps; it stops here")
        return False
    found = [(at, path) for path in checkpoints(out) if (at := valid_at(path, start)) is not None
             and (at - start).total_seconds() < failed]
    found.sort()
    chosen = found[-min(halvings, len(found))] if found else None
    parts = 2 ** halvings
    back = 0.0 if chosen is None else (chosen[0] - start).total_seconds()
    hours = _hours(getattr(arguments, "hours", None))
    end = None if hours is None else hours * 3600.0
    until = None if end is None or to_end else next((float(at) for at in instants(back, end, base / parts)
                                                       if float(at) >= failed + PAST_THE_TROUBLE), None)
    rest = " to its end" if to_end else ""
    if chosen is None:
        aside = set_aside(out)
        say(f"the forecast lost stability at {_clock(failed)}; going back to its start and on, with steps of "
            f"{base / parts:g} s instead of {base:g} s{rest} (the first try is in {aside.name}/)")
    else:
        say(f"the forecast lost stability at {_clock(failed)}; going back to {_clock(back)} and on, with steps of "
            f"{base / parts:g} s instead of {base:g} s{rest}")
        _note_recovery(out, dict(failed_seconds=failed, from_seconds=back, step_seconds=base / parts,
                                 own_step_seconds=base, until_seconds=until, error=str(error)[:300]))
    os.environ[LEG] = json.dumps({"divisor": parts, "halvings": halvings, "failed": failed, "step": base, "until": until})
    argv = _without(arguments._argv, "--restart-from")
    _next = [*argv, *([] if chosen is None else ["--restart-from", str(chosen[1])])]
    return True


def after_leg(arguments: argparse.Namespace) -> bool:
    """A recovering leg reached the time it runs to: the forecast goes on from its checkpoint there, on its own step."""

    global _next
    now = leg()
    if now.get("until") is None or not reached(_last_seconds if _last_seconds is not None else -1.0):
        return False
    out = Path(arguments.out).expanduser().absolute()
    argv, start, found = _without(arguments._argv, "--restart-from"), _start_of(arguments, out), newest(out)
    at = None if found is None else valid_at(found, start)
    if start is None or at is None or (at - start).total_seconds() < float(now["until"]) - 1.0:
        # No checkpoint of that time: on from the newest there is, or from the start, on the shorter step to the end.
        os.environ[LEG] = json.dumps({**now, "until": None})
        if found is None and out.is_dir():
            set_aside(out)
        say(f"no checkpoint of {_clock(float(now['until']))} to go on from: the forecast goes on from "
            f"{'its start' if found is None else found.name}, with steps of {float(now['step']) / int(now['divisor']):g} s to its end")
    else:
        say(f"past the unstable hours at {_clock(float(now['until']))}: back to steps of {float(now['step']):g} s")
        os.environ[LEG] = json.dumps({"divisor": 1, "halvings": now["halvings"], "failed": now["failed"],
                                      "step": now["step"], "until": None, "returned": True})
    _next = [*argv, *([] if found is None else ["--restart-from", str(found)])]
    return True


def goes_on() -> bool:
    """Whether this process has a command to continue with."""
    return _next is not None


def next_command() -> list[str] | None:
    """The command this process continues with, once."""

    global _next
    command, _next = _next, None
    return command


# --------------------------------------------------------------------------------------- woof hex resume FOLDER

#: The doors whose command, run again in its work folder, keeps what is finished and goes on.
RERUN_DOORS = ("global", "regional", "country", "ensemble")


#: The command of the door this process runs, until it starts its work folder (:func:`leave_door`).
_door: tuple[Path, dict[str, Any]] | None = None


def record_door(argv: Sequence[str], arguments: argparse.Namespace) -> None:
    """A door that works in a folder leaves its command there, for ``woof hex resume``, once it has started the
    folder: a door that refuses writes nothing."""

    global _door
    _door = None
    work = getattr(arguments, "work_dir", None) or getattr(arguments, "out_dir", None)
    if getattr(arguments, "command", None) not in (*RERUN_DOORS, "mesh-plan") or work is None:
        return
    if getattr(arguments, "stage", "all") != "all" or getattr(arguments, "list", False) or getattr(arguments, "dry_run", False):
        return
    if arguments.command == "mesh-plan" and not getattr(arguments, "run", False):
        return
    _door = (Path(work).expanduser().absolute(),
             {"schema": "gpuwm-hex.door-command/v1", "command": [str(item) for item in argv],
              "folder": os.getcwd(), "environment": request_of(argparse.Namespace())["environment"]})


def leave_door(folder: Path | str) -> None:
    """The door has started its work folder: its command goes there (woof.hex.run_status, mesh_plan_door)."""

    global _door
    if _door is None or Path(folder).expanduser().absolute() != _door[0]:
        return
    (work, words), _door = _door, None
    try:
        _write(work / DOOR, words)
    except OSError:
        pass    # the door itself says what is wrong with its folder


def _find(folder: Path) -> list[Path]:
    """The forecast folders a run folder holds, itself included, three levels down at most."""

    found, level = [], [folder]
    for _ in range(4):
        below = []
        for item in level:
            if (item / REQUEST).is_file():
                found.append(item)
                continue
            try:
                below += sorted(child for child in item.iterdir() if child.is_dir() and not child.is_symlink()
                                and "earlier-attempt" not in child.name)
            except OSError:
                continue
        level = below
    return found


def _run(command: Sequence[str], record: Mapping[str, Any]) -> int:
    import subprocess
    where = Path(str(record.get("folder") or "."))
    environment = {**{key: str(value) for key, value in (record.get("environment") or {}).items()}, **os.environ}
    say("running: woof hex " + " ".join(str(item) for item in command))
    return subprocess.run([sys.executable, "-m", "woof.hex.cli", *map(str, command)],
                          cwd=where if where.is_dir() else None, env=environment).returncode


def _with_hours(command: Sequence[str], hours: float | None) -> list[str]:
    command = [str(item) for item in command]
    return command if hours is None else [*_without(command, "--hours"), "--hours", f"{hours:g}"]


def run_resume(arguments: argparse.Namespace) -> int:
    folder = Path(arguments.run).expanduser().absolute()
    if not folder.is_dir():
        say(f"{folder} is not a folder")
        return 2
    door = _read(folder / DOOR)
    if door is not None and door["command"] and door["command"][0] in RERUN_DOORS:
        # The door keeps its finished stages, continues its forecast and draws what is left.
        return _run(_with_hours(door["command"], arguments.hours), door)
    found = _find(folder)
    if not found:
        say(f"{folder} holds no forecast this release can continue: no {REQUEST} in it or below it. A forecast made by an "
            "earlier release goes on with its own command and --restart-from CHECKPOINT")
        return 2
    code = 0
    for out in found:
        record = _read(out / REQUEST) or {}
        if not record.get("command"):
            say(f"{out / REQUEST} names no command")
            code = 2
            continue
        code = _run(_with_hours(_without(record["command"], "--restart-from"), arguments.hours), record) or code
    after = _read(folder / "global-vr-receipt.json") or {}
    if code == 0 and after.get("products_command"):
        drawn = _run(after["products_command"], door or {})
        if drawn:
            from .drawing_programs import finished_without
            finished_without(found[0], drawn, out=folder / "products")
    return code


def add_resume_parser(commands: Any) -> None:
    parser = commands.add_parser(
        "resume", help="go on with a forecast that stopped, or run a finished one longer",
        description="Go on with a run that stopped, from its newest checkpoint: any forecast folder, or the work folder of "
                    "global, regional, country, ensemble or mesh-plan. Every hour already made is kept.")
    parser.add_argument("run", metavar="FOLDER", help="the forecast's --out folder, or the run's --work-dir")
    parser.add_argument("--hours", type=float, default=None, metavar="N", help="run on to N forecast hours instead")
    parser.set_defaults(handler=run_resume)

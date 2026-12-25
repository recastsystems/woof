"""``woof run`` and ``woof resume`` on a configuration that ``woof go`` launches.

``woof domain`` writes a configuration for a forecast source with a ``[fetch]``
table and no ``[case_data]``, and ``woof go`` fetches, prepares and runs it.
``run`` refused that file for its missing table and ``resume`` refused it by
naming another command, while the help page gives ``woof resume CONFIG`` as the
way to continue a forecast.  Both now hand the file to ``go``: ``run`` with the
flags it was given, ``resume`` with the newest checkpoint of the run as well.
"""
from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

from woof import run_stamp
from woof.resume import LATEST, discover_checkpoint_sets, resolve_resume_checkpoint

#: Where a ``woof go`` run folder keeps its checkpoints: beside the wrfouts of
#: the prepared chain, of a custom domain's run, and of a forecast made from a
#: ``--prepare-only`` preparation.
_CHECKPOINT_FOLDERS = ("chain/run", "run", "forecast/chain/run", "forecast/run")

#: ``run`` and ``resume`` options with no ``go`` spelling, and what they are for.
#: The defaults pass; a value given by hand is refused by name.
_NOT_GO = "belongs to the supervised declared-input route and has no meaning for a run woof go prepares"


def _prepared_payload(path) -> dict | None:
    """The tables of an experiment that declares no inputs of its own, or None."""

    from woof.config_authority import read_config_authority
    from woof.experiment import is_experiment_toml_bytes

    try:
        # A run of `woof multi` reads the bytes captured for it, never the file as it stands now.
        raw = read_config_authority(path).payload
        if not is_experiment_toml_bytes(raw):
            return None
        payload = tomllib.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        return None
    return None if "case_data" in payload else payload


def is_go_config(path) -> bool:
    """Whether ``path`` is an experiment that names its download and no prepared inputs."""

    fetch = (_prepared_payload(path) or {}).get("fetch")
    return isinstance(fetch, dict) and bool(fetch.get("source"))


def _checkpoint_folder(run: Path) -> tuple[int, Path] | None:
    """The newest checkpoint's time on disk and folder, under one run folder."""

    held = []
    for leaf in _CHECKPOINT_FOLDERS:
        folder = run / leaf
        if not folder.is_dir():
            continue
        sets = discover_checkpoint_sets(folder)
        if sets:
            held.append((max(path.stat().st_mtime_ns for item in sets for path in item.members.values()),
                         folder))
    return max(held) if held else None


def newest_go_run(config, outdir) -> tuple[Path, Path] | None:
    """``(run folder, checkpoint folder)`` of the newest checkpoint a go run left, or None.

    ``outdir`` may be the run folder (``run-...``), the case folder that holds the
    run folders, or a folder that holds the case folder; the case folder
    ``woof go CONFIG`` writes by itself, ``<config-stem>-go`` beside the
    configuration, is looked in last.
    """

    config, outdir = Path(config), Path(outdir)
    stem = f"{config.stem}-go"
    # A checkpoint folder named directly answers through the run that owns it.
    for leaf in sorted(_CHECKPOINT_FOLDERS, key=len, reverse=True):
        parts = Path(leaf).parts
        if outdir.resolve().parts[-len(parts):] == parts and discover_checkpoint_sets(outdir):
            return outdir.resolve().parents[len(parts) - 1], outdir
    for base in (outdir, outdir / stem, config.parent / stem):
        if not base.is_dir():
            continue
        runs = [base, *(child for child in base.iterdir()
                        if child.is_dir() and run_stamp.is_run_folder(child))]
        held = [(found, run) for run in runs if (found := _checkpoint_folder(run)) is not None]
        if held:
            (_, folder), run = max(held, key=lambda item: item[0][0])
            return run, folder
    return None


def continue_line(config, run) -> str | None:
    """How a run that ended early goes on: its checkpoint's forecast time and the command, or None without one."""

    from woof.go_cli import printable

    try:
        found = _checkpoint_folder(Path(run))
        if found is None:
            return None
        held = resolve_resume_checkpoint(found[1]).checkpoint_set
    except (OSError, ValueError):
        return None
    return (f"go: this forecast can go on from its checkpoint at {held.valid_time:%Y-%m-%d %H:%M} UTC: "
            + printable(["woof", "resume", config, "--outdir", run]))


def recorded_config(folder) -> Path | None:
    """The configuration the go run in ``folder`` was launched with, or None.

    The file it was launched from where it is still there, else the copy its
    prepared bundle holds.
    """

    from woof.go_cli import _bundle_authority_candidates, _checkpoint_run_record

    found = newest_go_run(Path(folder) / "run.toml", folder)
    if found is None:
        return None
    record = _checkpoint_run_record(discover_checkpoint_sets(found[1])[0].handle)
    if record is None:
        return None
    plan = record["plan"]
    source = Path(plan.get("config_source") or "")
    if source.is_file():
        return source
    prepared = record["prepared"] or (plan.get("run_options") or {}).get("prepared_root")
    if not prepared:
        return None
    return next((config for config, _ in _bundle_authority_candidates(
        Path(prepared), plan, plan.get("run_options") or {}, record["prepare_only"]) if config.is_file()), None)


def _go_options(args, *, skip=()) -> list[str]:
    """The options of ``args`` that differ from their defaults, in ``go``'s spelling."""

    from woof.cli import build_parser

    commands = next(action for action in build_parser()._actions
                    if isinstance(action, argparse._SubParsersAction)).choices
    taken = {action.dest for action in commands["go"]._actions}
    words, refused = [], []
    for action in commands[args.command]._actions:
        if not action.option_strings or action.dest in {"help", "outdir", "restart", *skip}:
            continue
        value = getattr(args, action.dest, action.default)
        if value is None or value == action.default:
            continue
        flag = action.option_strings[-1]
        if action.dest not in taken:
            refused.append(flag)
        elif action.nargs == 0:
            words.append(flag)
        elif isinstance(value, (list, tuple)):
            repeated = isinstance(action, argparse._AppendAction)
            words += ([word for item in value for word in (flag, str(item))] if repeated
                      else [flag, *map(str, value)])
        else:
            words += [flag, str(value)]
    if refused:
        raise ValueError(
            f"{', '.join(refused)} {_NOT_GO}, and {args.config} is a woof go configuration. "
            f"Next: repeat the command without {'it' if len(refused) == 1 else 'them'}.")
    return words


def run_command(args) -> list[str] | None:
    """The ``go`` command line of ``woof run CONFIG``, or None for ``run``'s own route."""

    from woof.runplan import DEFAULT_OUTPUT_ROOT

    if args.config is None or not is_go_config(args.config):
        return None
    command = ["go", str(args.config), *_go_options(args)]
    if args.outdir is not None and Path(args.outdir) != DEFAULT_OUTPUT_ROOT:
        command += ["--outdir", str(args.outdir)]
    if getattr(args, "restart", None) is not None:
        command += ["--restart", str(args.restart)]
    print(f"run: {args.config} names a download, so woof go fetches, prepares and runs it",
          flush=True)
    return command


#: Where a case folder keeps the preparations of forecasts run longer.
LONGER_FOLDER = "longer"


def _checkpoint_seconds(checkpoint) -> tuple[float | None, float | None]:
    """``(model seconds, the run's length in seconds)`` the checkpoint records."""

    from woof.go_cli import _checkpoint_header
    from woof.io.restart_continuation import stored_run_seconds

    header = _checkpoint_header(Path(checkpoint))
    elapsed = header.get("elapsed_seconds")
    return (float(elapsed) if isinstance(elapsed, (int, float)) else None), stored_run_seconds(header)


def _longer_hours(args, config, checkpoint) -> float | None:
    """How many hours the forecast is to reach, where that is past its run's end, or None."""

    elapsed, length = _checkpoint_seconds(checkpoint)
    hours = getattr(args, "hours", None)
    if hours is None:
        # A configuration edited to a longer run asks for the same thing.
        asked = ((_prepared_payload(config) or {}).get("experiment") or {}).get("run_seconds")
        hours = float(asked) / 3600.0 if isinstance(asked, (int, float)) else None
        if hours is None or length is None or hours * 3600.0 <= length:
            if elapsed is not None and length is not None and elapsed >= length:
                raise ValueError(
                    f"this forecast is finished: {Path(checkpoint).name} is its last hour "
                    f"({length / 3600.0:g} h). Next: run it longer with "
                    f"woof resume {config} --hours N, N past {length / 3600.0:g}.")
            return None
    if length is None:
        raise ValueError(f"{checkpoint} does not record how long its forecast was, so it cannot be "
                         f"run longer. Next: start a longer forecast with woof go {config}.")
    if hours * 3600.0 < length:
        raise ValueError(f"--hours {hours:g} is before the end of this forecast ({length / 3600.0:g} h). "
                         "Next: leave --hours out to finish it, or give a later hour.")
    return None if hours * 3600.0 == length else float(hours)


def _longer_command(args, config, checkpoint, *, case: Path, hours: float) -> list[str] | None:
    """Prepare ``config`` for ``hours`` and give the ``go`` line that goes on from ``checkpoint``.

    The start and the hours already run are not computed again: the longer
    preparation holds the same start and the same first boundary intervals, the
    restore compares them to the byte, and the model steps from the checkpoint.
    """

    from woof.cli import main
    from woof.companion_setups import run_longer
    from woof.go_cli import _checkpoint_run_record, _file_sha256, _read_prepare_only_record

    options = _go_options(args, skip=("from_checkpoint", "hours"))
    folder = case.resolve() / LONGER_FOLDER / f"{hours:g}h"
    longer = Path(run_longer(config, hours, folder / Path(config).name)["config_path"])
    plan = (_checkpoint_run_record(Path(checkpoint)) or {}).get("plan") or {}
    ran = plan.get("run_options") if isinstance(plan.get("run_options"), dict) else {}
    print(f"resume: running this forecast to {hours:g} h from {Path(checkpoint).name}; the hours "
          f"already run are kept in their own folder", flush=True)
    if _prepared_payload(config) is None:
        # Declared inputs: the run prepares them itself.
        return ["go", str(longer), "--restart", str(checkpoint), *options, "--outdir", str(case)]

    def prepared() -> dict | None:
        run = run_stamp.latest(folder / "prepared")
        record = None if run is None else _read_prepare_only_record(run)
        if (record is None or (record.get("config") or {}).get("sha256") != _file_sha256(longer)
                or not Path(record.get("prepared_root") or "").is_dir()):
            return None
        return record

    record = prepared()
    if record is None:
        words = ["go", str(longer), "--prepare-only", "--outdir", str(folder / "prepared")]
        for key, flag in (("data_dir", "--data-dir"), ("geog_root", "--geog-root"),
                          ("initial_inputs", "--initial-inputs")):
            if ran.get(key) and Path(ran[key]).exists():
                words += [flag, str(ran[key])]
        for binding in ran.get("supplement") or ():
            words += ["--supplement", str(binding)]
        code = main(words)
        if code:
            raise SystemExit(code)
        record = prepared()
        if record is None:
            raise ValueError(f"the longer preparation in {folder / 'prepared'} left no record to run from")
    command = ["go", str(record.get("experiment_config") or longer), "--restart", str(checkpoint),
               "--prepared-root", str(record["prepared_root"]), *options, "--outdir", str(case)]
    if record.get("wps_namelist"):
        command += ["--wps-namelist", str(record["wps_namelist"])]
    return command + _runs_own_words(ran, options)


def _runs_own_words(ran: dict, options: list[str]) -> list[str]:
    """What the run was asked to draw and write, for the command that goes on from it.

    THE BREAKAGE THIS PREVENTS: a run started with ``--products refl`` and stopped was
    resumed with every product drawn, because only the resume's own options were passed on.
    """

    words = []
    if ran.get("render_products") and "--products" not in options:
        words += ["--products", str(ran["render_products"])]
    if ran.get("grib2") and "--grib2" not in options:
        words.append("--grib2")
    return words


def resume_command(args, config) -> list[str] | None:
    """The ``go`` command line that continues ``config``'s newest go run, or None.

    None when ``--outdir`` holds checkpoints of its own and ``config`` declares
    its inputs: ``run --restart`` continues those where they are.
    """

    from woof.go_cli import _checkpoint_run_record, _run_folder_authority

    config, outdir = Path(config), Path(args.outdir)
    prepared_route = _prepared_payload(config) is not None
    named = str(args.from_checkpoint) != LATEST
    if not prepared_route and (named or discover_checkpoint_sets(outdir)):
        return None
    if named:
        checkpoint = resolve_resume_checkpoint(outdir, args.from_checkpoint).checkpoint.resolve()
        run = run_stamp.owning_run(checkpoint)
        run = checkpoint.parent if run is None else Path(run)
    else:
        found = newest_go_run(config, outdir)
        if found is None:
            if not prepared_route:
                return None
            raise ValueError(
                f"no gpuwmrst_d*.npz checkpoint under {outdir} or "
                f"{config.parent / (config.stem + '-go')}, so there is no forecast to continue. A "
                "run writes them every restart_interval_s. Next: name the run folder with "
                f"--outdir RUN_DIR, or start the forecast with woof go {config}.")
        run, folder = found
        resolution = resolve_resume_checkpoint(folder)
        for note in resolution.skipped:
            print(f"resume: skipped newer checkpoint {note}", flush=True)
        checkpoint = resolution.checkpoint
        if (not prepared_route and _checkpoint_run_record(checkpoint) is None
                and _run_folder_authority(run) is None):
            return None
    case = run.parent if run_stamp.is_run_folder(run) else run
    longer = _longer_hours(args, config, checkpoint)
    if longer is not None:
        return _longer_command(args, config, checkpoint, case=case, hours=longer)
    options = _go_options(args, skip=("from_checkpoint", "hours"))
    plan = (_checkpoint_run_record(checkpoint) or {}).get("plan") or {}
    ran = plan.get("run_options") if isinstance(plan.get("run_options"), dict) else {}
    command = ["go", str(config), "--restart", str(checkpoint), *options, *_runs_own_words(ran, options)]
    if case.resolve() != (config.parent / f"{config.stem}-go").resolve():
        command += ["--outdir", str(case)]
    print(f"resume: continuing {run} from {checkpoint.name} with woof go; the rest of the "
          "forecast goes to a run folder of its own beside it", flush=True)
    return command

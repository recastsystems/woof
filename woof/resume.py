"""``woof resume`` -- continue a run from its newest valid checkpoint.

Thin sugar over the proven restart machinery: this module only LOCATES a
checkpoint.  Everything that makes a resume safe -- the manifest-valid
member proof, the config/setup/physics identity checks, the complete
tree-set refusal -- already lives in :mod:`woof.io.restart` and
:mod:`woof.supervisor` and runs unchanged when the located path is
handed to the ordinary ``run --restart`` dispatch.  Nothing here relaxes
a refusal; an invalid NEWEST checkpoint is skipped with a printed reason
and the next-newest valid one is taken, which is exactly what an
operator does by hand after a crash mid-write.

Checkpoint naming (``woof.io.restart.restart_filename`` and
``write_tree_restart``): ``gpuwmrst_d0X_YYYY-MM-DD_HH_MM_SS.npz`` for a
single domain, with a ``__<checkpoint_set_id>`` member suffix for tree
sets.  A SET is every file sharing one instant + set id; its handle is
the lowest grid id (the root), which is the path ``restore_tree_restart``
expects.
"""

from __future__ import annotations

import contextlib
import functools
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from woof.checkpoint_retention import (  # noqa: F401 -- re-exported: the doors import them from here too
    DEFAULT_KEEP_CHECKPOINTS, KEEP_CHECKPOINTS_ENV, add_retention_argument, checkpoint_sets_argument)

#: ``restart_filename``'s instant, made discoverable: the strftime pattern
#: is ``%Y-%m-%d_%H_%M_%S`` and tree members append ``__<set id>``.
_CHECKPOINT_NAME = re.compile(
    r"^gpuwmrst_d(?P<grid_id>[0-9]+)_"
    r"(?P<instant>[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2})"
    r"(?P<set_id>__.+)?\.npz$")

_INSTANT_FORMAT = "%Y-%m-%d_%H_%M_%S"

#: The ``--from`` spelling that asks for discovery instead of a path.
LATEST = "latest"


@dataclass(frozen=True)
class CheckpointSet:
    """One restart instant: every domain member written together."""

    valid_time: datetime
    set_id: str | None            # tree checkpoint_set_id suffix, sans "__"
    members: dict[int, Path]      # grid_id -> file

    @property
    def handle(self) -> Path:
        """The member ``run --restart`` takes: the root (lowest grid id)."""
        return self.members[min(self.members)]

    def describe(self) -> str:
        ids = ",".join(f"d{gid:02d}" for gid in sorted(self.members))
        tag = "" if self.set_id is None else f" set {self.set_id}"
        return (f"{self.valid_time.strftime(_INSTANT_FORMAT)}"
                f"{tag} ({ids})")


@dataclass(frozen=True)
class ResumeResolution:
    checkpoint: Path
    checkpoint_set: CheckpointSet | None   # None for an explicit --from path
    skipped: tuple[str, ...]               # newer sets refused, with reasons
    #: Disclosures about the resume itself, for the caller to print
    #: alongside ``skipped``.  Never a refusal and never a condition:
    #: each entry states something true about this resume that the
    #: operator could otherwise only derive from two modules or not at
    #: all (which memory mode this run resolves to, which road wrote
    #: the checkpoint).  Empty when there is nothing to say.
    notes: tuple[str, ...] = ()


def discover_checkpoint_sets(outdir) -> list[CheckpointSet]:
    """Every complete-on-disk checkpoint set in ``outdir``, newest first.

    Newest-first is by restart valid time, then by file modification time
    for two sets checkpointing the same instant (a supervisor retry writes
    a fresh set id at the same model clock), then by set id.

    The mtime is read in nanoseconds and the set id breaks the remaining
    tie.  Second-resolution mtimes and a coarsening filesystem could put
    two sets for one model instant on an exact tie, and the order then
    fell out of ``Path.glob`` discovery -- so which checkpoint a resume
    continued from was a property of the filesystem, not of the run.  A
    set with no id sorts below any set that has one.
    """
    outdir = Path(outdir)
    groups: dict[tuple[str, str | None], dict[int, Path]] = {}
    for path in outdir.glob("gpuwmrst_d*.npz"):
        match = _CHECKPOINT_NAME.fullmatch(path.name)
        if match is None:
            continue
        key = (match.group("instant"), match.group("set_id"))
        groups.setdefault(key, {})[int(match.group("grid_id"))] = path
    sets = [
        CheckpointSet(
            valid_time=datetime.strptime(instant, _INSTANT_FORMAT),
            set_id=None if set_id is None else set_id[2:],
            members=members)
        for (instant, set_id), members in groups.items()
    ]
    return sorted(
        sets,
        key=lambda s: (s.valid_time,
                       max(path.stat().st_mtime_ns
                           for path in s.members.values()),
                       "" if s.set_id is None else s.set_id),
        reverse=True)


def checkpoint_retention() -> int | None:
    """Complete sets to keep, from :data:`KEEP_CHECKPOINTS_ENV`; None keeps all."""
    raw = os.environ.get(KEEP_CHECKPOINTS_ENV, "").strip()
    if not raw:
        return None
    try:
        keep = int(raw)
    except ValueError:
        raise ValueError(
            f"{KEEP_CHECKPOINTS_ENV}={raw!r} is not a whole number of "
            "checkpoint sets; 0 keeps every set") from None
    if keep < 0:
        raise ValueError(
            f"{KEEP_CHECKPOINTS_ENV}={raw!r} is negative; 0 keeps every set")
    return keep or None


@contextlib.contextmanager
def retention_scope(keep: int | None, *, named=None):
    """Hand a forecast ``keep`` as its checkpoint retention, then put back what was there.

    The forecast's checkpoint writer reads the number of sets to keep from
    :data:`KEEP_CHECKPOINTS_ENV` (0 keeps every set), in this process when it
    is hosted here and in the stage subprocess, which inherits this
    environment, when it is not.  ``None`` inherits a hosting caller's
    policy, or selects the ordinary one-set default when unset.

    ``named`` is a ``--checkpoint-at`` value: such a run writes only the
    instants a later leg restarts from, so with no number asked for each of
    them stays.  Keeping the newest alone removed the earlier named set the
    moment the later one was whole.
    """
    with retention_restored():
        choose_retention(keep, named=named)
        yield


def choose_retention(keep: int | None, *, named=None) -> None:
    """The one retention rule of every door, written where the writer reads it.

    A number asked for wins, then a policy already in the environment, then
    the newest set alone (every set for the instants ``--checkpoint-at`` names).
    """
    if keep is None and not os.environ.get(KEEP_CHECKPOINTS_ENV, "").strip():
        keep = 0 if named else DEFAULT_KEEP_CHECKPOINTS
    if keep is not None:
        os.environ[KEEP_CHECKPOINTS_ENV] = str(int(keep))


@contextlib.contextmanager
def retention_restored():
    """Give the environment its checkpoint retention back on the way out."""
    previous = os.environ.get(KEEP_CHECKPOINTS_ENV)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(KEEP_CHECKPOINTS_ENV, None)
        else:
            os.environ[KEEP_CHECKPOINTS_ENV] = previous


def newest_set_by_default(main):
    """A prepared runner's ``main`` keeps the newest set, as ``woof go`` does.

    ``woof go`` and ``woof run-plan`` hand the runner their own retention;
    started by ``woof sim`` or by itself it kept every hourly set: 12 sets,
    11.8 GB of the 30.8 GB a 12 h 12 km and 3 km run wrote, of which a resume
    reads the last.  ``main`` applies its own ``--keep-checkpoints`` inside
    this scope (:func:`apply_retention_argument`).
    """
    @functools.wraps(main)
    def run(*args, **kwargs):
        with retention_scope(None):
            return main(*args, **kwargs)
    return run


def apply_retention_argument(args) -> None:
    """A typed ``--keep-checkpoints`` outranks what the runner inherited."""
    if getattr(args, "keep_checkpoints", None) is not None:
        os.environ[KEEP_CHECKPOINTS_ENV] = str(int(args.keep_checkpoints))


def retire_superseded_checkpoints(outdir, keep: int | None = None) -> list[Path]:
    """Remove every checkpoint set older than the newest ``keep`` complete ones.

    ``keep`` defaults to :func:`checkpoint_retention`.  A set counts as
    complete when every domain its own header declares is on disk
    (:func:`_whole_on_disk`); a torn set newer than the kept ones is left
    alone (resume skips it with its reason), and anything older than the
    kept ones goes.  Returns the removed files.

    A retired set's ``.member.json`` binding (the ensemble member identity
    record ``restart_roster.bind_checkpoint_member`` writes beside a set's
    root) goes with it, and so does a binding older than every kept set
    whose own set is already gone.  The first call for a run folder says
    its retention in the run's log, and every retirement says what went.
    THE BREAKAGE THIS PREVENTS (WOOF 10-member 3 -> 1 km 48 h ensemble,
    2026-11-17/18): the members kept exactly the two sets
    ``--keep-checkpoints 2`` asked for, but every retired set's binding
    stayed (470 of them beside 40 restart files) and the log said nothing,
    so the box was read as keeping all 48 hourly sets, the 222 GB of kept
    member histories under ``run/members`` were taken for restart sets,
    and nobody could tell from the run what retention it had.
    """
    outdir = Path(outdir)
    keep = checkpoint_retention() if keep is None else (int(keep) or None)
    _say_retention(outdir, keep)
    if not keep:
        return []
    sets = discover_checkpoint_sets(outdir)
    if not sets:
        return []
    kept, removed, kept_sets, said = 0, [], [], []
    for item in sets:
        if kept < keep:
            kept += _whole_on_disk(item)
            kept_sets.append(item)
            continue
        count, size = 0, 0
        for path in item.members.values():
            try:
                bytes_ = path.stat().st_size
                path.unlink()
            except FileNotFoundError:
                continue
            removed.append(path)
            count, size = count + 1, size + bytes_
        for path in item.members.values():
            path.with_suffix(".member.json").unlink(missing_ok=True)
        if count:
            said.append((item, count, size))
    oldest = min(item.valid_time for item in kept_sets)
    for binding in outdir.glob("gpuwmrst_d*.member.json"):
        root = binding.with_name(binding.name[:-len(".member.json")] + ".npz")
        match = _CHECKPOINT_NAME.fullmatch(root.name)
        if (match is not None and not root.exists()
                and datetime.strptime(match.group("instant"), _INSTANT_FORMAT) < oldest):
            binding.unlink(missing_ok=True)
    for item, count, size in said:
        print(f"checkpoint retention: {_retention_folder(outdir)} retired the "
              f"{item.valid_time:%Y-%m-%d %H:%M:%S} set ({count} files, "
              f"{size / 1e6:.1f} MB); it keeps the newest {keep}", flush=True)
    return removed


#: Run folders whose retention this process has said in its log.
_RETENTION_SAID: set[str] = set()


def _retention_folder(outdir: Path) -> str:
    return "/".join(Path(outdir).parts[-2:])


def _say_retention(outdir: Path, keep: int | None) -> None:
    """One line a run folder, the first time its retention is applied."""
    key = os.path.abspath(outdir)
    if key in _RETENTION_SAID:
        return
    _RETENTION_SAID.add(key)
    asked = os.environ.get(KEEP_CHECKPOINTS_ENV, "").strip() or "unset"
    if keep:
        how = (f"keeps the newest {keep} complete restart set{'' if keep == 1 else 's'}; an older set and its "
               "member binding go once a newer set is whole")
    else:
        how = "keeps every restart set"
    print(f"checkpoint retention: {_retention_folder(outdir)} {how} "
          f"({KEEP_CHECKPOINTS_ENV}={asked})", flush=True)


def _whole_on_disk(item: CheckpointSet) -> bool:
    """Whether every domain ``item``'s own header declares is on disk.

    Judged from the set itself and never from its neighbours.  A tree
    set's member count follows the live tree: it grows when a nest is
    born and shrinks when one retires.  Measuring every set against the
    largest one in the directory meant that, once a nest retired, no
    later set ever counted as complete, so nothing was pruned again and
    the checkpoints piled up for the rest of the run.  The same rule let
    a torn newer set (children written, root commit marker not yet) with
    as many files as an older whole set stand in for it, and the whole
    one was removed.

    A header that cannot be read vouches for nothing.  A single-domain
    checkpoint declares no ``domain_ids`` and carries no set id; it is
    whole by itself.
    """
    from woof.io.restart import read_restart_header

    try:
        header = read_restart_header(item.handle)
    except (OSError, ValueError):
        return False
    declared = header.get("domain_ids") if isinstance(header, dict) else None
    if declared is None:
        return item.set_id is None and len(item.members) == 1
    try:
        return sorted(int(gid) for gid in declared) == sorted(item.members)
    except (TypeError, ValueError):
        return False


def _default_validate(path: Path) -> None:
    from woof.supervisor import validate_manifest_checkpoint

    validate_manifest_checkpoint(path)


def _default_read_header(path: Path) -> dict:
    from woof.io.restart import read_restart_header

    return read_restart_header(path)


def _check_set(candidate: CheckpointSet, validate, read_header) -> None:
    """Raise with the reason this set cannot be resumed from."""
    header = read_header(candidate.handle)
    declared = header.get("domain_ids")
    if declared is not None and sorted(candidate.members) != list(declared):
        raise ValueError(
            f"tree set declares domains {list(declared)} but only "
            f"{sorted(candidate.members)} are on disk (torn set)")
    for grid_id in sorted(candidate.members):
        validate(candidate.members[grid_id])


_MEMORY_MODE_WORDS = {
    "off": "resident",
    "on": "streamed",
    "auto": "streamed where one budget fits the domain and resident "
            "otherwise",
    "mixed": "a per-domain mix of streamed and resident grids",
}


def _resolved_memory_mode(config) -> str | None:
    """The words for the mode THIS run's experiment resolves [tiles] to.

    The combination restart x memory mode is free by construction:
    :func:`woof.core.streaming.identity_payload_entry` contributes
    nothing to the restart identity, so a checkpoint written streamed
    resumes resident and one written resident resumes streamed.  That is
    a promise worth stating rather than leaving the operator to infer
    from two modules, and it is stated as a fact, never as a condition:
    nothing here can refuse a resume.

    ``None`` when the config cannot be read as a config at all; a
    disclosure declines to guess, and the loader that owns the refusal
    makes it a moment later.
    """
    from woof.core.streaming import StreamingOptions

    config = Path(config)
    if not config.is_file():
        return None
    import tomllib

    try:
        with open(config, "rb") as stream:
            raw = tomllib.load(stream)
    except (OSError, ValueError):
        return None
    tables = [raw.get("tiles")]
    domains = raw.get("domain")
    if isinstance(domains, list):
        tables += [dom.get("tiles") for dom in domains
                   if isinstance(dom, dict) and "tiles" in dom]
    modes = []
    for table in tables:
        try:
            options = StreamingOptions.from_mapping(
                table, source=str(config))
        except (TypeError, ValueError):
            return None
        modes.append(options.mode)
    return _MEMORY_MODE_WORDS.get(
        modes[0] if len(set(modes)) == 1 else "mixed")


def resume_memory_mode_note(config) -> str | None:
    """Which memory mode THIS resume resolves to, and why the file agrees.

    Stated as a fact and never as a condition: nothing here can refuse a
    resume.  See :func:`_resolved_memory_mode` for why the combination
    restart x memory mode is free, and :func:`resume_written_mode_note`
    for the half of the sentence that comes off the checkpoint itself.
    """
    resolved = _resolved_memory_mode(config)
    if resolved is None:
        return None
    return (f"this run resolves [tiles] to {resolved}; the checkpoint is "
            "mode-independent by contract (streaming contributes nothing "
            "to the restart identity), so a checkpoint written either way "
            "resumes either way")


def resume_written_mode_note(checkpoint, *, read_header=_default_read_header,
                             config=None) -> str | None:
    """What the CHECKPOINT says it was written with, beside this run's mode.

    The sentence the memory-mode disclosure could not say on its own.
    ``resume_memory_mode_note`` reads the experiment and can therefore
    only ever report the mode of the run doing the READING; the file's
    own ``written_mode`` stamp (``woof.io.restart.written_mode_note``)
    is the other half, and it is the half an operator cannot recover
    once the run that died has taken its logs with it.

    ``None`` costs nothing and refuses nothing.  It is the answer for a
    checkpoint that names no road (one written before the stamp existed,
    or one written by the streamed writer, which does not stamp yet; see
    ``woof.io.restart.written_mode_note``) and for a header that cannot
    be read at all, which the restart machinery refuses a moment later
    with the file in its hands.  So no note is read as "the file does
    not say", and the note is only ever made about a file that does.
    """
    from woof.io.restart import header_written_mode

    try:
        written = header_written_mode(read_header(checkpoint))
    except Exception:
        return None
    if written is None:
        return None
    resolved = None if config is None else _resolved_memory_mode(config)
    if resolved is None:
        return (f"this checkpoint was WRITTEN {written}; the restart is "
                "mode-independent by contract (streaming contributes "
                "nothing to the restart identity), so it resumes either "
                "way")
    return (f"this checkpoint was WRITTEN {written} and this run resolves "
            f"[tiles] to {resolved}; the restart is mode-independent by "
            "contract (streaming contributes nothing to the restart "
            "identity), so the difference is disclosed and never refused")


def resolve_resume_checkpoint(outdir, spec: str | Path = LATEST, *,
                              validate=_default_validate,
                              read_header=_default_read_header,
                              config=None) -> ResumeResolution:
    """Resolve ``--from`` to a checkpoint path the run machinery accepts.

    An explicit path is returned as-is after an existence check -- the
    restart machinery owns its validation and its identity refusals.
    ``latest`` walks the discovered sets newest first and returns the
    first whose members are all manifest-valid and whose tree header
    agrees with the files on disk; every newer set refused on the way is
    recorded so the caller can print why the resume point is older than
    the newest file.

    ``config`` is the experiment being resumed.  It contributes
    disclosure and never a refusal: it supplies the ``notes`` entry
    naming which memory mode this run resolves to and why the checkpoint
    does not care (:func:`resume_memory_mode_note`).  A config that
    cannot be read contributes no note and stops nothing; the loader
    that owns that refusal makes it a moment later.

    The resolved checkpoint contributes the other half of that sentence
    when it carries one: the road it was WRITTEN on
    (:func:`resume_written_mode_note`).  A file that names no road
    contributes nothing and resumes exactly as it always did.
    """
    outdir = Path(outdir)
    notes = () if config is None else tuple(
        note for note in (resume_memory_mode_note(config),)
        if note is not None)

    def with_written_mode(checkpoint) -> tuple[str, ...]:
        written = resume_written_mode_note(
            checkpoint, read_header=read_header, config=config)
        return notes if written is None else notes + (written,)

    if str(spec) != LATEST:
        checkpoint = Path(spec)
        if not checkpoint.is_file():
            raise ValueError(
                f"--from checkpoint {checkpoint} does not exist; pass a "
                f"gpuwmrst_*.npz file or '{LATEST}' to discover the "
                f"newest valid set in {outdir}")
        return ResumeResolution(checkpoint=checkpoint, checkpoint_set=None,
                                skipped=(),
                                notes=with_written_mode(checkpoint))
    candidates = discover_checkpoint_sets(outdir)
    if not candidates:
        # The breakage and the way out, and nothing about which ROUTE the
        # config steers to: every route this tree ships writes
        # gpuwmrst_d*.npz when restart_interval_s is positive, so a
        # sentence saying otherwise named a limit that does not exist.
        raise ValueError(
            f"no gpuwmrst_d*.npz checkpoint files in {outdir}; resume "
            "needs the --outdir of the run being continued, and that run "
            "must have written a restart (restart_interval_s).  Resume "
            "requires a complete valid set of gpuwmrst_d*.npz "
            "checkpoints")
    skipped: list[str] = []
    for candidate in candidates:
        try:
            _check_set(candidate, validate, read_header)
        except Exception as exc:
            skipped.append(f"{candidate.describe()}: {exc}")
            continue
        return ResumeResolution(checkpoint=candidate.handle,
                                checkpoint_set=candidate,
                                skipped=tuple(skipped),
                                notes=with_written_mode(candidate.handle))
    raise ValueError(
        f"every checkpoint set in {outdir} failed validation; refusing "
        "to guess.  Reasons, newest first:\n  " + "\n  ".join(skipped))


# --- the experiment argument -------------------------------------------
#
# A resume is given TWO things: the run directory and the configuration
# that run used.  The directory it is given is the run's own, and the run
# wrote its configuration into it -- so a resume that could not open the
# second argument was refusing a question it already had the answer to.
# Reported from a desktop install whose terminal built the argument out
# of the run's NAME while the file on disk carried the ".toml" the file
# manager was hiding.


#: What a run directory calls the configuration it was made from, in the
#: order a run directory is asked for one.  The three are written by
#: three different routes and do not appear together: ``child.toml`` is
#: ``woof downscale``'s derived child (:data:`woof.downscale.
#: DERIVED_CHILD_CONFIG_NAME`), ``experiment.toml`` is a prepared
#: forecast's, and ``captured-config-<run id>.toml`` is the exact payload
#: :mod:`woof.supervisor` handed its worker.  The capture is a glob
#: because its name carries the run id, and a directory resumed more than
#: once holds one per run.
RUN_RECORD_NAMES = ("child.toml", "experiment.toml")
RUN_RECORD_GLOB = "captured-config-*.toml"


@dataclass(frozen=True)
class ExperimentResolution:
    """Which file a resume will load as its experiment, and how it got there."""

    path: Path
    #: ``"<path>: <what it is instead>"`` for every rung that was not
    #: taken, in the order they were tried.  The refusal prints all of
    #: them; a resolution that succeeded on rung one has none.
    tried: tuple[str, ...] = ()
    #: How this file was reached, when it was not the argument as typed.
    #: ``None`` for the argument itself, which needs no explanation.
    note: str | None = None


def _run_record_candidates(outdir: Path) -> list[Path]:
    """The documents the run in ``outdir`` wrote to record its own config.

    Newest capture first, because a directory resumed more than once
    holds one capture per run and the last one is the configuration the
    last run was given.  Ordered by modification time in nanoseconds with
    the name breaking a tie, for the reason
    :func:`discover_checkpoint_sets` sorts the way it does: a coarsening
    filesystem must not decide which document a resume reads.
    """

    def stamp(path: Path) -> tuple[int, str]:
        try:
            return (path.stat().st_mtime_ns, path.name)
        except OSError:
            return (0, path.name)

    captures = sorted(outdir.glob(RUN_RECORD_GLOB), key=stamp, reverse=True)
    return [outdir / name for name in RUN_RECORD_NAMES] + captures


def resolve_resume_experiment(argument, outdir) -> ExperimentResolution:
    """The experiment ``woof resume ARG --outdir OUT`` should load.

    The argument as typed, first and always: an invocation that already
    names a readable configuration resolves on rung one and nothing else
    here is reached.  When it does not, four more rungs are tried in this
    order, and the refusal at the end names every one of them with what
    was found there instead:

    1. ``ARG`` -- what the reader typed, relative to the working
       directory exactly as every other path argument is.
    2. ``ARG.toml`` -- the extension a file manager hides and a caller
       building the argument out of a run's name never had.
    3. ``OUT/ARG`` -- the argument read against the run directory rather
       than against whatever directory the process happens to be in.
       Skipped for an absolute argument, which rungs 1 and 2 have
       already tried under that exact spelling.
    4. ``OUT/ARG.toml`` -- the two above together.
    5. the configuration the run in ``OUT`` recorded for itself
       (:data:`RUN_RECORD_NAMES`, :data:`RUN_RECORD_GLOB`).  This is the
       rung that makes the argument redundant in practice: the run
       directory a resume is pointed at already holds the bytes that run
       was made from, and those are the bytes the restart identity check
       is going to want.

    Nothing here relaxes a refusal.  Every rung has to be a readable,
    non-empty regular file by :func:`woof.experiment.config_path_kind`,
    which is the judgement the loader makes a moment later on the file
    this returns, and that file reaches the loader unchanged.
    """

    from woof.experiment import config_path_kind

    argument = Path(argument)
    outdir = Path(outdir)
    suffixed = Path(str(argument) + ".toml")
    already_toml = argument.suffix.lower() == ".toml"

    ladder: list[tuple[Path, str | None]] = [(argument, None)]
    if not already_toml:
        ladder.append((suffixed,
                       "the argument with the .toml extension a file "
                       "manager hides"))
    if not argument.is_absolute():
        ladder.append((outdir / argument,
                       "the argument read against --outdir instead of "
                       "the working directory"))
        if not already_toml:
            ladder.append((outdir / suffixed,
                           "the argument read against --outdir, with the "
                           ".toml extension"))
    for record in _run_record_candidates(outdir):
        ladder.append((record,
                       "the configuration the run in --outdir recorded "
                       "for itself"))

    tried: list[str] = []
    seen: set[str] = set()
    for candidate, note in ladder:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        kind = config_path_kind(candidate)
        if kind is None:
            return ExperimentResolution(
                path=candidate, tried=tuple(tried), note=note)
        tried.append(f"{candidate}: {kind}")

    from woof.explain import layered

    listing = "".join(f"\n    {entry}" for entry in tried)
    raise ValueError(layered(
        f"no configuration to resume: {argument} is not a readable "
        "configuration file, and neither is anything this resume could "
        f"name for it.  Tried:{listing}\n"
        "  remedy: pass the experiment .toml that `woof domain` wrote, "
        "or point --outdir at the directory the interrupted run wrote -- "
        f"it holds {' or '.join(RUN_RECORD_NAMES)} or {RUN_RECORD_GLOB} "
        "beside its gpuwmrst_d*.npz checkpoints.",
        "A resume is given the run's directory as well as its "
        "configuration, so the argument is resolved against that "
        "directory and then against the record the run wrote into it "
        "before anything is refused: the argument as typed, the same "
        "argument with the .toml a file manager hides, both of those "
        "read against --outdir, and last the configuration the run "
        "itself recorded.  Every rung is judged by the loader's own "
        "readable-regular-file test, so this ladder cannot admit a path "
        "the loader would then reject."))


# --- a downscaled child is not a run that resume can continue ----------


@dataclass(frozen=True)
class OfflineChildRun:
    """The ``woof downscale`` child that occupies a run directory."""

    outdir: Path
    #: The configuration this directory RECORDS, or ``None`` when it
    #: records none.  Only the ``--point`` derivation writes
    #: ``child.toml`` into ``--out``; a ``--child-config`` run is handed
    #: its configuration from outside the run directory, so that route
    #: leaves this empty and is named by what the run wrote instead
    #: (:func:`offline_child_run_at`).
    config: Path | None
    #: ``report.json`` when the child published one, which it does for
    #: BOTH outcomes: at its last frame, and at the health check that
    #: finds its fields non-finite.  The presence of the document says
    #: only that the child got far enough to publish one; ``result`` is
    #: the verdict, and :attr:`finished` is the reading of it.
    report: Path | None
    result: str | None
    frames: tuple[Path, ...]
    #: The one sentence under the report's ``failure`` block when it
    #: carries one, so this directory can say why the child stopped and
    #: not merely that it did.  It is appended after ``frames`` rather
    #: than placed beside ``result``: a field inserted into the middle
    #: of a frozen dataclass moves every positional index after it.
    failure: str | None = None

    @property
    def finished(self) -> bool:
        """Did this child reach its last frame?

        WHAT BREAKAGE THIS PREVENTS (gate law).  Read as "a report
        exists", this says a child that stopped at model second 2760 of
        28800 finished, and :func:`offline_child_resume_refusal` then
        withholds from that reader the one remedy they need -- run it
        again -- and offers them the frames instead.  A child that
        blows up publishes ``report.json`` too, with ``result`` FAIL
        and its capsule under ``failure``, so the verdict is what
        separates the two outcomes and the document's presence is not.
        """

        return self.report is not None and self.result == "PASS"


def _report_names_a_child(report: dict) -> bool:
    """Does this ``report.json`` say a downscaled child wrote it?

    Three readings, in the order they became true.  The document names
    its own pipeline, which both of a child's outcomes write; a child
    that reached its last frame counts its steps; and one that stopped
    being finite carries the capsule instead, whose first sentence is
    what the refusal quotes.  ``report.json`` is a name several routes
    in this tree write, so the reading is of the CONTENT and never of
    the file existing.
    """

    from woof.offline_child import CHILD_REPORT_PIPELINE

    if report.get("pipeline") == CHILD_REPORT_PIPELINE:
        return True
    if "child_steps" in report:
        return True
    failure = report.get("failure")
    return isinstance(failure, dict) and "summary" in failure


def offline_child_run_at(outdir) -> OfflineChildRun | None:
    """The downscaled child in ``outdir``, or ``None`` for anything else.

    THE ROUTE IS NAMED BY WHAT THE RUN WROTE.  ``woof downscale``
    leaves its plan document; a child's own ``report.json`` names its
    pipeline and carries either the steps of a run that reached its last
    frame or the capsule of one that stopped being finite
    (:func:`_report_names_a_child`).  Any of those names the route, and
    the configuration file beside them is read as a record, not as the
    marker.

    WHAT BREAKAGE THIS PREVENTS (gate law).  Requiring ``child.toml``
    in the directory recognised only the ``--point`` derivation, which
    is the one route that writes that file into ``--out``.  The same
    child run with its configuration handed in through
    ``--child-config`` -- which is where a configuration lives whenever
    a desktop or a script composed it -- was not recognised as a child
    at all, so a reader whose child blew up was answered "no
    gpuwmrst_d*.npz checkpoint files" instead of being handed the
    capsule and the re-run remedy this whole route exists to deliver.
    A configuration file on its own still names nothing: a reader is
    free to keep a file of that name anywhere.
    """

    import json

    from woof.downscale import (DERIVED_CHILD_CONFIG_NAME,
                                 DOWNSCALE_PLAN_NAME)

    outdir = Path(outdir)
    report_path = outdir / "report.json"
    report: dict = {}
    if report_path.is_file():
        try:
            loaded = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded = None
        if isinstance(loaded, dict):
            report = loaded
    if (not (outdir / DOWNSCALE_PLAN_NAME).is_file()
            and not _report_names_a_child(report)):
        return None
    config = outdir / DERIVED_CHILD_CONFIG_NAME
    # A child that was STOPPED carries its sentence under ``stop`` rather
    # than ``failure`` (result STOPPED): it did not fail, and the reader
    # is told why it ended all the same.
    failure = report.get("failure") or report.get("stop")
    summary = failure.get("summary") if isinstance(failure, dict) else None
    return OfflineChildRun(
        outdir=outdir, config=(config if config.is_file() else None),
        report=report_path if report else None,
        result=(str(report["result"]) if "result" in report else None),
        frames=tuple(sorted(outdir.glob("wrfout_d*"))),
        failure=(str(summary) if summary else None))


def offline_child_resume_refusal(child: OfflineChildRun) -> str:
    """Why a downscaled child cannot be resumed, and what to do instead.

    The concrete breakage: ``woof resume`` dispatches to ``woof run``,
    and a downscaled child's root is forced at every step from the
    ARCHIVED PARENT -- the initial state interpolated out of the parent
    history, the lateral boundary tendencies built from those frames on
    the parent's own cadence, the child-grid surface seed.  All of it is
    ``woof downscale``'s preparation; ``woof run`` has none of it and
    would integrate the child's root with no lateral forcing at all.
    ``woof downscale --restart`` is the door that continues a stopped
    child from its own checkpoint (:mod:`woof.offline_child_resume`), so
    a child with a checkpoint of its own is sent there, and one without
    is re-run.

    The way out depends on what the directory holds, and the reading
    that decides it is the report's VERDICT, never the report's
    existence: a child publishes one at its last frame and also at the
    health check that finds its fields non-finite.  A child whose
    report records PASS reached its last frame, so there is nothing
    left to integrate and what the reader almost certainly came for is
    the pictures: the render line goes first.  A child that stopped
    inside its forecast -- no report at all, or one carrying a failure
    -- is re-run, its own capsule is quoted back to it when it wrote
    one, and its frames can still be drawn.
    """

    from woof.explain import layered

    outdir = child.outdir
    frames = len(child.frames)
    draw = (f"woof render {outdir / 'wrfout_d*'} --series "
            f"--out {outdir / 'render'}")
    if child.finished:
        action = (
            f"there is nothing to resume in {outdir}: the downscaled "
            "child that wrote it reached its last frame, and its "
            f"report.json records the run as {child.result or 'finished'}."
            f"\n  remedy: draw the {frames} frame(s) it left:  {draw}")
    else:
        stopped = (
            f"{outdir} holds a downscaled child that did not reach its "
            "last frame, and `woof resume` cannot continue one: a "
            "child is forced at every step from the archived parent, "
            "and only `woof downscale` prepares that forcing.")
        if child.failure:
            stopped += f"  Its report.json says why:  {child.failure}"
        own = [item for item in discover_checkpoint_sets(outdir)
               if len(item.members) == 1]
        if own:
            # The child's own checkpoints: `woof downscale --restart`
            # continues it into this folder (woof.offline_child_resume).
            remedy = (
                "\n  remedy: continue it with the `woof downscale` command "
                f"that started it, adding  --restart latest  (--out {outdir}; "
                f"its newest checkpoint is {own[0].handle.name})")
        else:
            remedy = ("\n  remedy: run `woof downscale` again with the "
                      "same arguments and a fresh --out (it wrote no "
                      "checkpoint of its own to continue from)")
        action = (
            stopped + remedy
            + (f", or draw the {frames} frame(s) already written:  {draw}"
               if frames else "."))
    return layered(
        action,
        "`woof resume` is sugar over `woof run --restart`, and `woof "
        "run` reads one configuration and the inputs that configuration "
        "declares.  A downscaled child declares neither of the two things "
        "it actually runs on: its initial state is interpolated out of "
        "the parent history archive and its lateral boundaries are built "
        "from the parent frames, both by `woof downscale`, so it is "
        "`woof downscale --restart` that continues a child from its own "
        "checkpoint: it prepares that forcing again and restores the "
        "checkpoint into it.  The checkpoints in this directory are also "
        "what the NEXT downscale reads as parent evidence.  On a "
        "shell that does not expand a pattern for a native command "
        "(PowerShell), name the frames instead of the wrfout_d* above.")


PREPARED_SEARCH_DEPTH = 6
RUN_RECEIPT_NAMES = ("report.json", "run-receipt.json")


def _walk_directories(root: Path, max_depth: int, *, prune=None):
    """Every directory at or under ``root``, symlinks never followed.

    A symlinked directory is skipped rather than resolved: following one
    would let a link inside the source job's output tree point anywhere
    on the node, and every caller here is answering "what did THIS run
    write", which a link does not answer.

    ``prune`` is asked about each directory AFTER it is yielded.  When it
    answers true the subtree below that directory is not walked, which is
    how a container whose interior belongs to it -- a bundle root -- is
    reported once instead of once per document inside it.
    """
    try:
        base = root.resolve(strict=True)
    except OSError:
        return
    if not base.is_dir():
        return
    frontier = [(base, 0)]
    while frontier:
        directory, depth = frontier.pop()
        yield directory
        if depth >= max_depth:
            continue
        if prune is not None and prune(directory):
            continue
        try:
            entries = sorted(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.is_symlink() or not entry.is_dir():
                continue
            if not entry.is_relative_to(base):
                continue
            frontier.append((entry, depth + 1))


def discover_prepared_roots(outdir,
                            *, max_depth: int = PREPARED_SEARCH_DEPTH
                            ) -> list[Path]:
    """Every prepared input bundle the run under ``outdir`` left behind.

    A bundle root is a directory carrying one of
    ``woof.stage_cli.BUNDLE_DOCUMENTS`` -- the same document names the
    forecast stage binds a bundle by, so this asks the tree what it is
    rather than where it was expected to be.  That matters because the
    alternative, a table of per-chain paths, is wrong the first time a
    chain renames a directory, and it is wrong silently: the resume
    refuses for a drifted path table and names the bundle as missing.

    A bundle ROOT is what comes back, never every directory holding a
    bundle document, and the walk is pruned at the first match to keep
    that true.  A real prepared TREE bundle has an INTERIOR made of the
    same file names: ``woof/prepared_domain_tree_forecast.py`` requires
    ``<root>/hierarchy-artifacts/receipt.json`` at :1129 and
    ``<root>/hierarchy-artifacts/domains/dNN/receipt.json`` for every
    grid at :1254.  Counting those as siblings of the root they belong
    to turns one bundle into five and makes a sound resume look
    ambiguous, so the subtree below a match is the bundle's own business
    and is not walked.

    The walk stays inside ``outdir``, never follows a symlink and stops
    at ``max_depth``.  Returns sorted absolute paths; an empty list means
    the run wrote no bundle, which is a real answer and not an error.
    """
    from woof.stage_cli import BUNDLE_DOCUMENTS

    def carries_bundle_document(directory: Path) -> bool:
        return any((directory / name).is_file() for name in BUNDLE_DOCUMENTS)

    return sorted(
        directory
        for directory in _walk_directories(Path(outdir), max_depth,
                                           prune=carries_bundle_document)
        if carries_bundle_document(directory))


def select_prepared_root(outdir, checkpoint):
    """Bind a discovered bundle by receipt, then checkpoint proximity."""
    found = discover_prepared_roots(outdir)
    if not found:
        raise ValueError(
            "resume has no prepared input bundle to bind: the source job's output tree "
            "carries no bundle document; pass prepared_root naming the bundle this "
            "resume should reuse")
    if len(found) == 1:
        return found[0], "the only prepared bundle in the source job's output tree"
    named = set(declared_prepared_roots(outdir))
    narrowed = [item for item in found if item in named]
    if len(narrowed) == 1:
        return narrowed[0], "the bundle the source job's own run receipt names"
    return nearest_prepared_root(found, checkpoint), (
        "the bundle nearest the checkpoint being resumed, because the source "
        f"job left {len(found)} bundles and no receipt naming which one it ran; "
        "pass prepared_root to bind a different one")


def _resolved_parts(path) -> tuple[str, ...]:
    """``path``'s parts with every symlinked component already followed.

    ONE NAMESPACE, BOTH SIDES.  Comparing two paths component by
    component only answers anything when both were spelled the same way,
    and here they are not: :func:`discover_prepared_roots` returns
    resolved paths (``_walk_directories`` resolves its base), while the
    checkpoint arrives exactly as the source job recorded its outdir --
    ``woof/remote_worker.py`` :314 globs ``Path(old["outdir"])`` and
    returns that unresolved path.  A job whose output tree is reached
    through a link (a scratch mount, a per-job link) then shares NO
    component with any bundle, every count is 0, and the comparison
    silently degrades to the sorted-first bundle: the wrong scientific
    input, bound while the review says it was chosen for nearness.  So
    both sides are put in the resolved namespace before they are
    compared.
    """
    candidate = Path(path)
    try:
        return candidate.resolve().parts
    except OSError:
        return candidate.parts


def nearest_prepared_root(roots, checkpoint) -> Path:
    """Of several bundles, the one the checkpoint was written closest to.

    A forecast writes its restart beside the bundle it bound -- one
    chain's ``run/`` sits next to that same chain's prepared root -- so
    the deepest shared parent is a relation between two files THIS run
    left on disk, not a guess about which chain wrote them.  Both sides
    are compared resolved (:func:`_resolved_parts`), because a link
    anywhere above them would otherwise make every bundle equally far
    away.  Ties break on the sorted path so the answer is the same on
    every node.

    This is the answer when no run receipt names a bundle, which is the
    ordinary state of the job resume exists for: the one that died.
    """
    target = _resolved_parts(checkpoint)

    def shared_prefix(root: Path) -> int:
        count = 0
        for mine, theirs in zip(_resolved_parts(root), target):
            if mine != theirs:
                break
            count += 1
        return count

    ordered = sorted(Path(root) for root in roots)
    if not ordered:
        raise ValueError("nearest_prepared_root needs at least one bundle")
    return max(ordered, key=shared_prefix)


def declared_prepared_roots(outdir,
                            *, max_depth: int = PREPARED_SEARCH_DEPTH
                            ) -> list[Path]:
    """The prepared roots the run's own success receipts name, if any.

    Used only to NARROW a choice between several discovered bundles: a
    run that finished records ``input.prepared_root`` in its receipt,
    and a run that died records nothing, so an empty list is the
    ordinary case, is never a refusal on its own, and leaves the choice
    to :func:`nearest_prepared_root`.

    A recorded path that is RELATIVE is read against the receipt's own
    directory, not against this process's working directory: the value
    was written by a run on another node, and the only thing this
    process knows about that run is where its documents are.  Resolving
    it against the caller's cwd would name a bundle in an unrelated
    tree, and because the narrowing keeps only names that are also in
    the discovered set, that is a name nothing matches -- the receipt
    silently stops narrowing.  Returned paths are resolved, in the same
    namespace :func:`discover_prepared_roots` returns, so the two sets
    can be intersected at all.
    """
    import json

    found: list[Path] = []
    for directory in _walk_directories(Path(outdir), max_depth):
        for name in RUN_RECEIPT_NAMES:
            receipt = directory / name
            if not receipt.is_file():
                continue
            try:
                document = json.loads(receipt.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(document, dict):
                continue
            declared = document.get("input")
            if not isinstance(declared, dict):
                continue
            root = declared.get("prepared_root")
            if isinstance(root, str) and root:
                recorded = Path(root)
                if not recorded.is_absolute():
                    recorded = directory / recorded
                try:
                    found.append(recorded.resolve())
                except OSError:
                    continue
    return sorted(set(found))


__all__ = ["select_prepared_root", "PREPARED_SEARCH_DEPTH", "RUN_RECEIPT_NAMES",
           "discover_prepared_roots", "declared_prepared_roots", "nearest_prepared_root",
           "LATEST", "CheckpointSet", "ExperimentResolution",
           "OfflineChildRun", "RUN_RECORD_GLOB", "RUN_RECORD_NAMES",
           "ResumeResolution",

           "discover_checkpoint_sets", "offline_child_resume_refusal",
           "offline_child_run_at", "resolve_resume_checkpoint",
           "resolve_resume_experiment",
           "resume_memory_mode_note", "resume_written_mode_note"]

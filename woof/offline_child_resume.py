"""Continue a stopped downscaled child from its own newest checkpoint.

``woof downscale ... --out CHILD --restart {latest|CHECKPOINT}``.

WHY A CHILD COULD NOT BE CONTINUED BEFORE.  The child already wrote
engine-standard checkpoints (:func:`woof.io.restart.write_restart`) on its
own ``restart_interval_s``, but nothing ever read one back into a child: the
runner (:func:`woof.offline_child_run._run`) always cold-started from the
first parent frame and integrated from step 1, and both doors reserved
``--out`` create-only, so the only thing a stopped child's folder could do
was refuse the next attempt.  ``woof resume`` cannot stand in either: it
dispatches to ``woof run``, which has none of the forcing a child runs on.

WHAT A RESTART IS HERE.  Exactly what ``woof run --restart`` is for a
forecast (:func:`woof.io.restart.restore_restart`): the child is prepared
again, deterministically, from the same parent files, placement and
configuration -- initial state, lateral boundary tables, geography, physics
driver -- and the checkpoint is then restored INTO that prepared child,
which validates the configuration echo, the setup fingerprint (base state,
coordinates, map factors and every lateral boundary interval, so different
parent files are refused) and the physics setup before anything is
overwritten.  The child's boundary clock is then carried to the
checkpoint's step by replaying its integer recurrence, and integration goes
on from the next step.  Nothing about that is approximate: a run continued
this way writes the frames the unbroken run writes.

WHAT IS KEPT.  The frames at and before the checkpoint's valid time are the
run's own and are never rewritten (a checkpoint is written only after the
frame of its own step).  Frames after it are integrated again and replaced,
because the stop may have torn the one being written.  The configuration,
the plan document and the earlier events stay; the event stream is
continued, and ``report.json`` is replaced by the continued run's report,
which names the checkpoint it continued from.

This module holds the parts of that which do not need a card, so they are
held by tests without one.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction
import hashlib
from pathlib import Path

from woof.offline_child import OfflineChildContractError

#: The spelling that asks for the newest complete checkpoint in ``--out``.
LATEST = "latest"

#: The flag both doors spell, beside ``woof run --restart``.
RESTART_FLAG = "--restart"


@dataclass(frozen=True)
class ChildRestart:
    """The checkpoint a child continues from, located and admitted."""

    #: The checkpoint file, inside the child's own ``--out``.
    path: Path
    #: How the caller named it: ``latest`` or the path typed.
    requested: str
    #: Newer checkpoints passed over by ``latest``, each with its reason.
    skipped: tuple[str, ...]
    #: Model seconds since the child's start, from the checkpoint header.
    elapsed_seconds: float
    #: The steps the child had taken when it was written.
    step: int
    sha256: str

    def receipt(self) -> dict:
        return {"checkpoint": str(self.path), "requested": self.requested,
                "checkpoint_sha256": self.sha256,
                "elapsed_seconds": float(self.elapsed_seconds),
                "step": int(self.step),
                "skipped": list(self.skipped)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stopped_child_at(outdir, *, flag: str = "--out"):
    """The stopped child in ``outdir``, or a refusal saying why there is none.

    A restart continues a run that exists and did not finish.  A folder
    that is missing, is not a downscaled child's, or holds a child whose
    report records PASS is refused here, before the parent archive is
    opened, with what to do instead.
    """
    from woof.resume import offline_child_run_at

    outdir = Path(outdir)
    if not outdir.is_dir():
        raise OfflineChildContractError(
            f"{RESTART_FLAG} continues the child already in {flag} "
            f"{outdir}, and there is no such directory.  Pass the {flag} of "
            f"the stopped child, or drop {RESTART_FLAG} to start a new one.")
    child = offline_child_run_at(outdir)
    if child is None:
        raise OfflineChildContractError(
            f"{flag} {outdir} does not hold a downscaled child's run (no "
            f"downscale-plan.json and no child report.json), so "
            f"{RESTART_FLAG} has nothing to continue.  Pass the {flag} of "
            f"the stopped child, or drop {RESTART_FLAG} to start a new one.")
    if child.finished:
        raise OfflineChildContractError(
            f"{flag} {outdir} holds a child that reached its last frame "
            f"(report.json records {child.result}); there is nothing left "
            f"to integrate.  Its {len(child.frames)} frame(s) are on disk.")
    return child


def claim_stopped_child(outdir, *, flag: str = "--out"):
    """Take the owner file of a stopped child's folder, or refuse.

    The same owner file a running child holds
    (:func:`woof.offline_child.output_owner_path`), so a restart into a
    folder whose child is still running is refused, naming that process,
    and one whose owner died (a killed child leaves its file) is taken
    over by the ownership module's own stale-owner rule.
    """
    from woof import ownership
    from woof.offline_child import output_owner_path

    outdir = Path(outdir)
    stopped_child_at(outdir, flag=flag)
    try:
        return ownership.claim(output_owner_path(outdir),
                               purpose="downscale output")
    except ownership.OwnershipError as error:
        raise OfflineChildContractError(
            f"{flag} {outdir} is in use by "
            f"{ownership.describe_holder(error.holder)}, which is writing "
            f"this child.  Wait for it to stop before continuing it."
            + ownership.recovery_words(error)) from None


def _validate_member(path: Path) -> None:
    from woof.supervisor import validate_manifest_checkpoint

    validate_manifest_checkpoint(path)


def _read_header(path: Path) -> dict:
    from woof.io.restart import read_restart_header

    return read_restart_header(path)


def locate_child_checkpoint(outdir, spec, *, grid_id: int,
                            validate=_validate_member,
                            read_header=_read_header
                            ) -> tuple[Path, tuple[str, ...]]:
    """The checkpoint ``spec`` names in the child's own ``outdir``.

    ``latest`` takes the newest checkpoint whose every array is readable
    and agrees with its own manifest; newer ones that do not (a copy cut
    short, a disk that filled) are passed over and named with the reason.
    A path must be one of this child's own checkpoints: a file in
    ``outdir`` for this child's grid.  A checkpoint of another run -- the
    parent's, another child's -- is refused here by where it lives; the
    identity checks at restore refuse a copy carried in from elsewhere.
    """
    from woof.resume import (_CHECKPOINT_NAME, discover_checkpoint_sets,
                              resolve_resume_checkpoint)

    outdir = Path(outdir)
    if str(spec) == LATEST:
        sets = [item for item in discover_checkpoint_sets(outdir)
                if set(item.members) == {int(grid_id)}]
        if not sets:
            raise OfflineChildContractError(
                f"{RESTART_FLAG} latest: {outdir} holds no checkpoint of this "
                f"child (gpuwmrst_d{int(grid_id):02d}_*.npz).  The child "
                "writes one every restart_interval_s of its configuration; "
                "a child stopped before its first one has nothing to "
                "continue from and is run again from its start.")
        try:
            resolved = resolve_resume_checkpoint(
                outdir, LATEST, validate=validate, read_header=read_header)
        except ValueError as error:
            raise OfflineChildContractError(
                f"{RESTART_FLAG} latest: {error}") from None
        return Path(resolved.checkpoint), tuple(resolved.skipped)
    path = Path(spec)
    if not path.is_file():
        raise OfflineChildContractError(
            f"{RESTART_FLAG} {path}: no such file.  Pass one of the child's "
            f"gpuwmrst_d{int(grid_id):02d}_*.npz files in {outdir}, or "
            f"'{LATEST}'.")
    match = _CHECKPOINT_NAME.fullmatch(path.name)
    if (path.resolve().parent != outdir.resolve() or match is None
            or int(match.group("grid_id")) != int(grid_id)):
        raise OfflineChildContractError(
            f"{RESTART_FLAG} {path} is not one of this child's own "
            f"checkpoints: a child continues only from a "
            f"gpuwmrst_d{int(grid_id):02d}_*.npz it wrote into its own "
            f"--out ({outdir}).  A parent's checkpoint is --parent-restart.")
    try:
        validate(path)
    except Exception as error:
        raise OfflineChildContractError(
            f"{RESTART_FLAG} {path} cannot be continued from: {error}.  "
            f"'{LATEST}' takes the newest checkpoint that reads whole.") from None
    return path, ()


def admit_child_checkpoint(path: Path, cfg, *, steps: int, requested: str,
                           skipped=(), exact_step=None) -> ChildRestart:
    """Read the checkpoint header and hold it to this child before preparation.

    The configuration echo (:func:`woof.io.restart._require_config_match`,
    the same comparison the restore makes) and the clock are checked HERE,
    before the parent archive is interpolated, so a checkpoint of another
    child, grid or physics is refused in seconds.  The restore that follows
    preparation checks the rest -- setup and boundary fingerprints, physics
    setup, every array -- with nothing overwritten until all of it passes.
    ``exact_step`` is the child's rational step when its parent ran one
    (``dt`` is that step in floating point).
    """
    from woof.io.restart import (RestartManifestError, RestartMismatchError,
                                  _require_config_match, read_restart_header)

    try:
        header = read_restart_header(path)
        if not isinstance(header.get("config"), dict):
            raise RestartMismatchError(
                f"restart file {path} header carries no configuration echo")
        _require_config_match(header["config"], cfg, path)
    except (RestartMismatchError, RestartManifestError) as error:
        raise OfflineChildContractError(
            f"{RESTART_FLAG} {path} does not belong to this child: {error}"
        ) from None
    try:
        elapsed = float(header["elapsed_seconds"])
    except (KeyError, TypeError, ValueError):
        raise OfflineChildContractError(
            f"{RESTART_FLAG} {path} carries no readable elapsed_seconds") from None
    step = checkpoint_step(elapsed, cfg.dt if exact_step is None else exact_step)
    if step is None:
        raise OfflineChildContractError(
            f"{RESTART_FLAG} {path} was written at model second {elapsed:g}, "
            f"which is not a whole number of this child's {cfg.dt:g} s steps")
    if step <= 0:
        raise OfflineChildContractError(
            f"{RESTART_FLAG} {path} is the child's start; run it again from "
            "its start instead")
    if step >= int(steps):
        raise OfflineChildContractError(
            f"{RESTART_FLAG} {path} is the child's last step ({step} of "
            f"{int(steps)}); there is nothing left to integrate")
    return ChildRestart(path=Path(path), requested=str(requested),
                        skipped=tuple(skipped), elapsed_seconds=elapsed,
                        step=int(step), sha256=_sha256(Path(path)))


def checkpoint_step(elapsed_seconds: float, dt) -> int | None:
    """The whole step count ``elapsed_seconds`` is, or ``None`` when it is not.

    The clock writes ``ticks / tick_den``, the float nearest the exact time,
    so the count is whole exactly when its own time rounds to that float.
    """
    step_seconds = dt if isinstance(dt, Fraction) else Fraction(dt).limit_denominator(1_000_000)
    count = round(Fraction(elapsed_seconds) / step_seconds)
    return count if float(count * step_seconds) == float(elapsed_seconds) else None


def seek_child_clock(clock, step: int) -> None:
    """Carry a fresh child boundary clock to the end of step ``step``.

    The runner's per-step recurrence (seam reset, ``prepare_step``, solve,
    ``advance``) replayed without the solve.  The clock's only state is its
    integer ticks, its step count and WRF's REAL ``dtbc`` accumulator, so
    the replay reproduces the unbroken run's clock bit for bit, the
    accumulator's float32 roundings included.
    """
    if clock.ticks != 0 or clock.step_count != 0:
        raise ValueError("seek_child_clock needs a clock at the child's start")
    for _ in range(int(step)):
        if clock.lbc_reset_due():
            clock.mark_force()
        clock.prepare_step()
        clock.advance()


def kept_frames(outdir, *, start: datetime, grid_id: int, output_steps: int,
                dt: float, step: int) -> list[Path]:
    """The child's own frames at and before ``step``, which the restart keeps.

    Every history frame up to the checkpoint is the run's own record and is
    never rewritten.  One that is missing is refused: the continued run
    writes only what comes after the checkpoint, so its series would have a
    hole nobody asked for.
    """
    from woof.io.wrfout import wrfout_filename

    outdir = Path(outdir)
    frames, missing = [], []
    for index in range(0, int(step) + 1, int(output_steps)):
        valid = start + timedelta(seconds=float(index) * float(dt))
        path = outdir / wrfout_filename(valid, domain_id=int(grid_id))
        (frames if path.is_file() else missing).append(path)
    if missing:
        raise OfflineChildContractError(
            f"{RESTART_FLAG}: the child's frames before its checkpoint are "
            f"its own record and are kept, and {len(missing)} of them are "
            f"not in {outdir} ({', '.join(p.name for p in missing[:3])}"
            f"{', ...' if len(missing) > 3 else ''}).  Continue from a "
            "checkpoint whose earlier frames are all on disk, or run the "
            "child again from its start.")
    return frames

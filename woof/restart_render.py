"""History context for pictures produced by a resumed forecast."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

#: A history frame's valid time, as the history writer names it.
_FRAME_VALID = re.compile(
    r"_d\d{2}_(\d{4}-\d{2}-\d{2})_(\d{2})[_:](\d{2})[_:](\d{2})$")


def _frame_valid(frame: Path) -> datetime | None:
    """The valid time a frame's name carries, or ``None``."""
    match = _FRAME_VALID.search(Path(frame).name)
    if match is None:
        return None
    day, hour, minute, second = match.groups()
    return datetime.strptime(f"{day} {hour}:{minute}:{second}",
                             "%Y-%m-%d %H:%M:%S")


def history_before_restart(checkpoint) -> tuple[Path, ...]:
    """The history frames the run saved up to its checkpoint, never later ones.

    A resumed segment writes its frames into a new folder, starting one
    history interval after its checkpoint.  Its first rainfall pictures
    (``qpf_1h``, and every window that closes there) still need the frame
    before them, which the earlier segment wrote beside the checkpoint:
    without it the first new hour of a resumed forecast drew no rainfall
    at all, while the receipt said complete.  Both history layouts are
    read, the run folder itself and its ``wrfout/`` folder.  A checkpoint
    with no saved history beside it has nothing to supply.

    This is optional context for pictures.  The forecast owns checkpoint
    validation, so a header that cannot be read here gives no context
    instead of a second refusal of the restart.
    """
    if checkpoint is None:
        return ()
    from woof.io.restart import read_restart_header
    from woof.resume import discover_checkpoint_sets

    checkpoint = Path(checkpoint).resolve()
    try:
        header = read_restart_header(checkpoint)
        if header.get("domain_start_time") is not None:
            start = datetime.fromisoformat(header["domain_start_time"])
            offset = (float(header.get("domain_start_ticks", 0))
                      / float(header["tick_den"]))
            cutoff = start + timedelta(
                seconds=float(header["elapsed_seconds"]) - offset)
            if cutoff.tzinfo is not None:
                cutoff = cutoff.astimezone(timezone.utc).replace(tzinfo=None)
        else:
            cutoff = next(item.valid_time
                          for item in discover_checkpoint_sets(checkpoint.parent)
                          if checkpoint in item.members.values())
    except Exception:  # noqa: BLE001 - the restore refuses a bad checkpoint by name
        return ()
    from woof.stage_reuse import SEGMENT_PREFIX, drop_superseded_frames

    # A checkpoint written by a resumed attempt sits in segment-NNN; the
    # frames before it are spread over the run folder and every earlier
    # segment.  One valid time is read once, the later segment's copy.
    root = checkpoint.parent
    if root.name.startswith(SEGMENT_PREFIX):
        root = root.parent
    folders = [root, root / "wrfout"]
    try:
        segments = sorted(child for child in root.iterdir()
                          if child.name.startswith(SEGMENT_PREFIX) and child.is_dir())
    except OSError:
        segments = []
    for segment in segments:
        folders += [segment, segment / "wrfout"]
    frames = []
    for folder in folders:
        try:
            candidates = sorted(folder.glob("wrfout_d*"))
        except OSError:
            continue
        for path in candidates:
            valid = _frame_valid(path)
            if valid is not None and valid <= cutoff and path.is_file():
                frames.append(path)
    frames = drop_superseded_frames(root, frames)
    return tuple(sorted(frames, key=lambda path: path.name))


def hour_before(frame, history) -> list[Path]:
    """The saved frames of the hour ``frame`` closes, oldest first.

    On a whole-hour frame: its grid's latest whole-hour frame in
    ``history`` before it and every saved frame of that grid after that
    one, which is what the per-frame render of an unbroken run holds when
    it draws the same frame (``LiveProducts._closing_frames``).  Empty
    for a frame between hours, and when the saved history holds no
    whole-hour frame of its grid.  Longer windows are drawn by the
    end-of-run pass over the grid's whole series.
    """
    from woof.live_products import _grid_and_whole_hour

    frame = Path(frame)
    parsed = _grid_and_whole_hour(frame)
    if parsed is None or not parsed[1]:
        return []
    grid = parsed[0]
    own = []
    for path in history:
        path = Path(path)
        other = _grid_and_whole_hour(path)
        if other is not None and other[0] == grid and path.name < frame.name:
            own.append((path, other[1]))
    own.sort(key=lambda item: item[0].name)
    wholes = [path for path, whole in own if whole]
    if not wholes:
        return []
    return [path for path, _whole in own if path.name >= wholes[-1].name]

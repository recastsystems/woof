"""Publish complete forecast checkpoints at their discoverable filename, and keep only the newest of them."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from fractions import Fraction
import hashlib
import os
from pathlib import Path
import pickle
import shutil

#: How many of its own checkpoints a run keeps, set by the forecast door for every process of the run (KEEP_ENV unset
#: or 0: all of them).
KEEP_ENV = "WOOF_HEX_KEEP_CHECKPOINTS"
#: What a run asked for a checkpoint every N hours keeps when it names no count: the newest, and the one before it.
KEEP_EVERY = 2
_EVERY = "every:"
_written = {}


def every(text):
    """The N of ``every:N``, or None for a list of hours."""
    text = str(text or "").strip()
    if not text.startswith(_EVERY):
        return None
    try:
        hours = Fraction(text[len(_EVERY):].strip())
    except (ValueError, ZeroDivisionError):
        hours = Fraction(0)
    if hours <= 0:
        raise ValueError(f"--checkpoint-hours {text}: every:N takes a number of hours above 0, as in every:6")
    return hours


def hours_list(text, run_hours):
    """``--checkpoint-hours`` as a list of hours: ``every:N`` is each N hours of the run, its end left out; None when that
    names none. A list is returned as it was given."""
    step = every(text)
    if step is None:
        return text
    if run_hours is None:
        raise ValueError("--checkpoint-hours every:N needs the forecast length (--hours)")
    named, hour = [], step
    while hour < Fraction(str(run_hours)):
        named.append(str(int(hour)) if hour.denominator == 1 else repr(float(hour)))
        hour += step
    return ",".join(named) or None


def keep_count(text, named):
    """How many checkpoints a run keeps: the count it names (0: all), else :data:`KEEP_EVERY` for ``every:N`` and all of
    a list, whose hours were each asked for."""
    if named is not None:
        if int(named) < 0:
            raise ValueError(f"--keep-checkpoints {named}: a count of 1 or more, or 0 to keep them all")
        return int(named)
    return 0 if every(text) is None else KEEP_EVERY


def keep_newest(path, rows=()):
    """``path`` is a finished checkpoint of this process: remove the older ones it wrote beyond the run's count.

    Only files this run wrote itself, so the checkpoint a run was resumed from stays. ``rows``: the run's receipts of its
    checkpoints, where a removed one is marked."""
    path = Path(path)
    keep = int(os.environ.get(KEEP_ENV, "").strip() or 0)
    if not keep or not path.name.startswith("checkpoint."):
        return []
    mine = _written.setdefault(str(path.parent), [])
    mine.append(path)
    gone = []
    while len(mine) > keep:
        old = mine.pop(0)
        remove(old)
        gone.append(str(old))
    for row in rows:
        if isinstance(row, dict) and str(row.get("path")) in gone:
            row["removed"] = f"a newer checkpoint was finished; the run keeps {keep} (--keep-checkpoints)"
    return gone


def remove(checkpoint):
    """Remove one checkpoint with its receipt and any rank's shards."""
    checkpoint = Path(checkpoint)
    for path in checkpoint.parent.glob(checkpoint.name + "*"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def checkpoint_time(schedule, step):
    """Read the forecast clock without inserting a history event or draining its buckets."""
    if step in schedule["valid_times"]:
        return schedule["valid_times"][step]
    start = datetime.strptime(schedule["start_time"], "%Y-%m-%d_%H:%M:%S")
    instant = start + timedelta(seconds=step * schedule["dt_seconds"])
    if instant.microsecond:
        raise ValueError("checkpoint time must resolve to a whole second")
    return instant.strftime("%Y-%m-%d_%H:%M:%S")


class _Hashing:
    """A file whose SHA256 comes from the bytes as they are written: no second read of the whole file."""

    def __init__(self, stream):
        self.stream, self.digest = stream, hashlib.sha256()

    def write(self, data):
        self.digest.update(data)
        return self.stream.write(data)

    def flush(self):
        self.stream.flush()


def write_checkpoint(path, payload):
    """Publish ``payload`` at ``path``; returns the file's SHA256."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".part")
    with temporary.open("xb") as stream:
        writer = _Hashing(stream)
        pickle.dump(payload, writer, protocol=5)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return writer.digest.hexdigest()


def _holds_live_arrays(value):
    """Whether a payload carries a wave or ocean service's words, which may be that service's own host arrays: the
    next step would change them under the writer, so such a checkpoint is written before the next step."""
    if isinstance(value, dict):
        return any(key in value for key in ("waves", "coupled_ocean")) or any(map(_holds_live_arrays, value.values()))
    return isinstance(value, (list, tuple)) and any(map(_holds_live_arrays, value))


class CheckpointWriter:
    """Checkpoints written beside the steps, one at a time.

    THE BREAKAGE THIS PREVENTS: a due checkpoint was pickled, synced and then read back in full for its SHA256
    between two steps, with the card idle for all of it. The caller hands over host copies that no later step can
    change; the next checkpoint waits for the one before it. A write that fails is raised at the next checkpoint or
    at :meth:`close`; a rolling checkpoint (woof.hex.rolling_checkpoint) that fails is said and the forecast goes on.
    ``WOOF_HEX_ASYNC_CHECKPOINT=0`` writes on the forecast thread.
    """

    def __init__(self, folder, files, *, rolling_steps=()):
        self.folder, self.files, self.rolling_steps = Path(folder), files, frozenset(rolling_steps)
        self._rolling = None
        self._pending = None
        self._pool = (None if os.environ.get("WOOF_HEX_ASYNC_CHECKPOINT", "1").strip() == "0" else
                      ThreadPoolExecutor(max_workers=1, thread_name_prefix="hex-checkpoint"))

    def wanted(self, step, target):
        """Whether the checkpoint due at ``step`` is written: a rolling one only where this host has the room."""
        self.wait()
        if step not in self.rolling_steps:
            return True
        if self._rolling is None:
            from woof.hex.rolling_checkpoint import Rolling
            self._rolling = Rolling(self.folder)
        if Path(target).exists() or not self._rolling.admit():
            return False    # an earlier part of this forecast wrote it, or there is no room
        self._rolling.begin(target)
        return True

    def submit(self, step, target, payload, *, prepare=None, record=None):
        """Write ``payload``; ``prepare(payload)`` completes it and ``record(payload)`` gives the receipt's extra
        words, both on the writer's thread."""
        target = Path(target)

        def write():
            if prepare is not None:
                prepare(payload)
            digest = write_checkpoint(target, payload)
            self.files[str(step)] = {"path": str(target), "bytes": target.stat().st_size, "sha256": digest,
                                     **({} if record is None else record(payload))}
            if step not in self.rolling_steps:
                keep_newest(target, self.files.values())

        background = self._pool is not None and not _holds_live_arrays(payload)
        self._pending = (step, self._pool.submit(write) if background else None, write)
        if not background:
            self.wait()

    def wait(self):
        pending, self._pending = self._pending, None
        if pending is None:
            return
        step, future, write = pending
        try:
            write() if future is None else future.result()
        except (OSError, MemoryError) as error:
            if step not in self.rolling_steps:
                raise
            self._rolling.failed(error)

    def close(self):
        try:
            self.wait()
        finally:
            if self._pool is not None:
                self._pool.shutdown()
                self._pool = None

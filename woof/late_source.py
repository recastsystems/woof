"""``woof go CONFIG`` typed again after a late source stopped its forecast.

A forecast that fetches as its source posts stops, exit 75, when a lead is
later than its budget (docs/public/STREAMING.md).  It leaves a checkpoint at
the seam and a preparation whose head, and every interval up to that seam,
are published.  Launching the same configuration again continues that
forecast: the published intervals are copied into a new prepared folder
(:func:`woof.ingest.stream_resume.seal_prefix`), a producer started beside
the forecast fetches and prepares the rest
(:func:`woof.ingest.stream_resume.continue_prefix`), and the forecast
restores the checkpoint and goes on.

Breakage it closes: the same command started a new run at hour 0, and the
command the pages named (``--prepared-root PREPARED --restart CHECKPOINT``)
was refused, because the preparation it named had failed with the source.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterator

#: What a continuation writes in the run folder it continues: the copied
#: prefix, the producer's own run folder and its log.
WORK_DIRNAME = "continuation"
PREFIX_DIRNAME = "prepared"
PRODUCER_DIRNAME = "producer"
LOG_NAME = "continuation.log"
#: Where the continued forecast of an unstamped run folder writes; a
#: stamped launch claims a run folder of its own beside the first.
CONTINUED_PREFIX = "continued-"
#: A continuation's producer waits on the source for as long as the source's
#: own late rule lets it; this only ends one nothing else has ended.
PRODUCER_LIMIT_SECONDS = 7 * 86400
#: How long the prefix may take to say its producer is alive.
START_LIMIT_SECONDS = 120.0
#: How long a producer may take to finish its copy after the forecast ended.
SETTLE_LIMIT_SECONDS = 900.0


def _events(folder: Path) -> Iterator[dict[str, Any]]:
    try:
        with (folder / "events.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if not any(tag in line for tag in (
                        '"source_behind"', '"failed"', '"completed"',
                        '"cancelled"', '"resolved_plan"')):
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict):
                    yield record
    except OSError:
        return


def _continued_folders(folder: Path) -> list[Path]:
    found = []
    for child in folder.glob(CONTINUED_PREFIX + "*"):
        number = child.name.removeprefix(CONTINUED_PREFIX)
        if number.isdigit() and child.is_dir():
            found.append((int(number), child))
    return [child for _number, child in sorted(found)]


def continued_folder(folder) -> Path:
    """The next folder a continued forecast of ``folder`` writes into."""

    held = _continued_folders(Path(folder))
    number = (int(held[-1].name.removeprefix(CONTINUED_PREFIX)) + 1 if held else 1)
    return Path(folder) / f"{CONTINUED_PREFIX}{number}"


def _checkpoint_file(folder: Path, named) -> Path | None:
    """The checkpoint a record names, also in a run folder moved since."""

    if not named:
        return None
    path = Path(str(named))
    if path.is_file():
        return path.resolve()
    for parent in ("run", "chain/run", "forecast/chain/run"):
        moved = folder / parent / path.name
        if moved.is_file():
            return moved.resolve()
    return None


def late_source_stop(folder) -> dict[str, Any] | None:
    """The late lead a run folder's forecast ended on, with its checkpoint.

    ``None`` when the run ended any other way, is still running, or kept no
    checkpoint (it never reached one: nothing is lost by starting again).
    A continued forecast that stopped before it wrote a checkpoint of its
    own is continued from the one it restored.
    """

    folder = Path(folder)
    continued = _continued_folders(folder)
    if continued:
        return late_source_stop(continued[-1])
    behind = restored = ended = None
    for record in _events(folder):
        tag = record.get("event")
        if tag == "source_behind":
            behind = record
        elif tag == "resolved_plan":
            restored = (record.get("run_options") or {}).get("restart")
        elif tag in ("failed", "completed", "cancelled"):
            ended = record
    if (behind is None or ended is None or ended.get("event") != "failed"
            or ended.get("error_class") != "SourceBehind"):
        return None
    checkpoint = (_checkpoint_file(folder, behind.get("checkpoint"))
                  or _checkpoint_file(folder, restored))
    if checkpoint is None:
        return None
    return {"folder": folder, "checkpoint": checkpoint,
            **{key: behind.get(key) for key in (
                "source", "cycle", "lead", "model_elapsed_seconds",
                "model_valid_time")}}


def free_folder(path: Path) -> Path:
    if not path.exists():
        return path
    number = 2
    while path.with_name(f"{path.name}-{number}").exists():
        number += 1
    return path.with_name(f"{path.name}-{number}")


def seal_stopped_prefix(prepared_root, checkpoint, work: Path) -> Path:
    """The stopped run's published intervals as a prepared folder of their own."""

    from woof.ingest.stream_resume import seal_prefix
    from woof.io.restart import read_restart_header

    header = read_restart_header(checkpoint)
    intervals = (header.get("lateral_boundary_prefix") or {}).get("intervals") or ()
    prefix = work / PREFIX_DIRNAME
    seal_prefix(prepared_root, float(header["elapsed_seconds"]), prefix,
                required_intervals=len(intervals), next_interval=False)
    return prefix


def producer_command(config, prefix: Path, work: Path, *, flags=()) -> list[str]:
    """The producer that fetches and prepares what the stopped run lacked."""

    producer = work / PRODUCER_DIRNAME
    return [sys.executable, "-m", "woof.ingest.stream_resume", "continue",
            "--prepared-root", str(prefix), "--producer-root", str(producer),
            "--timeout-seconds", str(PRODUCER_LIMIT_SECONDS), "--producer",
            sys.executable, "-m", "woof", "go", str(config),
            "--prepare-only", "--run-stamp", "off", "--outdir", str(producer),
            *(str(flag) for flag in flags)]


class Producer:
    """The continuation's producer, which ends with the forecast it feeds."""

    def __init__(self, command, *, prefix: Path, log: Path):
        self.prefix, self.log = Path(prefix), Path(log)
        self._stream = self.log.open("ab")
        self.process = subprocess.Popen(
            list(command), stdin=subprocess.DEVNULL, stdout=self._stream,
            stderr=subprocess.STDOUT, start_new_session=os.name != "nt")

    def wait_alive(self, limit: float = START_LIMIT_SECONDS) -> None:
        """Return once the prefix carries its producer's first heartbeat.

        A forecast binds the prefix only while a producer is alive on it.
        """

        from woof.ingest.boundary_stream import PRODUCER_NAME, stream_dir

        beat = stream_dir(self.prefix) / PRODUCER_NAME
        deadline = time.monotonic() + float(limit)
        while not beat.is_file():
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"the producer ended {self.process.returncode} before it "
                    f"began ({self.log})")
            if time.monotonic() >= deadline:
                raise RuntimeError(f"the producer did not begin in {limit:g} s ({self.log})")
            time.sleep(0.1)

    def settle(self, *, finished: bool) -> None:
        """Let a finished forecast's producer end; stop any other's."""

        try:
            if finished:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self.process.wait(timeout=SETTLE_LIMIT_SECONDS)
            if self.process.poll() is None:
                # Its own handler stops the fetch and the preparation under it.
                self.process.terminate()
                try:
                    self.process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=30)
        finally:
            self._stream.close()


def say(stop: dict[str, Any]) -> str:
    lead = stop.get("lead")
    lead = f"f{int(lead):03d}" if isinstance(lead, (int, float)) else "a lead"
    elapsed = stop.get("model_elapsed_seconds")
    at = (f" at {float(elapsed) / 3600:g} h"
          if isinstance(elapsed, (int, float)) else "")
    return (f"{stop.get('source') or 'the source'} {lead} was late and the "
            f"forecast in {stop['folder']} stopped{at}")


__all__ = ["CONTINUED_PREFIX", "LOG_NAME", "Producer", "WORK_DIRNAME",
           "continued_folder", "free_folder", "late_source_stop",
           "producer_command", "say", "seal_stopped_prefix"]

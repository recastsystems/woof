"""What `woof go` cost, on disk, without anyone asking for it.

THE DEFECT THIS CLOSES, measured 2026-08-16.  `woof go` already times
every stage it runs -- it prints ``ok fetch (11s)`` and hands the same
number to an optional observer -- and a bare `woof go`, which is what
everybody types, had no observer, so every one of those numbers died
with the scrollback.  Answering one sentence's worth of question ("how
long from launch to sim step 1?") took a wrapper's timestamps, terminal
prose, proof.json, report.json and progress.jsonl assembled by hand.
Nothing the product writes answered it.

`woof run-plan` -- the least-used front door -- already wrote exactly
the right artifact: an append-only ``events.jsonl`` at
``gpuwm.run-plan.event.v1`` with ``stage_started``/``stage_finished``
carrying wall seconds.  So this module invents no format.  It attaches
that same :class:`woof.runplan.EventStream`, with that same grammar and
that same reader (:func:`woof.runplan.read_events`), to the front door
people actually use.

Three things are deliberate:

**It is not a host.**  ``hosts_forecast`` is False, so the forecast
stays the subprocess it has always been -- process isolation is what
keeps a CUDA failure inside one stage, and telemetry must not be the
reason a chain gives that up.  ``woof run-plan`` passes its own
observer, which does host, and this one steps aside for it entirely.

**The stage names are `go`'s chain, not run-plan's five.**  ``boot``,
``authority``, ``fetch``, ``manifest``, ``prepare``, ``forecast``,
``render``.  The envelope and the tag set are run-plan's; the stage
vocabulary belongs to the chain being described, and a consumer switches
on ``event`` (closed) and reads ``stage`` (open) exactly as it already
does for the HRRR chain's phases.

**Every number is relayed from an artifact.**  Fetch bandwidth is read
back out of ``fetch-manifest.json``; the forecast's internals are read
back out of ``progress.jsonl``; time to first plot is read back out of
the early render's receipt while the pictures it names still carry that
instant, and off the pictures' own mtimes otherwise.  Nothing here
re-derives a number a stage already published, and nothing here quotes a
number the published tree contradicts -- see :data:`TTFP_DEFINITION`.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping

from woof import LAUNCH_MONOTONIC, LAUNCH_UNIX_MS

#: Where the chain's event stream lands, inside the run root.  The same
#: filename run-plan uses, in the same grammar, on purpose.
CHAIN_EVENTS_FILENAME = "events.jsonl"

#: The stage whose subprocess draws each frame as it lands: the forecast
#: runner arms its own every-frame render
#: (:class:`woof.live_products.LandingRenders`) when `go` asks it to.
FORECAST_STAGE = "forecast"

#: How often, while the forecast stage runs, the runner's every-frame
#: record (``live-products.json``) is read for frames this stream has not
#: carried yet.  One small JSON read a second; a frame's pictures take
#: seconds to draw, so this adds at most a second to when a reader of
#: the stream hears of them.
LIVE_RELAY_SECONDS = 1.0

#: The fetch loop's per-lead record inside the fetch output folder, when
#: a window is fetched as its source posts (``woof fetch --as-posted``):
#: ``schedule.json`` (``gpuwm.posting-schedule.v1``: ``source``,
#: ``member``, ``cycle``, ``as_posted``, ``shape``, ``streams``, ``why``,
#: ``late_after_minutes``, ``start_needs``, ``expected_ready_at``,
#: ``expected_final_at``, ``table_sha256`` and one row per lead with
#: ``lead``, ``valid_time``, ``expected_at``, ``late_at``,
#: ``first_seen_at``, ``fetched_at``, ``endpoint`` and ``state``), one
#: ``fNNN.json`` marker per verified lead (``gpuwm.posted-lead.v1``) and
#: ``failed.json`` when a lead passed its late time.
POSTING_DIRNAME = "posting"
POSTING_SCHEDULE_NAME = "schedule.json"
POSTING_FAILED_NAME = "failed.json"

#: The events the forecast runner records in its wait log
#: (:data:`woof.ingest.boundary_stream.WAIT_LOG_NAME`) that this stream
#: carries: `go` runs the forecast as a subprocess with no stream of its
#: own, and a wait said only there reached no reader of ``events.jsonl``.
RELAYED_WAIT_EVENTS = frozenset({
    "source_wait_started", "source_wait_progress", "source_wait_finished",
    "boundary_wait_started", "boundary_wait_finished", "source_behind",
})

#: How far before this stream opened a posting file may have been written
#: and still be this run's (a filesystem's mtime is coarser than the clock).
POSTING_FRESH_SLACK_MS = 2000

#: The stage that covers everything before the first subprocess: the
#: CLI's own boot and imports, the config, the capability gate, the
#: memory gate and the geography gate.  MEASURED: 1.5 s warm, 1.7 s
#: cold, which is small and was nowhere.
BOOT_STAGE = "boot"

#: How ``time_to_first_plot_source`` names where the number came from.
TTFP_FROM_RECEIPT = "first-products receipt"
TTFP_FROM_MTIME = "earliest rendered picture mtime"

#: ONE definition behind both sources above, and the reason the receipt is
#: corroborated against the tree before it is quoted.
#:
#: MEASURED on both 3080 walks: `go` printed "time to first plot 0m 46s
#: (first-products receipt)" while the earliest PNG in the published run
#: tree carried 2m 45s.  Both numbers were real -- the early render did
#: publish at 46 s, and the finalize stage did rewrite those same paths at
#: 2m 45s -- and nothing reconciled them, so the headline contradicted the
#: only artifact a reader can check.
TTFP_DEFINITION = (
    "seconds from launch until the first picture still present in the "
    "render tree became readable"
)


def _forecast_breakdown(run_dir: Path) -> dict[str, Any] | None:
    """The forecast stage's own internals, out of its step log.

    The audit had to open progress.jsonl by hand to learn that 51 of a
    cold run's 88 seconds to step 1 were model step 1 itself.  This is
    that reading, done once, into the chain's own stream, so the whole
    launch-to-step-1 decomposition is answerable from one file.

    ``None`` when there is no readable step log -- a forecast that never
    started, a run with ``--progress-format off``.  Never an exception:
    this is telemetry about a run that has already finished.
    """

    from woof.progress_log import STEP_LOG_FILENAME, read_step_log

    path = Path(run_dir) / STEP_LOG_FILENAME
    try:
        records = read_step_log(path)
    except (OSError, ValueError):
        return None
    if not records:
        return None
    phases: dict[str, float] = {}
    first_step: float | None = None
    steps = 0
    end: Mapping[str, Any] = {}
    for record in records:
        event = record.get("event")
        if event == "phase":
            wall = record.get("wall_seconds")
            if isinstance(wall, (int, float)):
                phases[str(record.get("name"))] = float(wall)
        elif event == "step":
            steps += 1
            if record.get("step") == 1 and first_step is None:
                wall = record.get("step_wall_seconds")
                if isinstance(wall, (int, float)):
                    first_step = float(wall)
        elif event == "run_end":
            end = record
    integration = end.get("wall_seconds")
    return {
        "phases": phases,
        "first_step_seconds": first_step,
        "first_step_excess_seconds": end.get("first_step_excess_seconds"),
        "integration_seconds": (float(integration)
                                if isinstance(integration, (int, float))
                                else None),
        "steps": end.get("steps", steps),
        "status": end.get("status"),
    }


def _earliest_picture_unix_ms(render_dir: Path) -> int | None:
    """When the first picture of this run landed, by its own mtime.

    The fallback half of time-to-first-plot, and the method the audit
    itself used.  Coarser than the engine's own measurement -- a
    filesystem timestamp, not a stopwatch around the publish -- so it is
    labelled as such wherever it is reported rather than quietly mixed
    in with the exact one.
    """

    earliest: float | None = None
    try:
        for path in Path(render_dir).rglob("*.png"):
            try:
                stamp = path.stat().st_mtime
            except OSError:
                continue
            if earliest is None or stamp < earliest:
                earliest = stamp
    except OSError:
        return None
    return None if earliest is None else int(earliest * 1000)


class GoChainEvents:
    """`woof go`'s always-present stage observer.

    Duck-typed against the hooks :func:`woof.go_cli._run_stage` already
    raises (``stage_begin``, ``stage_heartbeat``, ``stage_end``), so the
    chain needed no new call sites to be instrumented -- the notifier
    and the elapsed values were already there and had nowhere to go.

    Telemetry never fails a chain.  ``_run_stage`` swallows anything a
    hook raises, and the two entry points it does not cover
    (:meth:`open` and :meth:`finish`) swallow their own.
    """

    #: `go` runs the forecast IN PROCESS for an observer that is hosting
    #: it -- that is the only way per-step and per-frame events can
    #: reach a host.  This observer is not a host: it wants the
    #: subprocess, because process isolation keeps a CUDA failure inside
    #: one stage, and no telemetry is worth trading that for.
    hosts_forecast = False

    def __init__(self, *, launch_monotonic: float | None = None,
                 launch_unix_ms: int | None = None):
        self._launch = (LAUNCH_MONOTONIC if launch_monotonic is None
                        else float(launch_monotonic))
        self._launch_unix_ms = (LAUNCH_UNIX_MS if launch_unix_ms is None
                                else int(launch_unix_ms))
        self._events = None
        self._stages: list[dict[str, Any]] = []
        #: The stages running now, by label.  Two overlap on a chained
        #: preparation: the forecast starts at the prepared head while the
        #: prepare stage builds the remaining boundary intervals.
        self._open: dict[str, dict[str, Any]] = {}
        self._data_dir: Path | None = None
        self._run_dir: Path | None = None
        self._render_dir: Path | None = None
        self.path: Path | None = None
        # The forecast stage's every-frame relay (:meth:`relay_live_products`).
        self._relay_thread: threading.Thread | None = None
        self._relay_stop = threading.Event()
        self._relay_lock = threading.Lock()
        self._relayed: set[tuple[str, int]] = set()
        self._relay_since_ms: int | None = None
        # The words for each preparation step (:meth:`warn`); a stage's
        # two output pipes are read on two threads.
        from woof.prep_progress import PrepProgress

        self._prep_words = PrepProgress()
        self._said_lock = threading.Lock()
        # The posting and wait relay (:meth:`relay_posting`,
        # :meth:`relay_waits`), from the stream's opening to its end.
        self._posting_thread: threading.Thread | None = None
        self._posting_stop = threading.Event()
        self._posting_lock = threading.Lock()
        self._posting_since_ms: int | None = None
        self._schedule_said: tuple | None = None
        self._leads_posted: set[tuple] = set()
        self._leads_ready: set[tuple] = set()
        self._wait_offset = 0
        self._source_behind_said = False
        #: The open ``phase: start`` source wait (:meth:`_relay_start_wait`).
        self._start_wait: dict[str, Any] | None = None
        #: The preparation published its head: every start need was read,
        #: so no later wait of the fetch is the run's start wait.
        self._head_published = False

    # -- lifecycle -----------------------------------------------------

    def open(self, path, *, plan: Mapping[str, Any] | None = None) -> None:
        """Start the stream, and close the boot stage that led to it.

        Called AFTER the gates rather than at the top of the chain, and
        that ordering is the point: a refused memory gate must leave the
        disk exactly as it found it, and opening a stream would create
        the run root for a run that never happened.  The boot stage is
        not lost by waiting -- it is emitted here, from the launch
        anchor, carrying its own unix-ms start.
        """

        from woof.runplan import EventStream

        if plan is not None:
            self._data_dir = plan.get("data")
            self._run_dir = plan.get("run")
            self._render_dir = plan.get("render")
        try:
            # mirror=None: run-plan's stream IS its stdout contract and
            # mirrors every line; `go`'s stdout is a person's terminal,
            # and doubling every stage line as JSON would be the noise
            # the one-line-per-stage design exists to avoid.
            self._events = EventStream(Path(path), mirror=None)
            self.path = Path(path)
        except OSError:
            self._events = None
            return
        boot = time.monotonic() - self._launch
        self._emit("stage_started", stage=BOOT_STAGE,
                   started_unix_ms=self._launch_unix_ms)
        self._finish(BOOT_STAGE, wall_seconds=boot, ok=True, exit_code=0,
                     started_unix_ms=self._launch_unix_ms)
        self._start_posting_relay(int(time.time() * 1000))

    def close(self) -> None:
        # A chain that ended inside its forecast stage (an interrupt, a
        # failure raised past the stage) still carries every frame the
        # runner drew before it ended, and every lead and wait.
        self._stop_live_relay()
        self._stop_posting_relay()
        events, self._events = self._events, None
        if events is not None:
            try:
                events.close()
            except OSError:
                pass

    # -- the chain's own hooks ----------------------------------------

    def fetch_folder(self, *, folder) -> None:
        """The fetch chose its folder: its posting files are read there."""

        self._data_dir = Path(folder)

    def stage_begin(self, *, label: str, command) -> None:
        opened = {
            "stage": label,
            "started_monotonic": time.monotonic(),
            "started_unix_ms": int(time.time() * 1000),
        }
        self._open[label] = opened
        self._emit("stage_started", stage=label,
                   command=[str(part) for part in command],
                   started_unix_ms=opened["started_unix_ms"])
        if label == FORECAST_STAGE:
            self._start_live_relay(opened["started_unix_ms"])

    def prepare_head_ready(self, *, head_sha256: str) -> None:
        """The preparation published its head; the forecast starts now."""

        self._head_published = True
        self._emit("prepare_head_ready", head_sha256=str(head_sha256),
                   ready_unix_ms=int(time.time() * 1000))

    def stage_heartbeat(self, *, label: str, elapsed_seconds: float,
                        progress) -> None:
        # Deliberately silent.  A heartbeat is a property of WAITING and
        # its whole audience is the person watching the terminal; every
        # fact it could carry is already in the stage's own published
        # progress file, which is on disk beside this stream.  Emitting
        # one line per 20 s per stage would make the event file mostly
        # heartbeats.
        return None

    def stage_warning(self, *, label: str, code: str, message: str,
                      **fields) -> None:
        # run-plan's own ``warning`` record, so one reader serves both
        # doors.  The chain composes these from artifacts after a stage
        # has exited; the stage's captured stderr never reaches here.
        self._emit("warning", code=code, message=message, stage=label,
                   **fields)

    def warn(self, code: str, message: str, **fields) -> None:
        """A run observer's ``warn``: onto the stream, and said in the terminal.

        The hook :func:`woof.go_cli._run_stage` sends each preparation
        step record to while a stage runs (``preparation_progress``), and
        the render stage sends its warnings to.  THE BREAKAGE: this
        observer had no ``warn``, so ``woof go`` on the GFS chain in a
        terminal dropped every step its preparer wrote and printed only
        the stage heartbeat, and ``events.jsonl`` carried no step either.
        A step is said as ``woof prep`` says it, under its stage; any
        other warning goes to stderr, where a terminal command's reader
        sees it.
        """

        self._emit("warning", code=code, message=message, **fields)
        if code == "preparation_progress":
            with self._said_lock:
                said = self._prep_words.event(fields.get("preparation"))
            if said is not None:
                print(f"     .. {said}", flush=True)
            return
        print(f"warning: {message}", file=sys.stderr, flush=True)

    def stage_end(self, *, label: str, exit_code: int, ok: bool,
                  elapsed_seconds: float, progress) -> None:
        self._end_stage(label=label, exit_code=exit_code, ok=ok,
                        elapsed_seconds=elapsed_seconds, progress=progress)

    def stage_secondary_end(self, *, label: str, exit_code: int, ok: bool,
                            elapsed_seconds: float, progress,
                            diagnostic: str) -> None:
        """Close a stage that failed after the run's primary failure."""

        self._end_stage(label=label, exit_code=exit_code, ok=ok,
                        elapsed_seconds=elapsed_seconds, progress=progress,
                        secondary=True, diagnostic=diagnostic)

    def _end_stage(self, *, label: str, exit_code: int, ok: bool,
                   elapsed_seconds: float, progress, secondary: bool = False,
                   diagnostic: str = "") -> None:
        opened = self._open.pop(label, None)
        started_unix_ms = (None if opened is None
                           else opened["started_unix_ms"])
        if label == FORECAST_STAGE:
            # Every frame the runner drew lands in the stream before the
            # stage that drew it closes.
            self._stop_live_relay()
        extra: dict[str, Any] = {}
        if label == "fetch" and self._data_dir is not None:
            extra = self._fetch_fields()
        if secondary:
            extra.update(secondary=True, diagnostic=diagnostic)
        self._finish(label, wall_seconds=float(elapsed_seconds), ok=bool(ok),
                     exit_code=int(exit_code),
                     started_unix_ms=started_unix_ms, **extra)

    # -- each frame the forecast runner drew, as it lands ---------------

    def relay_live_products(self) -> int:
        """Carry each frame the runner drew since the forecast stage began.

        THE BREAKAGE: ``woof go`` runs its forecast as a subprocess, and
        the runner's every-frame render told only that subprocess's
        stdout.  On the routes `go` does not host (a GFS start, single or
        nested), every frame was drawn while the forecast ran and recorded
        in ``live-products.json``, yet this stream carried no
        ``live_products_ready``: a reader of ``events.jsonl`` (the page's
        map viewer redraws on that event) learned of no picture until the
        run ended, where run-plan and a downscaled child say each frame as
        it is drawn.

        Read from the runner's own record, as every number here is
        (module docstring).  Only a frame published after the forecast
        stage began is carried, so a record left in the folder by an
        earlier run is never announced as this one's, and each frame once.
        Returns how many frames this call carried.  Never raises.
        """

        from woof.live_products import read_receipt

        directory = self._render_dir
        since = self._relay_since_ms
        if directory is None or since is None:
            return 0
        try:
            record = read_receipt(Path(directory))
        except Exception:  # noqa: BLE001 - telemetry never fails a chain
            return 0
        if record is None:
            return 0
        fresh = []
        with self._relay_lock:
            for entry in record.get("frames", []):
                if not isinstance(entry, dict):
                    continue
                published = entry.get("published_unix_ms")
                if not isinstance(published, int) or published < since:
                    continue
                key = (str(entry.get("frame")), published)
                if key in self._relayed:
                    continue
                self._relayed.add(key)
                fresh.append(entry)
            for entry in sorted(fresh,
                                key=lambda item: item["published_unix_ms"]):
                published = entry["published_unix_ms"]
                written = entry.get("written")
                self._emit(
                    "live_products_ready", domain=entry.get("domain"),
                    valid_time=entry.get("valid_time"),
                    frame=entry.get("frame"),
                    pictures=len(written) if isinstance(written, list) else 0,
                    render_seconds=entry.get("render_seconds"),
                    complete=entry.get("complete", True),
                    published_unix_ms=published,
                    seconds_from_launch=round(
                        (published - self._launch_unix_ms) / 1000.0, 6))
        return len(fresh)

    def _start_live_relay(self, since_unix_ms: int) -> None:
        self._stop_live_relay()
        if self._render_dir is None or self._events is None:
            return
        self._relay_since_ms = int(since_unix_ms)
        stop = threading.Event()
        self._relay_stop = stop

        def _watch() -> None:
            while not stop.wait(LIVE_RELAY_SECONDS):
                self.relay_live_products()

        thread = threading.Thread(target=_watch, name="gpuwm-go-live-relay",
                                  daemon=True)
        self._relay_thread = thread
        thread.start()

    def _stop_live_relay(self) -> None:
        """End the watch, then carry what landed since its last look."""

        thread, self._relay_thread = self._relay_thread, None
        if thread is None:
            return
        self._relay_stop.set()
        thread.join(LIVE_RELAY_SECONDS * 5)
        self.relay_live_products()

    # -- each lead as it posts, and each wait, as they happen ------------

    def _fresh(self, path: Path) -> bool:
        since = self._posting_since_ms
        try:
            stamp = int(path.stat().st_mtime * 1000)
        except OSError:
            return False
        return since is None or stamp >= since - POSTING_FRESH_SLACK_MS

    def relay_posting(self) -> int:
        """Carry the fetch loop's schedule and each lead as it posts.

        Read from the loop's own files (module docstring): the schedule
        once (``posting_schedule``), each lead once when a host first held
        it (``lead_posted``, from its schedule row or its marker) and once
        when it was fetched and verified (``lead_ready``, from its
        marker).  Only files written since this stream opened are this
        run's.  Returns how many events this call carried; never raises.
        """

        directory = self._data_dir
        if directory is None or self._events is None:
            return 0
        folder = Path(directory) / POSTING_DIRNAME
        carried = 0
        with self._posting_lock:
            try:
                schedule_path = folder / POSTING_SCHEDULE_NAME
                schedule = (_read_json_object(schedule_path)
                            if self._fresh(schedule_path) else None)
                if schedule is not None:
                    carried += self._relay_schedule(schedule, schedule_path)
                markers = sorted(folder.glob("f[0-9][0-9][0-9]*.json"))
            except OSError:
                return carried
            for path in markers:
                if not self._fresh(path):
                    continue
                marker = _read_json_object(path)
                if marker is None:
                    continue
                carried += self._relay_marker(marker, path, schedule or {})
        return carried

    def _relay_schedule(self, schedule: Mapping[str, Any],
                        path: Path) -> int:
        carried = 0
        key = (schedule.get("source"), schedule.get("member"),
               schedule.get("cycle"))
        rows = [row for row in schedule.get("leads") or []
                if isinstance(row, dict)]
        if self._schedule_said != key:
            self._schedule_said = key
            fields = {name: schedule.get(name) for name in (
                "source", "member", "cycle", "as_posted", "shape", "streams",
                "why", "late_after_minutes", "start_needs",
                "expected_ready_at", "expected_final_at")}
            self._emit("posting_schedule", **fields,
                       leads=[{name: row.get(name) for name in (
                           "lead", "valid_time", "expected_at", "late_at")}
                           for row in rows],
                       schedule_path=str(path),
                       table_sha256=schedule.get("table_sha256"))
            carried += 1
        for row in rows:
            if row.get("first_seen_at"):
                carried += self._lead_posted(schedule, row)
        carried += self._relay_start_wait(schedule, rows)
        return carried

    def _relay_start_wait(self, schedule: Mapping[str, Any],
                          rows: list[dict[str, Any]]) -> int:
        """Say the run's ``phase: start`` source wait (DESIGN A136 3.5, 3.7).

        Before its head the run waits on its start needs, and only the
        fetch's schedule can say so: the preparation waits on lead markers
        before the boundary stream (and its producer heartbeat) exists, so
        the forecast's seam waits never cover it.  The breakage this
        prevents: a run launched by the site rule (at ``expected_ready_at``,
        or on a readiness answer of 75) waited minutes for its first leads
        with no ``source_wait_*`` on its stream, so a reader of
        ``events.jsonl`` could not tell the wait from a hang, and the GUI's
        wait block had no phase or reason.

        The wait is the start-need lead :func:`start_wait_row` names;
        ``source_wait_progress`` every :data:`SOURCE_WAIT_PROGRESS_SECONDS`
        while it lasts, and ``source_wait_finished`` (with the lead's
        ``first_seen_at``) once the lead has posted.  A wait that ends any
        other way (the lead late, the run stopped) is said no more, as a
        seam wait ended by a refusal is not: ``source_behind`` or the
        terminal event says it.
        """

        from woof.ingest.boundary_stream import (
            SOURCE_WAIT_PROGRESS_SECONDS, source_wait_reason,
        )

        # After the head, a lead the fetch waits for again (its transfer
        # did not verify, so it is asked once more) is not the run's start
        # wait: the head read every start need, and the forecast says its
        # own waits at its seams.  It was said as `phase: start` while the
        # forecast stepped.
        row = None if self._head_published else start_wait_row(schedule)
        key = (None if row is None else
               (schedule.get("source"), schedule.get("cycle"), row.get("lead")))
        now = time.monotonic()
        carried = 0
        opened = self._start_wait
        if opened is not None and opened["key"] != key:
            self._start_wait = None
            lead = opened["fields"]["lead"]
            done = next((item for item in rows if item.get("lead") == lead), {})
            if done.get("first_seen_at") or done.get("state") in ("posted",
                                                                  "ready"):
                fields = opened["fields"]
                self._emit("source_wait_finished", phase="start",
                           source=fields["source"], cycle=fields["cycle"],
                           lead=lead,
                           waited_seconds=round(now - opened["since"], 3),
                           first_seen_at=done.get("first_seen_at"),
                           model_elapsed_seconds=None, model_valid_time=None)
                carried += 1
        if row is None:
            return carried
        if self._start_wait is None:
            fields = {
                "phase": "start", "source": schedule.get("source"),
                "cycle": schedule.get("cycle"), "lead": row.get("lead"),
                "valid_time": row.get("valid_time"),
                "expected_at": row.get("expected_at"),
                "late_at": row.get("late_at"),
                "model_elapsed_seconds": None, "model_valid_time": None,
                "interval": None,
                "reason": source_wait_reason({**row, "source":
                                              schedule.get("source")}),
            }
            self._start_wait = {"key": key, "since": now, "said": now,
                                "fields": fields}
            self._emit("source_wait_started", **fields, waited_seconds=0.0)
            return carried + 1
        opened = self._start_wait
        if now - opened["said"] >= SOURCE_WAIT_PROGRESS_SECONDS:
            opened["said"] = now
            # The fetch's word on the lead can change inside one wait (its
            # host not heard, then heard and not posted); the progress
            # record says the current one.
            opened["fields"]["reason"] = source_wait_reason(
                {**row, "source": schedule.get("source")})
            self._emit("source_wait_progress", **opened["fields"],
                       waited_seconds=round(now - opened["since"], 3))
            carried += 1
        return carried

    def _lead_posted(self, schedule: Mapping[str, Any],
                     row: Mapping[str, Any]) -> int:
        key = (schedule.get("source"), schedule.get("cycle"), row.get("lead"))
        if key in self._leads_posted:
            return 0
        self._leads_posted.add(key)
        expected = _instant_ms(row.get("expected_at"))
        seen = _instant_ms(row.get("first_seen_at"))
        endpoint = row.get("endpoint")
        if endpoint is None:
            objects = [item for item in row.get("objects") or []
                       if isinstance(item, dict)]
            endpoint = objects[0].get("endpoint") if objects else None
        self._emit(
            "lead_posted", source=schedule.get("source"),
            cycle=schedule.get("cycle"), lead=row.get("lead"),
            valid_time=row.get("valid_time"),
            expected_at=row.get("expected_at"),
            first_seen_at=row.get("first_seen_at"),
            # Negative when the lead posted before its row says it would,
            # which is the signal to re-fit the row.
            minutes_after_expected=(
                None if expected is None or seen is None
                else round((seen - expected) / 60000.0, 3)),
            # True when the lead was already up at the fetch's first ask
            # (a late launch, a past cycle): the minutes then bound its
            # posting from above and are no lateness to re-fit a row by.
            posted_when_first_asked=row.get("posted_when_first_asked"),
            endpoint=endpoint)
        return 1

    def _relay_marker(self, marker: Mapping[str, Any], path: Path,
                      schedule: Mapping[str, Any]) -> int:
        owner = {"source": marker.get("source", schedule.get("source")),
                 "cycle": marker.get("cycle", schedule.get("cycle"))}
        key = (owner["source"], owner["cycle"], marker.get("lead"))
        if key in self._leads_ready:
            return 0
        carried = 0
        if marker.get("first_seen_at"):
            carried += self._lead_posted(owner, marker)
        self._leads_ready.add(key)
        import hashlib

        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            digest = None
        sizes = [item.get("bytes") for item in marker.get("objects") or []
                 if isinstance(item, dict)]
        seen = _instant_ms(marker.get("first_seen_at"))
        fetched = _instant_ms(marker.get("fetched_at"))
        self._emit(
            "lead_ready", source=owner["source"], cycle=owner["cycle"],
            lead=marker.get("lead"), valid_time=marker.get("valid_time"),
            bytes=(sum(int(size) for size in sizes)
                   if sizes and all(isinstance(size, int) for size in sizes)
                   else None),
            fetch_seconds=(None if seen is None or fetched is None
                           else round((fetched - seen) / 1000.0, 3)),
            marker_sha256=digest)
        return carried + 1

    def relay_waits(self) -> int:
        """Carry each wait the forecast runner recorded in its wait log.

        The runner writes one JSON object per wait event it says (its
        own stream is absent under `go`); each whole line written since
        this stream opened is carried once, under its own tag and fields.
        Returns how many events this call carried; never raises.
        """

        from woof.ingest.boundary_stream import WAIT_LOG_NAME

        if self._run_dir is None or self._events is None:
            return 0
        path = Path(self._run_dir) / WAIT_LOG_NAME
        carried = 0
        with self._posting_lock:
            try:
                with path.open("rb") as stream:
                    stream.seek(self._wait_offset)
                    chunk = stream.read()
            except OSError:
                return 0
            end = chunk.rfind(b"\n")
            if end < 0:
                return 0
            self._wait_offset += end + 1
            since = self._posting_since_ms
            for raw in chunk[:end].splitlines():
                try:
                    record = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    continue
                if not isinstance(record, dict):
                    continue
                event = record.pop("event", None)
                stamp = record.pop("emitted_unix_ms", None)
                if event not in RELAYED_WAIT_EVENTS:
                    continue
                if (since is not None and isinstance(stamp, int)
                        and stamp < since - POSTING_FRESH_SLACK_MS):
                    continue
                if event == "source_behind":
                    self._say_source_behind(record)
                else:
                    self._emit(event, **record)
                carried += 1
        return carried

    def _say_source_behind(self, details: Mapping[str, Any]) -> None:
        from woof.runplan import source_behind_fields

        if self._source_behind_said:
            return
        self._source_behind_said = True
        self._emit("source_behind", **source_behind_fields(details))

    def _source_behind_from_artifacts(self) -> None:
        """Say ``source_behind`` from the run or the fetch, if not said.

        The forecast's own record when it stopped at a seam; otherwise
        the fetch loop's ``failed.json``, for a lead late before the
        forecast started (no model time, no frames).
        """

        if self._source_behind_said:
            return
        if self._run_dir is not None:
            progress = _read_json_object(Path(self._run_dir) / "progress.json")
            record = (progress or {}).get("source_behind")
            if isinstance(record, dict):
                self._say_source_behind(record)
                return
        if self._data_dir is not None:
            failed = _read_json_object(
                Path(self._data_dir) / POSTING_DIRNAME / POSTING_FAILED_NAME)
            if (isinstance(failed, dict)
                    and failed.get("code") == "source_behind"):
                self._say_source_behind({
                    **failed, "frames_kept": 0, "checkpoint": None,
                    "last_answer": failed.get("last_answer", failed.get(
                        "heard"))})

    def _start_posting_relay(self, since_unix_ms: int) -> None:
        self._stop_posting_relay()
        if self._events is None or (self._data_dir is None
                                    and self._run_dir is None):
            return
        self._posting_since_ms = int(since_unix_ms)
        stop = threading.Event()
        self._posting_stop = stop

        def _watch() -> None:
            while not stop.wait(LIVE_RELAY_SECONDS):
                self.relay_posting()
                self.relay_waits()

        thread = threading.Thread(target=_watch, name="gpuwm-go-posting-relay",
                                  daemon=True)
        self._posting_thread = thread
        thread.start()

    def _stop_posting_relay(self) -> None:
        """End the watch, then carry what landed since its last look."""

        thread, self._posting_thread = self._posting_thread, None
        if thread is None:
            return
        self._posting_stop.set()
        thread.join(LIVE_RELAY_SECONDS * 5)
        self.relay_posting()
        self.relay_waits()

    def arm_first_products(self, render_plan) -> None:
        # `go` offers every observer the chance to render the first
        # frame as it lands.  Taking it would mean hosting the forecast
        # in process (that is where the per-frame hook is raised), and
        # this observer will not do that -- so the early render is asked
        # for on the runner's own command line instead
        # (`go_cli.forecast_command`), which keeps the subprocess AND
        # gets the picture out early.  Nothing to do here; the hook
        # exists so `go` does not have to ask whether it is there.
        return None

    # -- the numbers only the end of the chain knows -------------------

    def first_products_receipt(self, *, render_dir=None
                               ) -> dict[str, Any] | None:
        """The early render's receipt as a TTFP fact, or ``None``.

        NOT named ``first_products``: ``go_cli._render_stage`` reads
        that exact attribute off its observer to decide whether an early
        render is armed and, if it is, calls ``.wait()`` on it.  A
        method by that name here would be truthy, would be waited on,
        and would take the render stage down with an AttributeError --
        outside the ``_notify`` guard that protects the rest.
        """

        from woof.first_products import read_receipt

        directory = self._render_dir if render_dir is None else Path(render_dir)
        if directory is None:
            return None
        receipt = read_receipt(Path(directory))
        if not isinstance(receipt, dict):
            return None
        published = receipt.get("published_unix_ms")
        if not isinstance(published, int):
            return None
        from woof.first_products import published_pictures_are_original

        return {
            "receipt": receipt,
            "published_unix_ms": published,
            "seconds_from_launch": round(
                (published - self._launch_unix_ms) / 1000.0, 6),
            # Whether the pictures this receipt names still carry its
            # instant, or were rewritten by a later render.  Recorded on
            # the event so the stream never carries a number the tree
            # contradicts without saying so.
            "pictures_still_original": published_pictures_are_original(
                receipt, Path(directory)),
        }

    def time_to_first_plot(self, *, render_dir=None) -> dict[str, Any] | None:
        """:data:`TTFP_DEFINITION`, and which measurement answered it.

        The early render's own receipt is preferred, because it is
        stamped by the process that published the pictures rather than
        read off a filesystem timestamp -- but only while the pictures it
        names still carry that instant.  A later render that rewrote
        those paths makes the receipt's number describe files that are no
        longer there, and quoting it then is how a headline comes to
        contradict the tree it is a headline about.  In that case, and
        when there was no early render at all, the earliest picture's own
        mtime answers, labelled as the coarser measurement it is.
        """

        directory = self._render_dir if render_dir is None else render_dir
        if directory is None:
            return None
        directory = Path(directory)
        early = self.first_products_receipt(render_dir=directory)
        if early is not None and early["pictures_still_original"]:
            return {
                "seconds": early["seconds_from_launch"],
                "source": TTFP_FROM_RECEIPT,
                "published_unix_ms": early["published_unix_ms"],
            }
        published = _earliest_picture_unix_ms(directory)
        if published is None:
            return None
        return {
            "seconds": round((published - self._launch_unix_ms) / 1000.0, 6),
            "source": TTFP_FROM_MTIME,
            "published_unix_ms": published,
        }

    def finish(self, *, status: str, exit_code: int = 0) -> dict[str, Any]:
        """Emit the terminal event: the whole chain, assembled, once.

        This is the record the audit could not find anywhere: every
        stage's wall, the forecast's own internals read back out of its
        step log, time to first plot, and -- stated rather than left for
        the reader to subtract -- how much of the process wall the named
        stages account for.
        """

        wall = time.monotonic() - self._launch
        accounted = sum(float(stage["wall_seconds"]) for stage in self._stages)
        ttfp = None
        try:
            ttfp = self.time_to_first_plot()
        except Exception:  # noqa: BLE001 - telemetry never fails a chain
            ttfp = None
        forecast = None
        if self._run_dir is not None:
            try:
                forecast = _forecast_breakdown(Path(self._run_dir))
            except Exception:  # noqa: BLE001
                forecast = None
        summary = {
            "wall_seconds": round(wall, 6),
            "stages": [dict(stage) for stage in self._stages],
            "accounted_seconds": round(accounted, 6),
            # Named, not left implicit.  The acceptance bar for this
            # instrument is that the stages account for the process, and
            # a reader must be able to check that without re-adding the
            # list themselves.
            "unaccounted_seconds": round(wall - accounted, 6),
            "forecast": forecast,
            "time_to_first_plot_seconds": (None if ttfp is None
                                           else ttfp["seconds"]),
            "time_to_first_plot_source": (None if ttfp is None
                                          else ttfp["source"]),
            # Stated, not implied.  Two quantities were both being called
            # "time to first plot" and the printed line named neither.
            "time_to_first_plot_definition": TTFP_DEFINITION,
            "launch_unix_ms": self._launch_unix_ms,
        }
        if ttfp is not None:
            early = self.first_products_receipt()
            if early is not None:
                receipt = early["receipt"]
                self._emit(
                    "first_products_ready",
                    domain=receipt.get("domain"),
                    valid_time=receipt.get("valid_time"),
                    frame=receipt.get("frame"),
                    paths=[str(entry.get("name"))
                           for entry in receipt.get("written", [])
                           if isinstance(entry, dict)],
                    render_products=receipt.get("render_products"),
                    render_seconds=receipt.get("render_seconds"),
                    published_unix_ms=early["published_unix_ms"],
                    seconds_from_launch=early["seconds_from_launch"],
                    pictures_still_original=early["pictures_still_original"])
        # Every lead and wait lands before the terminal event.
        self._stop_posting_relay()
        from woof.ingest.boundary_stream import SOURCE_BEHIND_EXIT_CODE

        extra: dict[str, Any] = {}
        if status != "SUCCESS" and int(exit_code) == SOURCE_BEHIND_EXIT_CODE:
            # A lead later than its budget: `source_behind` then `failed`.
            self._source_behind_from_artifacts()
            if self._source_behind_said:
                extra["error_class"] = "SourceBehind"
        if status == "SUCCESS":
            self._emit("completed", **summary)
        else:
            self._emit("failed", status=str(status), exit_code=int(exit_code),
                       **extra, **summary)
        self.close()
        return summary

    # -- internals -----------------------------------------------------

    def _fetch_fields(self) -> dict[str, Any]:
        """Bytes and bandwidth for the fetch stage, from its manifest."""

        from woof.fetch import fetch_throughput

        try:
            throughput = fetch_throughput(Path(self._data_dir))
        except Exception:  # noqa: BLE001 - telemetry never fails a stage
            return {}
        if throughput is None:
            return {}
        # `bytes_per_second` is bandwidth, and is null when this run
        # downloaded nothing.  A re-run against an existing --data-dir
        # only re-hashes what is there; reporting that as bandwidth read
        # 1.09 GB/s on the reference box, which is a true statement
        # about sha256 wearing the name of the network.
        return {
            "bytes": throughput["bytes"],
            "files": throughput["files"],
            "stage_seconds": throughput["seconds"],
            "downloaded_files": throughput["downloaded_files"],
            "adopted_files": throughput.get("adopted_files", 0),
            "reused_files": throughput.get("reused_files", 0),
            "downloaded_bytes": throughput["downloaded_bytes"],
            "downloaded_seconds": throughput["downloaded_seconds"],
            "bytes_per_second": throughput["bytes_per_second"],
            "verified_files": throughput["verified_files"],
            "verified_bytes": throughput["verified_bytes"],
            # The pooled transport's own receipt: workers, host caps,
            # wall, the serial model and the effective speedup.
            # `stage_seconds` above is the serial model (per-file sum);
            # the wall the user waited is in here.
            "concurrency": throughput.get("concurrency"),
        }

    def _finish(self, stage: str, *, wall_seconds: float, ok: bool,
                exit_code: int, started_unix_ms: int | None = None,
                **fields: Any) -> None:
        record = {
            "stage": stage,
            "wall_seconds": round(float(wall_seconds), 6),
            "ok": bool(ok),
            "exit_code": int(exit_code),
            **fields,
        }
        self._stages.append(record)
        self._emit("stage_finished", started_unix_ms=started_unix_ms,
                   finished_unix_ms=int(time.time() * 1000), **record)

    def _emit(self, event: str, **fields: Any) -> None:
        if self._events is None:
            return
        try:
            self._events.emit(event, **fields)
        except Exception:  # noqa: BLE001 - telemetry never fails a chain
            pass


def start_wait_row(schedule: Mapping[str, Any]) -> dict[str, Any] | None:
    """The fetch schedule's row of the start need the run waits on now, or ``None``.

    A run cannot start without its start needs (DESIGN A136 3.3, the
    schedule's ``start_needs``), so a start-need lead of the window's own
    source in state ``waiting`` (the fetch announced it as not posted yet)
    is the run's ``phase: start`` wait.  Any other lead the fetch waits for
    is not: the fetch polls later leads while the preparation builds the
    head from start needs that are in, and calling that a source wait hid
    the preparation's own progress behind a false one.  A donor's lead is
    not this window's row of the same number.  The heartbeat
    (:class:`woof.runplan._GoObserver`) and the stream (:class:`GoChainEvents`)
    both read the wait here, so they cannot disagree about it.
    """

    source = schedule.get("source")
    needs = {row.get("lead") for row in schedule.get("start_needs") or ()
             if isinstance(row, Mapping) and row.get("lead") is not None
             and row.get("source") in (None, source)}
    return next((dict(row) for row in schedule.get("leads") or ()
                 if isinstance(row, Mapping) and row.get("lead") in needs
                 and row.get("state") == "waiting"), None)


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _instant_ms(text) -> int | None:
    from datetime import datetime, timezone

    try:
        instant = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    return int(instant.timestamp() * 1000)


class HostedPostingRelay:
    """`go`'s posting relay, into the stream of the run that hosts `go`.

    ``woof run-plan`` hosts the GFS chain with its own observer and its
    own ``events.jsonl``, so no :class:`GoChainEvents` stream is open and
    nothing carried the as-posted fetch's schedule and leads onto the
    run's stream: its run page and GUI export had no ``posting`` while the
    fetch ran beside the preparation.  This carries exactly what `go`'s
    own stream carries from the fetch's ``posting/`` folder
    (``posting_schedule``, ``lead_posted``, ``lead_ready``) into
    ``events``; the hosted forecast says its own waits there already.
    """

    def __init__(self, events, *, data_dir) -> None:
        self._relay = GoChainEvents()
        self._relay._events = events
        self._relay._data_dir = Path(data_dir)

    def start(self, *, since_unix_ms: int) -> None:
        """Watch from ``since_unix_ms`` (the fetch's launch) on."""

        self._relay._start_posting_relay(int(since_unix_ms))

    def follow(self, folder) -> None:
        """The fetch chose its folder: its posting files are read there."""

        self._relay.fetch_folder(folder=folder)

    def head_ready(self) -> None:
        """The preparation published its head: no later wait is the start wait."""

        self._relay._head_published = True

    def stop(self) -> None:
        """End the watch after carrying what landed since its last look."""

        self._relay._stop_posting_relay()


def read_chain_events(path) -> list[dict[str, Any]]:
    """Replay one chain event stream.  Run-plan's reader, by name.

    Exported so a consumer does not have to know that `go`'s stream and
    `run-plan`'s stream are the same thing -- and so that if they ever
    stopped being, this import would be the thing that broke.
    """

    from woof.runplan import read_events

    return read_events(path)


def stage_walls(events: list[Mapping[str, Any]]) -> dict[str, float]:
    """``{stage: wall_seconds}`` from a replayed stream, in order."""

    return {str(record["stage"]): float(record["wall_seconds"])
            for record in events
            if record.get("event") == "stage_finished"
            and isinstance(record.get("wall_seconds"), (int, float))}


def summarize(path) -> dict[str, Any] | None:
    """The chain's terminal summary, read back off disk.

    One function so a Rust-reset lane comparing a before and an after
    does not each write their own parser of this file.
    """

    for record in reversed(read_chain_events(path)):
        if record.get("event") in ("completed", "failed"):
            return dict(record)
    return None


def load_baseline(path) -> dict[str, Any]:
    """One pinned baseline document, refusing an undated one.

    A baseline without provenance is a number with no claim attached:
    "prepare was 8.3 s" means nothing without the box, the card, the
    date and whether the caches were warm.  Refused rather than read,
    because the whole use of this file is a lane comparing its own
    measurement against it.
    """

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [key for key in ("schema", "provenance", "runs")
               if key not in payload]
    if missing:
        raise ValueError(
            f"{path} is not a stage baseline: it has no {missing}")
    provenance = payload["provenance"]
    required = ("box", "card", "date", "gpuwm_version", "case")
    absent = [key for key in required if not provenance.get(key)]
    if absent:
        raise ValueError(
            f"{path} carries no {absent} in its provenance; a baseline "
            "whose box, card, date, version and case are not stated is a "
            "number no later run can accurately compare itself against")
    return payload


__all__ = [
    "BOOT_STAGE", "CHAIN_EVENTS_FILENAME", "TTFP_FROM_MTIME",
    "TTFP_FROM_RECEIPT", "GoChainEvents", "load_baseline",
    "read_chain_events", "stage_walls", "summarize",
]

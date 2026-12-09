"""Progress and bounded subprocess supervision for prepared forecasts."""

from __future__ import annotations

import dataclasses
import importlib
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import time
import uuid

from woof import supervisor


# Two render joins (HALT_WAIT_SECONDS = 3 each) and their two-second
# interrupt grace periods can finish before the worker is forcibly ended.
STOP_GRACE_SECONDS = 10.0


class ForecastWatchdog:
    def __init__(self, command, *, clock=None, utc_clock=None):
        # Preparation has no deadline, as woof run has none by default: a
        # first run's kernel compilation and a large restore have no
        # measured price to bound them with.
        self.path = Path(command[command.index("--outdir") + 1]).resolve() / supervisor.HEARTBEAT_NAME
        # A forecast bound to a chained head waits on that head's producer;
        # its heartbeat carries the slowest forcing-time build, which sizes
        # the silence limit of a waiting record.
        self.producer = None
        if "--prepared-root" in command:
            from woof.ingest.boundary_stream import PRODUCER_NAME, stream_dir

            self.producer = stream_dir(Path(
                command[command.index("--prepared-root") + 1])) / PRODUCER_NAME
        # Read through the module at each call (``None``), so the clock a
        # caller patches onto ``time`` is the one the watchdog reads.
        self._clock = clock
        self._utc_clock = utc_clock
        self.run_id = str(uuid.uuid4())
        self.started_at = supervisor.utc_now()
        config = (Path(command[command.index("--experiment-config") + 1])
                  if "--experiment-config" in command else None)
        # The runner owns the named refusal for a missing input. Do not fail
        # between stage_begin and process launch while collecting telemetry.
        self.digest = (supervisor.config_digest(config)
                       if config is not None and config.is_file() else "")
        self.env = {"WOOF_FORECAST_RUN_ID": self.run_id,
                    "WOOF_FORECAST_STARTED_AT": self.started_at,
                    "WOOF_FORECAST_CONFIG_DIGEST": self.digest}
        self.command = [command[0], "-m", __name__, *command[2:]]
        self.last = None
        self.last_signal = self._now()
        self.history = supervisor.RollingStepWall()
        self.worker_pid = None

    def _slowest_build_seconds(self):
        if self.producer is None:
            return None
        try:
            beat = json.loads(self.producer.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return beat.get("slowest_build_seconds") if isinstance(beat, dict) else None

    def _now(self):
        return time.monotonic() if self._clock is None else self._clock()

    def check(self, pid):
        now = self._now()
        try:
            current = supervisor.read_heartbeat(self.path)
        except (OSError, ValueError):
            current = None
        if current is not None:
            self.worker_pid, error = supervisor._bind_attempt_heartbeat(
                current, run_id=self.run_id, config_digest=self.digest,
                started_at_utc=self.started_at, launch_pid=pid,
                effective_worker_pid=self.worker_pid)
            if error:
                return f"forecast heartbeat identity violation: {error}"
            if self.last is not None:
                error = supervisor._heartbeat_regression(self.last, current)
                if error:
                    return f"forecast heartbeat regression: {error}"
            if current != self.last:
                if (self.last is not None and self.last.status == "integrating"
                        and current.status == "integrating"
                        and current.outer_step > self.last.outer_step):
                    from datetime import datetime
                    self.history.add(
                        (datetime.fromisoformat(current.updated_at_utc)
                         - datetime.fromisoformat(self.last.updated_at_utc)).total_seconds())
                self.last = current
                self.last_signal = now
        status = "preparing:launch" if self.last is None else self.last.status
        if status == "complete":
            return None
        if status.startswith("preparing:"):
            return None
        if status.startswith(supervisor.WAITING_PREFIX):
            # A seam wait is timed by its own bound, never by the step
            # bound: waits on a posting source last minutes, and before
            # this record existed the watchdog stopped a forecast waiting
            # on a lead that was on schedule.
            return supervisor.waiting_stop_reason(
                self.last, silent_seconds=now - self.last_signal,
                slowest_build_seconds=self._slowest_build_seconds(),
                now=None if self._utc_clock is None else self._utc_clock())
        # A write between two steps (``writing:``) is timed by the bytes it
        # declares, as finalization is: the step bound alone stopped a
        # finished 1132x906x55 streamed run while it wrote its last frame.
        if status.startswith(supervisor.WORK_SIZED_PREFIXES):
            bound = supervisor.finalization_stale_threshold_seconds(
                self.history.stale_threshold_seconds, self.last.work_bytes)
            if status.startswith("finalizing:finish-first-products"):
                from woof.live_products import landing_render_wait_seconds

                bound += landing_render_wait_seconds()
        else:
            # A model step: no bound until a few steps have been timed (that
            # time is preparation: compiles, spawns, seams), then only a long
            # silence counts as a hang, with one warning line first
            # (supervisor.RollingStepWall.integration_hang_seconds).
            bound = self.history.integration_hang_seconds
            silent = now - self.last_signal
            warn_at = self.history.integration_warning_seconds
            if silent <= warn_at:
                self._warned = False
            elif math.isfinite(bound) and not getattr(self, "_warned", False):
                self._warned = True
                print(f"woof go: no progress in {status} for {silent:.0f} s "
                      f"(recent p99 {self.history.p99:.1f} s); the worker is "
                      f"stopped as hung at {bound:.0f} s of silence",
                      file=sys.stderr, flush=True)
        if now - self.last_signal > bound:
            return (f"forecast stalled in {status}: no progress for "
                    f"{now - self.last_signal:.1f} s (bound {bound:.1f} s); "
                    "stopped the worker to release its GPU and prevent an indefinite wait")
        return None

    def failed(self):
        if self.last is not None:
            supervisor.write_heartbeat(self.path, dataclasses.replace(
                self.last, status="failed", work_bytes=None, wait=None,
                updated_at_utc=supervisor.utc_now()))

    def terminate(self, process):
        if process.poll() is not None:
            return
        if os.name == "posix":
            import signal

            # Keep the terminal's process group. The worker catches SIGINT,
            # halts its renders and writes its own failure receipt first.
            try:
                process.send_signal(signal.SIGINT)
                process.wait(timeout=STOP_GRACE_SECONDS)
                return
            except ProcessLookupError:
                return
            except subprocess.TimeoutExpired:
                pass
        if os.name == "nt":
            # A venv launcher owns a child interpreter on Windows. Stop the
            # owned process tree so its pipes and CUDA context also close.
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           capture_output=True, timeout=15)
        supervisor._terminate_fresh_worker(process, timeout=2.0)


class ForecastHeartbeat(supervisor.RuntimeHeartbeat):
    #: The outer step of this process's first step beat, once published.
    entry_step = None

    def _write(self, status, *, work_bytes=None, wait=None):
        # A process's first step beat announces entry, not completed work:
        # step 0 on a cold start, the checkpoint's step on a restart. The
        # kernel compilation inside the step after it is still preparation,
        # so steps are timed only once the step count moves past entry.
        if status == "integrating":
            if self.entry_step is None:
                self.entry_step = self.last_step
            if self.last_step <= self.entry_step:
                status = "preparing:first-step"
        super()._write(status, work_bytes=work_bytes, wait=wait)

    def restarting(self, reason):
        # A new attempt enters again: its first step beat is entry, as the
        # process's first one was.
        self.entry_step = None
        super().restarting(reason)


def main(argv=None):
    if os.name == "posix":
        import signal

        # Detached launches can inherit SIGINT ignored. The parent's direct
        # stop request must still reach the runner's KeyboardInterrupt cleanup.
        signal.signal(signal.SIGINT, signal.default_int_handler)
    args = list(sys.argv[1:] if argv is None else argv)
    module, argv = args[0], args[1:]
    outdir = Path(argv[argv.index("--outdir") + 1])
    heartbeat = ForecastHeartbeat(
        outdir / supervisor.HEARTBEAT_NAME,
        run_id=os.environ["WOOF_FORECAST_RUN_ID"],
        config_sha256=os.environ["WOOF_FORECAST_CONFIG_DIGEST"],
        started_at_utc=os.environ["WOOF_FORECAST_STARTED_AT"])

    def owns_record():
        try:
            return supervisor.read_heartbeat(heartbeat.path).run_id == heartbeat.run_id
        except (OSError, ValueError):
            return False
    # The runner claims a new output directory. Do not create it before that
    # claim or write a terminal record over an existing run after a refusal.
    try:
        code = importlib.import_module(module).main(argv, observer=heartbeat)
    except BaseException:
        if owns_record():
            heartbeat.failed()
        raise
    if owns_record():
        if code:
            heartbeat.failed()
        else:
            elapsed = heartbeat.model_elapsed_seconds
            # A checkpoint at the stop tick finalizes without a step callback.
            for path in (outdir / "progress.json", outdir / "evidence/progress.json"):
                if path.is_file():
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    elapsed = payload.get("model_elapsed_seconds", elapsed)
                    break
            heartbeat.complete(elapsed)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

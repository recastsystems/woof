"""Warm every distinct member configuration's kernels while an ensemble prepares.

THE BREAKAGE (a 16-member storm-scale run, 10 Dec 2026, 518 x 380 x 49 at 3 km, gpuwm 3.0.14
roster door).  The ensemble door started no kernel pre-warm: ``woof go`` spawns
``python -m woof.kernel_prewarm CONFIG`` beside its fetch and preparation
(:meth:`woof.go_cli.SpeedHooks.warm_kernels_spawn`), and the ensemble door went
straight to ``recipe_door.run_recipe_ensemble`` without it.  Each member's runner
only starts the static plan during its restore (``kernel_prewarm.start_plan``), so
the variants a member's own selectors build -- a physics arm's microphysics and
boundary layer, the 16 x 16 forecast column's first uses -- compiled inside
step 1: a8phys (Thompson + MYJ) 26.4 s, m13 (Morrison + YSU) 18.2 s, with no
``prep.kernel_prewarm`` in either run's timeline.jsonl, while the preparation in
front of them ran 181-412 s with the compiler idle.

Here the door offers each member's configuration as it is written; one child per
distinct kernel configuration (:func:`woof.kernel_prewarm.plan_tag`) runs, in
member order, one after another (the second finds the shared modules already on
disk and compiles only its own arm), beside the preparation.  The forecast joins
it before the runner starts, bounded the way ``woof go`` bounds its own child
(:data:`woof.go_cli._KERNEL_PREWARM_WAIT_S`), so a late child never holds a
forecast: what it has not finished compiles at first use, as before.

Nothing about a kernel's source, options or cache entry changes: the child runs
the same loaders the forecast runs and leaves their images where the forecast
reads them.  Default on; ``WOOF_KERNEL_PREWARM=0`` or ``WOOF_KERNEL_PLAN=off``
turns it off, as for ``woof go``.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import threading
import time

#: The member configurations a door offers are deduplicated by this tag.
ENV = "WOOF_KERNEL_PREWARM"


def _disabled_reason(*, dry_run=False):
    if dry_run:
        return "dry run"
    if os.environ.get(ENV, "").strip().lower() in ("0", "off", "false", "no"):
        return f"{ENV} is off"
    try:
        from woof.kernel_plan import enabled as plan_enabled
        from woof.local_gpu import no_local_gpu
        from woof.forecast_gpu import kernel_device_gap
    except Exception as error:  # noqa: BLE001 - an optional warm-up never fails a run
        return f"{type(error).__name__}: {error}"
    if not plan_enabled():
        return "WOOF_KERNEL_PLAN is off"
    if no_local_gpu():
        return "no local GPU"
    return kernel_device_gap()


class EnsembleKernelWarm:
    """One pre-warm child per distinct member kernel configuration, run in member order."""

    def __init__(self, root, *, dry_run=False, wait_s=None, command=None):
        self.root = Path(root)
        self.dry_run = bool(dry_run)
        if wait_s is None:
            from woof.go_cli import _KERNEL_PREWARM_WAIT_S
            wait_s = _KERNEL_PREWARM_WAIT_S
        self.wait_s = float(wait_s)
        #: argv prefix of a child; tests replace it.
        self.command = list(command) if command is not None else [sys.executable, "-m", "woof.kernel_prewarm"]
        self.configs: list[dict] = []
        self._tags: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._process = None
        self.started = None
        self.reason = None

    # The door's member loop calls this once per member, before submitting its preparation.
    def offer(self, member_id, config, experiment=None):
        """Remember ``config`` for ``member_id`` unless an earlier member has the same kernel configuration."""
        try:
            from woof.kernel_prewarm import plan_tag
            if experiment is None:
                from woof.experiment import load_experiment
                experiment = load_experiment(config)
            tag = plan_tag(experiment)
        except Exception as error:  # noqa: BLE001 - an unreadable config is the preparation's to refuse
            tag = f"unread:{config}:{type(error).__name__}"
        with self._lock:
            row = self._tags.get(tag)
            if row is None:
                import hashlib
                row = {"config": str(config), "members": [], "tag_sha256": hashlib.sha256(tag.encode()).hexdigest()[:16],
                       "status": "queued"}
                self._tags[tag] = row
                self.configs.append(row)
            row["members"].append(int(member_id))
        return row

    def _mark(self, status, reason=None, **attrs):
        from woof.timeline.ledger import Ledger
        if reason is not None:
            print(f"note: kernel pre-warm {status}: {reason}", flush=True)
        Ledger(self.root / "timeline.jsonl" if self.root.is_dir() else None).emit(
            "prep.kernel_prewarm", "mark", attrs={"status": status, "reason": reason, "door": "ensemble", **attrs})

    def start(self):
        """Start the children in a background thread; returns at once."""
        self.reason = _disabled_reason(dry_run=self.dry_run)
        if self.reason is not None:
            for row in self.configs:
                row["status"] = "not started"
            self._mark("not started", self.reason)
            return self
        if not self.configs:
            self._mark("not started", "no member configuration offered")
            return self
        self.started = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="ensemble-kernel-prewarm", daemon=True)
        self._thread.start()
        return self

    def _run(self):
        for index, row in enumerate(self.configs):
            if self._stop.is_set():
                row["status"] = "not started"
                continue
            log_path = self.root / f"kernel-prewarm-{index:02d}.log"
            began = time.monotonic()
            try:
                # Whether an ensemble's members take ArWen+ is one decision for them all, made when their inputs exist
                # (woof.core.arwen_plus.settle_members); a child must not take it from one member's configuration.
                environment = dict(os.environ)
                if not environment.get("ARWEN_PLUS", "").strip():
                    environment["ARWEN_PLUS"] = "0"
                with open(log_path, "w", encoding="utf-8") as log:
                    process = subprocess.Popen(
                        [*self.command, row["config"]], env=environment, stdin=subprocess.DEVNULL, stdout=log,
                        stderr=subprocess.STDOUT, **({"start_new_session": True} if os.name == "posix" else {}))
                    with self._lock:
                        self._process = process
                    row["status"] = "running"
                    self._mark("started", child_pid=process.pid, config=index,
                               members=row["members"], tag=row["tag_sha256"])
                    code = process.wait()
                    with self._lock:
                        self._process = None
            except Exception as error:  # noqa: BLE001 - an optional warm-up never fails a run
                row.update(status="failed", error=f"{type(error).__name__}: {error}",
                           wall_seconds=round(time.monotonic() - began, 3))
                self._mark("not started", row["error"], config=index)
                continue
            stopped = self._stop.is_set()
            row.update(status=("stopped" if stopped else "finished" if code == 0 else "failed"),
                       returncode=code, wall_seconds=round(time.monotonic() - began, 3), log=log_path.name)
            self._mark(row["status"], None if code == 0 or stopped else f"child exited {code}; see {log_path.name}",
                       config=index, members=row["members"], returncode=code, wall_seconds=row["wall_seconds"])

    def join(self, wait_s=None):
        """Wait (bounded) for the children before the forecast starts; stop what is left. The receipt."""
        if self._thread is not None:
            limit = self.wait_s if wait_s is None else float(wait_s)
            waited = time.monotonic()
            self._thread.join(limit)
            if self._thread.is_alive():
                self._stop.set()
                with self._lock:
                    process = self._process
                if process is not None:
                    from woof.go_cli import _stop_kernel_prewarm
                    _stop_kernel_prewarm(process)
                self._thread.join(10.0)
                self._mark("stopped", f"no result {limit:.0f} s into the forecast stage; the forecast compiles "
                           "what is left at first use", wall_seconds=round(time.monotonic() - self.started, 3))
            elif time.monotonic() - waited > 1.0:
                print(f"  .. waited {time.monotonic() - waited:.0f} s for the members' kernel pre-warm "
                      f"({time.monotonic() - self.started:.0f} s in all)", flush=True)
        return self.receipt()

    def receipt(self):
        return {"door": "ensemble", "reason": self.reason, "configurations": [dict(row) for row in self.configs],
                "wall_seconds": None if self.started is None else round(time.monotonic() - self.started, 3)}


__all__ = ["ENV", "EnsembleKernelWarm"]

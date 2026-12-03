"""Opt-in step timer: where a model step's time goes, stage by stage.

Off by default.  ``WOOF_STEP_TIMING=1`` times every outer step (one step of
the outermost domain, with every nested step inside it);
``WOOF_STEP_TIMING=N`` times every Nth outer step.  ``WOOF_STEP_TIMING_TABLE=M``
prints the table every M outer steps (default 10; 0 prints it only at the
end).  The table goes into the step log (a ``step_timing`` event in
``progress.jsonl`` and the text log) and into the run receipt
(``report.json`` key ``step_timing``).

How it measures.  On a timed outer step, a CUDA event is recorded on the
current stream at every stage boundary; at the end of that outer step the
host waits once for the last event and reads the card time between each pair
of events.  Each interval belongs to the stage that was open when it began,
so the stages add up exactly to the card time of the step, and nested stages
are counted once (radiation is not also counted as "physics, other").  Time
the card spends waiting for the host is counted where the host was: inside a
stage, or in "host time between steps".  The first outer step of each run
leg is never timed: it pays kernel compilation and first-touch allocation.

With the switch off nothing in this module runs and nothing is patched: the
step path calls exactly the functions it calls without this module
(tests/test_step_timer.py checks every patched name is the original object
when off and after a timed run).  With it on, the instrument wraps the
named functions in place for the length of the run and puts the originals
back at the end; it only records events and reads the clock, so the forecast
is word for word the forecast without it (the same test compares every
device array of a stepped state, timer on and off).
"""

from __future__ import annotations

import functools
import importlib
import os
import sys
import threading
import time
from typing import Any, Callable

SCHEMA = "gpuwm-step-timing.v1"
ENV_ENABLE = "WOOF_STEP_TIMING"
ENV_TABLE = "WOOF_STEP_TIMING_TABLE"
DEFAULT_TABLE_EVERY = 10

#: Every stage the table can show, in table order, with its plain name.
STAGES: tuple[tuple[str, str], ...] = (
    ("rk_large_step", "Runge-Kutta large steps (pressure gradient, buoyancy, fluxes, other)"),
    ("rk_diagnostics", "pressure and density diagnostics"),
    ("acoustic", "acoustic sub-steps"),
    ("advection_momentum", "momentum advection"),
    ("advection_scalar", "scalar advection (theta, moisture, TKE)"),
    ("diffusion_les", "diffusion and large-eddy closure"),
    ("microphysics", "microphysics"),
    ("radiation", "radiation"),
    ("surface_land", "surface layer, land and ocean"),
    ("pbl", "boundary-layer scheme"),
    ("cumulus", "cumulus scheme"),
    ("physics_other", "physics, other (preparation, folding)"),
    ("lateral_boundaries", "lateral boundaries"),
    ("nest_forcing", "nest forcing from the parent"),
    ("feedback", "feedback to the parent"),
    ("halo_copy", "halo and copy work (time-level copies, tendency zeroing)"),
    ("step_end", "step end (boundary values, surface w, products)"),
    ("step_checks", "per-step checks and bookkeeping"),
    ("output", "history output writing"),
    ("checkpoint", "checkpoint writing"),
    ("between_steps", "host time between steps"),
)
STAGE_LABELS = dict(STAGES)
_STAGE_ORDER = {key: index for index, (key, _label) in enumerate(STAGES)}

#: (module, attribute, stage, kind).  ``call`` times the call;
#: ``launcher`` times every call of the launcher the function returns;
#: ``substeps`` is a launcher whose calls are also counted as acoustic
#: sub-steps; ``replay`` is the opt-in acoustic graph, counted by its nsub.
MODULE_PATCHES: tuple[tuple[str, str, str, str], ...] = (
    ("woof.core.dycore", "step", "rk_large_step", "call"),
    ("woof.core.dycore", "update_diagnostics", "rk_diagnostics", "call"),
    ("woof.core.dycore", "launch_flux_div_u", "advection_momentum", "call"),
    ("woof.core.dycore", "launch_flux_div_v", "advection_momentum", "call"),
    ("woof.core.dycore", "launch_flux_div_w", "advection_momentum", "call"),
    ("woof.core.dycore", "launch_flux_div_scalar", "advection_scalar", "call"),
    ("woof.core.dycore", "advance_scalars_stage", "advection_scalar", "call"),
    ("woof.core.moist", "advance_tke_stage", "advection_scalar", "call"),
    ("woof.core.dycore", "prepare_fixed_tendencies", "diffusion_les", "call"),
    ("woof.core.dycore", "add_fixed_dry_tendencies", "diffusion_les", "call"),
    ("woof.core.dycore", "add_scalar_diff6_wrf", "diffusion_les", "call"),
    ("woof.core.dycore", "add_scalar_coordinate_wrf", "diffusion_les", "call"),
    ("woof.core.dycore", "apply_microphysics", "microphysics", "call"),
    ("woof.core.dycore", "apply_state_lateral_boundaries", "lateral_boundaries", "call"),
    ("woof.core.dycore", "apply_state_boundary_values", "lateral_boundaries", "call"),
    ("woof.core.dycore", "_save_time_t", "halo_copy", "call"),
    ("woof.core.dycore", "_prepare_tendency_zero", "halo_copy", "launcher"),
    ("woof.core.dycore", "prepare_acoustic_coefficients", "acoustic", "call"),
    ("woof.core.dycore", "prepare_acoustic_substep_launch", "acoustic", "substeps"),
    ("woof.core.dycore", "_prepare_small_step_init_launch", "acoustic", "launcher"),
    ("woof.core.dycore", "_prepare_small_step_finish_launch", "acoustic", "launcher"),
    ("woof.core.dycore", "_prepare_emdiv_filter_launch", "acoustic", "launcher"),
    ("woof.core.dycore", "_prepare_sumflux_launch", "acoustic", "launcher"),
    ("woof.core.dycore", "_sumflux_launch", "acoustic", "call"),
    ("woof.core.dycore", "_replay_acoustic_graph", "acoustic", "replay"),
    ("woof.core.dycore", "_step_epilogue", "step_end", "call"),
    ("woof.core.dycore", "_wrf_step_epilogue", "step_end", "call"),
)

#: PhysicsDriver methods outside the slot table.
DRIVER_METHODS: tuple[tuple[str, str], ...] = (
    ("compute", "physics_other"),
    ("_run_radiation", "radiation"),
    ("_run_cumulus", "cumulus"),
)

#: Slot-table selectors whose runner methods are timed, and their stage.
SLOT_STAGES: tuple[tuple[str, str], ...] = (
    ("sf_sfclay_physics", "surface_land"),
    ("sf_surface_physics", "surface_land"),
    ("sf_ocean_physics", "surface_land"),
    ("bl_pbl_physics", "pbl"),
)

_OFF = ("", "0", "false", "no", "off")
_MISSING = object()
_ON = ("1", "on", "true", "yes")


def sampling_interval(environ=None) -> int:
    """0 when off, else time every Nth outer step."""
    raw = str((os.environ if environ is None else environ).get(ENV_ENABLE, "")).strip().lower()
    if raw in _OFF:
        return 0
    if raw in _ON:
        return 1
    try:
        every = int(raw)
    except ValueError:
        raise ValueError(
            f"{ENV_ENABLE}={raw!r}: use 1 (time every outer step), a whole "
            "number N (time every Nth outer step) or 0 (off)") from None
    if every < 0:
        raise ValueError(f"{ENV_ENABLE}={raw!r}: N must be 0 or more")
    return every


def table_interval(environ=None) -> int:
    raw = str((os.environ if environ is None else environ).get(ENV_TABLE, "")).strip()
    if raw == "":
        return DEFAULT_TABLE_EVERY
    try:
        every = int(raw)
    except ValueError:
        raise ValueError(
            f"{ENV_TABLE}={raw!r}: use a whole number of outer steps "
            "(0 prints the table only at the end)") from None
    if every < 0:
        raise ValueError(f"{ENV_TABLE}={raw!r}: M must be 0 or more")
    return every


# ---------------------------------------------------------------------------
# Clocks
# ---------------------------------------------------------------------------


class CardClock:
    """CUDA events on the current stream; one host wait per timed outer step."""

    def __init__(self):
        import cupy as cp

        self._cp = cp
        self._pool: list = []
        self._used = 0

    def reset(self) -> None:
        self._used = 0

    def mark(self):
        cp = self._cp
        stream = cp.cuda.get_current_stream()
        try:
            if cp.cuda.runtime.streamIsCapturing(stream.ptr):
                return None             # inside a graph capture: no boundary
        except Exception:  # noqa: BLE001 - legacy stream query on old drivers
            pass
        if self._used == len(self._pool):
            self._pool.append(cp.cuda.Event())
        event = self._pool[self._used]
        self._used += 1
        event.record(stream)
        return event

    def resolve(self, marks) -> list[float]:
        cp = self._cp
        for event in reversed(marks):
            event.synchronize()
        first = marks[0]
        return [0.0] + [cp.cuda.get_elapsed_time(first, event) / 1000.0
                        for event in marks[1:]]


class HostClock:
    """perf_counter marks; used where no card is present (tests, CPU paths)."""

    def reset(self) -> None:
        return None

    def mark(self):
        return time.perf_counter()

    def resolve(self, marks) -> list[float]:
        return [mark - marks[0] for mark in marks]


def _default_clock():
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() > 0:
            return CardClock()
    except Exception:  # noqa: BLE001 - no card: host clock
        pass
    return HostClock()


# ---------------------------------------------------------------------------
# The timer
# ---------------------------------------------------------------------------


class StepTimer:
    """Accumulates card time by (domain, stage) over the timed outer steps."""

    def __init__(self, every: int, table_every: int = DEFAULT_TABLE_EVERY, *,
                 clock=None, sink=None):
        if every < 1:
            raise ValueError("every must be at least 1")
        self.every = int(every)
        self.table_every = int(table_every)
        self._clock = clock
        self.sink = sink
        self._thread = threading.get_ident()
        self._active = False
        self._stack: list[tuple[int, str]] = []
        self._marks: list = []
        self._labels: list[tuple[int, str]] = []
        self._period_host = 0.0
        self.seconds: dict[tuple[int, str], float] = {}
        self.calls: dict[tuple[int, str], int] = {}
        self.steps: dict[int, int] = {}
        self.substeps: dict[int, int] = {}
        self.outer_steps = 0
        self.timed_outer_steps = 0
        self.card_seconds = 0.0
        self.host_seconds = 0.0
        self.legs = 0
        self._leg_outer = 0
        self._patches: list[tuple[Any, str, Any, bool]] = []
        self._stepper_edits: list[tuple[dict, int, Any]] = []
        self.unpatched: list[str] = []
        self.last_recorded = False

    # -- segments ----------------------------------------------------------

    @property
    def active(self) -> bool:
        return self._active

    def _boundary(self, label) -> bool:
        token = self._clock.mark()
        self.last_recorded = token is not None
        if token is None:
            return False
        self._marks.append(token)
        self._labels.append(label)
        return True

    def push(self, domain, stage: str) -> bool:
        """Open a stage; returns whether it was opened (pop only if so)."""
        if not self._active or threading.get_ident() != self._thread:
            return False
        if domain is None:
            domain = self._stack[-1][0]
        label = (int(domain), stage)
        self._stack.append(label)
        key = label
        self.calls[key] = self.calls.get(key, 0) + 1
        self._boundary(label)
        return True

    def pop(self) -> None:
        if not self._active or len(self._stack) < 2:
            return
        self._stack.pop()
        self._boundary(self._stack[-1])

    def count_step(self, domain: int) -> None:
        if self._active:
            self.steps[int(domain)] = self.steps.get(int(domain), 0) + 1

    def count_substeps(self, n: int) -> None:
        if self._active and self._stack:
            domain = self._stack[-1][0]
            self.substeps[domain] = self.substeps.get(domain, 0) + int(n)

    # -- outer steps --------------------------------------------------------

    def period_begin(self) -> None:
        self.outer_steps += 1
        self._leg_outer += 1
        if self._leg_outer == 1:          # first outer step of a leg: warm-up
            return
        if (self._leg_outer - 1) % self.every != 0:
            return
        if self._clock is None:
            self._clock = _default_clock()
        self._clock.reset()
        self._marks = []
        self._labels = []
        self._stack = [(0, "between_steps")]
        self._thread = threading.get_ident()
        self._active = True
        self._period_host = time.perf_counter()
        self._boundary(self._stack[0])

    def period_end(self) -> None:
        if self._active:
            self._boundary(self._stack[0])
            self._active = False
            offsets = self._clock.resolve(self._marks)
            for index, label in enumerate(self._labels[:-1]):
                span = max(0.0, offsets[index + 1] - offsets[index])
                self.seconds[label] = self.seconds.get(label, 0.0) + span
            self.card_seconds += max(0.0, offsets[-1])
            self.host_seconds += time.perf_counter() - self._period_host
            self.timed_outer_steps += 1
            self._marks = []
            self._labels = []
            self._stack = []
        if (self.table_every and self.outer_steps % self.table_every == 0
                and self.timed_outer_steps):
            self.emit(final=False)

    # -- report -------------------------------------------------------------

    def receipt(self) -> dict:
        total = self.card_seconds or 0.0
        rows = []
        for (domain, stage), seconds in self.seconds.items():
            steps = self.steps.get(domain, 0)
            rows.append({
                "domain": domain, "stage": stage,
                "label": STAGE_LABELS.get(stage, stage),
                "seconds": round(seconds, 6),
                "share": round(seconds / total, 6) if total > 0 else None,
                "ms_per_step": (round(1000.0 * seconds / steps, 4)
                                if steps and domain else None),
                "calls": self.calls.get((domain, stage), 0),
            })
        rows.sort(key=lambda row: -row["seconds"])
        domains = {}
        for domain, steps in sorted(self.steps.items()):
            substeps = self.substeps.get(domain, 0)
            domains[str(domain)] = {
                "steps_timed": steps,
                "acoustic_substeps": substeps,
                "acoustic_substeps_per_step": (round(substeps / steps, 3)
                                               if steps else None),
            }
        return {
            "schema": SCHEMA,
            "switch": f"{ENV_ENABLE}={self.every}",
            "every_outer_steps": self.every,
            "outer_steps": self.outer_steps,
            "timed_outer_steps": self.timed_outer_steps,
            "legs": self.legs,
            "not_timed": "the first outer step of each run leg (kernel compilation, first touch)",
            "card_seconds": round(self.card_seconds, 6),
            "host_seconds": round(self.host_seconds, 6),
            "clock": type(self._clock).__name__ if self._clock is not None else None,
            "domains": domains,
            "rows": rows,
            "unpatched": list(self.unpatched),
        }

    def table(self, receipt: dict | None = None) -> str:
        receipt = self.receipt() if receipt is None else receipt
        lines = [
            f"Step timing ({receipt['switch']}): {receipt['timed_outer_steps']} of "
            f"{receipt['outer_steps']} outer steps timed, "
            f"{receipt['card_seconds']:.3f} s card time "
            f"({receipt['host_seconds']:.3f} s host wall)"]
        for domain, row in receipt["domains"].items():
            per = row["acoustic_substeps_per_step"]
            lines.append(
                f"  d{int(domain):02d}: {row['steps_timed']} steps timed"
                + (f", {per:g} acoustic sub-steps per step" if per else ""))
        lines.append(f"  {'dom':<4} {'stage':<66} {'seconds':>10} {'share':>7} {'ms/step':>10}")
        for row in receipt["rows"]:
            dom = f"d{row['domain']:02d}" if row["domain"] else "all"
            share = "" if row["share"] is None else f"{100.0 * row['share']:6.2f}%"
            per = "" if row["ms_per_step"] is None else f"{row['ms_per_step']:10.3f}"
            lines.append(f"  {dom:<4} {row['label'][:66]:<66} {row['seconds']:10.3f} "
                         f"{share:>7} {per:>10}")
        return "\n".join(lines)

    def emit(self, *, final: bool) -> None:
        receipt = self.receipt()
        text = self.table(receipt)
        sink = getattr(self.sink, "step_timing", None)
        try:
            if sink is not None and getattr(self.sink, "enabled", True):
                sink(text=text, receipt=receipt, final=final)
            else:
                print(text, file=sys.stdout, flush=True)
        except Exception:  # noqa: BLE001 - telemetry never fails a run
            pass

    # -- install / uninstall -----------------------------------------------

    def _wrap_call(self, stage: str, fn: Callable) -> Callable:
        timer = self

        @functools.wraps(fn)
        def timed(*args, **kwargs):
            if not timer._active:
                return fn(*args, **kwargs)
            opened = timer.push(None, stage)
            try:
                return fn(*args, **kwargs)
            finally:
                if opened:
                    timer.pop()

        timed.__step_timer_original__ = fn
        return timed

    def _wrap_factory(self, stage: str, fn: Callable, *, substeps: bool) -> Callable:
        timer = self

        @functools.wraps(fn)
        def factory(*args, **kwargs):
            launcher = fn(*args, **kwargs)
            if launcher is None:
                return launcher
            return _TimedLauncher(timer, stage, launcher, substeps)

        factory.__step_timer_original__ = fn
        return factory

    def _wrap_replay(self, stage: str, fn: Callable) -> Callable:
        timer = self

        @functools.wraps(fn)
        def replay(state, stage_index, nsub, *args, **kwargs):
            if not timer._active:
                return fn(state, stage_index, nsub, *args, **kwargs)
            opened = timer.push(None, stage)
            try:
                replayed = fn(state, stage_index, nsub, *args, **kwargs)
            finally:
                if opened:
                    timer.pop()
            if replayed:
                timer.count_substeps(nsub)
            return replayed

        replay.__step_timer_original__ = fn
        return replay

    def _patch(self, owner, name: str, wrapped) -> None:
        own = name in vars(owner) if isinstance(owner, type) else True
        original = vars(owner)[name] if own else getattr(owner, name)
        self._patches.append((owner, name, original, own))
        setattr(owner, name, wrapped)

    def install(self) -> None:
        if self._patches:
            return
        for module_name, attribute, stage, kind in MODULE_PATCHES:
            try:
                module = importlib.import_module(module_name)
                fn = getattr(module, attribute)
            except (ImportError, AttributeError):
                self.unpatched.append(f"{module_name}.{attribute}")
                continue
            if kind == "call":
                wrapped = self._wrap_call(stage, fn)
            elif kind == "launcher":
                wrapped = self._wrap_factory(stage, fn, substeps=False)
            elif kind == "substeps":
                wrapped = self._wrap_factory(stage, fn, substeps=True)
            else:
                wrapped = self._wrap_replay(stage, fn)
            self._patch(module, attribute, wrapped)
        try:
            from woof.core.physics import PhysicsDriver
            from woof.core.physics_inventory import PHYSICS_SLOT_DISPATCH
        except ImportError:
            self.unpatched.append("woof.core.physics.PhysicsDriver")
            return
        methods = dict(DRIVER_METHODS)
        for selector, stage in SLOT_STAGES:
            for method in PHYSICS_SLOT_DISPATCH.get(selector, {}).values():
                if method:
                    methods.setdefault(method, stage)
        for method, stage in sorted(methods.items()):
            fn = getattr(PhysicsDriver, method, None)
            if not callable(fn):
                self.unpatched.append(f"PhysicsDriver.{method}")
                continue
            self._patch(PhysicsDriver, method, self._wrap_call(stage, fn))

    def uninstall(self) -> None:
        for steppers, grid_id, bound in reversed(self._stepper_edits):
            if bound is _MISSING:
                steppers.pop(grid_id, None)
            else:
                steppers[grid_id] = bound
        self._stepper_edits = []
        for owner, name, original, own in reversed(self._patches):
            if own:
                setattr(owner, name, original)
            else:
                delattr(owner, name)
        self._patches = []

    # -- the executor's callbacks -------------------------------------------

    def wrap_callbacks(self, callbacks: dict, steppers: dict) -> dict:
        """Time the executor's ops; returns the same keys, wrapped."""
        timer = self
        from woof.core import dycore

        raw_step = getattr(dycore.step, "__step_timer_original__", dycore.step)
        timed_step = dycore.step
        out = dict(callbacks)

        def op(stage, fn, domain_of):
            if fn is None:
                return None

            @functools.wraps(fn)
            def timed(*args, **kwargs):
                if not timer._active:
                    return fn(*args, **kwargs)
                opened = timer.push(domain_of(*args), stage)
                try:
                    return fn(*args, **kwargs)
                finally:
                    if opened:
                        timer.pop()
            return timed

        on_step = callbacks.get("step")
        if on_step is not None:
            @functools.wraps(on_step)
            def timed_on_step(grid_id, clock, *args, **kwargs):
                if not timer._active:
                    return on_step(grid_id, clock, *args, **kwargs)
                bound = steppers.get(grid_id, _MISSING)
                if timed_step is not raw_step and (bound is raw_step or bound is _MISSING):
                    # The resident road: its stepper was bound to dycore.step
                    # before the timer patched it.  Put back at leg end.
                    timer._stepper_edits.append((steppers, grid_id, bound))
                    steppers[grid_id] = timed_step
                opened = timer.push(grid_id, "step_checks")
                timer.count_step(grid_id)
                try:
                    return on_step(grid_id, clock, *args, **kwargs)
                finally:
                    if opened:
                        timer.pop()
            out["step"] = timed_on_step
        out["force"] = op("nest_forcing", callbacks.get("force"), lambda child, *_: child)
        for name in ("feedback_prepare", "feedback_commit", "feedback_finalize"):
            out[name] = op("feedback", callbacks.get(name), lambda child, *_: child)
        out["history"] = op("output", callbacks.get("history"), lambda grid, *_: grid)
        out["restart"] = op("checkpoint", callbacks.get("restart"), lambda *_: 0)
        begin = callbacks.get("period_begin")
        commit = callbacks.get("period_commit")

        def timed_begin(*args, **kwargs):
            timer.period_begin()
            if begin is not None:
                return begin(*args, **kwargs)
            return None

        def timed_commit(*args, **kwargs):
            try:
                if commit is not None:
                    return commit(*args, **kwargs)
                return None
            finally:
                timer.period_end()

        out["period_begin"] = timed_begin
        out["period_commit"] = timed_commit
        return out

    def leg_begin(self, sink=None) -> None:
        if sink is not None:
            self.sink = sink
        self.legs += 1
        self._leg_outer = 0
        self.install()

    def leg_end(self) -> None:
        if self._active:                  # a leg that raised mid-step
            self._active = False
            self._marks, self._labels, self._stack = [], [], []
        self.uninstall()
        if self.timed_outer_steps:
            self.emit(final=True)


class _TimedLauncher:
    """A launcher whose every call is timed; attributes pass through."""

    __slots__ = ("_timer", "_stage", "_launcher", "_substeps")

    def __init__(self, timer, stage, launcher, substeps):
        self._timer = timer
        self._stage = stage
        self._launcher = launcher
        self._substeps = substeps

    def __call__(self, *args, **kwargs):
        timer = self._timer
        if not timer._active:
            return self._launcher(*args, **kwargs)
        opened = timer.push(None, self._stage)
        recorded = opened and timer.last_recorded
        try:
            return self._launcher(*args, **kwargs)
        finally:
            if opened:
                timer.pop()
            if self._substeps and recorded:
                timer.count_substeps(1)

    def __getattr__(self, name):
        return getattr(self._launcher, name)


# ---------------------------------------------------------------------------
# One timer per process run
# ---------------------------------------------------------------------------

_RUN: StepTimer | None = None


def from_environment(environ=None) -> StepTimer | None:
    """The run's timer when the switch is on, else ``None`` (and nothing runs)."""
    global _RUN
    every = sampling_interval(environ)
    if not every:
        return None
    if _RUN is None or _RUN.every != every:
        _RUN = StepTimer(every, table_interval(environ))
    return _RUN


def run_receipt() -> dict | None:
    """The receipt block for ``report.json``, or ``None`` when never switched on."""
    if _RUN is None or not _RUN.outer_steps:
        return None
    return _RUN.receipt()


def reset() -> None:
    global _RUN
    if _RUN is not None:
        _RUN.uninstall()
    _RUN = None


__all__ = [
    "SCHEMA", "ENV_ENABLE", "ENV_TABLE", "STAGES", "STAGE_LABELS",
    "MODULE_PATCHES", "DRIVER_METHODS", "SLOT_STAGES", "StepTimer",
    "CardClock", "HostClock", "sampling_interval", "table_interval",
    "from_environment", "run_receipt", "reset",
]

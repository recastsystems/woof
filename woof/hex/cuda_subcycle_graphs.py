"""Reusable RK/acoustic launch graphs with caller-owned state staging.

No arithmetic is replaced. Boundary interpolation remains an eager launch of
the existing kernel so its binary32 clock arguments are refreshed on replay.

A rank of a split mesh replays the same subcycle in pieces: one graph up to each
halo round, the round itself with the rank's own exchanger, the next graph
(:class:`_Segments`).
"""

from __future__ import annotations
from .graph_launches import launched as _graph_launched

from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass, fields, is_dataclass, replace
import enum
import os
import time
import traceback
from types import SimpleNamespace
from typing import Any

import numpy as np

from .cuda_backend import runtime
from .cuda_graph_tables import GraphTables
from .turbo_controls import fast_part_taken


_GRAPH_LAUNCH_SCOPE: ContextVar[bool] = ContextVar("hex_graph_launch_scope", default=False)
_TABLE_STREAM: ContextVar[int | None] = ContextVar("hex_graph_table_stream", default=None)


def table_stream(cp: Any) -> int:
    """The stream a table kept per stream is looked up by: the current one, and during a capture the one the warm pass
    ran on, whose tables are complete by then (it is synchronized first).

    THE BREAKAGE THIS PREVENTS (0.4.15 to 0.7.13): the capture has a stream of its own, so the RRFS acoustic step built
    its mesh tables again inside it. The allocations no longer matched the warm pass's, the capture was refused, and
    every hrrrv5 region ran without the replayed graph and without a word."""

    named = _TABLE_STREAM.get()
    return int(cp.cuda.get_current_stream().ptr) if named is None else named


@contextmanager
def _tables_made_on(stream: int):
    token = _TABLE_STREAM.set(stream)
    try:
        yield
    finally:
        _TABLE_STREAM.reset(token)


@contextmanager
def graph_launch_scope():
    """Keep launch order while omitting event timing during graph setup."""
    token = _GRAPH_LAUNCH_SCOPE.set(True)
    try:
        yield
    finally:
        _GRAPH_LAUNCH_SCOPE.reset(token)


def preparing_graph() -> bool:
    """True from the preparation pass of a subcycle graph to the end of its capture: the passes that must launch what
    the graph will hold."""
    return _GRAPH_LAUNCH_SCOPE.get()


@dataclass(frozen=True, slots=True)
class _UnmeasuredTiming(runtime.KernelTiming):
    measured: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {**super(_UnmeasuredTiming, self).as_dict(), "measured": False}


def launch_timed(kernel, grid, block, args, *, warmup=1, repeats=1, stream=None):
    """Use ordinary timing outside graph setup, and exact launches inside."""
    if not _GRAPH_LAUNCH_SCOPE.get():
        return runtime.launch_timed(kernel, grid, block, args,
                                    warmup=warmup, repeats=repeats, stream=stream)
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be non-negative and repeats must be positive")
    cp = runtime._cupy()
    selected = cp.cuda.get_current_stream() if stream is None else stream
    for _ in range(1 + warmup + repeats):
        kernel(tuple(grid), tuple(block), tuple(args), stream=selected)
    return _UnmeasuredTiming(
        compile_seconds=runtime._KERNEL_COMPILE_SECONDS.get(id(kernel), 0.0),
        first_launch_ms=0.0, first_wall_ms=0.0, mean_launch_ms=0.0,
        min_launch_ms=0.0, max_launch_ms=0.0, repeats=repeats,
    )


def attach_subcycle_graphs(driver: Any) -> "SubcycleGraphs":
    """Attach the host controller to one already-admitted driver."""
    existing = getattr(driver, "subcycle_graphs", None)
    if existing is not None:
        return existing
    graphs = driver.subcycle_graphs = SubcycleGraphs(driver)
    from .turbo_controls import fast_part_expected
    fast_part_expected("the replayed dynamics graph")
    eager = driver._advance_dynamics_subcycle_v841

    def advance(state, **kwargs):
        return graphs.advance(eager, state, **kwargs)

    driver._advance_dynamics_subcycle_v841 = advance
    return graphs


#: Meshes of this many cells and more run the dynamics subcycle eager by
#: default (the 2026-10-14 memory census, items 5 and 11).  A replay
#: reads and writes fixed addresses, so the graph holds a staged copy of every
#: subcycle input (12.0 KB per column at x1.40962) and keeps its private
#: scratch pool for the life of the run (19.4 KB per column), memory the
#: transport and physics between replays cannot use.  At x1.40962 on an RTX
#: 5090 replay bought nothing: 0.248 s per step against 0.245 eager (census
#: runs arwen120-clean2 and arwen120-nographs-clean2), and a bigger mesh is
#: even less launch-bound.  Since F1 (2026-10-15) replay is byte-identical to
#: eager (tools/graph_identity_gate.sh), so this choice moves memory and speed
#: only, never a bit.  Smaller meshes (regional cuts, the gate meshes) keep
#: replay.  ``WOOF_HEX_CUDA_GRAPHS=1`` forces replay on any mesh and ``=0``
#: forces eager.
GRAPH_EAGER_FROM_CELLS = 40_962


def graphs_enabled(cells: int | None = None) -> bool:
    """Whether the forecast attaches subcycle graph replay.

    ``WOOF_HEX_CUDA_GRAPHS``: ``1`` replays, ``0`` runs eager, unset or
    ``auto`` replays below :data:`GRAPH_EAGER_FROM_CELLS` cells (and always
    when the caller does not say how many).
    """
    from woof.hip_backend import supports_graphs
    try:
        capture = supports_graphs()
    except ModuleNotFoundError as error:
        # No CuPy means no HIP runtime either; the policy below is the CUDA one.  THE BREAKAGE THIS
        # PREVENTS (hex 0.4.12 final gate, public CI battery): the AMD fold made this policy query import
        # CuPy, so the CPU battery could no longer read the graph policy at all.
        if error.name != "cupy":
            raise
        capture = True
    if not capture:
        if os.environ.get("WOOF_HEX_CUDA_GRAPHS") == "1":
            raise RuntimeError("CuPy ROCm has no stream capture; use WOOF_HEX_CUDA_GRAPHS=0")
        return False
    value = os.environ.get("WOOF_HEX_CUDA_GRAPHS", "auto")
    if value != "auto":
        return value == "1"
    return cells is None or int(cells) < GRAPH_EAGER_FROM_CELLS


def why_no_graph(cells: int, requested: bool) -> str:
    """Why a run attaches no graph: the setting, the mesh's size, or the time stepping."""
    setting = os.environ.get("WOOF_HEX_CUDA_GRAPHS", "auto")
    if requested:
        return "local time stepping or its shadow chooses each launch on the host"
    if setting != "auto":
        return f"WOOF_HEX_CUDA_GRAPHS={setting}"
    if int(cells) >= GRAPH_EAGER_FROM_CELLS:
        return (f"{int(cells):,} cells: from {GRAPH_EAGER_FROM_CELLS:,} the card is busy without it, and it holds "
                "31 KB of card memory per column (WOOF_HEX_CUDA_GRAPHS=1 takes it)")
    return "this device runtime has no stream capture"


def graph_policy(cells: int) -> dict[str, Any]:
    """The receipt row for the replay choice on a mesh of ``cells``."""
    return {"setting": os.environ.get("WOOF_HEX_CUDA_GRAPHS", "auto"),
            "cells": int(cells), "eager_from_cells": GRAPH_EAGER_FROM_CELLS,
            "replay": graphs_enabled(cells)}


def _error_detail(error: BaseException) -> dict[str, Any]:
    return {
        "type": type(error).__name__, "message": str(error),
        "site": [f"{frame.filename}:{frame.lineno}:{frame.name}"
                 for frame in traceback.extract_tb(error.__traceback__)[-12:]],
        "cleanup_errors": list(getattr(error, "__notes__", ())),
    }


#: Host values a replay never needs at their capture-time value, so they stay
#: out of the graph key: ``time_seconds`` is rebound on the returned state,
#: ``h2d`` is upload bookkeeping, and ``dynamics_substep`` is read only by a
#: physics stage callback, which never replays (``advance``).
_UNKEYED_HOST_FIELDS = frozenset({"time_seconds", "h2d", "dynamics_substep"})

#: Host leaves keyed by value. A capture bakes every host value the eager body
#: reads into kernel arguments, so a value that changes after capture must
#: change the key (F1, 2026-10-15: keying by type alone let the lagged-heating
#: switch stay at its capture-time "off" for the whole run).
_HOST_VALUE_TYPES = (bool, int, float, complex, str, bytes, type(None),
                     np.generic, np.dtype, enum.Enum)


def _layout(value: Any, cp: Any, *, pointers: bool = False) -> Any:
    if isinstance(value, cp.ndarray):
        layout = (tuple(value.shape), str(value.dtype), tuple(value.strides))
        return (*layout, int(value.data.ptr)) if pointers else layout
    if is_dataclass(value):
        return (type(value).__qualname__, tuple(
            (f.name, _layout(getattr(value, f.name), cp, pointers=pointers))
            for f in fields(value)
            if f.name not in _UNKEYED_HOST_FIELDS
        ))
    if isinstance(value, dict):
        return tuple((k, _layout(v, cp, pointers=pointers)) for k, v in value.items()
                     if k not in _UNKEYED_HOST_FIELDS)
    if isinstance(value, SimpleNamespace):
        return (type(value).__qualname__, _layout(vars(value), cp, pointers=pointers))
    if isinstance(value, (tuple, list)):
        return tuple(_layout(v, cp, pointers=pointers) for v in value)
    if pointers or isinstance(value, _HOST_VALUE_TYPES):
        return (type(value).__qualname__, repr(value))
    return type(value).__qualname__



_BDY_3STAGE_KERNEL_CACHE: dict[tuple[int, bool], Any] = {}
_BDY_3STAGE_SRC = r"""
extern "C" __global__ void bdy_state_at_3stage_scatter_f32(
    const int nlev, const int nsup, const int extent,
    const float dt1, const float dt2, const float dt3,
    const long long * __restrict__ idx,
    const float * __restrict__ state,
    const float * __restrict__ tend,
    float * __restrict__ out1,
    float * __restrict__ out2,
    float * __restrict__ out3)
{
    const int total = nlev * nsup;
    const int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= total) return;
    const int k = tid / nsup;
    const int j = tid - k * nsup;
    const long long dst_i = (long long)k * (long long)extent + idx[j];
    const float st = state[tid];
    const float td = tend[tid];
#if HEX_BDY_STRICT
    out1[dst_i] = __fsub_rn(st, __fmul_rn(dt1, td));
    out2[dst_i] = __fsub_rn(st, __fmul_rn(dt2, td));
    out3[dst_i] = __fsub_rn(st, __fmul_rn(dt3, td));
#else
    out1[dst_i] = st - dt1 * td;
    out2[dst_i] = st - dt2 * td;
    out3[dst_i] = st - dt3 * td;
#endif
}
"""
def _get_bdy_3stage_kernel(cp: Any) -> Any:
    from . import numerics as _numerics
    strict = bool(_numerics.is_strict())
    dev = cp.cuda.Device().id
    key = (dev, strict)
    k = _BDY_3STAGE_KERNEL_CACHE.get(key)
    if k is None:
        opts = (
            ("--std=c++17", "-DHEX_BDY_STRICT=1", "--fmad=false", "--ftz=false")
            if strict
            else ("--std=c++17", "-DHEX_BDY_STRICT=0", "--fmad=true", "--ftz=true")
        )
        k = _BDY_3STAGE_KERNEL_CACHE[key] = cp.RawKernel(_BDY_3STAGE_SRC, "bdy_state_at_3stage_scatter_f32", options=opts)
    return k

def _stage(value: Any, cp: Any, previous: Any = None) -> Any:
    if isinstance(value, cp.ndarray):
        target = cp.empty_like(value) if previous is None else previous
        if previous is None or target.data.ptr != value.data.ptr:
            cp.copyto(target, value)
        return target
    if is_dataclass(value):
        return replace(value, **{
            f.name: _stage(getattr(value, f.name), cp,
                           None if previous is None else getattr(previous, f.name))
            for f in fields(value)
        })
    if isinstance(value, dict):
        return {k: _stage(v, cp, None if previous is None else previous[k])
                for k, v in value.items()}
    if isinstance(value, SimpleNamespace):
        return type(value)(**_stage(vars(value), cp,
                           None if previous is None else vars(previous)))
    return value


class WithheldTendencyRead(RuntimeError):
    """The subcycle read a tendency-carrier field the graph does not stage."""


#: Carrier fields that are device arrays but are not staged: the held physics'
#: scalar block, which the v8.4.1 subcycle never reads (the scalar transport
#: after the subcycle reads the caller's own carrier). Staging it would copy
#: nScalars planes per subcycle, about 7 GB at 15 km. A driver whose subcycle
#: does read it (the RRFS driver's coupled source) runs eager, by name.
_WITHHELD_TENDENCY_ARRAYS = frozenset({"scalars"})


class _SubcycleTendencies(SimpleNamespace):
    """The physics-tendency carrier as the graph stages it.

    Every device array of the caller's carrier is staged and every field that
    is None stays None, so no field can fall out of the replayed subcycle. A
    field that appears after capture (F1: SG2's ``diabatic_theta``, None on
    step 1 and an array from step 2) changes the graph key, so the graph is
    captured again with it. The fields NOT staged -- the scalar block and every
    host value (clock, provenance, transfer counters), which a replay would
    freeze at capture -- raise on read instead of reading as absent:
    ``getattr(carrier, name, None)`` swallows only AttributeError, which is
    exactly how F1 stayed silent. The raise disables replay for that key and
    the subcycle runs eager, with the field named in the fallback receipt.
    """

    def __getattr__(self, name: str) -> Any:  # only names that are not staged
        if not name.startswith("__") and name in self.__dict__.get("_withheld", ()):
            raise WithheldTendencyRead(
                f"the dynamics subcycle read physics_tendencies.{name}, which "
                "CUDA graph replay does not stage"
            )
        raise AttributeError(name)


def _subcycle_tendencies(tendencies: Any, cp: Any) -> _SubcycleTendencies:
    if is_dataclass(tendencies):
        items = [(f.name, getattr(tendencies, f.name)) for f in fields(tendencies)]
    else:
        items = list(vars(tendencies).items())
    staged: dict[str, Any] = {}
    withheld: list[str] = []
    for name, value in items:
        if value is None or (isinstance(value, cp.ndarray)
                             and name not in _WITHHELD_TENDENCY_ARRAYS):
            staged[name] = value
        else:
            withheld.append(name)
    return _SubcycleTendencies(**staged, _withheld=tuple(sorted(withheld)))


class _Allocations:
    """Record pooled scratch addresses and reuse them during capture.

    Only addresses are recorded during the warm pass, so temporary arrays
    release their blocks for normal pool reuse. The private pool retains all
    those blocks for the graph's lifetime. Capture borrows the recorded
    addresses in the same allocation order without allocating CUDA memory.

    A borrowed address owns the memory it lies in: the state a replay returns is held by the driver, the late health
    check and the next step after its graph is gone. THE BREAKAGE THIS PREVENTS (0.7.0 to 0.7.13): a graph captured
    again gave its scratch back while the state of the step before still lay in it, and the check of that step read
    memory of another owner, or stopped the run with cudaErrorIllegalAddress.
    """

    def __init__(self, cp: Any) -> None:
        self.cp = cp
        self.allocator = cp.cuda.get_allocator()
        self.chunks: list[tuple[int, int, Any]] = []   # start, end, memory: what the pool asked of the caller's allocator
        allocator, chunks = self.allocator, self.chunks

        def chunk(size: int) -> Any:   # holds no reference to this object: a dropped graph frees its scratch at once
            memory = allocator(size)
            chunks.append((int(memory.ptr), int(memory.ptr) + int(size), memory.mem))
            return memory

        self.pool = cp.cuda.MemoryPool(chunk)
        self.device_id = cp.cuda.Device().id
        self.blocks: list[tuple[int, int]] = []
        self.replaying = False
        self.index = 0

    def _owner(self, pointer: int) -> Any:
        return next((memory for start, end, memory in self.chunks if start <= pointer < end), self.pool)

    def release(self) -> None:
        """Give the scratch back, but for the memory an array handed out still lies in: that goes with the array."""
        self.blocks.clear()
        self.chunks.clear()
        self.pool.free_all_blocks()

    def __call__(self, size: int) -> Any:
        if not self.replaying:
            block = self.pool.malloc(size)
            self.blocks.append((size, int(block.ptr)))
            return block
        if self.index >= len(self.blocks) or self.blocks[self.index][0] != size:
            raise RuntimeError("subcycle scratch allocation sequence changed")
        pointer = self.blocks[self.index][1]
        self.index += 1
        return self.cp.cuda.MemoryPointer(self.cp.cuda.UnownedMemory(
            pointer, size, self._owner(pointer), device_id=self.device_id,
        ), 0)


class _Driving:
    def __init__(self, base: Any, tendencies: dict[str, Any]) -> None:
        self.base = base
        self.tendencies = tendencies

    def tendency(self, name: str) -> Any:
        return self.tendencies[name]

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base, name)


def rank_exchanger(exchanger: Any) -> Any:
    """The rank's own halo exchanger: ``exchanger``, or the one a round recorder stands in for."""

    return exchanger._exchanger if type(exchanger) is _RoundRecorder else exchanger


class _Segments:
    """One subcycle of a rank as it is replayed: graphs and halo rounds, in the order the eager body makes them.

    A capture holds launches only, and a round's packets, flags and peers belong to the exchanger, so each round
    stays a call of it. The rounds read and write the captured arrays, whose addresses do not change.
    """

    def __init__(self, driver: Any, steps: list[tuple]) -> None:
        self.driver, self.steps = driver, steps
        self.graphs = sum((step[0] is None) + (step[0] is not None and step[3] is not None) for step in steps)
        self.rounds = sum(step[0] is not None for step in steps)

    def launch(self, stream: Any = None) -> None:
        exchanger = self.driver.halo_exchanger_v841
        for name, args, kwargs, graph in self.steps:
            def replay(_graph=graph):
                _graph.launch(stream=stream)
                _graph_launched("rank_segment")

            if name is None:
                replay()
            elif graph is None:
                getattr(exchanger, name)(*args, **kwargs)
            else:
                getattr(exchanger, name)(*args, **kwargs, interior_work=replay)


class _RoundRecorder:
    """A rank's exchanger while its subcycle is prepared and captured: every round is noted and none is made.

    The peers see a round only when the subcycle is replayed or runs eager, so what this rank does about its own
    graph (a capture, a capture that failed, a card that is full) never changes the rounds the others wait for. The
    words these passes compute behind a halo nobody filled are thrown away.
    """

    def __init__(self, exchanger: Any, stream: Any = None) -> None:
        self._exchanger, self._stream = exchanger, stream
        self._steps: list[tuple] = []

    def __getattr__(self, name: str) -> Any:   # tables, link, masks, declared parts: the rank's own
        return getattr(self._exchanger, name)

    def begin(self) -> None:
        if self._stream is not None:
            self._stream.begin_capture()

    def end(self) -> Any:
        return None if self._stream is None else self._stream.end_capture()

    def _round(self, name: str, args: tuple, kwargs: dict, interior_work: Any) -> None:
        if self._stream is None:
            if interior_work is not None:
                interior_work()
            return
        self._steps.append((None, (), {}, self.end()))
        graph = None
        if interior_work is not None:
            self.begin()
            interior_work()
            graph = self.end()
        # The body may bind other arrays to the same state object after the round: keep what this round was given.
        held = tuple(value if hasattr(value, "shape") else copy(value) for value in args)
        self._steps.append((name, held, kwargs, graph))
        self.begin()

    def round_acoustic(self, *args: Any, interior_work: Any = None, **kwargs: Any) -> None:
        self._round("round_acoustic", args, kwargs, interior_work)

    def round_stage_entry(self, *args: Any, interior_work: Any = None, **kwargs: Any) -> None:
        self._round("round_stage_entry", args, kwargs, interior_work)

    def finish_open_round(self) -> None:
        self._round("finish_open_round", (), {}, None)

    def _unheld(self, name: str) -> None:
        raise RuntimeError(f"the dynamics subcycle issued {name}, which its replay does not hold")

    def round_transport(self, *args: Any, **kwargs: Any) -> None:
        self._unheld("round_transport")

    def round_fct_scale(self, *args: Any, **kwargs: Any) -> None:
        self._unheld("round_fct_scale")

    def segments(self, driver: Any, last: Any) -> _Segments:
        return _Segments(driver, [*self._steps, (None, (), {}, last)])


def _replays_its_rounds(exchanger: Any) -> bool:
    """The partition exchangers; a local-time-step class exchanger ties its rounds to its peers' sub-steps."""
    from .partition_executor_v841 import HaloExchanger
    from .partition_samehost_v841 import SameHostHaloExchanger

    return (type(exchanger) in (SameHostHaloExchanger, HaloExchanger)
            and not getattr(exchanger, "trim_round_b", False))


class SubcycleGraphs:
    """One reusable graph per driver, with eager fallback on layout changes."""

    def __init__(self, driver: Any) -> None:
        # Recovery imports its timing helper by value. This driver wrapper
        # delegates unchanged outside the context-local graph setup scope,
        # including calls from other threads and other drivers.
        from .cuda_backend import recovery
        recovery.launch_timed = launch_timed
        self.driver = driver
        self.cp = driver.cp
        self.graph = None
        self.key = None
        self.inputs = None
        self.result = None
        self.allocations = None
        self.tables = None
        self.last_launch = None
        self.require_replay = os.environ.get("WOOF_HEX_CUDA_GRAPHS_REQUIRE_REPLAY", "0") == "1"
        self.boundaries: dict[tuple[str, int], Any] = {}
        self.tendencies: dict[str, Any] = {}
        self._tend_src_keys: dict[str, tuple[int, int]] = {}
        self._const_stage_ptrs: dict[str, tuple[Any, ...]] = {}
        self.pool: dict[int, Any] = {}
        self.counter_delta: tuple[int, ...] = (0, 0, 0)
        self.disabled_key = None
        self.disabled_error = None
        self.subcycle = 0
        self.schedule = None
        self.fallbacks: list[dict[str, Any]] = []
        self.stats: dict[str, Any] = {
            "captured_subcycles": 0, "replayed_subcycles": 0,
            "eager_subcycles": 0, "fallback_reasons": {},
            "prepare_seconds": 0.0, "capture_seconds": 0.0,
        }

    def receipt(self) -> dict[str, Any]:
        return {**self.stats, "fallback_reasons": dict(self.stats["fallback_reasons"]),
                "fallbacks": [dict(row) for row in self.fallbacks],
                "retained_scratch_bytes": int(self.allocations.pool.total_bytes())
                if self.allocations is not None else 0,
                "descriptor_tables": None if self.tables is None else self.tables.receipt()}

    def _fallback(self, state: Any, reason: str, error: Any = None) -> None:
        regional = self.driver.regional_v841
        detail = self.disabled_error if error is None else _error_detail(error)
        if detail is None:
            detail = {"type": "CaptureNotAttempted", "message": reason, "site": []}
        row = {
            "subcycle": self.subcycle,
            "dynamics_subcycle": getattr(getattr(regional, "_offsets", None),
                                          "dynamics_substep", None),
            "model_time_seconds": float(state.time_seconds),
            "acoustic_subcycles": [{"rk_stage": stage.stage,
                                    "small_steps": list(range(1, stage.acoustic_steps + 1))}
                                   for stage in self.schedule.stages] if self.schedule is not None else [],
            "reason": reason, "capture_error": detail,
            "breakage_prevented": {
                "host_halo_exchange": "rate classes (a moving region, local time steps) exchange among themselves inside a step; the replay holds a rank's exchanges only",
                "garbage_audit_readback": "capture cannot perform host garbage audit readback",
                "external_capture": "nested stream capture is unsupported",
                "staging_memory_exhausted": "fixed graph inputs exceed available device memory",
                "scratch_memory_exhausted": "retained graph scratch exceeds available device memory",
                "prepare_memory_exhausted": "graph preparation exceeds available device memory",
                "physics_stage_callback": "a stage callback's host code runs only at capture, "
                                          "so replay would reuse its capture-time tendencies",
                "tendency_field_withheld": "the subcycle reads a tendency field the graph does "
                                           "not stage; replay would run without it (F1)",
            }.get(reason, "an incomplete capture cannot execute the admitted subcycle"),
        }
        self.fallbacks.append(row)
        counts = self.stats["fallback_reasons"]
        counts[reason] = counts.get(reason, 0) + 1
        from .turbo_controls import fast_part_not_taken
        fast_part_not_taken("the replayed dynamics graph", f"{reason}: {row['breakage_prevented']}")
        from . import time_ledger
        time_ledger.emit("forecast.graph_fallback", attrs=row)
        if self.require_replay:
            raise RuntimeError(f"CUDA graph replay required; eager fallback: {reason}; {detail}")
        self.stats["eager_subcycles"] += 1

    def _stage_tendencies(self, tendencies: Any) -> None:
        if self.inputs is not None:
            self.inputs["physics_tendencies"] = _stage(tendencies, self.cp, self.inputs.get("physics_tendencies"))

    def _eager(self, eager: Any, state: Any, kwargs: Any, reason: str, error: Any = None) -> Any:
        self._fallback(state, reason, error)
        return eager(state, **kwargs)

    def _counters(self) -> tuple[int, ...]:
        regional = self.driver.regional_v841
        lts = getattr(self.driver, "local_timestep", None)
        return (self.driver.mixing_calls_v841,
                0 if regional is None else regional.discipline.scrubs,
                0 if regional is None else getattr(regional.discipline, "fused_launches", 0),
                # --local-timestep (woof.hex.cuda_driver_lts): its receipt counts the class launches a
                # subcycle makes, so a replay adds the captured subcycle's counts like the others
                # (fork jacobbieker/woof PR 473).
                *(() if lts is None else tuple(lts.launch_counts[name] for name in sorted(lts.launch_counts))))

    def _set_counters(self, value: tuple[int, ...]) -> None:
        self.driver.mixing_calls_v841 = value[0]
        if self.driver.regional_v841 is not None:
            self.driver.regional_v841.discipline.scrubs = value[1]
            if hasattr(self.driver.regional_v841.discipline, "fused_launches"):
                self.driver.regional_v841.discipline.fused_launches = value[2]
        lts = getattr(self.driver, "local_timestep", None)
        if lts is not None:
            for name, count in zip(sorted(lts.launch_counts), value[3:]):
                lts.launch_counts[name] = count

    def _tracker_state(self) -> Any:
        """The LTS stage tracker's position (woof.hex.cuda_driver_lts._StageTracker), or None."""
        lts = getattr(self.driver, "local_timestep", None)
        return None if lts is None else (lts.tracker.stage_index, lts.tracker.observed)

    def _restore_tracker(self, value: Any) -> None:
        # A pass that stops mid-stage (scratch OOM, a failed capture) leaves the tracker mid-stage;
        # the next eager subcycle restarts at RK1 and would be refused as a mis-scheduled stage.
        if value is not None:
            lts = self.driver.local_timestep
            lts.tracker.stage_index, lts.tracker.observed = value

    def _refresh_boundaries(self) -> None:
        regional = self.driver.regional_v841
        if regional is None:
            return
        from .turbo_controls import fwd_speed_enabled as _fwd_rb
        _fast_rb = _fwd_rb() and os.environ.get("WOOF_HEX_GRAPH_ZEROCOPY", "1") != "0"
        if not hasattr(self, "_tend_src_keys"):
            self._tend_src_keys = {}
        _drv = regional.driving
        _tend_map = getattr(_drv, "_tend", None)
        _expand_fn = getattr(_drv, "_expand", None)
        for name in ("rho_zz", "rtheta_m", "ru"):
            if _fast_rb and isinstance(_tend_map, dict) and name in _tend_map and _expand_fn is not None:
                # Always expand in-place into cached destination so in-place tendency updates are never missed.
                self.tendencies[name] = _expand_fn(name, _tend_map[name], out=self.tendencies.get(name))
            else:
                self.tendencies[name] = _stage(_drv.tendency(name), self.cp,
                                               self.tendencies.get(name))
        _state_map = getattr(_drv, "_state", None)
        _sup_map = getattr(_drv, "_support", None)
        _sup_idx_fn = getattr(_drv, "_support_index", None)
        if (_fast_rb and isinstance(_state_map, dict) and isinstance(_tend_map, dict)
                and _sup_map is not None and _sup_idx_fn is not None):
            _dt1 = _drv.remaining_seconds(regional.clock, regional._stage_offset(1))
            _dt2 = _drv.remaining_seconds(regional.clock, regional._stage_offset(2))
            _dt3 = _drv.remaining_seconds(regional.clock, regional._stage_offset(3))
            _kern = _get_bdy_3stage_kernel(self.cp)
            for name in ("rho_zz", "rtheta_m", "ru", "u"):
                _st = _state_map[name]
                _td = _tend_map[name]
                if not (_st.dtype == self.cp.float32 and _td.dtype == self.cp.float32
                        and _st.flags.c_contiguous and _td.flags.c_contiguous
                        and _st.shape == _td.shape):
                    for _stg in (1, 2, 3):
                        _k = (name, _stg)
                        self.boundaries[_k] = _drv.state_at(
                            name, regional.clock, regional._stage_offset(_stg),
                            out=self.boundaries.get(_k),
                        )
                    continue
                _idx = _sup_idx_fn(name)
                if _idx.dtype != self.cp.int64 or not _idx.flags.c_contiguous:
                    _idx = self.cp.ascontiguousarray(_idx, dtype=self.cp.int64)
                _nlev, _nsup = int(_st.shape[0]), int(_st.shape[1])
                if tuple(_idx.shape) != (_nsup,):
                    for _stg in (1, 2, 3):
                        _k = (name, _stg)
                        self.boundaries[_k] = _drv.state_at(
                            name, regional.clock, regional._stage_offset(_stg),
                            out=self.boundaries.get(_k),
                        )
                    continue
                _ext = int(_drv.nedges if name in ("ru", "u") else _drv.ncells)
                for _stg in (1, 2, 3):
                    _k = (name, _stg)
                    _o = self.boundaries.get(_k)
                    if (
                        _o is None
                        or tuple(_o.shape) != (_nlev, _ext)
                        or _o.dtype != _st.dtype
                        or not _o.flags.c_contiguous
                    ):
                        self.boundaries[_k] = self.cp.zeros((_nlev, _ext), dtype=_st.dtype)
                _tot = _nlev * _nsup
                _kern(((_tot + 255) // 256,), (256,), (
                    np.int32(_nlev), np.int32(_nsup), np.int32(_ext),
                    np.float32(_dt1), np.float32(_dt2), np.float32(_dt3),
                    _idx, _st, _td,
                    self.boundaries[(name, 1)], self.boundaries[(name, 2)], self.boundaries[(name, 3)],
                ))
        else:
            for stage in (1, 2, 3):
                for name in ("rho_zz", "rtheta_m", "ru", "u"):
                    key = (name, stage)
                    self.boundaries[key] = regional.driving.state_at(
                        name, regional.clock, regional._stage_offset(stage),
                        out=self.boundaries.get(key),
                    )

    @contextmanager
    def _round_scope(self, recorder: Any):
        """The subcycle body with ``recorder`` in the place of the rank's exchanger; one card has neither."""
        if recorder is None:
            yield
            return
        exchanger, self.driver.halo_exchanger_v841 = self.driver.halo_exchanger_v841, recorder
        try:
            yield
        finally:
            self.driver.halo_exchanger_v841 = exchanger

    @contextmanager
    def _boundary_scope(self):
        regional = self.driver.regional_v841
        if regional is None:
            yield
            return
        base = regional.driving
        old_hook = regional.driving_values
        regional.driving = _Driving(base, self.tendencies)
        regional.driving_values = lambda name, stage: self.boundaries[(name, stage)]
        try:
            yield
        finally:
            regional.driving = base
            regional.driving_values = old_hook

    def advance(self, eager: Any, state: Any, **kwargs: Any) -> Any:
        self.subcycle += 1
        self.schedule = kwargs.get("schedule")
        driver = self.driver
        cp = self.cp
        regional = driver.regional_v841
        if self.last_launch is not None:
            cp.cuda.get_current_stream().wait_event(self.last_launch)
        exchanger = driver.halo_exchanger_v841
        if exchanger is not None and not _replays_its_rounds(exchanger):
            return self._eager(eager, state, kwargs, "host_halo_exchange")
        if regional is not None and (
            regional.discipline.measure or regional.discipline.audit is not None
        ):
            return self._eager(eager, state, kwargs, "garbage_audit_readback")
        if cp.cuda.get_current_stream().is_capturing():
            return self._eager(eager, state, kwargs, "external_capture")
        if kwargs.get("physics_stage_callback") is not None:
            return self._eager(eager, state, kwargs, "physics_stage_callback")
        from .turbo_controls import fwd_speed_enabled as _fwd_speed_graphs
        _fwd_graphs = _fwd_speed_graphs()
        if _fwd_graphs and kwargs.get("acoustic_output_callback") is not None:
            return self._eager(eager, state, kwargs, "acoustic_output_callback")
        # F1 (2026-10-15): the graph sees the whole tendency carrier. An
        # allowlist of rho/rho_u/rho_theta dropped SG2's diabatic_theta, so
        # from step 2 every replay ran without MPAS's lagged microphysics
        # heating while eager added it (_SubcycleTendencies).
        staged_kwargs = dict(kwargs)
        if exchanger is not None:
            # What only a trimmed Round B or its overlapped flux sums read (_replays_its_rounds admits no trimming):
            # the sums are the caller's when they are not taken here, and a word that changes with the substep would
            # capture the subcycle again every time.  The plain driver (strict numerics) has none of the three.
            for name, value in (("split_flux_accum", None), ("is_final_subcycle", False), ("keep_final_theta_m", True)):
                if name in staged_kwargs:
                    staged_kwargs[name] = value
        tendencies = kwargs.get("physics_tendencies")
        if tendencies is not None:
            staged_kwargs["physics_tendencies"] = _subcycle_tendencies(tendencies, cp)
        dynamic = {"state": state, **staged_kwargs}
        atmosphere = driver.atmosphere
        from .turbo_controls import fast_dycore_enabled as _fast_dyc_g
        key = (
            os.environ.get("WOOF_HEX_ACOUSTIC_FUSION", "0"),
            _fast_dyc_g(),
            _layout(dynamic, cp), repr(kwargs["schedule"]), repr(driver.config),
            float(kwargs["outer_dt"]).hex(),
            tuple(_layout(getattr(atmosphere, name), cp, pointers=True)
                  for name in ("mesh", "vertical", "reference", "terrain")),
            _layout(driver.v841_context, cp, pointers=True),
            _layout(getattr(driver, "coefficients", None), cp, pointers=True),
            _layout(getattr(getattr(driver, "horizontal", None), "_deformation_v841", None),
                    cp, pointers=True),
            repr(getattr(driver, "mixing_config_v841", None)),
            id(regional), id(driver.cache.post_launch), id(exchanger),
            None if regional is None else (
                _layout(regional.masks, cp, pointers=True),
                _layout(regional.mesh_scaling_cell, cp, pointers=True),
                _layout(regional.mesh_scaling_edge, cp, pointers=True),
                _layout(regional.edge_sign_on_vertex, cp, pointers=True),
                _layout(regional.cells_on_edge_sentinel, cp, pointers=True),
                _layout(regional.spec_zone_mask_cell, cp, pointers=True),
                regional.discipline.enabled,
                tuple(sorted(regional.discipline._immutable)),
                repr(regional.outer_dt), repr(regional.config_relax_zone_divdamp_coef),
            ),
        )
        _deferred_free_alloc = None
        if key != self.key:
            if self.graph is not None:
                self.last_launch.synchronize()
            _deferred_free_alloc = self.allocations
            self.graph = self.result = self.inputs = self.allocations = None
            self.tables = None
            self.boundaries.clear()
            self.tendencies.clear()
            if hasattr(self, '_tend_src_keys'): self._tend_src_keys.clear()
            if hasattr(self, '_const_stage_ptrs'): self._const_stage_ptrs.clear()
            self.pool.clear()
            self.key = key
            self.disabled_key = self.disabled_error = None
        if key == self.disabled_key:
            if _deferred_free_alloc is not None:
                _deferred_free_alloc.release()
            return self._eager(eager, state, kwargs, "capture_unavailable")
        try:
            if not hasattr(self, "_const_stage_ptrs"):
                self._const_stage_ptrs = {}
            _zc = _fwd_graphs and os.environ.get("WOOF_HEX_GRAPH_ZEROCOPY", "1") != "0"
            if _zc and self.inputs is not None and self.graph is not None:
                _sub = int(kwargs.get("dynamics_substep", 1) or 1)
                _no_cb = kwargs.get("physics_stage_callback") is None
                _skip_keys = set()
                if _no_cb and _sub > 1:
                    for _ck in ("physics_tendencies", "moist_coefficients"):
                        _obj = dynamic.get(_ck)
                        if _obj is not None and _ck in self.inputs:
                            _ptrs = _layout(_obj, cp, pointers=True)
                            if self._const_stage_ptrs.get(_ck) == _ptrs:
                                _skip_keys.add(_ck)
                elif _no_cb and _sub == 1:
                    for _ck in ("physics_tendencies", "moist_coefficients"):
                        _obj = dynamic.get(_ck)
                        if _obj is not None:
                            self._const_stage_ptrs[_ck] = _layout(_obj, cp, pointers=True)
                _dyn_view = dynamic
                if _no_cb and kwargs.get("moist_coefficients") is not None:
                    # Subcycle never reads state.scalars when moist_coefficients are precomputed;
                    # bind self.inputs["state"].scalars to avoid a 182 MB/subcycle D2D copy!
                    _dyn_view = dict(dynamic)
                    _dyn_view["state"] = replace(state, scalars=self.inputs["state"].scalars)
                _opened = getattr(exchanger, "open_round", None)
                for _dk, _dv in _dyn_view.items():
                    if _dk in _skip_keys:
                        continue
                    if _opened and _dk == "physics_tendencies" and _dv is not None:
                        # Their round is not in yet: they are staged behind its fence, which the replay places.
                        _opened.append(lambda _late=_dv: self._stage_tendencies(_late))
                        self._const_stage_ptrs[_dk] = _layout(_dv, cp, pointers=True)
                        continue
                    self.inputs[_dk] = _stage(_dv, cp, self.inputs.get(_dk))
                    if _no_cb and _dk in ("physics_tendencies", "moist_coefficients"):
                        if _dv is None:
                            self._const_stage_ptrs.pop(_dk, None)
                        else:
                            self._const_stage_ptrs[_dk] = _layout(_dv, cp, pointers=True)
            else:
                if getattr(exchanger, "open_round", None):
                    exchanger.finish_open_round()
                self.inputs = _stage(dynamic, cp, self.inputs)
                if _zc and kwargs.get("physics_stage_callback") is None and int(kwargs.get("dynamics_substep", 1) or 1) == 1:
                    for _ck in ("physics_tendencies", "moist_coefficients"):
                        _obj = dynamic.get(_ck)
                        if _obj is not None:
                            self._const_stage_ptrs[_ck] = _layout(_obj, cp, pointers=True)
            if _fwd_graphs and regional is not None:
                regional.bind_state_rho(self.inputs["state"].rho)
            self._refresh_boundaries()
        except cp.cuda.memory.OutOfMemoryError as error:
            cp.cuda.get_current_stream().synchronize()
            self.disabled_key = key
            self.graph = self.result = self.allocations = self.inputs = None
            self.tables = None
            self.boundaries.clear()
            self.tendencies.clear()
            if hasattr(self, '_tend_src_keys'): self._tend_src_keys.clear()
            if hasattr(self, '_const_stage_ptrs'): self._const_stage_ptrs.clear()
            self.pool.clear()
            self.disabled_error = _error_detail(error)
            return self._eager(eager, state, kwargs, "staging_memory_exhausted", error)
        # All work stays on the caller stream except the initial capture.
        # Capture is recorded after staging is complete and replay then joins
        # the same stream, so the eager flux reduction cannot race the graph.
        if self.graph is None and _fast_dyc_g():
            from .cuda_dycore_fast_v841 import warm_fast_dycore_caches
            warm_fast_dycore_caches(driver)
        if self.graph is None:
            # Initialize lazy device constants and compile kernels outside the
            # recorded allocator. This preparation never commits a subcycle.
            # Restore caller inputs and counters before recording its launches.
            mark = time.perf_counter()
            before = self._counters()
            before_pool = {} if regional is None else dict(regional.discipline._unit_pool)
            preparation_error = None
            tracker_before = self._tracker_state()
            unmade = None if exchanger is None else _RoundRecorder(exchanger)
            try:
                with graph_launch_scope(), self._round_scope(unmade), self._boundary_scope():
                    prepared = eager(self.inputs["state"], **{
                        k: v for k, v in self.inputs.items() if k != "state"
                    })
                cp.cuda.get_current_stream().synchronize()
                del prepared
            except (cp.cuda.memory.OutOfMemoryError, WithheldTendencyRead) as error:
                preparation_error = error
            finally:
                self._set_counters(before)
                if regional is not None:
                    regional.discipline._unit_pool.clear()
                    regional.discipline._unit_pool.update(before_pool)
                self.stats["prepare_seconds"] += time.perf_counter() - mark
            if preparation_error is not None:
                cp.cuda.get_current_stream().synchronize()
                self._restore_tracker(tracker_before)
                self.disabled_key = key
                self.disabled_error = _error_detail(preparation_error)
                self.inputs = None
                self.boundaries.clear()
                self.tendencies.clear()
                reason = ("tendency_field_withheld"
                          if isinstance(preparation_error, WithheldTendencyRead)
                          else "prepare_memory_exhausted")
                return self._eager(eager, state, kwargs, reason, preparation_error)
            self.inputs = _stage(dynamic, cp, self.inputs)
            if _fwd_graphs and regional is not None:
                regional.bind_state_rho(self.inputs["state"].rho)
            if _deferred_free_alloc is not None:
                cp.cuda.get_current_stream().synchronize()
                _deferred_free_alloc.release()
                _deferred_free_alloc = None
            mark = time.perf_counter()
            allocations = _Allocations(cp)
            table_owners = [] if regional is None else [
                getattr(regional, "solve_region", None),
                getattr(regional.discipline, "fused", None),
            ]
            tables = GraphTables(cp, table_owners, allocations.allocator)
            before = self._counters()
            before_pool = {} if regional is None else dict(regional.discipline._unit_pool)
            warm_memory_failure = False
            tracker_before = self._tracker_state()
            try:
                with (cp.cuda.using_allocator(allocations), tables.scope(), graph_launch_scope(),
                      self._round_scope(unmade), self._boundary_scope()):
                    warm = eager(self.inputs["state"], **{
                        k: v for k, v in self.inputs.items() if k != "state"
                    })
            except cp.cuda.memory.OutOfMemoryError as error:
                warm_memory_failure = True
                self.disabled_error = _error_detail(error)
            if warm_memory_failure:
                cp.cuda.get_current_stream().synchronize()
                self._set_counters(before)
                self._restore_tracker(tracker_before)
                if regional is not None:
                    regional.discipline._unit_pool.clear()
                    regional.discipline._unit_pool.update(before_pool)
                self.inputs = None
                allocations.release()
                self.disabled_key = key
                self.stats["capture_seconds"] += time.perf_counter() - mark
                return self._eager(eager, state, kwargs, "scratch_memory_exhausted")
            after = self._counters()
            tracker_after = self._tracker_state()
            self.counter_delta = tuple(a - b for a, b in zip(after, before))
            if regional is not None:
                self.pool = dict(regional.discipline._unit_pool)
            cp.cuda.get_current_stream().synchronize()
            stream = cp.cuda.Stream(non_blocking=True)
            recorder = None if exchanger is None else _RoundRecorder(exchanger, stream)
            producer = int(cp.cuda.get_current_stream().ptr)
            allocations.replaying = True
            tables.capturing = True
            if regional is not None:
                # A pooled address can be ordinary scratch early in the
                # subcycle and a recovered density later. Replay the same
                # registration order during capture, rather than classifying
                # that address by the warm pass's final density bindings.
                regional.discipline._unit_pool.clear()
                regional.discipline._unit_pool.update(before_pool)
            try:
                with (stream, _tables_made_on(producer), cp.cuda.using_allocator(allocations), tables.scope(),
                      graph_launch_scope(), self._round_scope(recorder), self._boundary_scope()):
                    stream.begin_capture()
                    try:
                        captured = eager(self.inputs["state"], **{
                            k: v for k, v in self.inputs.items() if k != "state"
                        })
                    except BaseException as error:
                        # end_capture may report only capture invalidation.
                        # Preserve the body error and its concrete call site.
                        try:
                            stream.end_capture()
                        except BaseException as cleanup:
                            error.add_note(f"end_capture: {type(cleanup).__name__}: {cleanup}")
                        raise
                    else:
                        graph = stream.end_capture()
                        if recorder is not None:
                            graph = recorder.segments(driver, graph)
                if allocations.index != len(allocations.blocks):
                    raise RuntimeError("subcycle scratch allocation count changed")
            except (RuntimeError, cp.cuda.runtime.CUDARuntimeError) as error:
                if recorder is not None:
                    # The warm pass made no round, so its subcycle is not this rank's: the eager one is, rounds and all.
                    self._set_counters(before)
                    self._restore_tracker(tracker_before)
                    if regional is not None:
                        regional.discipline._unit_pool.clear()
                        regional.discipline._unit_pool.update(before_pool)
                    self.pool.clear()
                    self.disabled_key = key
                    self.disabled_error = _error_detail(error)
                    self.inputs = None
                    del warm
                    self.stats["capture_seconds"] += time.perf_counter() - mark
                    return self._eager(eager, state, kwargs, f"capture_failed:{type(error).__name__}:{error}", error)
                self._set_counters(after)
                self._restore_tracker(tracker_after)  # the warm pass's subcycle is the one published
                if regional is not None:
                    regional.discipline._unit_pool.clear()
                    regional.discipline._unit_pool.update(self.pool)
                self.pool.clear()
                self.disabled_key = key
                reason = f"capture_failed:{type(error).__name__}:{error}"
                self.disabled_error = _error_detail(error)
                self.stats["capture_seconds"] += time.perf_counter() - mark
                self._fallback(state, reason, error)
                # The warm pass already computed the staged subcycle exactly
                # once. Publish it instead of running an extra eager advance.
                cp.copyto(kwargs["validation_flag"], self.inputs["validation_flag"])
                self.inputs = None
                return warm
            self.graph, self.result, self.allocations = graph, captured, allocations
            self.tables = tables
            self.stats["capture_seconds"] += time.perf_counter() - mark
            self._set_counters(before)
            self.stats["captured_subcycles"] += 1
            if recorder is not None:
                del warm
                # Columns behind the unmade rounds may have set it in the warm pass.
                cp.copyto(self.inputs["validation_flag"], kwargs["validation_flag"])
                self.stats["rank_segments"] = {"graphs": graph.graphs, "halo_rounds": graph.rounds}
        before = self._counters()
        if regional is not None:
            regional.discipline._unit_pool.update(self.pool)
        self.graph.launch(stream=cp.cuda.get_current_stream())
        _graph_launched("subcycle")
        cp.copyto(kwargs["validation_flag"], self.inputs["validation_flag"])
        if self.last_launch is None:
            self.last_launch = cp.cuda.Event(disable_timing=True)
        self.last_launch.record(cp.cuda.get_current_stream())
        self._set_counters(tuple(a + b for a, b in zip(before, self.counter_delta)))
        self.stats["replayed_subcycles"] += 1
        fast_part_taken("the replayed dynamics graph")
        # Transport rebinds scalars and the outer step advances time_seconds.
        # Fresh host containers keep those edits out of the retained graph.
        return replace(self.result, state=replace(
            self.result.state, time_seconds=state.time_seconds,
            scalars=state.scalars if (_fwd_graphs and os.environ.get("WOOF_HEX_GRAPH_ZEROCOPY", "1") != "0") else self.inputs["state"].scalars,
        ))

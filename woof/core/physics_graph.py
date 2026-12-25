"""Whole physics calls replayed as CUDA graphs (experimental fast switches, 3.0.12).

A scheme's adapter call issues a hundred or more launches a step (the aerosol-aware Thompson
scheme about a hundred and sixty), each with its Python argument packing.  :class:`StepGraph`
records the call once and replays it (users: the aerosol-aware Thompson call under
WOOF_THOMPSON_F32; the WSM6 call under WOOF_REGIONAL_FAST_LIBM keeps a graph of its own):

* the first eligible call runs eagerly on the graph's own stream and inside the graph's own
  memory pool, so every temporary the call makes has a cached block there;
* the next call is captured (the capture runs nothing) and the graph is launched;
* every later call with the same key replays the graph.

Memory: everything the call allocates while it is captured comes from the graph's private
pool, which nothing else allocates from, so a replay writes only memory the graph owns.  A
call that makes CuPy array temporaries cannot be captured (the capture would have to allocate
device memory, which CUDA refuses during capture): its capture is refused and it runs eagerly,
which is why the classic Thompson call has no graph.
Arrays that outlive the call (state fields, scratch slots, tables) were made before the
capture and are part of the key, by address.

Health checks: a check inside the call records a device status word with the step's health
ledger (woof.core.health_ledger).  The capture keeps that write; each replay re-registers
the sites the capture saw, so a fault on a replayed step is refused at the step's drain as
on an eager one.  A call that must read the card on the host (a non-deferred check) cannot
be captured: the capture is refused, the call runs eagerly, and the graph stays off for that
card.

Step length: a captured launch keeps the scalar arguments it was recorded with.  A caller
whose launches take the step as a scalar must pass it through device memory instead (the
binary32 Thompson units read it from a module word, woof.core.thompson_f32.sync_graph_dt);
:meth:`StepGraph.run` takes ``prologue`` and ``epilogue`` callables recorded as the graph's
first and last nodes for that purpose.

One graph per key: the domains of a nested run, and a call that sometimes also makes the effective radii, each keep
their own and replay it.  THE BREAKAGE THIS PREVENTS: with one graph per card, two domains threw each other's away at
every step, so none was replayed, and each new one opened a CUDA stream, whose per-stream work memory is kept for the
life of the process: a 3-1 km nest grew by 6 GB in three forecast hours until the card was full.  A card has one
stream for all its graphs, and keeps the :data:`KEPT` keys last used.  A card also makes at most :data:`CAPTURES`
graphs of one call: a key that holds the time step is new at every change of an adaptive clock, and each capture of the
aerosol Thompson call left about 6 MB of card memory behind.  Past that number a new key runs without a graph.

One thread per card: when two threads (ranks sharing one card) reach the same
graph on one card, the graph is turned off on that card, because module words such as the
Thompson step are shared by every stream of a card.

``WOOF_PHYSICS_CUDA_GRAPH=0`` turns every such graph off (the calls run eagerly, with the
same arithmetic).
"""
from __future__ import annotations

import os
import sys
import traceback
import threading
from collections import OrderedDict

ENV = "WOOF_PHYSICS_CUDA_GRAPH"

#: Graphs a card keeps for one call.  A nested run needs two or three a domain; a moving nest leaves old ones behind.
KEPT = 24

#: Captures a card makes of one call in the life of the process.
CAPTURES = 48

_FALSY = frozenset(("0", "false", "no", "off"))
_LOCK = threading.Lock()
_DEVICE_THREADS: dict[tuple[str, int], set[int]] = {}


def graphs_allowed() -> bool:
    """False when ``WOOF_PHYSICS_CUDA_GRAPH`` is set to 0."""
    return os.environ.get(ENV, "").strip().lower() not in _FALSY


def shared_card(name: str, device: int) -> bool:
    """Record this thread for graph ``name`` on ``device``; True once two threads have."""
    with _LOCK:
        seen = _DEVICE_THREADS.setdefault((name, int(device)), set())
        seen.add(threading.get_ident())
        return len(seen) > 1


def closure_key(fn) -> tuple:
    """The device arrays ``fn`` closes over, by name, address and shape (for a graph's key).

    A replay writes to the addresses the capture saw; a scratch slot or field rebuilt at another
    address must make a new graph, never replay into memory that is no longer the array's.
    Arrays held in a dict the closure holds are included too.  Scalars (the step) are not.
    """
    import cupy as cp
    out = []
    for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if isinstance(value, cp.ndarray):
            out.append((name, int(value.data.ptr), value.shape))
        elif isinstance(value, dict):
            for k, v in value.items():
                if isinstance(v, cp.ndarray):
                    out.append((name, k, int(v.data.ptr), v.shape))
    return tuple(out)


class _Entry:
    __slots__ = ("key", "pool", "stream", "warm", "graph", "disabled", "sites")

    def __init__(self, key, cp, stream):
        self.key = key
        self.pool = cp.cuda.MemoryPool()
        self.stream = stream
        self.warm = False
        self.graph = None
        self.disabled = False
        self.sites: dict = {}


class StepGraph:
    """Warm, capture and replay one adapter call per card (see the module docstring)."""

    def __init__(self, name: str):
        self.name = name
        self._streams: dict[int, object] = {}
        self._entries: dict[int, OrderedDict] = {}
        self._captured: dict[int, int] = {}
        self.captures = 0
        self.replays = 0
        self.last_refusal: tuple[str, str] | None = None

    def entry(self, device: int):
        """The entry the card used last, or None."""
        kept = self._entries.get(int(device))
        return next(reversed(kept.values())) if kept else None

    def _entry_for(self, device: int, key, cp) -> _Entry:
        stream = self._streams.get(device)
        if stream is None:
            stream = self._streams[device] = cp.cuda.Stream(non_blocking=True)
        kept = self._entries.setdefault(device, OrderedDict())
        entry = kept.get(key)
        if entry is None:
            if len(kept) >= KEPT:
                stream.synchronize()                       # a graph still running keeps its memory until it ends
                kept.popitem(last=False)
            entry = kept[key] = _Entry(key, cp, stream)
        kept.move_to_end(key)
        return entry

    def run(self, key, body, *, prologue=None, epilogue=None) -> str:
        """Run ``body`` (a callable issuing the call's launches) once for this step.

        Returns how it ran: ``"eager"`` (not eligible), ``"warm"``, ``"captured"``,
        ``"replayed"`` or ``"refused"`` (the capture failed; eager from now on).
        """
        import cupy as cp
        from woof.core import health_ledger

        device = int(cp.cuda.Device().id)
        caller = cp.cuda.get_current_stream()
        if (not graphs_allowed() or caller.is_capturing()
                or shared_card(self.name, device)):
            body()
            return "eager"
        ledger = health_ledger.active()
        full_key = (key, None if ledger is None else (id(ledger), int(ledger.slots.data.ptr)))
        entry = self._entry_for(device, full_key, cp)
        if entry.disabled:
            body()
            return "eager"
        stream = entry.stream
        stream.wait_event(caller.record())
        how = "replayed"
        with stream, cp.cuda.using_allocator(entry.pool.malloc):
            if entry.graph is None and self._captured.get(device, 0) >= CAPTURES:
                body()
                how = "eager"
            elif entry.graph is None and not entry.warm:
                body()
                entry.warm = True
                how = "warm"
            elif entry.graph is None:
                self._captured[device] = self._captured.get(device, 0) + 1
                before = dict(ledger._describe) if ledger is not None else {}
                stream.begin_capture(mode=cp.cuda.runtime.streamCaptureModeThreadLocal)
                try:
                    if prologue is not None:
                        prologue()
                    body()
                    if epilogue is not None:
                        epilogue()
                    graph = stream.end_capture()
                except Exception as exc:
                    tb = traceback.format_exc()
                    frames = traceback.extract_tb(exc.__traceback__)
                    op = (f"{frames[-1].filename}:{frames[-1].lineno} in {frames[-1].name}: "
                          f"{frames[-1].line}" if frames else "<unknown>")
                    self.last_refusal = (op, tb)
                    try:
                        stream.end_capture()
                    except Exception:
                        pass
                    entry.disabled = True
                    print(f"woof: {self.name} CUDA graph capture refused at {op} ({exc}); "
                          f"this card runs the call without the graph\n{tb}",
                          file=sys.stderr, flush=True)
                    body()
                    how = "refused"
                else:
                    entry.graph = graph
                    self.captures += 1
                    if self.captures == 1:
                        print(f"woof: {self.name}: the call is replayed as a CUDA graph from here "
                              "on (WOOF_PHYSICS_CUDA_GRAPH=0 turns it off)", file=sys.stderr,
                              flush=True)
                    if ledger is not None:
                        entry.sites = {site: describe for site, describe
                                       in ledger._describe.items()
                                       if before.get(site) is not describe}
                    graph.launch(stream)
                    how = "captured"
            else:
                entry.graph.launch(stream)
                self.replays += 1
                if ledger is not None:
                    for site, describe in entry.sites.items():
                        ledger._describe[site] = describe
                        ledger.records += 1
        caller.wait_event(stream.record())
        return how

    def clear(self) -> None:
        self._entries.clear()

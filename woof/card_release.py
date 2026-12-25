"""Give the card back when the model stops, not when the process does.

THE BREAKAGE THIS PREVENTS: a forecast run by ``woof go`` or ``woof run``
kept every byte it had on the card until the command ended.  The maps, the
sounding columns and the receipts that follow the last step are CPU work, so
the card sat at 0 % with the domain's 10 to 30 GB still taken, for one to
several minutes a run, and nothing else could start on it.

:func:`give_back` is called by each forecast door after the last value it
reads from the card.  It drops the finished forecast's arrays, returns the
pools' memory to the driver on every card this process used, and tells a host
card queue that the rest of the command runs on the CPU
(``CARD_QUEUE_GPU_DONE``, a file the leased command appends its pid to, or
``CARD_QUEUE_PHASE``, a request file answered in ``FILE.ack``; the names the
hex engine's ``woof.hex.card_queue`` documents, with a site's own prefix in
``WOOF_CARD_QUEUE_PREFIX``).  Outside such a queue only the memory is given
back.  Nothing the run wrote or reports depends on it, so a failure here is
said and never ends a run.
"""
from __future__ import annotations

import gc
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

PREFIX = "CARD_QUEUE_"
PREFIX_ENV = "WOOF_CARD_QUEUE_PREFIX"
#: What a process started after the hand-back sees: no card.
CPU_ONLY = {"CUDA_VISIBLE_DEVICES": "", "GPUWM_NO_LOCAL_GPU": "1",
            "GPUWM_SOUNDINGS_RENDERER": "cpu"}
#: How long to wait for a queue's answer (it reads its request file every second).
ACK_SECONDS = 5.0


def _queue(suffix: str) -> str:
    site = os.environ.get(PREFIX_ENV, "")
    for prefix in (PREFIX, site):
        value = os.environ.get(prefix + suffix, "") if prefix else ""
        if value:
            return value
    return ""


def drop_arrays(*roots) -> int:
    """Forget every card array a finished forecast's objects still name; how many.

    For a door that waits for its pictures inside the frame that owns the
    model, where nothing goes out of scope until the wait is over.  Walks the
    objects of this engine only and puts ``None`` where an array was, so a read
    that should have happened earlier fails by name instead of reading freed
    memory.
    """
    cp = sys.modules.get("cupy")
    if cp is None:
        return 0
    seen, stack, dropped = set(), list(roots), 0
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, dict):
            pairs, put = list(item.items()), item.__setitem__
        elif isinstance(item, list):
            pairs, put = list(enumerate(item)), item.__setitem__
        elif isinstance(item, (tuple, set, frozenset)):
            stack.extend(item)
            continue
        elif type(item).__module__.partition(".")[0] in ("woof", "tilestream"):
            pairs = list(getattr(item, "__dict__", {}).items())
            put = lambda name, value, owner=item: object.__setattr__(owner, name, value)  # noqa: E731
        else:
            continue
        for name, value in pairs:
            if isinstance(value, cp.ndarray):
                put(name, None)
                dropped += 1
            else:
                stack.append(value)
    return dropped


def _drop_step_graphs() -> None:
    """Forget the recorded step graphs, each of which keeps a memory pool of its own.

    THE BREAKAGE THIS PREVENTS: an adaptive clock left twenty recorded Thompson
    calls of 600 MB each, outside the pool :func:`_free_pools` returns, so a run
    whose last step was over still held 12 GB of the card until it ended.
    """
    rk3 = sys.modules.get("woof.core.rk3_graph")
    if rk3 is not None:
        rk3.clear_graphs()
    thompson = sys.modules.get("woof.core.microphysics_aerosol")
    graph = getattr(thompson, "_MP28_GRAPH", None)
    if graph is not None:
        graph.clear()


def _free_pools() -> int:
    """Return every card's unused pool memory to the driver; the bytes that went."""
    cp = sys.modules.get("cupy")
    if cp is None or not cp.cuda.is_available():
        return 0
    freed, used = 0, []
    for device in range(cp.cuda.runtime.getDeviceCount()):
        with cp.cuda.Device(device):
            if int(cp.get_default_memory_pool().total_bytes()):
                used.append(device)  # never open a context on a card this run did not use
                cp.cuda.Device(device).synchronize()
    _drop_step_graphs()  # nothing replays them now
    for device in used:
        with cp.cuda.Device(device):
            pool = cp.get_default_memory_pool()
            held = int(pool.total_bytes())
            cp.fft.config.get_plan_cache().clear()
            pool.free_all_blocks()
            freed += held - int(pool.total_bytes())
    cp.get_default_pinned_memory_pool().free_all_blocks()
    return freed


def _tell_queue() -> bool:
    """Tell the queue that leased this command its card; True when it was told.

    Only the lease's own command may say it: its parent is the queue, by the
    pid the queue names or the pid in its request file's name.
    """
    marker, phase, lease = _queue("GPU_DONE"), _queue("PHASE"), _queue("LEASE_PID")
    parent = str(os.getppid())
    if marker and parent == lease:
        os.environ.update(CPU_ONLY)
        with open(marker, "a", encoding="ascii") as stream:
            stream.write(f"{os.getpid()}\n")
        return True
    if marker or not phase or not (
            parent == lease or parent in re.split(r"[-_.]", Path(phase).name)):
        return False
    os.environ.update(CPU_ONLY)
    request = Path(phase)
    seq = f"{os.getpid()}-{time.time_ns()}"
    pending = request.with_name(f"{request.name}.{os.getpid()}.new")
    pending.write_text(json.dumps({
        "seq": seq, "phase": "cpu", "keep_mib": 0, "pid": os.getpid(),
        "label": "woof: the forecast ended; maps and receipts on the CPU"}))
    os.replace(pending, request)
    answer = request.with_name(request.name + ".ack")
    began = time.monotonic()
    while time.monotonic() - began < ACK_SECONDS:
        try:
            if json.loads(answer.read_text()).get("seq") == seq:
                return True
        except (OSError, ValueError, AttributeError):
            pass
        time.sleep(0.2)
    return False


def give_back(*, error: BaseException | None = None, declare: bool = True) -> dict:
    """Free this process's card memory and, with ``declare``, tell the card queue.

    ``error`` is the failure a run ended with: its traceback holds the loop's
    frames and through them the whole domain, so their locals are dropped (the
    traceback still prints).  ``declare=False`` is a caller that will step
    another forecast in this process.
    """
    started = time.perf_counter()
    result = {"freed_bytes": 0, "queue_told": False}
    try:
        if error is not None:
            seen = error
            while seen is not None:
                traceback.clear_frames(seen.__traceback__)
                seen = seen.__cause__ or seen.__context__
        gc.collect()
        result["freed_bytes"] = _free_pools()
        if declare:
            result["queue_told"] = _tell_queue()
    except Exception as problem:  # noqa: BLE001 - the run is whole either way
        print(f"warning: the card's memory was not handed back "
              f"({type(problem).__name__}: {problem}); it is freed when this command ends",
              file=sys.stderr, flush=True)
        return result
    result["seconds"] = round(time.perf_counter() - started, 3)
    if result["freed_bytes"]:
        print(f"card free: {result['freed_bytes'] / 2**30:.1f} GiB handed back; the rest of "
              "this run is CPU work", flush=True)
    return result


__all__ = ["ACK_SECONDS", "CPU_ONLY", "PREFIX", "PREFIX_ENV", "drop_arrays", "give_back"]

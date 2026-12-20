"""Give a queued card back the moment a composing door's GPU work ends.

THE BREAKAGE THIS PREVENTS (reference system overflow box, 2026-10-27 21:05-21:28Z): zoom-globe arms
(``woof hex mesh-plan --global-mesh --generate --run``) held exclusive cards 6 and 7 at 0 % GPU through their
products stage (the Rust renderers and the ``rw_soundings --columns`` writer: 188 s of a 652 s lease on the
3 h 96 -> 3 km arm) while other jobs queued for those cards. The card queue (``run.sh``) could give a card back
early only once the leased command had EXITED and every process left was CPU-only; a composing door draws its
products as its own last stage, so it exited only after the maps were drawn. The plain ``forecast`` door
already detaches its products (``forecast_door.start_detached_products``); the composing doors had no way to
say "the card is free now, I am still running".

The contract with the queue (run.sh gpu-done, 2026-10-27): the queue gives the command it leases
``CARD_QUEUE_GPU_DONE`` (a file path) and ``CARD_QUEUE_LEASE_PID`` (its own pid; ``woof.hex.card_queue``). The leased command process
itself (its parent is the queue; a door composed under another command is not the lease's command and says
nothing) appends its pid to that file once it will not touch the card again, and starts everything after it
with no visible CUDA device. The queue then releases the cards while the command keeps running (once no
process in the tree that could still see the card is undeclared or on the card), still waits for the command,
and returns its exit code. The host-RAM lease stays until the command ends. Outside such a queue this does
nothing.

A queue that keeps the lease and lowers its card budget instead (``CARD_QUEUE_PHASE``, or the site prefix's
``PHASE``: a request file) is told the same moment with ``{"seq", "phase": "cpu", "keep_mib": 0}``; it answers in
``FILE.ack`` with that seq, and the rest of the card is free for other jobs at once. THE BREAKAGE THIS PREVENTS
(woof hex 0.7.11 zoom globe, 60 km with a 30 km CONUS box, one RTX 5090, 18 Dec 2026): that host's pool offers the
phase file and no ``GPU_DONE``, so the run held its whole 24,000 MiB share from the forecast's end (07:30:33Z) to the
command's end (07:34:24Z) with the card at 0 %. Such a queue names no lease pid; it names its phase file under its
own pid (``phase-PID-TOKEN.json``), so the same rule holds: only the lease's own command declares.
"""

from __future__ import annotations

import json
import os
import re
import time
from woof.hex import card_queue
from pathlib import Path
from typing import MutableMapping

GPU_DONE = card_queue.name(card_queue.GPU_DONE)
LEASE_PID = card_queue.name(card_queue.LEASE_PID)
PHASE = card_queue.name(card_queue.PHASE)
#: What a process that must not touch the card is started with. The sounding renderer draws through Vulkan, which
#: an empty CUDA_VISIBLE_DEVICES does not hide: THE BREAKAGE THIS PREVENTS (woof hex 0.7.12 hand-back proof,
#: 18 Dec 2026): with CUDA_VISIBLE_DEVICES empty, `rw_soundings --probe-device` still answered "gpu NVIDIA GeForce
#: RTX 5070 Ti Vulkan DiscreteGpu" for batches over 8 pictures a CPU thread, and a 508 MiB context no CUDA list
#: named showed on a card given back while the products rendered their soundings; GPUWM_SOUNDINGS_RENDERER=cpu answered
#: "cpu rasteriser".
CPU_ONLY = {"CUDA_VISIBLE_DEVICES": "", "GPUWM_NO_LOCAL_GPU": "1", "GPUWM_SOUNDINGS_RENDERER": "cpu"}
#: How long the door waits for a phase queue's answer (it polls its request file every second).
PHASE_ACK_SECONDS = 5.0


def _lease_command(lease: str, phase: str = "") -> bool:
    """Whether this process is the lease's own command: its parent is the queue (the queue's pid, or the pid a phase
    queue names its request file under)."""

    parent = str(os.getppid())
    if lease:
        return parent == lease
    return bool(phase) and parent in re.split(r"[-_.]", Path(phase).name)


def _cpu_phase(path: str) -> bool:
    """Ask a phase queue to lower this lease to what its tree still holds on the card; True when it answered."""

    request = Path(path)
    seq = f"{os.getpid()}-{time.time_ns()}"
    pending = request.with_name(f"{request.name}.{os.getpid()}.new")
    pending.write_text(json.dumps({"seq": seq, "phase": "cpu", "keep_mib": 0, "pid": os.getpid(),
                                   "label": "woof hex: the forecast ended; maps and products on the CPU"}))
    os.replace(pending, request)
    answer = request.with_name(request.name + ".ack")
    began = time.monotonic()
    while time.monotonic() - began < PHASE_ACK_SECONDS:
        try:
            if json.loads(answer.read_text()).get("seq") == seq:
                return True
        except (OSError, ValueError, AttributeError):
            pass
        time.sleep(0.2)
    return False


def gpu_work_done(env: MutableMapping[str, str] | None = None) -> bool:
    """Declare this process's GPU work over; True when a card queue was told.

    From here on this process and ``env`` (the environment a door passes to its later stages) see no CUDA
    device, so the products (CPU work in Rust binaries) cannot open a context on a card the queue has given to
    another job. Does nothing, and changes no environment, outside a lease or when this process is not the
    lease's own command."""

    path, lease = card_queue.get(card_queue.GPU_DONE), card_queue.get(card_queue.LEASE_PID)
    phase = "" if path else card_queue.get(card_queue.PHASE)
    if not (path or phase) or not _lease_command(lease, phase):
        return False
    # The environment changes before the queue is told, so nothing this door starts after the declaration
    # can see the card the queue is about to give away.
    os.environ.update(CPU_ONLY)
    if env is not None:
        env.update(CPU_ONLY)
    try:
        if phase:
            return _cpu_phase(phase)
        with open(path, "a", encoding="ascii") as marker:
            marker.write(f"{os.getpid()}\n")
    except OSError:
        return False
    return True


__all__ = ["CPU_ONLY", "GPU_DONE", "LEASE_PID", "PHASE", "PHASE_ACK_SECONDS", "gpu_work_done"]

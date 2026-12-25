# SPDX-License-Identifier: Apache-2.0
"""A run larger than its card: what the card cannot hold stays in the machine's own memory (``--host-memory on``).

THE BREAKAGE THIS PREVENTS (0.7.13): a region or a globe that needs more memory than its card has free was refused, and the
only ways on were a smaller region or more cards.

The run's arrays are made in memory the card and the machine share (CUDA managed memory). A kernel that reads an array
which is not on the card has it brought there, and what was read longest ago goes back to the machine. A step's dynamics
and its physics each read a part of the run, so what one of them does not need waits outside the card while the other
runs. The kernels, their order and their numbers are the run's own, so the values are those of a card that holds it all.

It is slower by what is moved, so a run that fits the card never takes it. One that does not takes it by itself only on a
card that could not hold it even empty and holds little of anyone else's (``--host-memory auto``, the default): a 60 km
default globe on a 24 GB card. On a card that could hold it when empty, others are using the rest, and a run in shared
memory fills what its card has free, so it would take room promised to them: there it takes it only when asked
(``--host-memory on``), and the refusal names it."""
from __future__ import annotations

from dataclasses import replace
import os
import sys
from typing import Any

#: What the forecast's ``--host-memory`` said (on, off or auto); ``taken`` once a run is on it.
SWITCH = "WOOF_HEX_HOST_MEMORY"
#: Of the machine's free memory, the part a run may plan with: the files it writes and other programs keep the rest.
HOST_SHARE = 0.8
#: Less to move is less to wait for: such a run keeps the small work areas and narrow radiation batches of a full card,
#: and its memory pool keeps what it has (giving a block back and taking it again moves its pages for nothing).
SMALLER = {"WOOF_HEX_FAST_SMALL_WORK": "1", "WOOF_HEX_RADIATION_WIDE": "0", "WOOF_FAST_ARENA_CAP_MIB": "1024",
           "WOOF_HEX_POOL_RELEASE": "0"}


def wanted(environ: Any = None) -> bool:
    env = os.environ if environ is None else environ
    return str(env.get(SWITCH, "") or "").strip().lower() in ("on", "1", "taken")


def by_itself(environ: Any = None) -> bool:
    """``--host-memory auto``: taken where the card could never hold the run and holds little else (:func:`admit`)."""
    env = os.environ if environ is None else environ
    return str(env.get(SWITCH, "") or "").strip().lower() == "auto"


def card_bytes(cp: Any) -> int | None:
    """All the memory of the run's card, or None where it cannot be read."""
    try:
        return int(cp.cuda.runtime.memGetInfo()[1])
    except Exception:  # noqa: BLE001 -- a card that cannot say is one the run does not take this way by itself
        return None


def takes_by_itself(required: int, free: int, total: int | None, host: int | None) -> bool:
    """``auto``: the card could not hold the run even empty, less than BUSY_SHARE of it is in use, and the machine
    has the rest to give."""
    from .card_choice import BUSY_SHARE
    return (total is not None and host is not None and int(required) > int(total)
            and int(total) - int(free) <= BUSY_SHARE * int(total) and int(required) - int(free) <= HOST_SHARE * host)


def would_take(required: int, free: int, total: int | None, *, switch: str | None, host_free: int | None = None) -> bool:
    """Whether the forecast door would run a one-card run of this price with its rest in the machine's memory, judged
    before the mesh and any download (the global and regional doors' early refusals), so a plain run is not refused
    there for what the door then takes. ``switch``: the run's --host-memory, None for the default (auto)."""
    asked = str(switch or "auto").strip().lower()
    if asked == "off" or int(required) <= int(free) or not offered():
        return False
    host = host_free_bytes() if host_free is None else host_free
    if asked != "on":
        return takes_by_itself(required, free, total, host)
    return host is not None and int(required) - int(free) <= HOST_SHARE * host


def door_words(switch: str | None) -> str:
    """The sentence an early refusal of the global or regional command adds."""
    return (" Or give --forecast-arg=--host-memory=on: what the card cannot hold stays in the machine's own memory, and "
            "the same forecast runs slower." if offered() and str(switch or "auto").strip().lower() != "on" else "")


def offered() -> bool:
    """Whether a refusal on this machine names it: Linux, not WSL, and a CUDA build of CuPy (an AMD one has no such
    memory), read without a CUDA context."""
    from .rank_processes import supported
    if not supported()[0]:
        return False
    try:
        import cupy
    except Exception:  # noqa: BLE001 -- no card stack here, so nothing to offer
        return False
    return not getattr(cupy.cuda.runtime, "is_hip", False)


def words() -> str:
    """The sentence a refusal adds."""
    return (" Or give --host-memory on: what the card cannot hold stays in the machine's own memory, and the same forecast "
            "runs slower.") if offered() and not wanted() else ""


def host_free_bytes(meminfo: str = "/proc/meminfo") -> int | None:
    try:
        with open(meminfo, encoding="ascii") as stream:
            return next(int(line.split()[1]) << 10 for line in stream if line.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError):
        return None


def why_not(cp: Any) -> str | None:
    """Why this card cannot fetch memory while a kernel runs, or None."""
    if getattr(cp.cuda.runtime, "is_hip", False):
        return "is for CUDA cards"
    if not cp.cuda.Device().attributes.get("ConcurrentManagedAccess"):
        return "needs a driver that moves memory while a kernel runs, which Windows does not have, WSL with it"
    return None


def admit(verdict: Any, *, cp: Any = None, host_free: int | None = None, total: int | None = None, say: Any = None) -> Any:
    """``verdict`` (an AdmissionVerdict) as it is, or admitted with the rest of the run in the machine's memory: when asked
    (``--host-memory on``), or by itself (``auto``) where the card could not hold the run even empty and less than
    :data:`woof.hex.card_choice.BUSY_SHARE` of it is in use, so no room promised to another run is taken.

    THE BREAKAGE ``auto`` PREVENTS (0.7.15): a 60 km default globe on a 24 GB card was refused by a plain command, and run
    with the card's pool held to 24,000 MiB it ran out at 25,314 MiB."""
    asked = wanted()
    if verdict.admitted or not (asked or by_itself()):
        return verdict
    try:
        if cp is None:
            import cupy as cp
        reason = why_not(cp)
    except Exception as error:  # noqa: BLE001 -- a card that cannot be read is not taken this way by itself
        if not asked:
            return verdict
        reason = f"could not read the card ({error})"
    if reason and not asked:
        return verdict
    if reason:
        raise ValueError(f"--host-memory on {reason}: name more cards (--devices 0,1), or run a smaller region")
    short = int(verdict.required_bytes) - int(verdict.free_bytes)
    host = host_free_bytes() if host_free is None else host_free
    if not asked and not takes_by_itself(int(verdict.required_bytes), int(verdict.free_bytes),
                                         card_bytes(cp) if total is None else total, host):
        return verdict
    if host is None or short > HOST_SHARE * host:
        held = "is not known" if host is None else f"is {HOST_SHARE * host / 2**20:,.0f} MiB"
        raise ValueError(f"--host-memory on: this run needs {short / 2**20:,.0f} MiB beside the card, and what the machine "
                         f"can give {held}: run a smaller region, or on more cards (--devices 0,1)")
    install(cp)
    (say or (lambda line: print(line, file=sys.stderr, flush=True)))(
        f"woof hex: this run needs {int(verdict.required_bytes) / 2**20:,.0f} MiB and the card has "
        f"{int(verdict.free_bytes) / 2**20:,.0f} MiB free, so {short / 2**20:,.0f} MiB of it stays in the machine's own memory "
        "and moves as the step needs it "
        + ("(--host-memory on)" if asked else "(the card could not hold it even empty; --host-memory off refuses instead)")
        + ": the same forecast, slower")
    return replace(verdict, admitted=True)


def install(cp: Any) -> None:
    """Serve every later array of this process from memory shared with the machine."""
    os.environ[SWITCH] = "taken"
    for name, value in SMALLER.items():
        os.environ.setdefault(name, value)
    if getattr(cp, "_default_memory_pool", None) is None:       # what get_default_memory_pool() gives every caller
        raise ValueError("--host-memory on: this CuPy keeps its default memory pool elsewhere than the releases it was tested with")
    cp._default_memory_pool = cp.cuda.MemoryPool(cp.cuda.malloc_managed)
    cp.cuda.set_allocator(cp._default_memory_pool.malloc)

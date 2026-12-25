"""Whether this computer's own memory holds a run, asked before any download, and said in the plans.

THE BREAKAGE THIS PREVENTS (woof hex to 0.7.13): only the card was checked. On a computer with 31 GB of memory the
system stopped a 120 km forecast part way, twice, after its downloads, and no plan, page or check had said how much it
takes.

What a run needs is what its forecast process holds, which no other setting lowers. Everything else beside it, the
kernel compiles, the live maps and the products pass, is sized from the memory that is free (:mod:`woof.hex.compile_memory`,
:mod:`woof.hex.first_look`), so on a large computer the same run takes more (:mod:`woof.hex.host_fit` has those peaks)."""
from __future__ import annotations

import sys
from typing import Any

MIB = 1 << 20

#: What the first look, the products pass and the system want beside the forecast to work side by side with it.
BESIDE_MIB = 8 * 1024


def available_mib() -> int | None:
    """What a new process may still take of this computer's memory, its own memory limit included; None where nothing
    says."""

    from .first_look import available_memory_bytes

    free = available_memory_bytes()
    if free is None:   # no /proc: what the engine reads on Windows
        from .compile_memory import available_mib as elsewhere
        return elsewhere()
    return int(free) // MIB


def swap_mib() -> int:
    """Free swap: a run that is short by less than this is slow, not stopped."""

    try:
        with open("/proc/meminfo", encoding="ascii") as lines:
            for line in lines:
                if line.startswith("SwapFree:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


#: What the default globe's process (the ``arwen`` route, gfs_v17, 55 levels, one card) held at its peak, (cells, MiB): one
#: or two hours of the 240, 120 and 60 km globes on 20 and 21 Dec 2026, the smaller figure where two computers differ (120
#: km 11,274 and 13,622; 60 km 18,284 to 21,356). THE BREAKAGE IT PREVENTS (0.7.15 before release): the route was priced
#: on the MPAS suites' line, 4,448 MiB for the 120 km run.
ARWEN_HELD = ((10_242, 7_884), (40_962, 11_274), (163_842, 18_284))
#: What each rank past the first adds there: two ranks of the 240 km globe held 18,929 MiB with everything beside them.
ARWEN_EXTRA_RANK_MIB = 9_000


def _arwen_mib(cells: float) -> float:
    """The measured sizes joined by straight lines, the first and the last carried on."""

    at = next((k for k in range(1, len(ARWEN_HELD)) if cells <= ARWEN_HELD[k][0]), len(ARWEN_HELD) - 1)
    (x0, y0), (x1, y1) = ARWEN_HELD[at - 1:at + 1]
    return y0 + (y1 - y0) * (cells - x0) / (x1 - x0)


def forecast_mib(cells: int, *, route: str, ranks: int = 1, levels: int = 55) -> int:
    """What the forecast's own processes hold at their peak: the measured line of ``global_ensemble`` (the whole-run
    high-water mark of the forecast process at 40,962 and 99,898 cells), its part by cells in proportion to the levels;
    on the WOOF-ArWen route that route's own runs."""

    from .global_ensemble import HOST_BYTES_FLOOR, HOST_BYTES_PER_CELL, HOST_BYTES_PER_EXTRA_RANK

    taller, more = max(1.0, int(levels) / 55.0), max(0, int(ranks) - 1)
    if route == "arwen":
        floor = _arwen_mib(0)
        return int(floor + (_arwen_mib(int(cells)) - floor) * taller + more * ARWEN_EXTRA_RANK_MIB)
    per_cell = HOST_BYTES_PER_CELL.get(route, HOST_BYTES_PER_CELL["mpas"]) * taller
    return int((HOST_BYTES_FLOOR + int(cells) * per_cell + more * HOST_BYTES_PER_EXTRA_RANK) // MIB)


def check(cells: int, *, route: str, ranks: int = 1, levels: int = 55, available: int | None = None,
          swap: int | None = None) -> dict[str, Any]:
    """``need_mib``, ``available_mib``, and at most one of ``refusal`` and ``note`` in words. A computer whose free memory
    cannot be read is neither refused nor warned."""

    need = forecast_mib(cells, route=route, ranks=ranks, levels=levels)
    free = available_mib() if available is None else int(available)
    out: dict[str, Any] = {"need_mib": need, "available_mib": free, "comfortable_mib": need + BESIDE_MIB}
    if free is None:
        return out
    size = f"{int(cells):,} cells" + (f" on {ranks} cards" if ranks > 1 else "")
    if free + (swap_mib() if swap is None else int(swap)) < need:
        out["refusal"] = (
            f"Not enough memory on this computer (not the card): a forecast of {size} holds about {need / 1024:,.0f} GB "
            f"and {free / 1024:,.1f} GB is free. Close other programs, or run a smaller mesh or region here.")
    elif free < need + BESIDE_MIB:
        out["note"] = (
            f"memory: a forecast of {size} holds about {need / 1024:,.0f} GB of this computer's memory and "
            f"{free / 1024:,.0f} GB is free, so kernels compile and maps are drawn fewer at a time")
    return out


def largest_cells(available: int, *, route: str = "arwen") -> int:
    """The most columns of 55 levels whose forecast ``available`` MiB holds (doctor), with a globe's default physics."""

    low, high = 0, 100_000_000
    while high - low > 1:
        half = (low + high) // 2
        low, high = (half, high) if forecast_mib(half, route=route) <= int(available) else (low, half)
    return low


def hold(cells: int, *, route: str, ranks: int = 1, levels: int = 55) -> int:
    """Tell the kernel compiles ahead of this run what the run itself will hold (MiB), so they leave it free."""

    from . import compile_memory

    need = forecast_mib(cells, route=route, ranks=ranks, levels=levels)
    compile_memory.hold_for_run(need)
    return need


def say(line: str) -> None:
    print(f"woof hex: {line}", file=sys.stderr, flush=True)


__all__ = ["BESIDE_MIB", "available_mib", "check", "forecast_mib", "hold", "largest_cells", "say", "swap_mib"]
